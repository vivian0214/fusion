# 使用Wald协议生成的LR/PAN输入训练全色锐化模型。
import torch
# print(torch.cuda.is_available())
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter # type: ignore
from config import Config
from dataset import get_train_loaders
from model import PansharpeningNet
from loss import SpectralFocusedLoss
import os
import time


def _use_amp(config):
    return bool(getattr(config, 'use_amp', False)) and str(config.device).startswith('cuda')


def _sync_if_needed(config):
    if getattr(config, 'profile_timing', False) and str(config.device).startswith('cuda'):
        torch.cuda.synchronize()


def _to_device(tensor, config):
    return tensor.to(config.device, non_blocking=getattr(config, 'non_blocking', False))

def save_checkpoint(state, filename):
    """保存检查点"""
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")

def setup_logger(config):
    """初始化日志记录器"""
    os.makedirs(config.log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=config.log_dir)
    # 记录配置信息
    writer.add_text('Config', str(vars(config)), 0)
    return writer

def setup_model(config):
    """创建模型、损失函数、优化器和学习率调度器"""
    model = PansharpeningNet(config).to(config.device)
    criterion = SpectralFocusedLoss(l1_weight=config.l1_weight,
                                    sam_weight=config.sam_weight,
                                    spatial_weight=config.spatial_weight,
                                    correlation_weight=config.correlation_weight,
                                    ssim_weight=config.ssim_weight,
                                    edge_weight=getattr(config, 'edge_weight', 0),
                                    supervised_flag=True).to(config.device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=getattr(config, 'weight_decay', 0.0)
    )

    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=config.warm_factor,  # 起始因子（可配置，如 self.config.warmup_start_factor）
        end_factor=1.0,  # 结束因子，即恢复到原始学习率
        total_iters=config.warmup_epochs  # 预热 epoch 数
    )

    # 余弦退火调度器：预热之后使用，T_max 为剩余 epoch 数
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.num_epochs - config.warmup_epochs,
        eta_min=config.min_lr  # 最小学习率（可选，默认 0）
    )

    # 组合调度器：前 warmup_epochs 个 epoch 用 warmup_scheduler，之后用 cosine_scheduler
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[config.warmup_epochs]  # 在 warmup_epochs 步后切换
    )
    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    return model, criterion, optimizer, scheduler

def _set_requires_grad(module, flag):
    for p in module.parameters():
        p.requires_grad = flag

def apply_training_stage(model, criterion, config, stage_name):
    if stage_name == 'spatial_pretrain':
        criterion.set_weights(
            l1_weight=getattr(config, 'stage1_l1_weight', config.l1_weight),
            sam_weight=getattr(config, 'stage1_sam_weight', config.sam_weight),
            spatial_weight=getattr(config, 'stage1_spatial_weight', config.spatial_weight),
            correlation_weight=getattr(config, 'stage1_correlation_weight', config.correlation_weight),
            ssim_weight=getattr(config, 'stage1_ssim_weight', config.ssim_weight),
            edge_weight=getattr(config, 'stage1_edge_weight', getattr(config, 'edge_weight', 0)),
        )
        _set_requires_grad(model, True)
        return

    if stage_name == 'spectral_finetune':
        criterion.set_weights(
            l1_weight=getattr(config, 'stage2_l1_weight', config.l1_weight),
            sam_weight=getattr(config, 'stage2_sam_weight', config.sam_weight),
            spatial_weight=getattr(config, 'stage2_spatial_weight', config.spatial_weight),
            correlation_weight=getattr(config, 'stage2_correlation_weight', config.correlation_weight),
            ssim_weight=getattr(config, 'stage2_ssim_weight', config.ssim_weight),
            edge_weight=getattr(config, 'stage2_edge_weight', getattr(config, 'edge_weight', 0)),
        )
        if getattr(config, 'stage2_freeze_backbone', True):
            _set_requires_grad(model, False)
            _set_requires_grad(model.cross_decoders, True)
            _set_requires_grad(model.reconstruction, True)
            model.residual_alpha.requires_grad = True
        else:
            _set_requires_grad(model, True)
        return

    raise ValueError(f'Unsupported stage_name: {stage_name}')

def train_epoch(model, train_loader, criterion, optimizer, config, writer, global_step, scaler=None):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    total_l1 = 0.0
    total_sam = 0.0
    timing = {'data': 0.0, 'forward_loss': 0.0, 'backward': 0.0, 'optimizer': 0.0}
    end_time = time.perf_counter()
    amp_enabled = _use_amp(config)
    for lr, pan, hr in train_loader:
        _sync_if_needed(config)
        timing['data'] += time.perf_counter() - end_time

        pan = _to_device(pan, config)
        ms = _to_device(lr, config)
        gt = _to_device(hr, config)

        optimizer.zero_grad(set_to_none=getattr(config, 'set_to_none', True))
        _sync_if_needed(config)
        forward_start = time.perf_counter()
        with torch.amp.autocast('cuda', enabled=amp_enabled):
            output = model(pan, ms)
            loss, loss_dict = criterion(output, gt, pan)
        _sync_if_needed(config)
        timing['forward_loss'] += time.perf_counter() - forward_start

        backward_start = time.perf_counter()
        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        clip_norm = getattr(config, 'grad_clip_norm', None)
        if clip_norm is not None and clip_norm > 0:
            if amp_enabled and scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        _sync_if_needed(config)
        timing['backward'] += time.perf_counter() - backward_start

        optim_start = time.perf_counter()
        if amp_enabled and scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        _sync_if_needed(config)
        timing['optimizer'] += time.perf_counter() - optim_start

        total_loss += loss.item()
        total_l1 += loss_dict['l1']
        total_sam += loss_dict['sam']
        global_step += 1
        end_time = time.perf_counter()

        # # 每100步记录损失
        # if global_step % 100 == 0:
        #     writer.add_scalar('Loss/train_step', loss.item(), global_step)
        #     writer.add_scalar('Loss/train_l1_step', loss_dict['l1'], global_step)
        #     writer.add_scalar('Loss/train_sam_step', loss_dict['sam'], global_step)

    avg_loss = total_loss / len(train_loader)
    avg_l1 = total_l1 / len(train_loader)
    avg_sam = total_sam / len(train_loader)
    return avg_loss, avg_l1, avg_sam, global_step, timing

def validate_epoch(model, val_loader, criterion, config):
    """验证一个epoch"""
    model.eval()
    total_loss = 0.0
    total_l1 = 0.0
    total_sam = 0.0
    amp_enabled = _use_amp(config)
    with torch.no_grad():
        for lr, pan, hr in val_loader:
            pan = _to_device(pan, config)
            ms = _to_device(lr, config)
            gt = _to_device(hr, config)
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                output = model(pan, ms)
                loss, loss_dict = criterion(output, gt, pan)
            total_loss += loss.item()
            total_l1 += loss_dict['l1']
            total_sam += loss_dict['sam']
    avg_loss = total_loss / len(val_loader)
    avg_l1 = total_l1 / len(val_loader)
    avg_sam = total_sam / len(val_loader)
    return avg_loss, avg_l1, avg_sam

def log_epoch(writer, epoch, train_loss, train_l1, train_sam,
              val_loss, val_l1, val_sam, lr):
    """记录epoch级别的标量"""
    writer.add_scalar('Loss/train_epoch', train_loss, epoch)
    writer.add_scalar('Loss/train_l1_epoch', train_l1, epoch)
    writer.add_scalar('Loss/train_sam_epoch', train_sam, epoch)
    writer.add_scalar('Loss/val_epoch', val_loss, epoch)
    writer.add_scalar('Loss/val_l1_epoch', val_l1, epoch)
    writer.add_scalar('Loss/val_sam_epoch', val_sam, epoch)
    writer.add_scalar('Learning_rate', lr, epoch)

# def log_images(writer, epoch, val_loader, model, config, num_samples=4):
#     """记录图像样例到TensorBoard"""
#     model.eval()
#     with torch.no_grad():
#         lr, pan, hr = next(iter(val_loader))
#         print(f'lr:{lr.shape}')
#         print(f'pan: {pan.shape}')
#         print(f'hr: {hr.shape}')
#         pan = pan[:num_samples].to(config.device)
#         ms = lr[:num_samples].to(config.device)
#         gt = hr[:num_samples].to(config.device)
#         out = model(pan, ms)
#
#         writer.add_images('Input/PAN', pan, epoch, dataformats='NCHW')
#         writer.add_images('Input/MS', ms, epoch, dataformats='NCHW')
#         writer.add_images('Output/Reconstructed', out, epoch, dataformats='NCHW')
#         writer.add_images('Target/GT', gt, epoch, dataformats='NCHW')

def log_images(writer, epoch, val_loader, model, config, num_samples=4):
    """记录图像样例到TensorBoard（转换为RGB显示）"""
    model.eval()
    with torch.no_grad():
        lr, pan, hr = next(iter(val_loader))   # lr: (B, C_ms, H_low, W_low), pan: (B,1,H,W), hr: (B, C_ms, H, W)
        # 只取前 num_samples 个样本
        pan = pan[:num_samples].to(config.device)
        ms = lr[:num_samples].to(config.device)   # 低分辨率MS
        gt = hr[:num_samples].to(config.device)   # 高分辨率真值
        out = model(pan, ms)                     # 融合结果 (B, 9, H, W)

        # 转换为 3 通道 RGB 显示
        def to_rgb(img):
            """
            img: (B, C, H, W) 范围 [0,1]
            返回: (B, 3, H, W) RGB图像
            """
            if img.shape[1] == 1:  # 单通道 -> 复制为3通道
                return img.repeat(1, 3, 1, 1)
            elif img.shape[1] >= 3:  # 多通道 -> 取前3个通道
                return img[:, :3, :, :]
            else:
                raise ValueError(f"Unexpected channels: {img.shape[1]}")

        # 记录图像（确保值在[0,1]）
        writer.add_images('Input/PAN', to_rgb(pan), epoch, dataformats='NCHW')
        writer.add_images('Input/MS', to_rgb(ms), epoch, dataformats='NCHW')
        writer.add_images('Output/Reconstructed', to_rgb(out), epoch, dataformats='NCHW')
        writer.add_images('Target/GT', to_rgb(gt), epoch, dataformats='NCHW')

def train(config):
    """主训练流程"""
    # 1. 初始化
    if str(config.device).startswith('cuda'):
        torch.backends.cudnn.benchmark = getattr(config, 'cudnn_benchmark', True)
    writer = setup_logger(config)
    train_loader, val_loader = get_train_loaders(config)
    model, criterion, optimizer, scheduler = setup_model(config)
    scaler = torch.amp.GradScaler('cuda', enabled=_use_amp(config))
    os.makedirs(config.save_dir, exist_ok=True)
    # 指定模型初始化
    if config.start_model is True and os.path.isfile(config.start_ckp):
        checkpoint = torch.load(config.start_ckp, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Initial model with {config.start_ckp}")

    # 用于记录最佳验证损失
    best_val_loss = float('inf')
    start_epoch = 0

    # 恢复训练
    if config.resume and os.path.isfile(config.resume_ckp):
        print(f"Resuming from checkpoint {config.resume_ckp}")
        checkpoint = torch.load(config.resume_ckp, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"Resumed from epoch {start_epoch}, best val loss: {best_val_loss:.4f}")

    # # 可选：记录模型结构
    # dummy_pan = torch.randn(1, config.pan_channels, 256, 256).to(config.device)
    # dummy_ms = torch.randn(1, config.ms_channels, 64, 64).to(config.device)
    # writer.add_graph(model, (dummy_pan, dummy_ms))

    global_step = 0
    current_stage = None
    for epoch in range(start_epoch,config.num_epochs):
        start_time = time.time()
        if getattr(config, 'use_two_stage', True):
            stage_name = 'spatial_pretrain' if epoch < config.stage1_epochs else 'spectral_finetune'
        else:
            stage_name = getattr(config, 'train_stage', 'spatial_pretrain')

        if stage_name != current_stage:
            apply_training_stage(model, criterion, config, stage_name)
            current_stage = stage_name
            print(f"Switch training stage -> {stage_name}")

        # 训练
        train_start = time.perf_counter()
        train_loss, train_l1, train_sam, global_step, train_timing = train_epoch(
            model, train_loader, criterion, optimizer, config, writer, global_step, scaler
        )
        train_elapsed = time.perf_counter() - train_start

        # 验证
        val_interval = max(1, int(getattr(config, 'val_interval', 1)))
        run_val = ((epoch + 1) % val_interval == 0) or (epoch == start_epoch) or (epoch + 1 == config.num_epochs)
        val_elapsed = 0.0
        val_loss = val_l1 = val_sam = None
        if run_val:
            val_start = time.perf_counter()
            val_loss, val_l1, val_sam = validate_epoch(model, val_loader, criterion, config)
            val_elapsed = time.perf_counter() - val_start


        # # 每10个epoch记录图像
        # if epoch % 10 == 0:
        #     log_images(writer, epoch, val_loader, model, config)

        # 打印信息
        elapsed = time.time() - start_time
        val_text = (
            f"Val Loss: {val_loss:.4f} (L1: {val_l1:.4f}, SAM: {val_sam:.4f}) "
            if run_val else f"Val: skipped(interval={val_interval}) "
        )
        print(f"Epoch [{epoch+1}/{config.num_epochs}] "
              f"Stage: {stage_name} "
              f"Train Loss: {train_loss:.4f} (L1: {train_l1:.4f}, SAM: {train_sam:.4f}) "
              f"{val_text}"
              f"Time: {elapsed:.2f}s"
              )
        if getattr(config, 'profile_timing', False):
            print(
                "Timing "
                f"train={train_elapsed:.2f}s "
                f"val={val_elapsed:.2f}s "
                f"data={train_timing['data']:.2f}s "
                f"forward_loss={train_timing['forward_loss']:.2f}s "
                f"backward={train_timing['backward']:.2f}s "
                f"optimizer={train_timing['optimizer']:.2f}s"
            )

        # 1. 保存最新模型
        checkpoint_val_loss = val_loss if run_val else best_val_loss
        latest_interval = getattr(config, 'latest_interval', 1)
        if latest_interval is not None and (
            (epoch + 1) % int(latest_interval) == 0 or epoch == start_epoch or epoch + 1 == config.num_epochs
        ):
            latest_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'train_loss': train_loss,
                'val_loss': checkpoint_val_loss,
                'best_val_loss': best_val_loss,
            }
            save_checkpoint(latest_checkpoint, os.path.join(config.save_dir, 'latest.pth'))

        # 2. 保存最佳模型（基于验证损失）
        if run_val and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
            }
            save_checkpoint(best_checkpoint, os.path.join(config.save_dir, 'best.pth'))
            print(f"New best model saved with val loss {val_loss:.4f}")

        # 3. 可选：每隔一定epoch保存一个带编号的检查点（如每10个epoch）
        if config.save_interval is not None and (epoch + 1) % config.save_interval == 0:
            epoch_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'train_loss': train_loss,
                'val_loss': checkpoint_val_loss,
                'best_val_loss': best_val_loss,
            }
            save_checkpoint(epoch_checkpoint, os.path.join(config.save_dir, f'epoch_{epoch + 1}.pth'))

            # tensorboard记录
            lr = optimizer.param_groups[0]['lr']

            if run_val:
                log_epoch(writer, epoch, train_loss, train_l1, train_sam,
                          val_loss, val_l1, val_sam, lr)

        # 更新学习率
        scheduler.step()


    writer.close()
    print("Training finished!")

if __name__ == '__main__':
    config = Config()
    train(config)
