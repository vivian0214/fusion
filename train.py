# 使用Wald协议生成的LR/PAN输入训练全色锐化模型。
import os
import time

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter  # type: ignore

from config import Config
from dataset import get_train_loaders
from loss import SpectralFocusedLoss
from model import PansharpeningNet
from train_epoch import _use_amp, log_epoch, train_epoch, validate_epoch


def save_checkpoint(state, filename):
    """保存检查点"""
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")


def setup_logger(config):
    """初始化TensorBoard日志记录器"""
    os.makedirs(config.log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=config.log_dir)
    writer.add_text('Config', str(vars(config)), 0)
    return writer


def setup_model(config):
    """创建模型、损失函数、优化器和学习率调度器"""
    model = PansharpeningNet(config).to(config.device)
    criterion = SpectralFocusedLoss(
        l1_weight=config.l1_weight,
        sam_weight=config.sam_weight,
        spatial_weight=config.spatial_weight,
        correlation_weight=config.correlation_weight,
        ssim_weight=config.ssim_weight,
        edge_weight=getattr(config, 'edge_weight', 0),
        supervised_flag=True,
    ).to(config.device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=getattr(config, 'weight_decay', 0.0),
    )

    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=config.warm_factor,
        end_factor=1.0,
        total_iters=config.warmup_epochs,
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.num_epochs - config.warmup_epochs,
        eta_min=config.min_lr,
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[config.warmup_epochs],
    )
    return model, criterion, optimizer, scheduler


def _set_requires_grad(module, flag):
    for p in module.parameters():
        p.requires_grad = flag


def apply_training_stage(model, criterion, config, stage_name):
    if stage_name == 'spatial_pretrain':
        criterion.set_weights(
            l1_weight=config.stage1_l1_weight,
            sam_weight=config.stage1_sam_weight,
            spatial_weight=config.stage1_spatial_weight,
            correlation_weight=config.stage1_correlation_weight,
            ssim_weight=config.stage1_ssim_weight,
            edge_weight=config.stage1_edge_weight,
        )
        _set_requires_grad(model, True)
        return

    if stage_name == 'spectral_finetune':
        criterion.set_weights(
            l1_weight=config.stage2_l1_weight,
            sam_weight=config.stage2_sam_weight,
            spatial_weight=config.stage2_spatial_weight,
            correlation_weight=config.stage2_correlation_weight,
            ssim_weight=config.stage2_ssim_weight,
            edge_weight=config.stage2_edge_weight,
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


def train(config):
    """主训练流程"""
    if str(config.device).startswith('cuda'):
        torch.backends.cudnn.benchmark = getattr(config, 'cudnn_benchmark', True)
    writer = setup_logger(config)
    train_loader, val_loader = get_train_loaders(config)
    model, criterion, optimizer, scheduler = setup_model(config)
    scaler = torch.amp.GradScaler('cuda', enabled=_use_amp(config))
    os.makedirs(config.save_dir, exist_ok=True)

    if config.start_model is True and os.path.isfile(config.start_ckp):
        checkpoint = torch.load(config.start_ckp, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Initial model with {config.start_ckp}")

    best_val_loss = float('inf')
    start_epoch = 0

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

    global_step = 0
    current_stage = None
    for epoch in range(start_epoch, config.num_epochs):
        start_time = time.time()
        if getattr(config, 'use_two_stage', True):
            stage_name = 'spatial_pretrain' if epoch < config.stage1_epochs else 'spectral_finetune'
        else:
            stage_name = getattr(config, 'train_stage', 'spatial_pretrain')

        if stage_name != current_stage:
            apply_training_stage(model, criterion, config, stage_name)
            current_stage = stage_name
            print(f"Switch training stage -> {stage_name}")

        train_start = time.perf_counter()
        train_loss, train_l1, train_sam, global_step, train_timing = train_epoch(
            model, train_loader, criterion, optimizer, config, writer, global_step, scaler
        )
        train_elapsed = time.perf_counter() - train_start

        val_interval = max(1, int(getattr(config, 'val_interval', 1)))
        run_val = ((epoch + 1) % val_interval == 0) or (epoch == start_epoch) or (epoch + 1 == config.num_epochs)
        val_elapsed = 0.0
        val_loss = val_l1 = val_sam = None
        if run_val:
            val_start = time.perf_counter()
            val_loss, val_l1, val_sam = validate_epoch(model, val_loader, criterion, config)
            val_elapsed = time.perf_counter() - val_start

        # if epoch % 10 == 0:
        #     log_images(writer, epoch, val_loader, model, config)

        elapsed = time.time() - start_time
        val_text = (
            f"Val Loss: {val_loss:.4f} (L1: {val_l1:.4f}, SAM: {val_sam:.4f}) "
            if run_val else f"Val: skipped(interval={val_interval}) "
        )
        print(
            f"Epoch [{epoch + 1}/{config.num_epochs}] "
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

            lr = optimizer.param_groups[0]['lr']
            if run_val:
                log_epoch(writer, epoch, train_loss, train_l1, train_sam, val_loss, val_l1, val_sam, lr)

        scheduler.step()

    writer.close()
    print("Training finished!")


if __name__ == '__main__':
    config = Config()
    train(config)
