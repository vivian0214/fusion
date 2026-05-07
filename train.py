# 使用Wald协议生成的LR/PAN输入训练全色锐化模型。
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter  # type: ignore

from config import Config
from dataset import get_train_loaders
from loss import SpectralFocusedLoss
from myfunction.common_functions import define_path
from model import PansharpeningNet
from train_epoch import _use_amp, log_epoch, train_epoch, validate_epoch


def save_checkpoint(state, filename):
    """保存检查点"""
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")


def setup_logger(config):
    """初始化TensorBoard日志记录器"""
    define_path(config.log_dir)
    writer = SummaryWriter(log_dir=config.log_dir)
    writer.add_text('Config', str(vars(config)), 0)
    return writer


def setup_model(config):
    """创建模型、损失函数、优化器和学习率调度器"""
    if config.warmup_epochs < 0:
        raise ValueError(f"warmup_epochs should >= 0, got {config.warmup_epochs}")
    if config.hold_lr_epochs < 0:
        raise ValueError(f"hold_lr_epochs should >= 0, got {config.hold_lr_epochs}")
    cosine_epochs = config.num_epochs - config.warmup_epochs - config.hold_lr_epochs
    if cosine_epochs <= 0:
        raise ValueError(
            "num_epochs should be greater than warmup_epochs + hold_lr_epochs, "
            f"got num_epochs={config.num_epochs}, warmup_epochs={config.warmup_epochs}, "
            f"hold_lr_epochs={config.hold_lr_epochs}"
        )

    model = PansharpeningNet(config).to(config.device)
    criterion = SpectralFocusedLoss(
        l1_weight=config.l1_weight,
        sam_weight=config.sam_weight,
        spatial_weight=config.spatial_weight,
        correlation_weight=config.correlation_weight,
        ssim_weight=config.ssim_weight,
        edge_weight=config.edge_weight,
        supervised_flag=True,
        reconstruction_loss_type=config.loss_type,
    ).to(config.device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    schedulers = []
    milestones = []
    next_milestone = 0
    if config.warmup_epochs > 0:
        schedulers.append(
            optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=config.warm_factor,
                end_factor=1.0,
                total_iters=config.warmup_epochs,
            )
        )
        next_milestone += config.warmup_epochs
        milestones.append(next_milestone)
    if config.hold_lr_epochs > 0:
        schedulers.append(
            optim.lr_scheduler.ConstantLR(
                optimizer,
                factor=1.0,
                total_iters=config.hold_lr_epochs,
            )
        )
        next_milestone += config.hold_lr_epochs
        milestones.append(next_milestone)
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=config.min_lr,
    )
    schedulers.append(cosine_scheduler)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)
    return model, criterion, optimizer, scheduler


def _set_requires_grad(module, flag):
    for p in module.parameters():
        p.requires_grad = flag


def _load_stage2_start_model(model, checkpoint_state):
    """二阶段迁移加载：只允许一阶段模型缺少新增物理模块权重。"""
    incompatible = model.load_state_dict(checkpoint_state, strict=False)
    allowed_missing_prefixes = ("physics_descriptor", "physics_conditioner.")
    bad_missing = [
        key for key in incompatible.missing_keys
        if not key.startswith(allowed_missing_prefixes)
    ]
    if bad_missing:
        raise RuntimeError(f"Unexpected missing keys when loading start model: {bad_missing}")
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected keys when loading start model: {incompatible.unexpected_keys}")
    print(f"Missing keys while loading start model: {incompatible.missing_keys}")
    print(f"Unexpected keys while loading start model: {incompatible.unexpected_keys}")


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
        if config.stage2_freeze_backbone:
            _set_requires_grad(model, False)
            _set_requires_grad(model.cross_decoders, True)
            _set_requires_grad(model.reconstruction, True)
            if config.use_physics_conditioning:
                _set_requires_grad(model.physics_conditioner, True)
        else:
            _set_requires_grad(model, True)
        return

    raise ValueError(f'Unsupported stage_name: {stage_name}')


def train(config):
    """主训练流程"""
    if config.save_interval is not None and config.save_interval <= 0:
        raise ValueError(f"save_interval should > 0 or None, got {config.save_interval}")
    if str(config.device).startswith('cuda'):
        torch.backends.cudnn.benchmark = config.cudnn_benchmark
    writer = setup_logger(config)
    train_loader, val_loader = get_train_loaders(config)
    model, criterion, optimizer, scheduler = setup_model(config)
    scaler = torch.amp.GradScaler('cuda', enabled=_use_amp(config))
    define_path(config.save_dir)

    
    if config.start_model is True:
        start_ckp = Path(config.start_ckp)
        if not start_ckp.is_file():
            raise FileNotFoundError(f"start_ckp not found: {start_ckp}")
        checkpoint = torch.load(start_ckp, map_location=config.device)
        _load_stage2_start_model(model, checkpoint['model_state_dict'])
        print(f"Initial model with {start_ckp}")

    best_val_loss = float('inf')
    start_epoch = 0

    if config.resume:
        resume_ckp = Path(config.resume_ckp)
        if not resume_ckp.is_file():
            raise FileNotFoundError(f"resume_ckp not found: {resume_ckp}")
        print(f"Resuming from checkpoint {resume_ckp}")
        checkpoint = torch.load(resume_ckp, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        print(f"Resumed from epoch {start_epoch}, best val loss: {best_val_loss:.4f}")

    global_step = 0
    current_stage = None
    for epoch in range(start_epoch, config.num_epochs):
        start_time = time.time()
        if config.use_two_stage:
            stage_name = 'spatial_pretrain' if epoch < config.stage1_epochs else 'spectral_finetune'
        else:
            stage_name = config.train_stage

        if stage_name != current_stage:
            apply_training_stage(model, criterion, config, stage_name)
            current_stage = stage_name
            print(f"Switch training stage -> {stage_name}")

        train_start = time.perf_counter()
        train_loss, train_l1, train_sam, global_step, train_timing = train_epoch(
            model, train_loader, criterion, optimizer, config, writer, global_step, scaler
        )
        train_elapsed = time.perf_counter() - train_start

        val_interval = int(config.val_interval)
        if val_interval <= 0:
            raise ValueError(f"val_interval should > 0, got {config.val_interval}")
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
        if config.profile_timing:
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
        latest_interval = int(config.latest_interval)
        if latest_interval <= 0:
            raise ValueError(f"latest_interval should > 0, got {config.latest_interval}")
        if (epoch + 1) % latest_interval == 0 or epoch == start_epoch or epoch + 1 == config.num_epochs:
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
            save_checkpoint(latest_checkpoint, Path(config.save_dir) / 'latest.pth')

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
            save_checkpoint(best_checkpoint, Path(config.save_dir) / 'best.pth')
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
            save_checkpoint(epoch_checkpoint, Path(config.save_dir) / f'epoch_{epoch + 1}.pth')

            lr = optimizer.param_groups[0]['lr']
            if run_val:
                log_epoch(writer, epoch, train_loss, train_l1, train_sam, val_loss, val_l1, val_sam, lr)

        scheduler.step()

    writer.close()
    print("Training finished!")


if __name__ == '__main__':
    config = Config()
    train(config)
