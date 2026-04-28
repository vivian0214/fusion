# 定义单个epoch的训练、验证、设备搬运和TensorBoard记录函数。
import time

import torch


def _use_amp(config):
    return bool(config.use_amp) and str(config.device).startswith('cuda')


def _sync_if_needed(config):
    if config.profile_timing and str(config.device).startswith('cuda'):
        torch.cuda.synchronize()


def _to_device(tensor, config):
    return tensor.to(config.device, non_blocking=config.non_blocking)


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

        optimizer.zero_grad(set_to_none=config.set_to_none)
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
        clip_norm = config.grad_clip_norm
        if clip_norm is not None and clip_norm < 0:
            raise ValueError(f"grad_clip_norm should >= 0 or None, got {clip_norm}")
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


def log_images(writer, epoch, val_loader, model, config, num_samples=4):
    """记录图像样例到TensorBoard，转换为RGB显示"""
    model.eval()
    with torch.no_grad():
        lr, pan, hr = next(iter(val_loader))
        pan = pan[:num_samples].to(config.device)
        ms = lr[:num_samples].to(config.device)
        gt = hr[:num_samples].to(config.device)
        out = model(pan, ms)

        def to_rgb(img):
            if img.shape[1] == 1:
                return img.repeat(1, 3, 1, 1)
            if img.shape[1] >= 3:
                return img[:, :3, :, :]
            raise ValueError(f"Unexpected channels: {img.shape[1]}")

        writer.add_images('Input/PAN', to_rgb(pan), epoch, dataformats='NCHW')
        writer.add_images('Input/MS', to_rgb(ms), epoch, dataformats='NCHW')
        writer.add_images('Output/Reconstructed', to_rgb(out), epoch, dataformats='NCHW')
        writer.add_images('Target/GT', to_rgb(gt), epoch, dataformats='NCHW')
