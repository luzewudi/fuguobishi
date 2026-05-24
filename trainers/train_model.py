import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
import pandas as pd
import numpy as np
import wandb
from tqdm.auto import tqdm
from collections import deque
from utils.log_kit import logger

def train_dfq_pro(model, dataloader, optimizer, scheduler, config, epoch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    total_losses = {
        'total_loss': 0.0,
        'reconstruction_loss': 0.0,
        'vae_loss': 0.0,
        'env_vae_loss': 0.0,
        'inter_kl': 0.0
    }
    num_batches = 0

    with tqdm(total=min(len(dataloader), config.training.max_steps_per_epoch), desc=f"Training Epoch {epoch+1}") as pbar:
        for batch_data, batch_indices in dataloader:
            if num_batches >= config.training.max_steps_per_epoch:
                break

            num_features = config.model.num_latent
            num_env = config.data.env_size

            char = batch_data[:, :, :num_features]
            env_vars = batch_data[:, :, num_features:num_features + num_env]
            returns = batch_data[:, -1, -1].unsqueeze(-1)

            inputs = char.to(device).float()
            env_inputs = env_vars.to(device).float() if config.use_environmental_training else torch.zeros(
                inputs.size(0), inputs.size(1), config.data.env_size, device=device
            )
            labels = returns.to(device).float()

            optimizer.zero_grad()
            outputs = model(inputs, env_inputs, labels)

            if isinstance(outputs, dict) and 'total_loss' in outputs:
                loss_tensor = outputs['total_loss']
            else:
                loss_tensor = 0
                if isinstance(outputs, dict):
                    loss_tensor = (
                        config.model.lambda_recon * outputs.get('reconstruction_loss', 0) +
                        config.model.lambda_vae * outputs.get('vae_loss', 0) +
                        config.model.lambda_env_vae * outputs.get('env_vae_loss', 0) +
                        config.model.lambda_kl * outputs.get('inter_kl', 0)
                    )

            loss_tensor.backward()
            optimizer.step()

            if isinstance(outputs, dict):
                for k in total_losses.keys():
                    if k in outputs:
                        try:
                            total_losses[k] += float(outputs[k].item())
                        except Exception:
                            total_losses[k] += float(outputs[k])
            else:
                total_losses['total_loss'] += float(loss_tensor.item() if hasattr(loss_tensor, 'item') else loss_tensor)

            num_batches += 1
            pbar.set_postfix({'total_loss': f"{total_losses['total_loss'] / num_batches:.4f}"})
            pbar.update(1)

            if config.training.use_wandb and num_batches % max(1, config.training.log_every) == 0:
                log_dict = {}
                if isinstance(outputs, dict):
                    for k in ['total_loss', 'reconstruction_loss', 'vae_loss', 'env_vae_loss', 'inter_kl']:
                        if k in outputs:
                            log_dict[f"train/{k}"] = float(outputs[k].item()) if hasattr(outputs[k], 'item') else float(outputs[k])
                else:
                    log_dict["train/total_loss"] = float(loss_tensor.item()) if hasattr(loss_tensor, 'item') else float(loss_tensor)
                wandb.log(log_dict)

    avg_losses = {k: (v / num_batches if num_batches else 0.0) for k, v in total_losses.items()}
    if scheduler is not None:
        scheduler.step()

    try:
        smooth_steps = getattr(config.training, 'smooth_steps', 1)
        if smooth_steps and smooth_steps >= 1:
            if not hasattr(config.training, '_params_deque'):
                config.training._params_deque = deque(maxlen=smooth_steps)
            state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            config.training._params_deque.append(state_cpu)
    except Exception:
        logger.warning("警告: 保存参数快照时发生异常（参数平滑功能）")

    return avg_losses

@torch.no_grad()
def validate_dfq_pro(model, dataloader, config, epoch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    total_losses = {
        'total_loss': 0.0,
        'reconstruction_loss': 0.0,
        'vae_loss': 0.0,
        'env_vae_loss': 0.0,
        'inter_kl': 0.0
    }
    num_batches = 0

    with tqdm(total=len(dataloader), desc=f"Validation Epoch {epoch+1}") as pbar:
        for char_with_label, _ in dataloader:
            num_features = config.model.num_latent
            num_env = config.data.env_size

            char = char_with_label[:, :, :num_features]
            env_vars = char_with_label[:, :, num_features:num_features + num_env]
            returns = char_with_label[:, -1, -1].unsqueeze(-1)

            inputs = char.to(device).float()
            env_inputs = env_vars.to(device).float() if config.use_environmental_training else torch.zeros(
                inputs.size(0), inputs.size(1), config.data.env_size, device=device
            )
            labels = returns.to(device).float()

            outputs = model(inputs, env_inputs, labels)
            if isinstance(outputs, dict):
                for k in total_losses.keys():
                    if k in outputs:
                        try:
                            total_losses[k] += float(outputs[k].item())
                        except Exception:
                            total_losses[k] += float(outputs[k])
            num_batches += 1
            pbar.update(1)

    avg_losses = {k: (v / num_batches if num_batches else 0.0) for k, v in total_losses.items()}
    if config.training.use_wandb:
        wandb.log({f"val/{k}": v for k, v in avg_losses.items()})
    return avg_losses

def save_checkpoint(model, optimizer, scheduler, epoch, val_loss, config, save_path):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'val_loss': val_loss,
        'config': config
    }
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    try:
        torch.save(checkpoint, save_path)
        logger.info(f"检查点已保存到: {save_path}")
    except Exception:
        logger.error("错误: 无法保存原始检查点")

    try:
        params_deque = getattr(config.training, '_params_deque', None)
        if params_deque and len(params_deque) > 0:
            deque_list = list(params_deque)
            n = len(deque_list)
            avg_state = {}
            for k in deque_list[0].keys():
                tensor_sum = None
                for st in deque_list:
                    t = st[k].float()
                    tensor_sum = t if tensor_sum is None else tensor_sum + t
                avg_state[k] = (tensor_sum / n)
            smoothed_path = save_path.replace('.pt', '_smoothed.pt')
            smoothed_checkpoint = {
                'epoch': epoch,
                'model_state_dict': avg_state,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'val_loss': val_loss,
                'config': config,
                'smoothed_from': n
            }
            torch.save(smoothed_checkpoint, smoothed_path)
            logger.info(f"平滑模型检查点已保存到: {smoothed_path}")
    except Exception:
        logger.warning("警告: 计算或保存平滑模型时发生异常")

def load_checkpoint(model, optimizer, scheduler, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint.get('scheduler_state_dict') is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint.get('epoch', 0)
    val_loss = checkpoint.get('val_loss', None)
    logger.info(f"检查点已加载: epoch={epoch}, val_loss={val_loss}")
    return epoch, val_loss


