import torch
import pandas as pd
import numpy as np
import os
from models.module import DFQFactorVAEPro
from data.dataset import init_data_loader
from trainers.train_model import train_dfq_pro, validate_dfq_pro, save_checkpoint
from models.seed import set_seed
from config import Config
from models.predict import ModelPredictor
import wandb
from utils.log_kit import logger
from pathlib import Path

# 自动登录wandb
wandb_api_key = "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"
os.environ["WANDB_API_KEY"] = wandb_api_key
# 如果在需要代理的网络环境（如使用 Clash）下运行，强制进程使用本地 HTTP 代理（端口 7890）
# 将这两行放在任何 wandb/login 或 network 调用之前，确保上传走代理
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"
os.environ["ALL_PROXY"] = "http://127.0.0.1:7890"
wandb.login(key=wandb_api_key)


def create_config() -> Config:
    """
    创建配置对象，直接使用config.py中的默认配置

    Returns:
        config: 配置对象
    """
    # 加载默认配置
    config = Config()

    # 如果启用调试模式，使用小参数快速测试
    if config.training.debug:
        logger.info("启用调试模式，使用小参数快速测试")
        config.model.hidden_size = 12
        config.model.num_factor = 4
        config.model.num_latent = 8  # debug模式使用更少的特征
        config.data.seq_len = 3
        config.data.env_size = 3  # debug模式使用更少的环境变量
        config.data.label_size = 2  # debug模式使用更少的标签
        config.training.num_epochs = 20
        config.training.max_steps_per_epoch = 250

    logger.info("="*60)
    logger.info("配置信息:")
    logger.info(f"  模型类型: DFQ-FactorVAE-pro")
    logger.info(f"  数据路径: {config.data.processed_data_path}")
    logger.info(f"  训练轮数: {config.training.num_epochs}")
    logger.info(f"  学习率: {config.training.lr}")
    logger.info(f"  随机种子: {config.training.seed}")
    logger.info(f"  批次大小: {config.training.batch_size}")
    logger.info(f"  每轮最大步数: {config.training.max_steps_per_epoch}")
    logger.info(f"  早停耐心值: {config.training.early_stop}")
    logger.info(f"  Wandb启用: {config.training.use_wandb}")
    logger.info(f"  调试模式: {config.training.debug}")
    logger.info(f"  实验名称: {config.training.run_name}")
    logger.info("="*60)
    # 将训练保存目录改为 output/<run_name>/checkpoints，便于和后续输出（predictions/scores/backtest）统一放在 output 下
    try:
        project_root = Path(__file__).resolve().parents[0]
        out_dir = project_root.joinpath("output", config.training.run_name, "checkpoints")
        config.training.save_dir = str(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"训练 checkpoint 保存目录已设置为: {config.training.save_dir}")
    except Exception:
        # 不阻塞，保留原有配置
        pass
    return config


def main(config: Config):
    """
    主训练函数
    支持DFQ-FactorVAE-pro和原始FactorVAE模型
    """
    set_seed(config.training.seed)

    # 随机种子已由 set_seed 统一设置

    # 创建保存目录
    os.makedirs(config.training.save_dir, exist_ok=True)

    # 加载预处理好的数据
    logger.info("加载预处理好的数据...")
    processed_data_path = config.data.processed_data_path
    try:
        processed_data = pd.read_pickle(processed_data_path)
        logger.info(f"成功加载预处理数据: {processed_data_path}")
        logger.info(f"数据形状: {processed_data.shape}")

        # 验证数据维度
        cols = processed_data.columns.tolist()
        label_cols = [c for c in cols if c.startswith('LABEL')]
        env_cols = [c for c in cols if c.startswith(('month_', 'year_'))]
        feature_cols = [c for c in cols if not (c.startswith('LABEL') or c.startswith(('month_', 'year_')))]

        logger.info(f"数据信息: 特征列 {len(feature_cols)} 个, 环境变量列 {len(env_cols)} 个, 标签列 {len(label_cols)} 个")

        # 在非debug模式下验证数据维度
        if not config.training.debug:
            logger.info(f"配置要求: 特征 {config.model.num_latent} 个, 环境变量 {config.data.env_size} 个, 标签 {config.data.label_size} 个")
            if len(feature_cols) < config.model.num_latent:
                logger.error(f"❌ 特征数量不足: 需要{config.model.num_latent}, 实际{len(feature_cols)}")
                exit(1)
            if len(env_cols) < config.data.env_size:
                logger.error(f"❌ 环境变量数量不足: 需要{config.data.env_size}, 实际{len(env_cols)}")
                exit(1)
            if len(label_cols) < config.data.label_size:
                logger.error(f"❌ 标签数量不足: 需要{config.data.label_size}, 实际{len(label_cols)}")
                exit(1)
        else:
            logger.info(f"Debug模式: 使用前 {config.model.num_latent} 特征, {config.data.env_size} 环境变量, {config.data.label_size} 标签")

        # 根据 config.training.labels_to_run 选择要训练的 LABEL 列（支持列名字符串或数字周期）
        # 说明：推荐使用数字周期（如 5,20）或列名（如 "LABEL5"）。空列表或 None 表示训练所有 LABEL。
        requested = getattr(config.training, 'labels_to_run', None)
        if not requested:
            selected_label_cols = label_cols
        else:
            resolved = []
            for item in requested:
                # 支持整数周期，如 5 -> "LABEL5"
                if isinstance(item, int):
                    name = f"LABEL{item}"
                    if name in label_cols:
                        resolved.append(name)
                    else:
                        logger.warning(f"labels_to_run 指定的周期 {item} 对应列 '{name}' 在数据中未找到，跳过")
                elif isinstance(item, str):
                    # 字符串如果是纯数字，也按周期处理
                    if item.isdigit():
                        name = f"LABEL{int(item)}"
                        if name in label_cols:
                            resolved.append(name)
                        else:
                            logger.warning(f"labels_to_run 指定的周期字符串 '{item}' 对应列 '{name}' 在数据中未找到，跳过")
                    elif item in label_cols:
                        resolved.append(item)
                    else:
                        logger.warning(f"labels_to_run 中的名称 '{item}' 在数据中未找到，跳过")
                else:
                        logger.warning(f"labels_to_run 中的条目 {item} 类型不支持（仅支持整数周期或列名字符串），跳过")
            if len(resolved) == 0:
                logger.warning("未解析到有效的 labels_to_run，默认训练所有 LABEL")
                selected_label_cols = label_cols
            else:
                selected_label_cols = resolved

    except FileNotFoundError:
        raise FileNotFoundError(
            f"预处理数据文件不存在: {processed_data_path}\n"
            "请先运行: python make_dataset_pro.py"
        )

    # 按照每个 LABEL 单独训练（把当前 LABEL 放到最后一列，保证数据输入格式为：[特征] + [环境变量] + [LABEL]）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    for label_name in selected_label_cols:
        logger.info("="*40)
        logger.info(f"开始针对标签训练: {label_name}")
        run_name = f"{config.training.run_name}_{label_name}"

        # 为当前 label 构建选择列：特征 + 环境变量 + 当前 LABEL（放到最后）
        selected_features = feature_cols[:config.model.num_latent] + env_cols[:config.data.env_size] + [label_name]
        logger.info(f"选择特征: {len(feature_cols[:config.model.num_latent])} 特征 + {len(env_cols[:config.data.env_size])} 环境变量 + 1 标签 ({label_name}) = {len(selected_features)} 列")

        # 创建数据加载器（每个 label 使用独立的数据选择）
        train_dataloader = init_data_loader(
            processed_data,
            step_len=config.data.seq_len,
                                        shuffle=True,
            start=config.data.train_start,
            end=config.data.train_end,
            select_feature=selected_features
        )

        val_dataloader = init_data_loader(
            processed_data,
            step_len=config.data.seq_len,
            shuffle=False,
            start=config.data.val_start,
            end=config.data.val_end,
            select_feature=selected_features
        )

        # 为当前 label 初始化模型、优化器、调度器
        model = DFQFactorVAEPro(config)
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr, weight_decay=config.training.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.training.num_epochs * config.training.max_steps_per_epoch
        )

        # 预测器（用于每 epoch 生成预测）
        predictor = ModelPredictor(config)

        # 测试集 dataloader（用于每 epoch 输出测试集指标，可按需关闭）
        test_dataloader = init_data_loader(
            processed_data,
            step_len=config.data.seq_len,
                                        shuffle=False, 
            start=config.data.test_start,
            end=config.data.test_end,
            select_feature=selected_features
        )

        def build_labels_df(dataloader):
            """从 dataloader 构建 label DataFrame (MultiIndex datetime,instrument -> label)"""
            all_labels = []
            all_indices = []
            for batch_data, batch_indices in dataloader:
                # batch_data: (B, seq_len, feat+env+label)
                returns = batch_data[:, -1, -1].cpu().numpy().reshape(-1)
                all_labels.append(returns)
                all_indices.extend(batch_indices)
            if len(all_labels) == 0:
                return pd.DataFrame()
            labels_array = np.concatenate(all_labels, axis=0)
            flat_indices = []
            for b in all_indices:
                if isinstance(b, list):
                    flat_indices.extend(b)
                else:
                    flat_indices.append(b)
            if len(flat_indices) != len(labels_array):
                # 对齐失败时返回空 DataFrame，避免抛错
                return pd.DataFrame()
            multi_index = pd.MultiIndex.from_tuples(flat_indices, names=['datetime', 'instrument'])
            labels_df = pd.DataFrame(labels_array, index=multi_index, columns=['label'])
            return labels_df

        # 初始化 wandb（每个 label 单独一个 run）
        if config.training.use_wandb:
            wandb.init(
                project=config.training.wandb_project,
                config=config.__dict__,
                name=run_name,
                reinit=True,
                save_code=False,
                settings=wandb.Settings(start_method="thread"),
            )
            wandb.config.update(config.__dict__ if hasattr(config, '__dict__') else {})

        # 训练循环（每个 label 单独保存最优模型与日志）
        best_val_loss = float('inf')
        early_stop_counter = 0

        logger.info("开始训练...")
        for epoch in range(config.training.num_epochs):
            train_losses = train_dfq_pro(model, train_dataloader, optimizer, scheduler, config, epoch)
            val_losses = validate_dfq_pro(model, val_dataloader, config, epoch)

            train_loss = train_losses['total_loss']
            val_loss = val_losses['total_loss']

            logger.info(f"Epoch {epoch+1}/{config.training.num_epochs}: Train {train_loss:.4f} | Val {val_loss:.4f}")

            if config.training.use_wandb:
                wandb.log({
                    "epoch": epoch,
                    "train/total_loss": train_losses['total_loss'],
                    "train/reconstruction_loss": train_losses['reconstruction_loss'],
                    "train/vae_loss": train_losses['vae_loss'],
                    "train/env_vae_loss": train_losses['env_vae_loss'],
                    "train/inter_kl": train_losses['inter_kl'],
                    "val/total_loss": val_losses['total_loss'],
                    "val/reconstruction_loss": val_losses['reconstruction_loss'],
                    "val/vae_loss": val_losses['vae_loss'],
                    "val/env_vae_loss": val_losses['env_vae_loss'],
                    "val/inter_kl": val_losses['inter_kl'],
                    "learning_rate": scheduler.get_last_lr()[0]
                })



            # 早停与保存
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            save_path = os.path.join(config.training.save_dir, f'{run_name}_best_model.pt')
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, config, save_path)
            logger.info(f"保存最佳模型: {save_path}")
        else:
            early_stop_counter += 1
            if early_stop_counter >= config.training.early_stop:
                logger.info(f"早停触发，验证损失在 {config.training.early_stop} 个epoch内无改善，停止 {label_name} 的训练")
                break
        logger.info(f"{label_name} 训练完成！最佳验证损失: {best_val_loss:.4f}")
        if config.training.use_wandb:
            wandb.log({"best_val_loss": best_val_loss})
        wandb.finish()

    print("所有标签训练完成。")
    
if __name__ == '__main__':
    # 创建配置
    config = create_config()

    # 开始训练
    main(config)
