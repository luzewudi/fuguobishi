import torch
import numpy as np
import pandas as pd
from typing import List, Optional, Union, Tuple, TYPE_CHECKING
from tqdm.auto import tqdm
import os
from config import Config
from utils.log_kit import logger

if TYPE_CHECKING:
    # 类型检查专用导入，便于 IDE 跳转
    from models.module import DFQFactorVAEPro, FactorVAE

class ModelPredictor:
    def __init__(self, config: Optional[Config] = None):
        """
        初始化预测器。可以传入一个 Config 实例，但通常可传 None，
        load_model 会在检测到 checkpoint 内保存的 config 时覆盖该属性。
        """
        self.config = config
    def load_model(self, model_path: str, device: str = 'auto') -> Tuple["DFQFactorVAEPro", str]:
        """
        简化后的加载逻辑：
        - 直接使用 torch.load(..., weights_only=False) 加载 checkpoint
        - 如果 checkpoint 中包含 `config`，则用其覆盖当前的 config（便于使用训练时的超参）
        - 只使用 `DFQFactorVAEPro` 构建模型
        - 尝试严格加载 state_dict，失败时回退为按形状匹配的非严格加载
        """
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"加载模型: {model_path}")
        logger.info(f"使用设备: {device}")

        # 直接加载 checkpoint（注意：假设该 checkpoint 来源可信）
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)

        # 如果 checkpoint 中有保存的 config，则直接用 checkpoint 的 config 覆盖当前 config
        if 'config' in checkpoint:
            try:
                logger.info("检测到 checkpoint 中的 `config`，将使用该配置覆盖当前 config")
                self.config = checkpoint['config']
            except Exception as e:
                print(f"警告：使用 checkpoint 中的 config 覆盖失败，保留当前 config（错误：{e}）")

        # 构建模型（仅使用 DFQFactorVAEPro）
        from models.module import DFQFactorVAEPro
        model = DFQFactorVAEPro(self.config)

        # 加载权重：优先严格加载，失败则按形状匹配部分加载
        sd_from_ckpt = checkpoint.get('model_state_dict', None)

        try:
            model.load_state_dict(sd_from_ckpt)
            logger.info("模型权重严格加载成功。")
        except RuntimeError as e:
            logger.warning(f"严格加载失败（可能存在结构或形状差异）：{e}")
            logger.info("尝试按形状匹配进行非严格加载（只加载匹配的键）。")
            model_state = model.state_dict()
            compatible = {
                k: v for k, v in sd_from_ckpt.items()
                if k in model_state and getattr(v, "shape", None) == getattr(model_state[k], "shape", None)
            }
            missing_in_ckpt = [k for k in model_state.keys() if k not in sd_from_ckpt]
            mismatched_shapes = [k for k, v in sd_from_ckpt.items() if k in model_state and getattr(v, "shape", None) != getattr(model_state[k], "shape", None)]
            if missing_in_ckpt:
                logger.debug(f"以下键在 checkpoint 中缺失（当前模型有但 checkpoint 没有）: {missing_in_ckpt}")
            if mismatched_shapes:
                logger.debug(f"以下键形状不匹配（未加载）: {mismatched_shapes}")
            model.load_state_dict(compatible, strict=False)
            print(f"非严格加载完成，已加载参数数: {len(compatible)}/{len(model_state)}")

        model.to(device)
        model.eval()
        logger.info("模型加载完成。")
        return model, device

    def predict_single_batch(self, model: "Union[DFQFactorVAEPro, FactorVAE]",
                           batch_data: torch.Tensor,
                           batch_indices: List,
                           device: str) -> Tuple[np.ndarray, List]:
        with torch.no_grad():
            batch_data = batch_data.to(device)
            # 假设 dataloader 已经通过 select_feature 只返回纯特征张量（不含环境变量与标签）。
            # 因此这里直接使用 batch_data 作为 features；若 upstream dataloader 包含 env/label，
            # 请在调用端确保已剔除，否则可能导致预测使用到不应包含的信息。
            features = batch_data
            predictions = model.prediction(features.float())
            return predictions.cpu().numpy(), batch_indices

    def generate_predictions(self, model: torch.nn.Module,
                           dataloader,
                           device: str,
                           save_path: Optional[str] = None) -> pd.DataFrame:
        logger.info("开始生成预测结果...")
        all_predictions = []
        all_indices = []
        with tqdm(total=len(dataloader), desc="Generating predictions") as pbar:
            for batch_data, batch_indices in dataloader:
                batch_predictions, batch_indices_processed = self.predict_single_batch(
                    model, batch_data, batch_indices, device
                )
                all_predictions.append(batch_predictions)
                all_indices.extend(batch_indices_processed)
                pbar.update(1)
        predictions_array = np.concatenate(all_predictions, axis=0)
        if all_indices:
            # 将每个样本的 index_item 缩为单个 (datetime, instrument) 标识（取窗口的最后一个时间点）
            flat_indices = []
            for batch_idx in all_indices:
                if isinstance(batch_idx, list) and len(batch_idx) > 0:
                    flat_indices.append(batch_idx[-1])
                else:
                    flat_indices.append(batch_idx)
            # 将 None 替换为 (pd.NaT, None) 以保证 MultiIndex 构建不会失败
            # flat_indices = [fi if fi is not None else (pd.NaT, None) for fi in flat_indices]
            multi_index = pd.MultiIndex.from_tuples(flat_indices, names=['datetime', 'instrument'])
            predictions_df = pd.DataFrame(
                predictions_array,
                index=multi_index,
                columns=['prediction']
            )
        else:
            predictions_df = pd.DataFrame(
                predictions_array,
                columns=['prediction']
            )
        logger.info(f"预测完成，共生成 {len(predictions_df)} 条预测结果")
        if save_path:
            predictions_df.to_pickle(save_path)
            logger.info(f"预测结果已保存到: {save_path}")
        return predictions_df

    def save_predictions(self, predictions: pd.DataFrame,
                        save_path: str,
                        format: str = 'pickle') -> None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if format == 'pickle':
            predictions.to_pickle(save_path)
        elif format == 'csv':
            predictions.to_csv(save_path)
        elif format == 'parquet':
            predictions.to_parquet(save_path)
        else:
            raise ValueError(f"不支持的格式: {format}")
        print(f"预测结果已保存到: {save_path} (格式: {format})")

def predict_model(model_path: str,
                 data_path: str,
                 save_path: Optional[str] = None,
                 model_type: str = 'auto') -> pd.DataFrame:
    from data.dataset import init_data_loader
    # 不再从外部传入 config；由 load_model 从 checkpoint 中获取并覆盖 predictor.config
    predictor = ModelPredictor(None)
    model, device = predictor.load_model(model_path)
    # 使用 checkpoint 中的配置（若 checkpoint 未包含则回退为默认 Config）
    config = predictor.config if getattr(predictor, "config", None) is not None else Config()
    import pandas as pd
    try:
        raw_data = pd.read_pickle(data_path)
        logger.info(f"加载预处理数据: {data_path}")
    except:
        pro_data_path = data_path.replace('.pkl', '_pro.pkl')
        try:
            raw_data = pd.read_pickle(pro_data_path)
            logger.info(f"加载预处理数据: {pro_data_path}")
        except:
            raise FileNotFoundError(f"找不到预处理数据文件。请先运行: python make_dataset_pro.py")

    # 按照 main.py 的逻辑识别列：feature_cols / env_cols / label_cols
    cols = raw_data.columns.tolist()
    label_cols = [c for c in cols if c.startswith('LABEL')]
    env_cols = [c for c in cols if c.startswith(('month_', 'year_'))]
    feature_cols = [c for c in cols if not (c.startswith('LABEL') or c.startswith(('month_', 'year_')))]

    logger.info(f"数据信息: 特征列 {len(feature_cols)} 个, 环境变量列 {len(env_cols)} 个, 标签列 {len(label_cols)} 个")
    
    # 完整性检查（在非 debug 模式下抛错）
    if not getattr(config.training, 'debug', False):
        print(f"配置要求: 特征 {config.model.num_latent} 个, 环境变量 {config.data.env_size} 个, 标签 {config.data.label_size} 个")
        if len(feature_cols) < config.model.num_latent:
            raise RuntimeError(f"特征数量不足: 需要{config.model.num_latent}, 实际{len(feature_cols)}")
        if len(env_cols) < config.data.env_size:
            raise RuntimeError(f"环境变量数量不足: 需要{config.data.env_size}, 实际{len(env_cols)}")
        if len(label_cols) < config.data.label_size:
            raise RuntimeError(f"标签数量不足: 需要{config.data.label_size}, 实际{len(label_cols)}")

    # 构造与训练时一致的特征选择：
    # 训练时模型只使用前 config.model.num_latent 个特征作为输入（环境变量与 LABEL 不应包含在模型输入中）
    selected_features = feature_cols[:config.model.num_latent]
    # 将 selected_features 传入 dataloader，确保模型输入维度与训练时一致（不含 env/label）
    test_dataloader = init_data_loader(
        raw_data,
        step_len=config.data.seq_len,
        shuffle=False,
        start=config.data.test_start,
        end=config.data.test_end,
        select_feature=selected_features
    )

    predictions = predictor.generate_predictions(model, test_dataloader, device, save_path)
    return predictions

if __name__ == "__main__":
    predictions = predict_model(
        model_path='./checkpoints/DFQ_FactorVAE_Pro_best_model.pt',
        data_path='./data/csi_data_pro.pkl',
        save_path='./predictions/dfq_pro_predictions.pkl'
    )
    logger.info(f"预测完成，结果形状: {predictions.shape}")
    logger.info("预测结果预览:\n" + predictions.head().to_string())


