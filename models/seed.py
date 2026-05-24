import random
import numpy as np

def set_seed(seed: int):
    """
    Set random seeds for reproducibility across random, numpy and torch (if available).
    放在 models 包内，便于模型训练/评估时直接调用。
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        # 如果没有 torch 环境则忽略
        pass


