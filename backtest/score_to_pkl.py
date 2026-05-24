#!/usr/bin/env python3
"""
backtest/score_to_pkl.py
将模型输出的得分（长表或多文件）合并并保存为矩阵式 pkl，供后续因子分析/回测使用。

此脚本不接受命令行参数，使用项目中常见的默认路径。
"""
import os
import glob
import pandas as pd
from typing import List
from config import default_config
from pathlib import Path
import traceback
from utils.log_kit import logger



OUTPUT_ROOT = Path(__file__).resolve().parents[1].joinpath("output")

# 不再使用仓库根目录的固定路径常量，输入/输出均组织到 output/<model_name>/...
OUT_PATH = None
PREDICTIONS_FROM_MODEL_PATH = None

def load_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in (".pkl", ".pickle"):
        df = pd.read_pickle(path)
    elif ext in (".parquet",):
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"unsupported file: {path}")
    # normalize column names
    cols = {c.lower(): c for c in df.columns}
    def find(name_list):
        for n in name_list:
            if n in cols:
                return cols[n]
        return None
    date_col = find(["date", "trade_date", "time"])
    stock_col = find(["stock", "ticker", "symbol"])
    score_col = find(["score", "factor", "pred", "prediction", "value"])
    if date_col is None or stock_col is None or score_col is None:
        raise ValueError(f"cannot find required columns in {path}; found: {list(df.columns)}")
    df = df.rename(columns={date_col: "date", stock_col: "stock", score_col: "score"})
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df[["date", "stock", "score"]]

def read_inputs(globs: List[str]) -> pd.DataFrame:
    files = []
    for pattern in globs:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        raise FileNotFoundError(f"no input files found in patterns: {globs}")
    parts = []
    for f in files:
        try:
            parts.append(load_file(f))
        except Exception as e:
            logger.warning(f"skipping {f}: {e}")
    if not parts:
        raise RuntimeError("no valid score files loaded")
    df = pd.concat(parts, ignore_index=True)
    return df

def pivot_scores(df_long: pd.DataFrame) -> pd.DataFrame:
    df = df_long.copy()
    df_pivot = df.pivot_table(index="date", columns="stock", values="score", aggfunc="first")
    df_pivot = df_pivot.sort_index()
    return df_pivot



def main():
    # 支持多种查询 checkpoint 的方式：
    # 1) 环境变量 MODEL_PATH 指向单个 checkpoint 文件或包含 checkpoint 的目录
    # 2) 否则在 config.training.save_dir（默认 ./checkpoints）中扫描 *_best_model*.pt（并配对 _smoothed）
    from models.predict import predict_model

    def generate_from_model(checkpoint_path: str, save_dir: Path) -> pd.DataFrame:
        """对单个 checkpoint 生成 predictions 并返回长表格式 df_long"""
        logger.info(f"使用模型生成预测: {checkpoint_path}")
        model_name = None
        try:
            import torch
            ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            cfg = ck.get("config") if isinstance(ck, dict) else None
            if cfg is not None:
                try:
                    model_name = getattr(cfg.training, "run_name", None)
                except Exception:
                    try:
                        model_name = cfg.get("training", {}).get("run_name")
                    except Exception:
                        model_name = None
        except Exception:
            traceback.print_exc()
            model_name = None
        if not model_name:
            model_name = Path(checkpoint_path).stem

        model_out_dir = save_dir.joinpath(model_name)
        preds_dir = model_out_dir.joinpath("predictions")
        preds_dir.mkdir(parents=True, exist_ok=True)
        # 使用 config 中的数据路径（经过处理的数据）
        raw_data_path = default_config.data.processed_data_path
        # 如果配置路径是相对路径，基于项目根目录解析为绝对路径
        if not Path(raw_data_path).is_absolute():
            project_root = Path(__file__).resolve().parents[1]
            data_path = str(project_root.joinpath(raw_data_path))
        else:
            data_path = str(Path(raw_data_path))
        # 区分 smoothed 文件名
        stem = Path(checkpoint_path).stem
        save_preds_path = str(preds_dir.joinpath(f"predictions_{stem}.pkl"))
        preds = predict_model(model_path=checkpoint_path, data_path=data_path, save_path=save_preds_path)
        # 将 preds 转为长表
        if isinstance(preds.index, pd.MultiIndex):
            preds.index = preds.index.set_names(["datetime", "instrument"])
            df_long = preds.reset_index()
            if "datetime" in df_long.columns and "instrument" in df_long.columns:
                df_long = df_long.rename(columns={"datetime": "date", "instrument": "stock"})
            else:
                df_long = df_long.rename(columns={df_long.columns[0]: "date", df_long.columns[1]: "stock"})
            if "prediction" in df_long.columns:
                df_long = df_long.rename(columns={"prediction": "score"})
            elif "score" not in df_long.columns:
                valcol = [c for c in df_long.columns if c not in ("date", "stock")][0]
                df_long = df_long.rename(columns={valcol: "score"})
        else:
            df_long = preds.reset_index().rename(columns={preds.index.name or "index": "date", preds.columns[0]: "score"})
        df_long["date"] = pd.to_datetime(df_long["date"]).dt.date
        return df_long[["date", "stock", "score"]], model_name

    # 收集要处理的 checkpoint 列表
    # 根据 config.training.run_name 在 output/<run_name>/checkpoints 中查找 *_best_model*.pt
    model_name_root = getattr(default_config.training, "run_name", None) or "default_model"
    model_ckpt_dir = OUTPUT_ROOT.joinpath(model_name_root, "checkpoints")
    if not model_ckpt_dir.exists():
        # 回退到 config.training.save_dir（兼容老配置）
        model_ckpt_dir = Path(default_config.training.save_dir or "./checkpoints")
    if not model_ckpt_dir.exists():
        logger.error(f"未找到模型 checkpoint 目录: {model_ckpt_dir}，请确认训练已保存 checkpoint")
        return
    # 列出所有 *_best_model*.pt，但优先只将非 _smoothed 的 base ckpt 作为主处理列表，
    # 这样内部再对每个 base_ckpt 查找对应的 smoothed 文件并处理，避免重复三次运行。
    all_ckpts = sorted(model_ckpt_dir.glob("*_best_model*.pt"))
    base_ckpts = [p for p in all_ckpts if "_smoothed" not in p.stem]
    ckpt_paths = base_ckpts if base_ckpts else all_ckpts

    if not ckpt_paths:
        logger.error("未找到任何 checkpoint 文件，请检查 output/<run_name>/checkpoints 或 config.training.save_dir")
        return

    # 对每个 base checkpoint（best）处理，并尝试对应的 smoothed 文件
    for base_ckpt in ckpt_paths:
        smoothed_ckpt = base_ckpt.parent.joinpath(base_ckpt.stem + "_smoothed.pt")
        # 处理 base
        try:
            scores_long, model_name = generate_from_model(str(base_ckpt), OUTPUT_ROOT)
            df_mat = pivot_scores(scores_long)
            model_out_dir = OUTPUT_ROOT.joinpath(model_name)
            scores_dir = model_out_dir.joinpath("scores")
            scores_dir.mkdir(parents=True, exist_ok=True)
            out_path = scores_dir.joinpath("scores_from_model.pkl")
            pd.to_pickle(df_mat, str(out_path))
            logger.info(f"saved matrix scores to {out_path}")
        except Exception as e:
            logger.error(f"处理 {base_ckpt} 失败: {e}")
        # 如果存在 smoothed，则也生成预测与 scores，文件名带 smoothed 后缀
        if smoothed_ckpt.exists():
            try:
                scores_long_sm, model_name_sm = generate_from_model(str(smoothed_ckpt), OUTPUT_ROOT)
                df_mat_sm = pivot_scores(scores_long_sm)
                scores_dir_sm = OUTPUT_ROOT.joinpath(model_name_sm, "scores")
                scores_dir_sm.mkdir(parents=True, exist_ok=True)
                out_path_sm = scores_dir_sm.joinpath("scores_from_model_smoothed.pkl")
                pd.to_pickle(df_mat_sm, str(out_path_sm))
                logger.info(f"saved smoothed matrix scores to {out_path_sm}")
            except Exception as e:
                logger.error(f"处理 smoothed {smoothed_ckpt} 失败: {e}")

if __name__ == "__main__":
    main()


