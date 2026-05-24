#!/usr/bin/env python3
"""
scores_pkl_to_npy.py

将 output 目录下各策略的 scores 文件夹中的 pkl 得分矩阵转换为 npy 格式。

【关键】使用与 sim_backtest.py 相同的 data/npydata 目录中的 dates.npy 和 ticker_names.npy
作为基准，确保所有因子矩阵的行列完全对齐。

输入: output/<策略名>/scores/scores_from_model.pkl
               output/<策略名>/scores/scores_from_model_smoothed.pkl
      data/npydata/ticker_names.npy  （股票列表基准）
      data/npydata/dates.npy         （日期列表基准）

输出: E:/FactorVAE预测因子得分文件/<策略名>.npy
               E:/FactorVAE预测因子得分文件/<策略名>_smoothed.npy

npy 形状为 (n_stocks, n_dates)，空值填充为 NaN。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ====== 路径配置 ======
# 项目根目录（脚本所在目录的父目录）
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# data/npydata 目录（与 sim_backtest.py 保持一致）
# 如果不存在，尝试从用户指定的原始数据目录获取
NP_DATA_DIR = PROJECT_ROOT / "data" / "npydata"

# 备用路径：如果 npydata 不存在，使用原始数据目录
EOD_DATA_DIR = Path("D:/凯纳/原始数据/eod")

# output 目录
OUTPUT_ROOT = PROJECT_ROOT / "output"

# 输出目录
OUTPUT_DIR = Path("E:/FactorVAE预测因子得分文件")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _to_text(x: Any) -> str:
    """稳健地把 bytes / numpy.bytes_ 等转换为 str。"""
    try:
        if isinstance(x, (bytes, bytearray, np.bytes_)):
            b = bytes(x)
            for enc in ("utf-8", "gb18030"):
                try:
                    return b.decode(enc)
                except Exception:
                    pass
            return b.decode("utf-8", errors="replace")
    except Exception:
        pass
    return str(x)


def normalize_stock_code(code: Any) -> str:
    """
    将股票代码标准化为 6 位字符串。
    - 兼容 b'000001' / '000001.SZ' / 'SZ000001' / 'SH600006' 等
    """
    s = _to_text(code).strip()
    if not s:
        return ""
    # 提取数字
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 6:
        return digits[-6:]
    if digits:
        return digits.zfill(6)
    return s


def normalize_date(d) -> str:
    """将日期转换为 8 位 YYYYMMDD 格式字符串。"""
    s = _to_text(d).strip()
    if "-" in s:
        s = s.replace("-", "")
    # 只保留数字并截取前8位
    s = "".join(ch for ch in s if ch.isdigit())[:8]
    return s


def _load_tickers_and_dates() -> tuple[list[str], list[str]]:
    """
    读取 ticker_names.npy 与 dates.npy，并统一为（6位ticker、8位YYYYMMDD日期）。
    这是确保所有因子矩阵行列对齐的关键！

    尝试多个路径：
    1. data/npydata/
    2. EOD_DATA_DIR (D:/凯纳/原始数据/eod)
    """
    # 尝试的路径列表
    possible_paths = [
        (NP_DATA_DIR / "ticker_names.npy", NP_DATA_DIR / "dates.npy"),
        (EOD_DATA_DIR / "ticker_names.npy", EOD_DATA_DIR / "dates.npy"),
        (EOD_DATA_DIR / "ticker_names.npy", EOD_DATA_DIR / "DATE.npy"),  # 大写变体
        (EOD_DATA_DIR / "TICKER.npy", EOD_DATA_DIR / "dates.npy"),
    ]

    for ticker_path, dates_path in possible_paths:
        if ticker_path.exists() and dates_path.exists():
            print(f"找到基准文件: {ticker_path.parent}")
            ticker_names_raw = np.load(str(ticker_path), allow_pickle=True)
            dates_raw = np.load(str(dates_path), allow_pickle=True)

            # 标准化股票代码（保留所有行，无法解析的保留原值）
            tickers: list[str] = []
            for t in ticker_names_raw:
                normalized = normalize_stock_code(t)
                tickers.append(normalized)  # 即使是空字符串也保留
            invalid_tickers = sum(1 for t in tickers if not t)
            if invalid_tickers:
                print(f"  [注意] 有 {invalid_tickers} 个股票代码无法解析，将保留占位但不填充数据")

            # 标准化日期（保留所有行，无法解析的保留原值）
            dates_8: list[str] = []
            for d in dates_raw:
                normalized = normalize_date(d)
                dates_8.append(normalized)  # 即使是空字符串也保留
            invalid_dates = sum(1 for d in dates_8 if not d)
            if invalid_dates:
                print(f"  [注意] 有 {invalid_dates} 个日期无法解析，将保留占位但不填充数据")

            print(f"基准 ticker 数量: {len(tickers)}")
            print(f"基准日期数量: {len(dates_8)}")
            if dates_8:
                print(f"日期范围: {dates_8[0]} ~ {dates_8[-1]}")

            return tickers, dates_8

    # 都找不到
    print(f"[警告] 未找到基准文件，尝试过的路径:")
    for tp, dp in possible_paths:
        print(f"  ticker: {tp} -> {'存在' if tp.exists() else '不存在'}")
        print(f"  dates:  {dp} -> {'存在' if dp.exists() else '不存在'}")
    return [], []


def _infer_tickers_and_dates_from_pkl(pkl_path: Path) -> tuple[list[str], list[str]]:
    """
    从 pkl 文件推断 ticker 和 date 列表。
    这作为备用方案，当基准文件不存在时使用。
    """
    df = pd.read_pickle(str(pkl_path))
    # 从列名推断股票代码
    original_cols = df.columns.tolist()
    normalized_cols = [normalize_stock_code(c) for c in original_cols]

    # 检查是否有重复或空值
    empty_count = sum(1 for c in normalized_cols if not c)
    dup_count = len(normalized_cols) - len(set(normalized_cols))
    print(f"[推断] 原始列数: {len(original_cols)}")
    print(f"[推断] 标准化后空值: {empty_count}")
    print(f"[推断] 标准化后重复: {dup_count}")

    if empty_count > 0 or dup_count > 0:
        # 去除空值但保留所有唯一的非空代码
        tickers = []
        seen = set()
        for c in normalized_cols:
            if c and c not in seen:
                tickers.append(c)
                seen.add(c)
        print(f"[推断] 去重后股票数: {len(tickers)}")
    else:
        tickers = normalized_cols

    # 从索引推断日期
    dates_8 = [normalize_date(d) for d in df.index]
    print(f"[推断] pkl ticker 数量: {len(tickers)}")
    print(f"[推断] pkl 日期数量: {len(dates_8)}")
    if dates_8:
        print(f"[推断] pkl 日期范围: {dates_8[0]} ~ {dates_8[-1]}")
    return tickers, dates_8


def pkl_to_npy(
    pkl_path: Path,
    out_path: Path,
    tickers: list[str],
    ticker_to_idx: dict,
    date_to_idx: dict,
    strategy_name: str,
    suffix: str = ""
) -> None:
    """
    将单个 pkl 得分矩阵转换为 npy 格式，使用基准 ticker 和 date 进行对齐。

    pkl 格式: DataFrame，index=date，columns=stock_code，values=score
    npy 格式: (n_stocks, n_dates)，按基准 ticker_names.npy 和 dates.npy 排列
    """
    print(f"\n{'='*60}")
    print(f"处理: {pkl_path}")
    print(f"{'='*60}")

    # 读取 pkl
    df = pd.read_pickle(str(pkl_path))
    if not isinstance(df, pd.DataFrame) or df.empty:
        print(f"[警告] {pkl_path} 为空或非 DataFrame，跳过")
        return

    print(f"  原始形状: {df.shape}")

    # 将 DataFrame 转为行式存储：遍历每行，提取 (date, stock_code, score)
    # 不依赖 df.columns 和 df.index 作为索引，而是用数据本身做精确匹配
    # 列名就是股票代码，index 就是日期
    col_stock_codes = df.columns.tolist()
    date_index = df.index.tolist()

    # 标准化：股票代码 -> 6位，日期 -> 8位
    # 构建 (stock_code -> 标准化6位) 的映射
    stock_code_normalized = [normalize_stock_code(c) for c in col_stock_codes]

    # 标准化日期
    date_strs = [normalize_date(d) for d in date_index]

    # 建立 DataFrame 内部索引 -> 标准化 code/date 的查找
    # col_idx -> normalized_ticker
    col_idx_to_ticker = {ci: t for ci, t in enumerate(stock_code_normalized) if t}
    # row_idx -> normalized_date
    row_idx_to_date = {ri: d for ri, d in enumerate(date_strs) if d}

    print(f"  pkl 日期数量: {len(row_idx_to_date)}")
    print(f"  pkl 股票数量: {len(col_idx_to_ticker)}")
    if date_strs and date_strs[0]:
        print(f"  pkl 日期范围: {date_strs[0]} ~ {date_strs[-1]}")

    # 创建空的输出矩阵 (n_stocks, n_dates)
    # 使用原始 tickers 列表长度，确保与 ticker_names.npy 完全一致
    n_stocks = len(tickers)
    n_dates = len(date_to_idx)
    mat = np.full((n_stocks, n_dates), np.nan, dtype=np.float64)

    # 填充数据：遍历 DataFrame 内部坐标，精确匹配基准
    filled_count = 0
    # 遍历每一行
    for ri in range(df.shape[0]):
        date_str = row_idx_to_date.get(ri)
        if date_str is None or date_str not in date_to_idx:
            continue
        j = date_to_idx[date_str]

        row = df.iloc[ri]
        # 遍历该行的每一列
        for ci, ticker in col_idx_to_ticker.items():
            if ticker not in ticker_to_idx:
                continue
            i = ticker_to_idx[ticker]
            value = row.iloc[ci]
            if pd.isna(value):
                continue
            mat[i, j] = float(value)
            filled_count += 1

    print(f"  转换后形状: ({n_stocks}, {n_dates})")
    print(f"  填充数据点数: {filled_count}")
    print(f"  NaN 比例: {np.isnan(mat).sum() / mat.size:.2%}")

    # 保存 npy
    np.save(str(out_path), mat)
    print(f"  已保存: {out_path}")


def main() -> None:
    print("=" * 60)
    print("scores_pkl_to_npy: 将 pkl 得分矩阵转换为 npy 格式")
    print("(使用 data/npydata 作为基准确保行列对齐)")
    print(f"基准数据目录: {NP_DATA_DIR}")
    print(f"输入目录: {OUTPUT_ROOT}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)

    # 加载基准 ticker 和 date（关键！）
    print("\n[1] 加载基准 ticker 和 date...")
    tickers, dates_8 = _load_tickers_and_dates()

    # 构建索引映射（保留所有行，即使无法解析也要占位）
    ticker_to_idx: dict[str, int] = {}
    for i, t in enumerate(tickers):
        if t:  # 有效的股票代码才加入映射
            ticker_to_idx[t] = i
        # 不解析的股票名仍然占位，ticker_to_idx 中没有它就不会匹配

    date_to_idx: dict[str, int] = {}
    for i, d in enumerate(dates_8):
        if d:  # 有效的日期才加入映射
            date_to_idx[d] = i
        # 不解析的日期仍然占位，date_to_idx 中没有它就不会匹配

    # 查找所有 scores 文件夹
    print("\n[2] 查找策略的 scores 文件夹...")
    scores_dirs = []
    for strategy_dir in sorted(OUTPUT_ROOT.iterdir()):
        if not strategy_dir.is_dir():
            continue
        scores_dir = strategy_dir / "scores"
        if scores_dir.exists():
            scores_dirs.append((strategy_dir.name, scores_dir))

    if not scores_dirs:
        print(f"[错误] 未找到任何 scores 文件夹: {OUTPUT_ROOT}")
        sys.exit(1)

    print(f"找到 {len(scores_dirs)} 个策略:")
    for name, _ in scores_dirs:
        print(f"  - {name}")

    # 如果基准为空，从第一个 pkl 推断
    if not tickers or not dates_8:
        print("\n[1.5] 基准为空，从第一个 pkl 推断 ticker 和 date...")
        # 找第一个存在的 pkl
        first_pkl = None
        for _, scores_dir in scores_dirs:
            p = scores_dir / "scores_from_model.pkl"
            if p.exists():
                first_pkl = p
                break
            p = scores_dir / "scores_from_model_smoothed.pkl"
            if p.exists():
                first_pkl = p
                break
        if first_pkl:
            tickers, dates_8 = _infer_tickers_and_dates_from_pkl(first_pkl)
            ticker_to_idx = {t: i for i, t in enumerate(tickers) if t}
            date_to_idx = {d: i for i, d in enumerate(dates_8) if d}
        else:
            print("[错误] 没有任何 pkl 文件可供推断基准")
            sys.exit(1)

    # 转换每个策略
    print("\n[3] 转换 pkl 到 npy...")
    results = []
    for strategy_name, scores_dir in scores_dirs:
        print(f"\n{'#'*60}")
        print(f"# 策略: {strategy_name}")
        print(f"# 目录: {scores_dir}")
        print(f"{'#'*60}")

        # 处理原始 pkl
        pkl_path = scores_dir / "scores_from_model.pkl"
        if pkl_path.exists():
            out_name = f"{strategy_name}.npy"
            out_path = OUTPUT_DIR / out_name
            try:
                pkl_to_npy(pkl_path, out_path, tickers, ticker_to_idx, date_to_idx, strategy_name)
                results.append(("原始", strategy_name, out_path, "成功"))
            except Exception as e:
                import traceback
                traceback.print_exc()
                results.append(("原始", strategy_name, out_path, f"失败: {e}"))
        else:
            results.append(("原始", strategy_name, None, "文件不存在"))
            print(f"[跳过] {pkl_path} 不存在")

        # 处理 smoothed pkl
        pkl_smooth_path = scores_dir / "scores_from_model_smoothed.pkl"
        if pkl_smooth_path.exists():
            out_name = f"{strategy_name}_smoothed.npy"
            out_path = OUTPUT_DIR / out_name
            try:
                pkl_to_npy(pkl_smooth_path, out_path, tickers, ticker_to_idx, date_to_idx, strategy_name, suffix="_smoothed")
                results.append(("平滑", strategy_name, out_path, "成功"))
            except Exception as e:
                import traceback
                traceback.print_exc()
                results.append(("平滑", strategy_name, out_path, f"失败: {e}"))
        else:
            results.append(("平滑", strategy_name, None, "文件不存在"))
            print(f"[跳过] {pkl_smooth_path} 不存在")

    # 输出汇总
    print("\n" + "=" * 60)
    print("转换结果汇总")
    print("=" * 60)
    print(f"{'类型':<8} {'策略名':<50} {'状态':<20}")
    print("-" * 78)
    for kind, strategy, out_path, status in results:
        print(f"{kind:<8} {strategy:<50} {status:<20}")

    # 统计
    success = sum(1 for _, _, _, s in results if "成功" in s)
    skip = sum(1 for _, _, _, s in results if "不存在" in s)
    fail = sum(1 for _, _, _, s in results if "失败" in s)
    print(f"\n成功: {success}, 跳过: {skip}, 失败: {fail}")
    print(f"\n输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
