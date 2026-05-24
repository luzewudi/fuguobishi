# -*- coding: utf-8 -*-
"""
数据验证脚本 - 对比Qlib和自定义实现的因子差异
"""
import pandas as pd
import numpy as np

# 加载数据
df_qlib = pd.read_pickle(r"D:\pytorch项目\FactorVAE-main\csi_data.pkl")
df_自己 = pd.read_pickle(r"D:\pytorch项目\DFQ-FactorVAE_Pro-plus\数据预处理\data\csi_data_pro.pkl")

print("="*100)
print("数据结构:")
print(f"  qlib shape: {df_qlib.shape}, columns: {len(df_qlib.columns)}")
print(f"  自己 shape: {df_自己.shape}, columns: {len(df_自己.columns)}")
print("="*100)

# 获取指定日期和股票的因子
target_date = '2009-01-05'
target_stock = 'SH600000'

mask_qlib = (df_qlib.index.get_level_values(0) == target_date) & (df_qlib.index.get_level_values(1) == target_stock)
mask_自己 = (df_自己.index.get_level_values(0) == target_date) & (df_自己.index.get_level_values(1) == target_stock)

row_qlib = df_qlib[mask_qlib]
row_自己 = df_自己[mask_自己]

print(f"\n目标: {target_date} {target_stock}")
print(f"qlib匹配: {len(row_qlib)} 行, 自己匹配: {len(row_自己)} 行")

# 获取公共列
common_cols = [c for c in row_qlib.columns if c in row_自己.columns]
print(f"公共因子数量: {len(common_cols)}")

# 分组显示
groups = {
    'KBAR基础K线': ['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2'],
    'Price原始价格': ['OPEN0', 'HIGH0', 'LOW0', 'VWAP0'],
    'ROC': ['ROC5', 'ROC10', 'ROC20', 'ROC30', 'ROC60'],
    'MA': ['MA5', 'MA10', 'MA20', 'MA30', 'MA60'],
    'STD': ['STD5', 'STD10', 'STD20', 'STD30', 'STD60'],
    'BETA': ['BETA5', 'BETA10', 'BETA20', 'BETA30', 'BETA60'],
    'RSQR': ['RSQR5', 'RSQR10', 'RSQR20', 'RSQR30', 'RSQR60'],
    'RESI': ['RESI5', 'RESI10', 'RESI20', 'RESI30', 'RESI60'],
    'MAX': ['MAX5', 'MAX10', 'MAX20', 'MAX30', 'MAX60'],
    'MIN': ['MIN5', 'MIN10', 'MIN20', 'MIN30', 'MIN60'],
    'QTLU': ['QTLU5', 'QTLU10', 'QTLU20', 'QTLU30', 'QTLU60'],
    'QTLD': ['QTLD5', 'QTLD10', 'QTLD20', 'QTLD30', 'QTLD60'],
    'RANK': ['RANK5', 'RANK10', 'RANK20', 'RANK30', 'RANK60'],
    'RSV': ['RSV5', 'RSV10', 'RSV20', 'RSV30', 'RSV60'],
    'IMAX': ['IMAX5', 'IMAX10', 'IMAX20', 'IMAX30', 'IMAX60'],
    'IMIN': ['IMIN5', 'IMIN10', 'IMIN20', 'IMIN30', 'IMIN60'],
    'IMXD': ['IMXD5', 'IMXD10', 'IMXD20', 'IMXD30', 'IMXD60'],
    'CORR': ['CORR5', 'CORR10', 'CORR20', 'CORR30', 'CORR60'],
    'CORD': ['CORD5', 'CORD10', 'CORD20', 'CORD30', 'CORD60'],
    'CNTP': ['CNTP5', 'CNTP10', 'CNTP20', 'CNTP30', 'CNTP60'],
    'CNTN': ['CNTN5', 'CNTN10', 'CNTN20', 'CNTN30', 'CNTN60'],
    'CNTD': ['CNTD5', 'CNTD10', 'CNTD20', 'CNTD30', 'CNTD60'],
    'SUMP': ['SUMP5', 'SUMP10', 'SUMP20', 'SUMP30', 'SUMP60'],
    'SUMN': ['SUMN5', 'SUMN10', 'SUMN20', 'SUMN30', 'SUMN60'],
    'SUMD': ['SUMD5', 'SUMD10', 'SUMD20', 'SUMD30', 'SUMD60'],
    'VMA': ['VMA5', 'VMA10', 'VMA20', 'VMA30', 'VMA60'],
    'VSTD': ['VSTD5', 'VSTD10', 'VSTD20', 'VSTD30', 'VSTD60'],
    'WVMA': ['WVMA5', 'WVMA10', 'WVMA20', 'WVMA30', 'WVMA60'],
    'VSUMP': ['VSUMP5', 'VSUMP10', 'VSUMP20', 'VSUMP30', 'VSUMP60'],
    'VSUMN': ['VSUMN5', 'VSUMN10', 'VSUMN20', 'VSUMN30', 'VSUMN60'],
    'VSUMD': ['VSUMD5', 'VSUMD10', 'VSUMD20', 'VSUMD30', 'VSUMD60'],
}

errors_dict = {}

for group_name, factors in groups.items():
    print(f"\n{'='*80}")
    print(f"【{group_name}】")
    print(f"{'因子':<12} {'Qlib值':<25} {'自己值':<25} {'绝对误差':<20} {'相对误差%':<12}")
    print("-"*80)

    group_errors = []
    for factor in factors:
        if factor not in common_cols:
            continue

        v_qlib = row_qlib[factor].values[0] if len(row_qlib) > 0 else np.nan
        v_自己 = row_自己[factor].values[0] if len(row_自己) > 0 else np.nan

        if pd.isna(v_qlib) and pd.isna(v_自己):
            abs_err = 0.0
            rel_err = 0.0
        elif pd.isna(v_qlib) or pd.isna(v_自己):
            abs_err = abs(v_qlib - v_自己) if not pd.isna(v_qlib) else abs(v_自己)
            rel_err = float('inf')
        else:
            abs_err = abs(v_qlib - v_自己)
            rel_err = abs(abs_err / (abs(v_qlib) + 1e-10)) * 100

        group_errors.append(abs_err)
        errors_dict[factor] = abs_err

        qlib_str = "%.8f" % v_qlib if not pd.isna(v_qlib) else "NaN"
        self_str = "%.8f" % v_自己 if not pd.isna(v_自己) else "NaN"
        abs_str = "%.8f" % abs_err
        rel_str = "%.6f%%" % rel_err if rel_err != float('inf') else "inf"

        status = "OK" if abs_err < 1e-6 else ("WARN" if abs_err < 0.01 else "FAIL")
        if status == "FAIL":
            rel_str = f"\033[91m{rel_str}\033[0m"

        print(f"{factor:<12} {qlib_str:<25} {self_str:<25} {abs_str:<20} {rel_str}")

    if group_errors:
        max_err = max(group_errors)
        avg_err = np.mean(group_errors)
        fail_count = sum(1 for e in group_errors if e >= 0.01)
        print(f"\n  统计: 最大误差={max_err:.8f}, 平均误差={avg_err:.8f}, 失败数量={fail_count}/{len(group_errors)}")

# 汇总误差
print("\n" + "="*100)
print("误差汇总 (按绝对误差排序):")
print("="*100)
sorted_errors = sorted(errors_dict.items(), key=lambda x: x[1], reverse=True)
for factor, err in sorted_errors:
    if err >= 0.001:  # 只显示误差>=0.1%的
        print(f"  {factor:<15}: {err:.8f}")

print("\n" + "="*100)
print("误差统计:")
all_errors = list(errors_dict.values())
print(f"  最大绝对误差: {max(all_errors):.8f}")
print(f"  平均绝对误差: {np.mean(all_errors):.8f}")
print(f"  误差<1e-6: {sum(1 for e in all_errors if e < 1e-6)}")
print(f"  误差>=1e-3: {sum(1 for e in all_errors if e >= 1e-3)}")
print("="*100)
