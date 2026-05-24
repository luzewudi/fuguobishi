"""
实盘级股票交易模拟器
- 支持涨跌停限制（涨停无法买入，跌停无法卖出）
- 先卖后买的交易顺序
- 资金逐笔校验
- 详细的交易状态记录
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class Simulator:
    """
    实盘级股票交易模拟器

    核心特性：
    1. 涨跌停限制：涨停无法买入，跌停无法卖出
    2. 交易顺序：先执行卖出（回笼资金），再执行买入
    3. 资金校验：买入前逐笔检查现金是否充足
    4. 交易状态：记录正常/涨停/跌停/资金不足等状态
    """

    def __init__(
        self,
        initial_cash: float,
        commission_rate: float,
        stamp_tax_rate: float,
        limit_status: Optional[Dict[str, int]] = None
    ):
        """
        初始化模拟器

        Args:
            initial_cash: 初始资金
            commission_rate: 券商佣金费率
            stamp_tax_rate: 印花税率
            limit_status: 涨跌停状态字典 {stock_code: status}，1=涨停，-1=跌停，0=正常
        """
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.limit_status = limit_status if limit_status else {}

        # 持仓信息：股票代码 -> 持仓数量
        self.positions: Dict[str, int] = {}

        # 统计信息
        self.total_commission = 0.0
        self.total_stamp_tax = 0.0
        self.trade_records: List[Dict] = []

        # 最小交易单位按交易所
        self.exchange_limits = {'SH': 100, 'SZ': 100, 'BJ': 100, 'HK': 100}

    def _normalize_stock_code(self, stock_code: str) -> str:
        """标准化股票代码为6位数字格式"""
        stock_code = str(stock_code).upper()
        if len(stock_code) == 8 and (stock_code.startswith('SH') or stock_code.startswith('SZ')):
            return stock_code[2:]
        return stock_code

    def _add_prefix(self, stock_code: str) -> str:
        """为股票代码添加交易所前缀"""
        stock_code = str(stock_code)
        if not stock_code.startswith(('SH', 'SZ')):
            if stock_code.startswith(('6', '8', '9')):
                return 'SH' + stock_code
            elif stock_code.startswith(('0', '3', '2')):
                return 'SZ' + stock_code
        return stock_code

    def get_exchange(self, stock_code: str) -> str:
        """根据股票代码判断所属交易所"""
        if stock_code.startswith(('60', '68', '90')):
            return 'SH'
        if stock_code.startswith(('00', '30', '20')):
            return 'SZ'
        if stock_code.startswith(('43', '83', '87')):
            return 'BJ'
        return 'SH'

    def apply_exchange_limits(self, target_shares: int, stock_code: str) -> int:
        """应用交易所最小交易单位限制"""
        min_unit = self.exchange_limits.get(self.get_exchange(stock_code), 100)
        if target_shares <= 0:
            return 0
        adjusted = (target_shares // min_unit) * min_unit
        if adjusted < min_unit:
            return 0
        return adjusted

    def get_limit_status(self, stock_code: str) -> int:
        """获取股票涨跌停状态"""
        return self.limit_status.get(stock_code, 0)

    def is_limit_up(self, stock_code: str) -> bool:
        """判断是否涨停"""
        return self.get_limit_status(stock_code) == 1

    def is_limit_down(self, stock_code: str) -> bool:
        """判断是否跌停"""
        return self.get_limit_status(stock_code) == -1

    def is_tradable(self, stock_code: str, action: str, price: float) -> Tuple[bool, str]:
        """
        检查股票是否可交易

        Args:
            stock_code: 股票代码
            action: 'BUY' 或 'SELL'
            price: 当前价格

        Returns:
            (是否可交易, 原因说明)
        """
        # 检查价格有效性
        if pd.isna(price):
            return False, "价格无效(NaN)"

        # 检查涨跌停状态
        limit_status = self.get_limit_status(stock_code)

        if action == 'SELL':
            if limit_status == -1:
                return False, "跌停无法卖出"
            elif limit_status == 1:
                return False, "涨停可以卖出(但实际极少发生)"
        elif action == 'BUY':
            if limit_status == 1:
                return False, "涨停无法买入"
            elif limit_status == -1:
                return False, "跌停可以买入(但实际极少发生)"

        return True, "正常"

    def get_total_equity(self, current_prices: Dict[str, float]) -> float:
        """计算当前总资产"""
        pv = self.cash
        for s, shares in self.positions.items():
            px = current_prices.get(s, np.nan)
            if pd.isna(px):
                continue
            pv += shares * px
        return pv

    def calculate_equal_positions(
        self,
        stock_list: list,
        current_prices: Dict[str, float]
    ) -> Dict[str, int]:
        """
        计算等额目标持仓（每只股票分配相同金额）

        Args:
            stock_list: 股票代码列表
            current_prices: 当前价格 {stock_code: price}

        Returns:
            {stock_code: target_shares}
        """
        total_equity = self.get_total_equity(current_prices)
        n_stocks = len(stock_list)
        
        if n_stocks <= 0:
            return {}
        
        # 每只股票分配等额资金（总资产等额分配）
        avg_value_per_stock = total_equity / n_stocks
        
        targets = {}
        for s in stock_list:
            normalized_s = self._normalize_stock_code(s)
            price = current_prices.get(normalized_s, np.nan)
            
            if pd.isna(price):
                logger.warning(f"股票 {normalized_s} 价格无效，跳过")
                continue
            
            # 考虑佣金计算可买股数：cash / (price * (1 + commission_rate))
            max_affordable_shares_raw = avg_value_per_stock / (price * (1 + self.commission_rate))
            target_shares = self.apply_exchange_limits(int(max_affordable_shares_raw), normalized_s)
            
            if target_shares > 0:
                targets[normalized_s] = target_shares
        
        return targets

    def calculate_weighted_positions(
        self,
        stock_weights: Dict[str, float],
        current_prices: Dict[str, float]
    ) -> Dict[str, int]:
        """
        根据目标权重计算目标持仓。

        Args:
            stock_weights: 目标权重 {stock_code: weight}，函数内部会重新归一化。
            current_prices: 当前价格 {stock_code: price}

        Returns:
            {stock_code: target_shares}
        """
        clean_weights = {}
        for stock, weight in stock_weights.items():
            normalized_s = self._normalize_stock_code(stock)
            try:
                weight = float(weight)
            except (TypeError, ValueError):
                continue
            price = current_prices.get(normalized_s, np.nan)
            if pd.isna(price) or price <= 0 or not np.isfinite(weight) or weight <= 0:
                continue
            clean_weights[normalized_s] = clean_weights.get(normalized_s, 0.0) + weight

        weight_sum = sum(clean_weights.values())
        if weight_sum <= 0:
            return {}

        total_equity = self.get_total_equity(current_prices)
        targets = {}
        for normalized_s, weight in clean_weights.items():
            price = current_prices.get(normalized_s, np.nan)
            if pd.isna(price) or price <= 0:
                logger.warning(f"股票 {normalized_s} 价格无效，跳过")
                continue

            target_value = total_equity * (weight / weight_sum)
            max_affordable_shares_raw = target_value / (price * (1 + self.commission_rate))
            target_shares = self.apply_exchange_limits(int(max_affordable_shares_raw), normalized_s)

            if target_shares > 0:
                targets[normalized_s] = target_shares

        return targets

    def _record_trade(
        self,
        trade_date: str,
        stock_code: str,
        action: str,
        shares: int,
        price: float,
        value: float,
        fee: float,
        stamp: float,
        status: str,
        reason: str = ""
    ):
        """记录交易（含状态信息）"""
        self.trade_records.append({
            "date": trade_date,
            "stock_code": stock_code,
            "action": action,
            "shares": shares,
            "price": price,
            "value": value,
            "commission": fee,
            "stamp_tax": stamp,
            "trade_status": status,  # 交易状态：正常/涨停/跌停/资金不足/价格无效
            "reason": reason,  # 详细原因说明
            "limit_status": self.get_limit_status(stock_code)  # 当时的涨跌停状态
        })

    def adjust_positions(
        self,
        target_positions: Dict[str, int],
        current_prices: Dict[str, float],
        trade_date: str,
        scores: Optional[Dict[str, float]] = None,
        factor_direction: bool = False
    ):
        """
        调整仓位到目标持仓（实盘级撮合逻辑）

        执行步骤：
        1. 轧差计算：对比当前持仓和目标持仓，计算买卖增量
        2. 执行卖出：先处理所有可卖出的股票（非跌停）
        3. 执行买入：按得分排序，资金逐笔校验

        Args:
            target_positions: 目标持仓 {stock_code: shares}
            current_prices: 当前价格 {stock_code: price}
            trade_date: 交易日期
            scores: 选股得分 {stock_code: score}，用于买入排序
        """
        logger.info(f"=" * 60)
        logger.info(f"调仓日期: {trade_date}")
        logger.info(f"当前现金: {self.cash:.2f}")
        logger.info(f"当前持仓数: {len(self.positions)}")
        logger.info(f"目标持仓数: {len(target_positions)}")

        commission = 0.0
        stamp = 0.0

        # ==================== 第一步：轧差计算 ====================
        sell_plan = []  # 需要卖出的股票 [(stock_code, shares, price)]
        buy_plan = []   # 需要买入的股票 [(stock_code, shares, price, score)]

        all_stocks = set(list(self.positions.keys()) + list(target_positions.keys()))

        logger.debug(f"轧差计算 - 当前持仓: {self.positions}")
        logger.debug(f"轧差计算 - 目标持仓: {target_positions}")

        for s in all_stocks:
            current_shares = self.positions.get(s, 0)
            target_shares = target_positions.get(s, 0)

            # 如果格式不一致，尝试标准化后再检查
            if current_shares == 0 and target_shares == 0:
                # 可能是格式不一致，尝试查找
                normalized_s = self._normalize_stock_code(s)
                current_shares = self.positions.get(normalized_s, 0)
                target_shares = target_positions.get(normalized_s, 0)
                if current_shares > 0 or target_shares > 0:
                    logger.debug(f"股票代码格式不一致修正: {s} -> {normalized_s}, current={current_shares}, target={target_shares}")

            if current_shares == target_shares:
                continue

            price = current_prices.get(s, np.nan)
            if pd.isna(price):
                # 尝试标准化后的价格
                normalized_s = self._normalize_stock_code(s)
                price = current_prices.get(normalized_s, np.nan)

            if pd.isna(price):
                logger.warning(f"股票 {s} 价格无效，无法调仓")
                continue

            diff = target_shares - current_shares

            if diff < 0:  # 需要卖出
                sell_shares = -diff
                sell_plan.append((s, sell_shares, price))
            elif diff > 0:  # 需要买入
                score = scores.get(s, 0) if scores else 0
                buy_plan.append((s, diff, price, score))

        logger.info(f"轧差结果: 需卖出 {len(sell_plan)} 只，需买入 {len(buy_plan)} 只")

        # ==================== 第二步：执行卖出 ====================
        logger.info(f"--- 执行卖出 ({len(sell_plan)} 只) ---")
        sold_successfully = []  # 成功卖出的股票

        for s, sell_shares, price in sell_plan:
            is_tradable, reason = self.is_tradable(s, 'SELL', price)

            # 标准化股票代码
            normalized_s = self._normalize_stock_code(s)
            current_shares = self.positions.get(normalized_s, 0)

            if not is_tradable:
                # 卖出失败，记录交易（shares=0）
                logger.warning(f"[卖出失败] {s} ({normalized_s}): {reason}")
                self._record_trade(
                    trade_date, s, 'SELL', 0, price, 0, 0, 0,
                    status=self._get_status_from_reason(reason),
                    reason=reason
                )
                # 保持原仓位不变
                continue

            # 执行卖出
            trade_value = sell_shares * price
            fee = trade_value * self.commission_rate
            stamp_tax = trade_value * self.stamp_tax_rate

            self.cash += trade_value - fee - stamp_tax
            self.positions[normalized_s] = current_shares - sell_shares

            if self.positions[normalized_s] == 0:
                del self.positions[normalized_s]

            commission += fee
            stamp += stamp_tax
            sold_successfully.append((s, sell_shares, trade_value))

            logger.info(f"[卖出成功] {s}: {sell_shares}股 @ {price:.2f} = {trade_value:.2f}, 净得 {trade_value - fee - stamp_tax:.2f}")

            # 记录交易
            self._record_trade(
                trade_date, s, 'SELL', sell_shares, price, trade_value, fee, stamp_tax,
                status="正常", reason=""
            )

        # 更新卖出后的现金
        logger.info(f"卖出完成，当前现金: {self.cash:.2f}")

        # ==================== 第三步：执行买入 ====================
        # 根据因子方向排序：factor_direction=True=因子值小的排前面（做空因子），False=因子值大的排前面（做多因子）
        buy_plan.sort(key=lambda x: x[3], reverse=not factor_direction)

        logger.info(f"--- 执行买入 ({len(buy_plan)} 只，按得分排序) ---")
        buy_failed = []  # 买入失败的股票及原因

        for s, target_shares, price, score in buy_plan:
            is_tradable, reason = self.is_tradable(s, 'BUY', price)

            # 标准化股票代码
            normalized_s = self._normalize_stock_code(s)
            current_shares = self.positions.get(normalized_s, 0)

            if not is_tradable:
                # 买入失败，记录交易（shares=0）
                logger.warning(f"[买入失败] {s} ({normalized_s}): {reason}")
                self._record_trade(
                    trade_date, s, 'BUY', 0, price, 0, 0, 0,
                    status=self._get_status_from_reason(reason),
                    reason=reason
                )
                buy_failed.append((s, reason))
                continue

            # 检查现金是否充足
            estimated_value = target_shares * price
            estimated_fee = estimated_value * self.commission_rate
            total_required = estimated_value + estimated_fee

            if total_required > self.cash:
                # 资金不足，尝试按现金购买（需要考虑佣金）
                # 公式：max_shares = cash / (price * (1 + commission_rate))
                max_affordable = self.cash / (price * (1 + self.commission_rate))
                max_affordable = self.apply_exchange_limits(int(max_affordable), s)

                if max_affordable <= 0:
                    logger.warning(f"[资金不足] {s} ({normalized_s}): 需要 {total_required:.2f}, 仅有 {self.cash:.2f}，无法购买")
                    self._record_trade(
                        trade_date, s, 'BUY', 0, price, 0, 0, 0,
                        status="资金不足", reason=f"需要 {total_required:.2f}, 仅有 {self.cash:.2f}"
                    )
                    buy_failed.append((s, "资金不足"))
                    continue

                # 部分成交
                target_shares = max_affordable
                actual_value = target_shares * price
                actual_fee = actual_value * self.commission_rate

                logger.info(f"[部分成交] {s} ({normalized_s}): 原计划 {int(total_required / price)} 股，实际成交 {target_shares} 股")
            else:
                actual_value = estimated_value
                actual_fee = estimated_fee

            # 执行买入
            # 保护逻辑：确保不会超支，使用实际计算的总金额
            actual_total = actual_value + actual_fee

            self.cash -= actual_total
            self.positions[normalized_s] = current_shares + target_shares

            commission += actual_fee

            # 保护现金不为负数（处理浮点误差）
            if self.cash < 0 and self.cash > -1:  # 允许极小的负误差
                logger.debug(f"现金修正: {self.cash:.2f} -> 0.00 (浮点误差)")
                self.cash = 0.0

            logger.info(f"[买入成功] {s} ({normalized_s}): {target_shares}股 @ {price:.2f} = {actual_value:.2f}, 得分 {score:.4f}, 现金剩余 {self.cash:.2f}")

            # 记录交易
            self._record_trade(
                trade_date, s, 'BUY', target_shares, price, actual_value, actual_fee, 0,
                status="正常", reason=""
            )

        # 更新统计信息
        self.total_commission += commission
        self.total_stamp_tax += stamp

        # ==================== 调仓完成汇总 ====================
        logger.info(f"调仓完成:")
        logger.info(f"  - 现金: {self.cash:.2f}")
        logger.info(f"  - 持仓数: {len(self.positions)}")
        logger.info(f"  - 本次佣金: {commission:.2f}, 印花税: {stamp:.2f}")
        logger.info(f"  - 卖出成功: {len(sold_successfully)}, 卖出失败: {len(sell_plan) - len(sold_successfully)}")
        logger.info(f"  - 买入成功: {len(buy_plan) - len(buy_failed)}, 买入失败: {len(buy_failed)}")
        logger.info(f"=" * 60)

        # 保护现金不为负数（处理浮点误差）
        if self.cash < 0:
            if self.cash > -1:  # 允许极小的负误差，直接归零
                logger.debug(f"调仓完成现金修正: {self.cash:.2f} -> 0.00 (浮点误差)")
                self.cash = 0.0
            else:
                # 严重的负现金，可能计算有误，记录警告
                logger.warning(f"调仓完成后现金为负数: {self.cash:.2f}，请检查计算逻辑")

        return commission, stamp

    def _get_status_from_reason(self, reason: str) -> str:
        """根据原因获取状态"""
        if "涨停" in reason:
            return "涨停"
        elif "跌停" in reason:
            return "跌停"
        elif "资金不足" in reason:
            return "资金不足"
        elif "价格无效" in reason:
            return "价格无效"
        else:
            return "异常"

    def get_position_values(self, current_prices: Dict[str, float]) -> Dict[str, float]:
        """获取当前持仓价值"""
        vals = {}
        for s, sh in self.positions.items():
            px = current_prices.get(s, np.nan)
            vals[s] = 0.0 if pd.isna(px) else sh * px
        return vals

    def get_summary(self) -> Dict:
        """获取模拟器摘要信息"""
        return {
            'initial_cash': self.initial_cash,
            'current_cash': self.cash,
            'total_commission': self.total_commission,
            'total_stamp_tax': self.total_stamp_tax,
            'total_trades': len(self.trade_records),
            'current_positions': len(self.positions),
            'positions': dict(self.positions)
        }

    def update_limit_status(self, new_limit_status: Dict[str, int]):
        """更新涨跌停状态"""
        self.limit_status = new_limit_status

    def get_trade_records_df(self) -> pd.DataFrame:
        """获取交易记录DataFrame"""
        if not self.trade_records:
            return pd.DataFrame()
        df = pd.DataFrame(self.trade_records)
        # 添加一些派生列
        if not df.empty:
            df['fee_total'] = df['commission'] + df['stamp_tax']
        return df
