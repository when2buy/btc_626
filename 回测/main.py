#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BTC-ETH-SOL 统计套利策略 - Production Ready 回测系统 v2.0

核心特点：
• 滚动自适应 β（Huber + OLS 混合，默认 5 分钟刷新）
• 动态 Z-score、波动层次仓位、R² 守门员 + 熄火 / 休眠
• 三币种对冲组合：BTC = α + β1*ETH + β2*SOL + ε
• 完整的手续费和滑点计算
• 真实可交易的回测逻辑
• 支持数据缓存和增量下载

作者：基于研究代码改进
版本：v2.0 - 三资产完整版
"""

import time
import logging
import json
import os
import sys
import warnings
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import HuberRegressor

# 抑制运行时警告
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
np.seterr(divide='ignore', invalid='ignore', over='ignore')

# 导入配置
sys.path.insert(0, os.path.dirname(__file__))
from simple_config import *

# ============================================================================
# 日志配置
# ============================================================================
def setup_logging():
    """设置日志系统"""
    log_dir = Path(__file__).parent
    log_file = log_dir / 'robust_stat_arb_v2.log'

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    root_logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(log_file, encoding='utf-8', mode='w')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root_logger.addHandler(console_handler)

    return logging.getLogger(__name__)

logger = setup_logging()

# ============================================================================
# 数据加载模块
# ============================================================================
class AlpacaDataLoader:
    """Alpaca数据加载器（支持缓存和增量下载）"""

    def __init__(self, api_key, secret_key, cache_dir='./data_cache'):
        self.api_key = api_key
        self.secret_key = secret_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

        try:
            from alpaca.data.historical import CryptoHistoricalDataClient
            from alpaca.data.requests import CryptoBarsRequest
            from alpaca.data.timeframe import TimeFrame

            self.client = CryptoHistoricalDataClient()
            self.CryptoBarsRequest = CryptoBarsRequest
            self.TimeFrame = TimeFrame

            logger.info("Alpaca数据客户端初始化成功")
        except ImportError:
            logger.error("请安装 alpaca-py: pip install alpaca-py")
            raise
        except Exception as e:
            logger.error(f"Alpaca客户端初始化失败: {e}")
            raise

    def _get_cache_filename(self, start_date, end_date):
        """生成缓存文件名"""
        start_str = start_date.replace('-', '')
        end_str = end_date.replace('-', '')
        return self.cache_dir / f"crypto_data_{start_str}_to_{end_str}.csv"

    def _download_data(self, symbols, start_date, end_date):
        """从Alpaca下载数据"""
        logger.info(f"从Alpaca下载数据: {symbols}, {start_date} 至 {end_date}")

        try:
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

            # 转换为Alpaca格式
            alpaca_symbols = [f"{s.split('-')[0]}/USD" for s in symbols]

            request = self.CryptoBarsRequest(
                symbol_or_symbols=alpaca_symbols,
                timeframe=self.TimeFrame.Minute,
                start=start_dt,
                end=end_dt
            )

            bars = self.client.get_crypto_bars(request).df

            if bars.empty:
                logger.warning("未获取到任何数据")
                return pd.DataFrame()

            df = bars.reset_index()
            logger.info(f"成功下载 {len(df)} 条记录")

            return df

        except Exception as e:
            logger.error(f"下载数据失败: {e}")
            return pd.DataFrame()

    def load_data(self, symbols, start_date, end_date, use_cache=True):
        """加载数据（支持缓存和增量下载）"""
        logger.info(f"加载数据: {symbols}, {start_date} 至 {end_date}")

        # 为rolling window预留历史数据
        max_window = max(WINDOW, 1440)
        buffer_days = (max_window // 1440) + 2
        extended_start = (pd.to_datetime(start_date) - pd.Timedelta(days=buffer_days)).strftime("%Y-%m-%d")

        logger.info(f"为rolling计算扩展开始日期: {extended_start} (原始: {start_date})")

        cache_file = self._get_cache_filename(extended_start, end_date)

        # 检查缓存
        if use_cache and cache_file.exists():
            logger.info(f"发现缓存文件: {cache_file}")
            df = pd.read_csv(cache_file, parse_dates=['timestamp'])

            # 检查是否需要增量下载
            last_ts = df['timestamp'].max()
            end_dt = pd.to_datetime(end_date)

            if last_ts.tz is not None:
                end_dt = end_dt.tz_localize(last_ts.tz)

            if last_ts < end_dt:
                logger.info(f"缓存数据不完整，增量下载: {last_ts} 至 {end_date}")
                new_data = self._download_data(symbols, last_ts.strftime("%Y-%m-%d"), end_date)

                if not new_data.empty:
                    df = pd.concat([df, new_data], ignore_index=True)
                    df = df.drop_duplicates(subset=['timestamp', 'symbol'])
                    df = df.sort_values(['timestamp', 'symbol'])
                    df.to_csv(cache_file, index=False)
                    logger.info(f"增量数据已合并并缓存，总记录: {len(df)}")
        else:
            logger.info("无缓存或不使用缓存，完整下载数据")
            df = self._download_data(symbols, extended_start, end_date)

            if not df.empty and use_cache:
                df.to_csv(cache_file, index=False)
                logger.info(f"数据已缓存到: {cache_file}")

        if df.empty:
            logger.error("数据加载失败")
            return pd.DataFrame(), start_date

        # 对齐并合并数据
        aligned_data = self._align_and_merge(df, symbols)

        return aligned_data, start_date

    def _align_and_merge(self, raw_data, symbols):
        """对齐并合并多个资产的数据"""
        logger.info("对齐并合并资产数据...")

        raw_data['timestamp'] = pd.to_datetime(raw_data['timestamp'])

        # 为每个资产创建DataFrame
        dfs = []
        for symbol in symbols:
            alpaca_symbol = f"{symbol.split('-')[0]}/USD"
            asset_data = raw_data[raw_data['symbol'] == alpaca_symbol].copy()

            if asset_data.empty:
                logger.warning(f"未找到 {symbol} 的数据")
                continue

            asset_data = asset_data[['timestamp', 'close']].rename(columns={'close': symbol})
            dfs.append(asset_data)

        if not dfs:
            logger.error("没有有效的资产数据")
            return pd.DataFrame()

        # 合并所有资产
        result = dfs[0]
        for df in dfs[1:]:
            result = result.merge(df, on='timestamp', how='outer')

        # 创建完整时间索引并前向填充
        result = result.set_index('timestamp').sort_index()

        start_time = result.index.min()
        end_time = result.index.max()

        if start_time.tz is not None:
            full_index = pd.date_range(start_time, end_time, freq='1min')
        else:
            full_index = pd.date_range(start_time, end_time, freq='1min', tz='UTC')

        result = result.reindex(full_index).ffill()
        result.index.name = 'timestamp'
        result = result.reset_index()

        logger.info(f"数据对齐完成: {len(result)} 条记录, {len(dfs)} 个资产")

        return result

# ============================================================================
# 策略模块
# ============================================================================
class MultiAssetStatArbStrategy:
    """BTC-ETH-SOL 三资产统计套利策略"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.n = len(data)

        # 提取价格序列
        self.btc = data[ASSETS[0]].to_numpy()
        self.eth = data[ASSETS[1]].to_numpy()
        self.sol = data[ASSETS[2]].to_numpy()

        # 对数价格
        self.log_btc = np.log(self.btc)
        self.log_eth = np.log(self.eth)
        self.log_sol = np.log(self.sol)

        # 使用timestamp作为索引（而不是整数索引）
        timestamps = pd.to_datetime(data['timestamp'])

        # 结果存储
        self.const = pd.Series(np.nan, index=timestamps)
        self.beta1 = pd.Series(np.nan, index=timestamps)
        self.beta2 = pd.Series(np.nan, index=timestamps)
        self.r2 = pd.Series(np.nan, index=timestamps)
        self.residual = pd.Series(np.nan, index=timestamps)
        self.z_score = pd.Series(np.nan, index=timestamps)

        logger.info(f"策略初始化: {self.n} 条数据, 3个资产: {ASSETS}")
        logger.info(f"BTC均价: {np.nanmean(self.btc):.2f}, ETH均价: {np.nanmean(self.eth):.2f}, SOL均价: {np.nanmean(self.sol):.2f}")

    def calculate_rolling_regression(self):
        """计算滚动多元回归：log(BTC) = α + β1*log(ETH) + β2*log(SOL) + ε

        混合使用Huber和OLS，根据残差分布自适应选择
        """
        logger.info("开始计算滚动多元对数回归...")
        logger.info(f"回归窗口: {MIN_WIN} 分钟, 刷新频率: 每 {BETA_STEP} 分钟")

        ols_count = 0
        huber_count = 0

        # 计算相关性用于动态窗口（可选）
        btc_series = pd.Series(self.log_btc)
        eth_series = pd.Series(self.log_eth)
        rho = btc_series.rolling(1440).corr(eth_series).fillna(1.0)

        for i in range(MIN_WIN, self.n, BETA_STEP):
            # 使用固定或自适应窗口
            win = int(max(MIN_WIN, 1440 * rho.iloc[i]))
            start = max(0, i - win)

            # 准备回归数据
            x1_win = self.log_eth[start:i]
            x2_win = self.log_sol[start:i]
            y_win = self.log_btc[start:i]

            # 过滤非有限值
            mask = np.isfinite(x1_win) & np.isfinite(x2_win) & np.isfinite(y_win)
            if mask.sum() < 100:
                continue

            x1_win = x1_win[mask]
            x2_win = x2_win[mask]
            y_win = y_win[mask]

            # 简化：直接使用OLS回归，更稳定
            try:
                # OLS回归：log(BTC) = α + β1*log(ETH) + β2*log(SOL)
                X = np.column_stack([np.ones(len(x1_win)), x1_win, x2_win])

                # 使用最小二乘法
                coef, residuals_sq, rank, s = np.linalg.lstsq(X, y_win, rcond=None)

                const_val, beta1_val, beta2_val = coef[0], coef[1], coef[2]

                # 验证结果有效性
                if not np.all(np.isfinite([const_val, beta1_val, beta2_val])):
                    continue

                # 计算预测值和R²
                y_pred = X @ coef

                if not np.all(np.isfinite(y_pred)):
                    continue

                rss = ((y_pred - y_win) ** 2).sum()
                tss = ((y_win - y_win.mean()) ** 2).sum()
                r2_val = 1 - rss / tss if tss > 0 else 0

                # β合理性检查（放宽限制）
                if not (-10.0 < beta1_val < 10.0 and -10.0 < beta2_val < 10.0):
                    logger.debug(f"β超出范围 @ {i}: β1={beta1_val:.4f}, β2={beta2_val:.4f}")
                    continue

                # R²合理性检查
                if r2_val < 0 or r2_val > 1:
                    logger.debug(f"R²异常 @ {i}: {r2_val:.4f}")
                    continue

                # 保存结果
                self.const.iloc[i] = const_val
                self.beta1.iloc[i] = beta1_val
                self.beta2.iloc[i] = beta2_val
                self.r2.iloc[i] = r2_val

                ols_count += 1

            except Exception as e:
                logger.debug(f"回归失败 @ {i}: {e}")
                continue

        # 前向填充
        self.const.ffill(inplace=True)
        self.beta1.ffill(inplace=True)
        self.beta2.ffill(inplace=True)
        self.r2.ffill(inplace=True)

        logger.info("回归计算完成")
        logger.info(f"成功计算 {ols_count} 次回归")

        # 检查是否有有效结果
        valid_beta1 = self.beta1.dropna()
        valid_beta2 = self.beta2.dropna()
        valid_r2 = self.r2.dropna()

        if len(valid_beta1) > 0:
            logger.info(f"β1(ETH) 范围: [{valid_beta1.min():.4f}, {valid_beta1.max():.4f}]")
            logger.info(f"β2(SOL) 范围: [{valid_beta2.min():.4f}, {valid_beta2.max():.4f}]")
            logger.info(f"R² 范围: [{valid_r2.min():.4f}, {valid_r2.max():.4f}]")
        else:
            logger.warning("警告：没有计算出有效的回归结果！")
            logger.warning("可能原因：数据不足、数据质量问题或窗口参数设置不当")

    def calculate_residual(self):
        """计算对数残差"""
        logger.info("计算对数残差...")

        # 计算残差，已经有正确的timestamp索引
        self.residual = pd.Series(
            self.log_btc - (
                self.const.to_numpy() +
                self.beta1.to_numpy() * self.log_eth +
                self.beta2.to_numpy() * self.log_sol
            ),
            index=self.const.index  # 使用timestamp索引
        )

        logger.info(f"残差范围: [{self.residual.min():.4f}, {self.residual.max():.4f}]")

    def calculate_z_score(self):
        """计算Z-score"""
        logger.info(f"计算Z-score (窗口: {WINDOW} 分钟)...")

        mu = self.residual.rolling(WINDOW).mean()
        sigma = self.residual.rolling(WINDOW).std()

        self.z_score = (self.residual - mu) / sigma

        logger.info(f"Z-score 范围: [{self.z_score.min():.2f}, {self.z_score.max():.2f}]")

    def run(self):
        """执行完整策略计算"""
        logger.info("="*80)
        logger.info("开始策略计算流程")
        logger.info("="*80)

        self.calculate_rolling_regression()
        self.calculate_residual()
        self.calculate_z_score()

        logger.info("策略计算完成！")

        return {
            'const': self.const,
            'beta1': self.beta1,
            'beta2': self.beta2,
            'r2': self.r2,
            'residual': self.residual,
            'z_score': self.z_score
        }

# ============================================================================
# 回测引擎
# ============================================================================
class RealTradingBacktest:
    """
    真实可交易的回测引擎（三资产版本）

    特点：
    1. BTC-ETH-SOL三腿对冲
    2. 完整的手续费和滑点
    3. 动态仓位管理
    4. R²守门员和波动率熄火
    5. 止损止盈机制
    """

    def __init__(self, data: pd.DataFrame, strategy_results: dict):
        self.data = data

        # 价格数据
        self.btc_price = data[ASSETS[0]]
        self.eth_price = data[ASSETS[1]]
        self.sol_price = data[ASSETS[2]]

        # 策略结果
        self.z_score = strategy_results['z_score']
        self.r2 = strategy_results['r2']
        self.residual = strategy_results['residual']
        self.beta1 = strategy_results['beta1']
        self.beta2 = strategy_results['beta2']
        self.const = strategy_results['const']

        # 资金和持仓
        self.capital = INITIAL_CAPITAL

        self.btc_position = 0
        self.eth_position = 0
        self.sol_position = 0

        self.btc_entry_price = 0
        self.eth_entry_price = 0
        self.sol_entry_price = 0
        self.entry_time = None

        self.open_fee = 0
        self.open_slippage = 0

        self.position_direction = 0  # 1: 做多残差, -1: 做空残差

        self.trades = []
        self.equity_curve = []

        # 交易成本
        self.fee_rate = FEE_RATE
        self.slippage_bps = 5

        logger.info("="*80)
        logger.info("回测引擎初始化完成")
        logger.info(f"初始资金: {INITIAL_CAPITAL:,.2f} USDT")
        logger.info(f"手续费率: {self.fee_rate*100:.3f}%")
        logger.info(f"滑点: {self.slippage_bps} bps")
        logger.info("="*80)

    def calculate_trading_cost(self, btc_notional, eth_notional, sol_notional):
        """计算交易成本（三腿）"""
        total_notional = btc_notional + eth_notional + sol_notional

        fee = total_notional * self.fee_rate
        slippage = total_notional * (self.slippage_bps / 10000)

        return fee, slippage, fee + slippage

    def calculate_unrealized_pnl(self, btc_price, eth_price, sol_price):
        """计算未实现盈亏"""
        if self.position_direction == 0:
            return 0

        btc_pnl = self.btc_position * (btc_price - self.btc_entry_price)
        eth_pnl = self.eth_position * (eth_price - self.eth_entry_price)
        sol_pnl = self.sol_position * (sol_price - self.sol_entry_price)

        return btc_pnl + eth_pnl + sol_pnl

    def record_equity_point(self, timestamp, btc_price, eth_price, sol_price):
        """记录权益曲线"""
        unrealized_pnl = self.calculate_unrealized_pnl(btc_price, eth_price, sol_price)

        self.equity_curve.append({
            'timestamp': timestamp,
            'capital': self.capital,
            'unrealized_pnl': unrealized_pnl,
            'total_equity': self.capital + unrealized_pnl,
            'btc_position': self.btc_position,
            'eth_position': self.eth_position,
            'sol_position': self.sol_position
        })

    def open_position(self, timestamp, btc_price, eth_price, sol_price, direction,
                     z, r2, beta1, beta2, resid, scale, vol_ratio):
        """开仓：建立三腿对冲组合"""

        # 动态仓位调整
        if USE_DYNAMIC_SIZING:
            abs_z = abs(z)
            if abs_z >= Z_SCALE_MAX:
                z_multiplier = SCALE_MULTIPLIER
            elif abs_z >= Z_SCALE_MIN:
                z_multiplier = 1.0 + (SCALE_MULTIPLIER - 1.0) * (abs_z - Z_SCALE_MIN) / (Z_SCALE_MAX - Z_SCALE_MIN)
            else:
                z_multiplier = 1.0
            scale = scale * z_multiplier
        else:
            z_multiplier = 1.0

        # 仓位上限
        cap = INV_CAP_HV if vol_ratio > 2 else INV_CAP
        position_scale = min(scale, cap)

        notional = position_scale * self.capital

        if notional < MIN_NOTIONAL:
            return

        # 验证数据
        if not np.isfinite(beta1) or not np.isfinite(beta2):
            return
        if btc_price <= 0 or eth_price <= 0 or sol_price <= 0:
            return

        # 三腿对冲：BTC = α + β1*ETH + β2*SOL + ε
        # 做多残差 = Long BTC, Short (β1*ETH + β2*SOL)
        btc_qty = direction * (notional / btc_price)
        eth_qty = -direction * abs(btc_qty) * beta1 * (btc_price / eth_price)
        sol_qty = -direction * abs(btc_qty) * beta2 * (btc_price / sol_price)

        self.btc_position = btc_qty
        self.eth_position = eth_qty
        self.sol_position = sol_qty

        self.btc_entry_price = btc_price
        self.eth_entry_price = eth_price
        self.sol_entry_price = sol_price
        self.entry_time = timestamp
        self.position_direction = direction

        # 计算名义金额
        btc_notional = abs(self.btc_position) * btc_price
        eth_notional = abs(self.eth_position) * eth_price
        sol_notional = abs(self.sol_position) * sol_price
        total_notional = btc_notional + eth_notional + sol_notional

        # 计算成本
        fee, slippage, total_cost = self.calculate_trading_cost(btc_notional, eth_notional, sol_notional)

        self.open_fee = fee
        self.open_slippage = slippage

        side = "做多残差(Long BTC)" if direction > 0 else "做空残差(Short BTC)"

        logger.info(f"[开仓] {timestamp} {side}")
        logger.info(f"  BTC: {self.btc_position:+.8f} @ {btc_price:.2f} (${btc_notional:.2f})")
        logger.info(f"  ETH: {self.eth_position:+.8f} @ {eth_price:.2f} (${eth_notional:.2f})")
        logger.info(f"  SOL: {self.sol_position:+.8f} @ {sol_price:.2f} (${sol_notional:.2f})")
        logger.info(f"  β1={beta1:.4f}, β2={beta2:.4f} | 总名义: ${total_notional:.2f}")
        logger.info(f"  手续费: ${fee:.2f} | 滑点: ${slippage:.2f} | 总成本: ${total_cost:.2f}")
        logger.info(f"  Z={z:.2f} | R²={r2:.3f} | 仓位倍数={z_multiplier:.2f}x")

        self.trades.append({
            'timestamp': timestamp,
            'type': 'open',
            'side': side,
            'btc_position': self.btc_position,
            'eth_position': self.eth_position,
            'sol_position': self.sol_position,
            'btc_price': btc_price,
            'eth_price': eth_price,
            'sol_price': sol_price,
            'beta1': beta1,
            'beta2': beta2,
            'total_cost': total_cost,
            'z': z,
            'r2': r2
        })

    def close_position(self, timestamp, btc_price, eth_price, sol_price,
                      z, r2, beta1, beta2, resid, reason):
        """平仓：计算真实盈亏"""
        if self.position_direction == 0:
            return

        # 计算各币种盈亏
        btc_pnl = self.btc_position * (btc_price - self.btc_entry_price)
        eth_pnl = self.eth_position * (eth_price - self.eth_entry_price)
        sol_pnl = self.sol_position * (sol_price - self.sol_entry_price)
        gross_pnl = btc_pnl + eth_pnl + sol_pnl

        # 计算平仓成本
        btc_notional = abs(self.btc_position) * btc_price
        eth_notional = abs(self.eth_position) * eth_price
        sol_notional = abs(self.sol_position) * sol_price
        total_notional = btc_notional + eth_notional + sol_notional

        close_fee, close_slippage, close_cost = self.calculate_trading_cost(
            btc_notional, eth_notional, sol_notional
        )

        # 总成本
        total_cost = self.open_fee + self.open_slippage + close_fee + close_slippage

        # 净盈亏
        net_pnl = gross_pnl - total_cost

        # 更新资金
        self.capital += net_pnl

        duration = timestamp - self.entry_time
        side = "平多残差" if self.position_direction > 0 else "平空残差"

        logger.info(f"[平仓] {timestamp} {side} | 原因: {reason}")
        logger.info(f"  BTC盈亏: ${btc_pnl:+.2f} | ETH盈亏: ${eth_pnl:+.2f} | SOL盈亏: ${sol_pnl:+.2f}")
        logger.info(f"  总毛利: ${gross_pnl:+.2f} | 总成本: ${total_cost:.2f}")
        logger.info(f"  净盈亏: ${net_pnl:+.2f} | 收益率: {net_pnl/total_notional*100:+.3f}%")
        logger.info(f"  持有时长: {duration} | 最终资金: ${self.capital:.2f}")

        self.trades.append({
            'timestamp': timestamp,
            'type': 'close',
            'side': side,
            'btc_pnl': btc_pnl,
            'eth_pnl': eth_pnl,
            'sol_pnl': sol_pnl,
            'gross_pnl': gross_pnl,
            'total_cost': total_cost,
            'net_pnl': net_pnl,
            'return_pct': net_pnl / total_notional if total_notional > 0 else 0,
            'z': z,
            'r2': r2,
            'reason': reason,
            'duration': duration
        })

        # 清空持仓
        self.btc_position = 0
        self.eth_position = 0
        self.sol_position = 0
        self.position_direction = 0
        self.open_fee = 0
        self.open_slippage = 0

    def run_backtest(self):
        """运行回测主循环"""
        logger.info("="*80)
        logger.info("开始回测")
        logger.info("="*80)

        # 计算波动率参考值
        vol_day = self.residual.rolling(1440).std()
        sigma_ref = vol_day.median()

        if not np.isfinite(sigma_ref) or sigma_ref <= 0:
            sigma_ref = vol_day.dropna().median()
        if not np.isfinite(sigma_ref) or sigma_ref <= 0:
            sigma_ref = 1.0

        logger.info(f"参考波动率 σ_ref = {sigma_ref:.4f}")

        # 动态仓位规模
        scale_ratio = sigma_ref / vol_day.replace(0, np.nan)
        scale_dyn = (SCALE_BASE * scale_ratio).clip(lower=0.0, upper=1.5).fillna(SCALE_BASE)

        # 动态Z阈值
        vol_ratio_series = (vol_day / sigma_ref).clip(lower=0.0, upper=4.0)
        z_enter_dyn = Z_ENTER * (1 + vol_ratio_series / 6).fillna(1.0)

        sleep_until = None
        max_profit_since_open = 0

        # 主循环
        for i in range(WINDOW, len(self.data)):
            timestamp = self.data['timestamp'].iloc[i]

            btc_price = self.btc_price.iloc[i]
            eth_price = self.eth_price.iloc[i]
            sol_price = self.sol_price.iloc[i]

            z = self.z_score.iloc[i]
            r2 = self.r2.iloc[i]
            resid = self.residual.iloc[i]
            beta1 = self.beta1.iloc[i]
            beta2 = self.beta2.iloc[i]

            # 数据有效性检查
            if np.isnan(z) or np.isnan(r2) or np.isnan(beta1) or np.isnan(beta2):
                continue

            # 休眠检查
            if sleep_until and timestamp < sleep_until:
                continue

            # R²质量检查（持仓时）
            if r2 < R2_THRES and self.position_direction != 0:
                self.close_position(timestamp, btc_price, eth_price, sol_price,
                                  z, r2, beta1, beta2, resid, "R²不足")
                self.record_equity_point(timestamp, btc_price, eth_price, sol_price)

                # 自适应休眠
                if USE_ADAPTIVE_R2:
                    sleep_bars = SLEEP_BARS_LONG if r2 < R2_MIN_ACCEPTABLE else SLEEP_BARS
                else:
                    sleep_bars = SLEEP_BARS

                sleep_until = timestamp + timedelta(minutes=sleep_bars)
                logger.info(f"R²={r2:.3f} < {R2_THRES}, 休眠 {sleep_bars} 分钟")
                continue

            # R²不足时禁止开仓
            if r2 < R2_THRES and self.position_direction == 0:
                continue

            # 波动率熄火检查
            current_vol = vol_day.iloc[i]
            if not np.isfinite(current_vol) or current_vol <= 0:
                vol_ratio_inst = 1.0
            else:
                vol_ratio_inst = current_vol / sigma_ref

            scale_value = scale_dyn.iloc[i] if np.isfinite(scale_dyn.iloc[i]) else SCALE_BASE
            z_enter_value = z_enter_dyn.iloc[i] if np.isfinite(z_enter_dyn.iloc[i]) else Z_ENTER

            # 严重熄火
            if vol_ratio_inst > VOL_OFF_MULT_SEVERE:
                if self.position_direction != 0:
                    self.close_position(timestamp, btc_price, eth_price, sol_price,
                                      z, r2, beta1, beta2, resid, "严重波动熄火")
                    self.record_equity_point(timestamp, btc_price, eth_price, sol_price)
                    sleep_until = timestamp + timedelta(minutes=SLEEP_BARS_LONG)
                    logger.warning(f"严重波动熄火 (σ_ratio={vol_ratio_inst:.2f}), 长休眠")
                continue

            # 普通熄火
            if vol_ratio_inst > VOL_OFF_MULT:
                if self.position_direction != 0:
                    self.close_position(timestamp, btc_price, eth_price, sol_price,
                                      z, r2, beta1, beta2, resid, "波动率过高")
                    self.record_equity_point(timestamp, btc_price, eth_price, sol_price)
                    sleep_until = timestamp + timedelta(minutes=SLEEP_BARS)
                continue

            # 信号检测
            if self.position_direction == 0:
                # 开仓信号
                if z < -z_enter_value and r2 > R2_THRES:
                    self.open_position(timestamp, btc_price, eth_price, sol_price, 1,
                                     z, r2, beta1, beta2, resid, scale_value, vol_ratio_inst)
                    max_profit_since_open = 0
                elif z > z_enter_value and r2 > R2_THRES:
                    self.open_position(timestamp, btc_price, eth_price, sol_price, -1,
                                     z, r2, beta1, beta2, resid, scale_value, vol_ratio_inst)
                    max_profit_since_open = 0
            else:
                # 持仓管理
                hold_minutes = (timestamp - self.entry_time).total_seconds() / 60

                # 计算当前盈亏
                unrealized_pnl = self.calculate_unrealized_pnl(btc_price, eth_price, sol_price)
                btc_notional = abs(self.btc_position) * btc_price
                eth_notional = abs(self.eth_position) * eth_price
                sol_notional = abs(self.sol_position) * sol_price
                close_fee, close_slippage, close_cost = self.calculate_trading_cost(
                    btc_notional, eth_notional, sol_notional
                )
                total_cost_estimate = self.open_fee + self.open_slippage + close_cost
                current_net_pnl = unrealized_pnl - total_cost_estimate

                # 更新最大盈利
                if current_net_pnl > max_profit_since_open:
                    max_profit_since_open = current_net_pnl

                # 盈利回撤止盈
                if USE_TRAILING_TAKE_PROFIT and hold_minutes >= MIN_HOLD_TIME:
                    if max_profit_since_open > 2.0:
                        profit_drawdown = (max_profit_since_open - current_net_pnl) / max_profit_since_open
                        if profit_drawdown >= PROFIT_DRAWDOWN_THRESHOLD:
                            logger.info(f"触发止盈！最大: ${max_profit_since_open:.2f}, "
                                      f"当前: ${current_net_pnl:.2f}, 回撤: {profit_drawdown*100:.1f}%")
                            self.close_position(timestamp, btc_price, eth_price, sol_price,
                                              z, r2, beta1, beta2, resid, "盈利回撤止盈")
                            self.record_equity_point(timestamp, btc_price, eth_price, sol_price)
                            max_profit_since_open = 0
                            continue

                # 止损
                if USE_STOP_LOSS and i % STOP_LOSS_CHECK_FREQ == 0:
                    if hold_minutes >= MIN_HOLD_TIME:
                        if current_net_pnl < -MAX_LOSS_PER_TRADE:
                            logger.warning(f"触发止损！当前亏损: ${current_net_pnl:.2f}")
                            self.close_position(timestamp, btc_price, eth_price, sol_price,
                                              z, r2, beta1, beta2, resid, "止损")
                            self.record_equity_point(timestamp, btc_price, eth_price, sol_price)
                            max_profit_since_open = 0
                            continue

                # 平仓信号
                if abs(z) < Z_EXIT:
                    if hold_minutes < MIN_HOLD_TIME:
                        logger.debug(f"Z回归但持有仅{hold_minutes:.0f}分钟，继续持有")
                    else:
                        self.close_position(timestamp, btc_price, eth_price, sol_price,
                                          z, r2, beta1, beta2, resid, "Z-score回归")
                        max_profit_since_open = 0

            # 记录权益
            self.record_equity_point(timestamp, btc_price, eth_price, sol_price)

        # 最终平仓
        if self.position_direction != 0:
            final_time = self.data['timestamp'].iloc[-1]
            final_btc = self.btc_price.iloc[-1]
            final_eth = self.eth_price.iloc[-1]
            final_sol = self.sol_price.iloc[-1]
            final_z = self.z_score.iloc[-1]
            final_r2 = self.r2.iloc[-1]
            final_beta1 = self.beta1.iloc[-1]
            final_beta2 = self.beta2.iloc[-1]
            final_resid = self.residual.iloc[-1]

            self.close_position(final_time, final_btc, final_eth, final_sol,
                              final_z, final_r2, final_beta1, final_beta2, final_resid, "回测结束")
            self.record_equity_point(final_time, final_btc, final_eth, final_sol)

        logger.info("="*80)
        logger.info("回测完成")
        logger.info("="*80)

        return self.trades, self.equity_curve

# ============================================================================
# 绩效分析
# ============================================================================
def calculate_metrics(trades, equity_curve, initial_capital):
    """计算回测绩效指标"""
    close_trades = [t for t in trades if t['type'] == 'close']

    if not close_trades or not equity_curve:
        return {
            '总收益%': 0.0,
            '年化%': 0.0,
            '夏普': 0.0,
            '最大回撤%': 0.0,
            '胜率%': 0.0,
            '交易数': 0,
            '平均盈亏': 0.0
        }

    # 总收益
    final_capital = equity_curve[-1]['total_equity']
    total_return = (final_capital / initial_capital - 1) * 100

    # 年化收益
    start_dt = equity_curve[0]['timestamp']
    end_dt = equity_curve[-1]['timestamp']
    period_days = (end_dt - start_dt).total_seconds() / 86400
    years = max(period_days / 365.25, 1/365)
    annual_return = ((final_capital / initial_capital) ** (1 / years) - 1) * 100

    # 夏普比率
    equity_df = pd.DataFrame(equity_curve)
    equity_df['timestamp'] = pd.to_datetime(equity_df['timestamp'])
    equity_df = equity_df.set_index('timestamp')

    daily_equity = equity_df['total_equity'].resample('D').last().ffill()
    daily_returns = daily_equity.pct_change().dropna()

    if len(daily_returns) > 0 and daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365)
    else:
        sharpe = 0.0

    # 最大回撤
    cummax = daily_equity.cummax()
    drawdown = (daily_equity - cummax) / cummax
    max_drawdown = abs(drawdown.min()) * 100

    # 胜率
    winning_trades = sum(1 for t in close_trades if t.get('net_pnl', 0) > 0)
    win_rate = (winning_trades / len(close_trades)) * 100

    # 平均盈亏
    avg_pnl = np.mean([t.get('net_pnl', 0) for t in close_trades])

    return {
        '总收益%': total_return,
        '年化%': annual_return,
        '夏普': sharpe,
        '最大回撤%': max_drawdown,
        '胜率%': win_rate,
        '交易数': len(close_trades),
        '平均盈亏': avg_pnl
    }

def print_metrics(metrics):
    """打印绩效指标"""
    print("\n" + "="*80)
    print("回测绩效指标")
    print("="*80)
    print(f"总收益: {metrics['总收益%']:>10.2f}%")
    print(f"年化收益: {metrics['年化%']:>10.2f}%")
    print(f"夏普比率: {metrics['夏普']:>10.2f}")
    print(f"最大回撤: {metrics['最大回撤%']:>10.2f}%")
    print(f"胜率: {metrics['胜率%']:>10.2f}%")
    print(f"交易数: {metrics['交易数']:>10}")
    print(f"平均盈亏: ${metrics['平均盈亏']:>10.2f}")
    print("="*80)

# ============================================================================
# 主函数
# ============================================================================
def main():
    print("="*80)
    print("BTC-ETH-SOL 统计套利策略 - Production Ready 回测系统 v2.0")
    print("="*80)
    print(f"初始资金: {INITIAL_CAPITAL:,.2f} USDT")
    print(f"回测期间: {BACKTEST_START} 至 {BACKTEST_END}")
    print(f"交易模式: BTC-ETH-SOL 三币种对冲组合")
    print(f"回归模型: log(BTC) = α + β1*log(ETH) + β2*log(SOL) + ε")
    print(f"Z-score 阈值: 开仓 {Z_ENTER} / 平仓 {Z_EXIT}")
    print(f"R² 门槛: {R2_THRES}")
    print("="*80)

    # 1. 加载数据
    logger.info("加载数据...")
    loader = AlpacaDataLoader(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    data, user_start_date = loader.load_data(ASSETS, BACKTEST_START, BACKTEST_END)

    if data.empty:
        logger.error("数据加载失败，退出")
        return

    logger.info(f"数据加载完成: {len(data)} 条记录")
    logger.info(f"数据区间: {data['timestamp'].iloc[0]} 至 {data['timestamp'].iloc[-1]}")

    # 2. 运行策略
    strategy = MultiAssetStatArbStrategy(data)
    results = strategy.run()

    # 3. 运行回测
    engine = RealTradingBacktest(data, results)
    trades, equity = engine.run_backtest()

    # 4. 计算绩效
    metrics = calculate_metrics(trades, equity, INITIAL_CAPITAL)

    # 5. 输出结果
    print_metrics(metrics)

    # 详细统计
    close_trades = [t for t in trades if t['type'] == 'close']
    if close_trades:
        net_pnls = [t.get('net_pnl', 0) for t in close_trades]
        gross_pnls = [t.get('gross_pnl', 0) for t in close_trades]
        costs = [t.get('total_cost', 0) for t in close_trades]

        winning_pnls = [p for p in net_pnls if p > 0]
        losing_pnls = [p for p in net_pnls if p < 0]

        print("\n详细统计:")
        print(f"  总交易次数: {len(close_trades)}")
        print(f"  盈利次数: {len(winning_pnls)} | 亏损次数: {len(losing_pnls)}")
        if winning_pnls:
            print(f"  平均盈利: ${np.mean(winning_pnls):.2f}")
        if losing_pnls:
            print(f"  平均亏损: ${np.mean(losing_pnls):.2f}")
        print(f"  最大单笔盈利: ${max(net_pnls):.2f}")
        print(f"  最大单笔亏损: ${min(net_pnls):.2f}")

        print("\n成本统计:")
        print(f"  总毛利: ${sum(gross_pnls):.2f}")
        print(f"  总成本: ${sum(costs):.2f}")
        print(f"  总净利: ${sum(net_pnls):.2f}")
        if sum(gross_pnls) != 0:
            print(f"  成本率: {sum(costs)/abs(sum(gross_pnls))*100:.2f}%")

        print(f"\n  最终资金: ${engine.capital:,.2f}")

    # 6. 保存结果
    output_dir = Path(__file__).parent / 'output'
    output_dir.mkdir(exist_ok=True)

    # 保存权益曲线
    equity_df = pd.DataFrame(equity)
    equity_file = output_dir / 'equity_curve.csv'
    equity_df.to_csv(equity_file, index=False)
    logger.info(f"权益曲线已保存: {equity_file}")

    # 保存交易记录
    trades_df = pd.DataFrame(trades)
    trades_file = output_dir / 'trades.csv'
    trades_df.to_csv(trades_file, index=False)
    logger.info(f"交易记录已保存: {trades_file}")

    # 保存指标
    metrics_file = output_dir / 'metrics.json'
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"绩效指标已保存: {metrics_file}")

    # 7. 生成可视化图表
    try:
        from visualization import generate_all_plots
        generate_all_plots(equity, trades, results['residual'], results['z_score'], output_dir)
    except ImportError:
        logger.warning("可视化模块未找到，跳过图表生成")
    except Exception as e:
        logger.error(f"生成图表时出错: {e}")

    logger.info("回测完成！")

if __name__ == '__main__':
    main()
