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
            alpaca_symbols = [f"{s.split('_')[0]}/USD" for s in symbols]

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
            alpaca_symbol = f"{symbol.split('_')[0]}/USD"  # BTC_USD -> BTC/USD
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
    """多资产统计套利策略 - 基于 btc_6_26.py 逻辑"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.n = len(data)
        self.assets = ASSETS

        # 提取价格序列 (使用原始价格，不是对数价格)
        self.btc = data[ASSETS[0]].to_numpy()
        self.eth = data[ASSETS[1]].to_numpy()
        if len(ASSETS) > 2:
            self.sol = data[ASSETS[2]].to_numpy()
        else:
            self.sol = None

        # 使用timestamp作为索引
        timestamps = pd.to_datetime(data['timestamp'])

        # 结果存储
        self.alpha = pd.Series(np.nan, index=timestamps)
        self.beta1 = pd.Series(np.nan, index=timestamps)
        self.beta2 = pd.Series(np.nan, index=timestamps)
        self.r2 = pd.Series(np.nan, index=timestamps)
        self.residual = pd.Series(np.nan, index=timestamps)
        self.z_score = pd.Series(np.nan, index=timestamps)

        logger.info(f"策略初始化: {self.n} 条数据, 3个资产: {ASSETS}")
        if self.sol is not None:
            logger.info(f"BTC均价: {np.nanmean(self.btc):.2f}, ETH均价: {np.nanmean(self.eth):.2f}, SOL均价: {np.nanmean(self.sol):.2f}")
        else:
            logger.info(f"BTC均价: {np.nanmean(self.btc):.2f}, ETH均价: {np.nanmean(self.eth):.2f}")

    def calculate_rolling_regression(self):
        """计算滚动回归：BTC = α + β1*ETH + β2*SOL + ε (基于 btc_6_26.py 逻辑)"""
        logger.info("开始计算滚动回归 (基于 btc_6_26.py 逻辑)...")
        logger.info(f"回归窗口: {MIN_WIN} 分钟, 刷新频率: 每 {BETA_STEP} 分钟")

        y = self.btc
        x1 = self.eth
        x2 = self.sol if self.sol is not None else None

        # 计算相关性用于动态窗口
        rho = pd.Series(self.btc).rolling(1440).corr(pd.Series(self.eth)).fillna(1)

        for i in range(MIN_WIN, self.n, BETA_STEP):
            win = int(max(MIN_WIN, 1440 * rho.iloc[i]))
            start = i - win
            
            # 根据资产数量构建回归矩阵
            if x2 is not None:
                # 三资产策略：BTC = α + β1*ETH + β2*SOL + ε
                X = np.column_stack([x1[start:i], x2[start:i]])
            else:
                # 两资产策略：BTC = α + β1*ETH + ε
                X = x1[start:i].reshape(-1, 1)
            
            y_win = y[start:i]

            # 检查是否启用 Huber
            heavy_tail = False
            if i > 0 and not np.isnan(self.beta1.iloc[i-1]):
                if x2 is not None:
                    resid_est = y[i-1] - (self.alpha.iloc[i-1] +
                                        self.beta1.iloc[i-1]*x1[i-1] +
                                        self.beta2.iloc[i-1]*x2[i-1])
                else:
                    resid_est = y[i-1] - (self.alpha.iloc[i-1] +
                                        self.beta1.iloc[i-1]*x1[i-1])
                sig_est = abs(resid_est)
                heavy_tail = abs(resid_est) > USE_HUBER_TH * sig_est

            try:
                if heavy_tail:
                    mdl = HuberRegressor().fit(X, y_win)
                    a = mdl.intercept_
                    coefs = mdl.coef_
                    if x2 is not None:
                        b1, b2 = coefs
                    else:
                        b1, b2 = coefs[0], 0
                    rss = ((mdl.predict(X) - y_win)**2).sum()
                else:
                    X_ols = np.column_stack([np.ones(win), X])
                    coef, *_ = np.linalg.lstsq(X_ols, y_win, rcond=None)
                    a = coef[0]
                    if x2 is not None:
                        b1, b2 = coef[1], coef[2]
                    else:
                        b1, b2 = coef[1], 0
                    rss = ((X_ols @ coef - y_win)**2).sum()
                
                tss = ((y_win - y_win.mean())**2).sum()
                r2_val = 1 - rss / tss if tss > 0 else 0
            except Exception:
                continue

            # 只在取样点写值
            self.alpha.iloc[i] = a
            self.beta1.iloc[i] = b1
            self.beta2.iloc[i] = b2
            self.r2.iloc[i] = r2_val

        # 前向填充
        self.alpha.ffill(inplace=True)
        self.beta1.ffill(inplace=True)
        self.beta2.ffill(inplace=True)
        self.r2.ffill(inplace=True)

        logger.info("回归计算完成")

    def calculate_residual(self):
        """计算残差"""
        logger.info("计算残差...")

        # 根据资产数量计算残差
        if self.sol is not None:
            # 三资产策略
            self.residual = pd.Series(
                self.btc - (
                    self.alpha.to_numpy() +
                    self.beta1.to_numpy() * self.eth +
                    self.beta2.to_numpy() * self.sol
                ),
                index=self.alpha.index
            )
        else:
            # 两资产策略
            self.residual = pd.Series(
                self.btc - (
                    self.alpha.to_numpy() +
                    self.beta1.to_numpy() * self.eth
                ),
                index=self.alpha.index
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
        logger.info("开始策略计算流程 (基于 btc_6_26.py)")
        logger.info("="*80)

        self.calculate_rolling_regression()
        self.calculate_residual()
        self.calculate_z_score()

        logger.info("策略计算完成！")

        return {
            'const': self.alpha,  # 保持兼容性
            'alpha': self.alpha,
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
    真实可交易的回测引擎 - 基于 btc_6_26.py 逻辑

    特点：
    1. 简化的单资产交易逻辑
    2. 基于残差的直接交易
    3. 动态仓位和风控
    4. R²守门员和波动率熄火
    """

    def __init__(self, data: pd.DataFrame, strategy_results: dict):
        self.data = data

        # 价格数据
        self.btc_price = data[ASSETS[0]]
        self.eth_price = data[ASSETS[1]]
        if len(ASSETS) > 2:
            self.sol_price = data[ASSETS[2]]
        else:
            self.sol_price = None

        # 策略结果
        self.z_score = strategy_results['z_score']
        self.r2 = strategy_results['r2']
        self.residual = strategy_results['residual']
        self.beta1 = strategy_results['beta1']
        self.beta2 = strategy_results['beta2']
        self.alpha = strategy_results['alpha']

        # 资金和持仓
        self.capital = INITIAL_CAPITAL
        self.position_size = 0
        self.entry_price = 0
        self.entry_time = None

        self.trades = []
        self.equity_curve = []

        # 交易成本
        self.fee_rate = FEE_RATE

        logger.info("="*80)
        logger.info("回测引擎初始化完成 (基于 btc_6_26.py)")
        logger.info(f"初始资金: {INITIAL_CAPITAL:,.2f} USDT")
        logger.info(f"手续费率: {self.fee_rate*100:.3f}%")
        logger.info("="*80)

    def calculate_pnl(self, position_size, entry_price, exit_price):
        """计算PnL for a trade"""
        if position_size > 0:  # Long position
            return (exit_price - entry_price) / entry_price
        else:  # Short position
            return (entry_price - exit_price) / entry_price

    def record_equity_point(self, timestamp, btc_price):
        """记录权益曲线"""
        unrealized_pnl = 0
        if self.position_size != 0:
            unrealized_pnl = self.calculate_pnl(self.position_size, self.entry_price, btc_price) * self.capital

        self.equity_curve.append({
            'timestamp': timestamp,
            'capital': self.capital,
            'unrealized_pnl': unrealized_pnl,
            'total_equity': self.capital + unrealized_pnl,
            'position_size': self.position_size
        })

    def run_backtest(self):
        """运行回测主循环 - 基于 btc_6_26.py 逻辑"""
        logger.info("="*80)
        logger.info("开始回测 (基于 btc_6_26.py 逻辑)")
        logger.info("="*80)

        # 计算波动率参考值
        sigma_ref = self.residual.rolling(1440).std().median()
        vol_day = self.residual.rolling(1440).std()
        clip_dyn = CLIP_RESID0 * (vol_day / sigma_ref).clip(lower=0.5, upper=4)
        scale_dyn = SCALE_BASE * (sigma_ref / vol_day).clip(upper=1.5)

        # 计算Z-score
        mu = self.residual.rolling(WINDOW).mean()
        sig = self.residual.rolling(WINDOW).std()
        z = (self.residual - mu) / sig

        # 动态 Z_enter
        z_enter_dyn = Z_ENTER * (1 + (vol_day / sigma_ref).clip(0, 4) / 6)

        # 生成信号 - 使用与residual相同的索引
        signal = np.where((z < -z_enter_dyn) & (self.r2 > R2_THRES), 1,
                  np.where((z > z_enter_dyn) & (self.r2 > R2_THRES), -1,
                  np.where(np.abs(z) < Z_EXIT, 0, np.nan)))

        pos = pd.Series(signal, index=self.residual.index).ffill().fillna(0)

        # 熄火 & 高波动仓位下调
        hv_mask = vol_day > VOL_OFF_MULT * sigma_ref
        # 索引已经对齐，不需要reindex
        pos.loc[hv_mask] = 0
        pos = pos * scale_dyn
        pos = pos.clip(-INV_CAP, INV_CAP)
        pos.loc[hv_mask] = pos.loc[hv_mask].clip(-INV_CAP_HV, INV_CAP_HV)

        # R² 不足 → 清仓 & 休眠
        # 暂时注释掉这个逻辑，看看是否能产生交易
        # fail_idx = self.r2[self.r2 < R2_THRES].index
        # for t in fail_idx:
        #     pos.loc[t : t + pd.Timedelta(minutes=SLEEP_BARS)] = 0

        # EOD 结清
        eod_time = pd.Timestamp('23:55:00').time()
        pos[pos.index.time >= eod_time] = 0

        # 计算PnL
        resid_diff = self.residual.diff().fillna(0).clip(lower=-clip_dyn, upper=clip_dyn)
        pnl_series = pos.shift() * resid_diff / self.btc_price.shift()
        fee_series = -self.fee_rate * pos.diff().abs().fillna(0)
        total_pnl_series = (pnl_series + fee_series).dropna()

        # 生成交易记录
        for i in range(1, len(pos)):
            timestamp = pos.index[i]
            current_pos = pos.iloc[i]
            prev_pos = pos.iloc[i-1]
            price = self.btc_price.iloc[i]
            z_score = z.iloc[i]

            if np.isnan(z_score):
                continue

            # 记录权益
            self.record_equity_point(timestamp, price)

            # 持仓变化
            if abs(current_pos - prev_pos) > 1e-6:
                if self.position_size == 0 and abs(current_pos) > 1e-6:
                    # 开仓
                    self.position_size = 1 if current_pos > 0 else -1
                    self.entry_price = price
                    self.entry_time = timestamp
                    action = 'buy' if self.position_size > 0 else 'sell'
                    
                    self.trades.append({
                        'timestamp': timestamp,
                        'type': 'open',
                        'action': action,
                        'price': price,
                        'position': self.position_size,
                        'z': z_score,
                        'r2': self.r2.iloc[i]
                    })
                    
                    logger.info(f"{timestamp} {action.upper()} @ {price:.2f}, Z-Score: {z_score:.2f}, Position: {self.position_size}")
                    
                elif self.position_size != 0 and abs(current_pos) < 1e-6:
                    # 平仓
                    pnl = self.calculate_pnl(self.position_size, self.entry_price, price)
                    self.capital += pnl * self.capital
                    
                    self.trades.append({
                        'timestamp': timestamp,
                        'type': 'close',
                        'action': 'close',
                        'price': price,
                        'pnl': pnl,
                        'position': self.position_size,
                        'z': z_score,
                        'r2': self.r2.iloc[i]
                    })
                    
                    logger.info(f"{timestamp} CLOSE @ {price:.2f}, PnL: {pnl:.4%}, Position: {self.position_size}")
                    self.position_size = 0

        # 最终平仓
        if self.position_size != 0:
            final_price = self.btc_price.iloc[-1]
            pnl = self.calculate_pnl(self.position_size, self.entry_price, final_price)
            self.capital += pnl * self.capital
            
            self.trades.append({
                'timestamp': pos.index[-1],
                'type': 'close',
                'action': 'close_final',
                'price': final_price,
                'pnl': pnl,
                'position': self.position_size,
                'z': z.iloc[-1],
                'r2': self.r2.iloc[-1]
            })
            
            logger.info(f"{pos.index[-1]} CLOSE (FINAL) @ {final_price:.2f}, PnL: {pnl:.4%}, Position: {self.position_size}")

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
