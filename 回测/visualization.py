#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化模块 - 回测结果分析图表

生成3套完整图表：
1. strategy_analysis.png - 策略核心指标分析
2. daily_pnl_analysis.png - 每日盈亏分析
3. trade_analysis.png - 交易细节分析
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# 设置中文字体（如果需要）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_strategy_analysis(ret_series, resid_series, z_score_series, trades, equity_curve, output_dir):
    """
    绘制策略分析图表

    包含4个子图：
    1. 权益曲线对比（分钟 vs 日结算）
    2. 回撤分析
    3. 残差时间序列
    4. Z-score与交易信号
    """
    print("[INFO] 生成策略分析图表...")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # === 子图1: 权益曲线 ===
    equity_df = pd.DataFrame(equity_curve)
    equity_df['timestamp'] = pd.to_datetime(equity_df['timestamp'])

    # 分钟级权益
    axes[0, 0].plot(equity_df['timestamp'], equity_df['total_equity'],
                   linewidth=2, color='blue', label='Minute-by-minute', alpha=0.8)

    # 日结算权益
    daily_equity = equity_df.set_index('timestamp')['total_equity'].resample('D').last()
    axes[0, 0].plot(daily_equity.index, daily_equity.values,
                   linewidth=2, color='red', label='Daily Settlement', marker='o', markersize=3)

    axes[0, 0].set_title('Portfolio Equity Curve', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Portfolio Value ($)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

    # === 子图2: 回撤 ===
    cummax = equity_df['total_equity'].cummax()
    drawdown = (equity_df['total_equity'] - cummax) / cummax

    axes[0, 1].fill_between(equity_df['timestamp'], drawdown.values, 0,
                           color='red', alpha=0.3)
    axes[0, 1].plot(equity_df['timestamp'], drawdown.values,
                   color='red', linewidth=1)
    axes[0, 1].set_title('Drawdown', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Drawdown')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    axes[0, 1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))

    # === 子图3: 残差时间序列 ===
    # 每小时采样
    if not resid_series.empty:
        resid_series = resid_series.dropna()
        if len(resid_series) > 60:
            resid_sample = resid_series.iloc[::60]
        else:
            resid_sample = resid_series

        # 确保index是DatetimeIndex
        if hasattr(resid_sample.index, 'to_timestamp'):
            resid_dates = resid_sample.index.to_timestamp()
        elif not isinstance(resid_sample.index, pd.DatetimeIndex):
            resid_dates = pd.to_datetime(resid_sample.index)
        else:
            resid_dates = resid_sample.index

        axes[1, 0].plot(resid_dates, resid_sample.values,
                       linewidth=0.8, alpha=0.7, label='Residual', color='purple')

    axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.5)
    axes[1, 0].set_title('Residual Time Series (Hourly)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Date')
    axes[1, 0].set_ylabel('Residual')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

    # === 子图4: Z-score与交易信号 ===
    # 每小时采样
    if not z_score_series.empty:
        z_score_series_clean = z_score_series.dropna()

        if len(z_score_series_clean) > 60:
            z_sample = z_score_series_clean.iloc[::60]
        else:
            z_sample = z_score_series_clean

        # 确保index是DatetimeIndex
        if hasattr(z_sample.index, 'to_timestamp'):
            z_dates = z_sample.index.to_timestamp()
        elif not isinstance(z_sample.index, pd.DatetimeIndex):
            z_dates = pd.to_datetime(z_sample.index)
        else:
            z_dates = z_sample.index

        axes[1, 1].plot(z_dates, z_sample.values,
                       linewidth=1, alpha=0.7, color='purple', label='Z-score')
    else:
        z_sample = pd.Series()

    # 阈值线
    from simple_config import Z_ENTER, Z_EXIT
    axes[1, 1].axhline(y=Z_ENTER, color='red', linestyle='--', alpha=0.7,
                      label=f'Entry ±{Z_ENTER}')
    axes[1, 1].axhline(y=-Z_ENTER, color='red', linestyle='--', alpha=0.7)
    axes[1, 1].axhline(y=Z_EXIT, color='orange', linestyle='--', alpha=0.7,
                      label=f'Exit ±{Z_EXIT}')
    axes[1, 1].axhline(y=-Z_EXIT, color='orange', linestyle='--', alpha=0.7)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)

    # 添加交易信号
    if trades:
        open_trades = [t for t in trades if t.get('type') == 'open']
        close_trades = [t for t in trades if t.get('type') == 'close']

        if open_trades:
            buy_signals = [(pd.to_datetime(t['timestamp']), t.get('z', 0))
                          for t in open_trades if str(t.get('side', '')).startswith('做多')]
            sell_signals = [(pd.to_datetime(t['timestamp']), t.get('z', 0))
                           for t in open_trades if str(t.get('side', '')).startswith('做空')]

            if buy_signals:
                buy_times, buy_z = zip(*buy_signals)
                axes[1, 1].scatter(buy_times, buy_z, marker='^', color='lime',
                                 edgecolor='k', s=80, label='Buy', zorder=6)

            if sell_signals:
                sell_times, sell_z = zip(*sell_signals)
                axes[1, 1].scatter(sell_times, sell_z, marker='v', color='red',
                                 edgecolor='k', s=80, label='Sell', zorder=6)

        if close_trades:
            close_times = [pd.to_datetime(t['timestamp']) for t in close_trades]
            close_z = [t.get('z', 0) for t in close_trades]
            axes[1, 1].scatter(close_times, close_z, marker='o', color='orange',
                             alpha=0.6, s=40, label='Close', zorder=5)

    axes[1, 1].set_title('Z-Score with Trade Signals', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Z-Score')
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

    plt.tight_layout()
    output_file = Path(output_dir) / "strategy_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[INFO] 策略分析图表已保存: {output_file}")


def plot_daily_pnl_analysis(trades, output_dir):
    """
    绘制每日盈亏分析图表

    包含2个子图：
    1. 每日盈亏柱状图
    2. 累计权益曲线
    """
    print("[INFO] 生成每日盈亏分析图表...")

    close_trades = [t for t in trades if t['type'] == 'close']

    if not close_trades:
        print("[WARNING] 没有平仓交易，跳过每日盈亏分析")
        return

    # 按日期汇总盈亏
    daily_pnl_dict = {}
    for trade in close_trades:
        date = pd.to_datetime(trade['timestamp']).date()
        if date not in daily_pnl_dict:
            daily_pnl_dict[date] = []
        daily_pnl_dict[date].append(trade.get('net_pnl', 0))

    dates = sorted(daily_pnl_dict.keys())
    daily_total_pnl = [sum(daily_pnl_dict[date]) for date in dates]
    cumulative_pnl = np.cumsum(daily_total_pnl)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))

    # === 子图1: 每日盈亏柱状图 ===
    colors = ['green' if pnl > 0 else 'red' for pnl in daily_total_pnl]
    ax1.bar(dates, daily_total_pnl, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    ax1.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax1.set_title('Daily P&L', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Daily P&L ($)')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

    # === 子图2: 累计盈亏曲线 ===
    from simple_config import INITIAL_CAPITAL
    equity_from_trades = [INITIAL_CAPITAL] + [INITIAL_CAPITAL + pnl for pnl in cumulative_pnl]
    equity_dates_full = [dates[0]] + dates

    ax2.plot(equity_dates_full, equity_from_trades, color='blue', linewidth=2,
            marker='o', markersize=4, label='Cumulative Equity')
    ax2.axhline(INITIAL_CAPITAL, color='gray', linestyle='--', linewidth=1,
               label='Initial Capital')
    ax2.set_title('Cumulative Equity Curve from Trades', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Equity ($)')
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

    plt.tight_layout()
    output_file = Path(output_dir) / "daily_pnl_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[INFO] 每日盈亏分析图表已保存: {output_file}")


def plot_trade_analysis(trades, output_dir):
    """
    绘制交易分析图表

    包含2个子图：
    1. 盈亏 vs Z-score 散点图
    2. 盈亏分布直方图
    """
    print("[INFO] 生成交易分析图表...")

    close_trades = [t for t in trades if t['type'] == 'close']

    if not close_trades:
        print("[WARNING] 没有平仓交易，跳过交易分析")
        return

    pnl_values = [t.get('net_pnl', 0) for t in close_trades]
    z_values = [t.get('z', 0) for t in close_trades]

    # 增加图表高度，确保两个子图都能完整显示
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

    # === 子图1: 盈亏 vs Z-score 散点图 ===
    colors_pnl = ['green' if pnl > 0 else 'red' for pnl in pnl_values]
    sizes = [abs(pnl) * 10 + 20 for pnl in pnl_values]

    ax1.scatter(z_values, pnl_values, c=colors_pnl, s=sizes, alpha=0.6,
               edgecolors='black', linewidth=0.5)
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax1.axvline(x=0, color='black', linestyle='-', alpha=0.5)
    ax1.set_title('Trade P&L vs Z-Score at Close', fontsize=16, fontweight='bold', pad=15)
    ax1.set_ylabel('P&L ($)', fontsize=12)
    ax1.set_xlabel('Z-Score at Close', fontsize=12)
    ax1.grid(True, alpha=0.3)

    # === 子图2: 盈亏分布直方图 ===
    ax2.hist(pnl_values, bins=30, color='skyblue', alpha=0.7,
            edgecolor='black', linewidth=0.5)
    ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.7,
               label='Break-even')
    ax2.axvline(x=np.mean(pnl_values), color='green', linestyle='--', linewidth=2,
               alpha=0.7, label=f'Average: ${np.mean(pnl_values):.2f}')
    ax2.set_title('Trade P&L Distribution', fontsize=16, fontweight='bold', pad=15)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_xlabel('P&L ($)', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    # 调整子图之间的间距
    plt.tight_layout(pad=2.0)

    output_file = Path(output_dir) / "trade_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[INFO] 交易分析图表已保存: {output_file}")


def generate_all_plots(equity_curve, trades, resid_series, z_score_series, output_dir):
    """
    生成所有可视化图表

    Args:
        equity_curve: 权益曲线数据
        trades: 交易记录列表
        resid_series: 残差序列
        z_score_series: Z-score序列
        output_dir: 输出目录
    """
    print("\n" + "="*80)
    print("开始生成可视化图表")
    print("="*80)

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # 检查数据有效性
    if not equity_curve:
        print("[WARNING] 权益曲线数据为空，跳过图表生成")
        return

    # 构建回报率序列（用于图表）
    equity_df = pd.DataFrame(equity_curve)
    ret_series = equity_df['total_equity'].pct_change().fillna(0)

    # 生成三套图表
    try:
        plot_strategy_analysis(ret_series, resid_series, z_score_series, trades,
                              equity_curve, output_dir)
    except Exception as e:
        print(f"[ERROR] 策略分析图表生成失败: {e}")

    try:
        plot_daily_pnl_analysis(trades, output_dir)
    except Exception as e:
        print(f"[ERROR] 每日盈亏图表生成失败: {e}")

    try:
        plot_trade_analysis(trades, output_dir)
    except Exception as e:
        print(f"[ERROR] 交易分析图表生成失败: {e}")

    print("="*80)
    print("图表生成完成！")
    print(f"图表保存位置: {output_dir}")
    print("="*80)
