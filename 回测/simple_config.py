# -*- coding: utf-8 -*-
"""
BTC-ETH-SOL 统计套利策略 - 基于 btc_6_26.py 的参数配置

使用 btc_6_26.py 中验证有效的参数设置
"""

ALPACA_API_KEY = "PKAN4IIIWDKCXANX41KY"
ALPACA_SECRET_KEY = "awPuaIASbefw3BGefdcaauNx8GslhVm1BqvEZan6"

ASSETS = ["BTC_USD", "ETH_USD"]  # 暂时使用BTC-ETH两币种策略，因为SOL数据从8月才开始
ASSET_SYMBOLS = ["BTC/USD", "ETH/USD"]  # Alpaca symbols

INITIAL_CAPITAL = 2000.0
FEE_RATE = 2e-4  # 0.02% (匹配 btc_6_26.py 的 FEE = 2e-4)
MIN_NOTIONAL = 5.0

# === 核心参数 (匹配 btc_6_26.py) ===
WINDOW = 720                # Z-score 回看窗口(12h)
Z_ENTER = 1.2
Z_EXIT = 0.4
SCALE_BASE = 0.05
CLIP_RESID0 = 800
CLIP_BETA = 6
INV_CAP = 0.15
EOD_FLAT = 23.9167  # 23:55 in decimal hours

# ------ 新增 / 调整参数 -------------------------------------------------------
MIN_WIN = 180          # 最短回归窗口=3h
BETA_STEP = 5          # β 每 5 分钟刷新一次
R2_THRES = 0.35        # R² 不足→清仓
SLEEP_BARS = 120       # 休眠 2h
INV_CAP_HV = 0.07      # 高波动仓位 cap
VOL_OFF_MULT = 3       # 熄火触发 (σ_today / σ_ref)
USE_HUBER_TH = 2.5     # |z|>阈值 或 R²<0.5 时改用 Huber

# 交易时段
USE_TRADING_HOURS = False
TRADING_START_HOUR = 13
TRADING_END_HOUR = 23

# 回测配置
BACKTEST_START = "2024-01-01"
BACKTEST_END = "2024-12-31"

LOG_LEVEL = "INFO"
SAVE_TRADES = True
SAVE_EQUITY = True
