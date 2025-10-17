# -*- coding: utf-8 -*-
"""
BTC-ETH 统计套利策略 - 新参数配置

更激进的参数：低Z阈值(1.2)、小仓位(0.05)、低R²要求(0.35)
"""

ALPACA_API_KEY = "PKAN4IIIWDKCXANX41KY"
ALPACA_SECRET_KEY = "awPuaIASbefw3BGefdcaauNx8GslhVm1BqvEZan6"

ASSETS = ["BTC", "ETH", "SOL"]  # 3只资产：BTC、ETH、SOL

INITIAL_CAPITAL = 2000.0
FEE_RATE = 1e-3  # 0.1% (更低的手续费假设)
MIN_NOTIONAL = 5.0

# 对数回归
MIN_WIN = 180      # 最短回归窗口=3h (从2880降低到180)
BETA_STEP = 5      # β 每 5 分钟刷新一次 (从15降低到5)
USE_HUBER = True   # 启用Huber回归以应对重尾分布
HUBER_EPSILON = 1.35  # Huber损失函数的阈值（标准参数）
USE_ADAPTIVE_REGRESSION = True  # 根据残差分布自动选择OLS/Huber
RESIDUAL_TAIL_THRESHOLD = 2.5  # 残差尾部阈值：|z|>该值时使用Huber

# Z-score
WINDOW = 720       # Z-score 回看窗口=12h (从1440降低到720)
Z_ENTER = 1.2      # 更低的进场门槛，更多交易机会 (从4.0降低到1.2)
Z_EXIT = 0.4       # 更快平仓 (从0.5降低到0.4)

# 风险控制
R2_THRES = 0.35    # 更低的R²要求，更多机会 (从0.88降低到0.35)
R2_MIN_ACCEPTABLE = 0.25  # 最低可接受R²（低于此值长时间休眠）
SLEEP_BARS = 120   # 休眠 2h (从240降低到120)
SLEEP_BARS_LONG = 480  # 长时间休眠 8h（R²极低时）
USE_ADAPTIVE_R2 = True  # 根据R²质量动态调整休眠时长

SCALE_BASE = 0.05  # 更小的基础仓位 (从0.70降低到0.05)
INV_CAP = 0.15     # 单边持仓上限 (从0.50降低到0.15)
INV_CAP_HV = 0.07  # 高波动仓位 cap (从0.30降低到0.07)

VOL_OFF_MULT = 3   # 熄火触发 (σ_today / σ_ref) (从2.5提高到3)
VOL_OFF_MULT_SEVERE = 4  # 严重熄火：清仓并长休眠
VOL_REGIME_LOW = 0.7  # 低波动率阈值（相对sigma_ref）
VOL_REGIME_HIGH = 1.5  # 高波动率阈值

COST_MULT = 1.5

# 动态仓位
USE_DYNAMIC_SIZING = True
Z_SCALE_MIN = 1.0   # 调整为新的Z阈值范围
Z_SCALE_MAX = 2.0   # 调整为新的Z阈值范围
SCALE_MULTIPLIER = 1.8

# 止损止盈
USE_STOP_LOSS = True
MAX_LOSS_PER_TRADE = 5.0   # 匹配0.05小仓位的止损空间 (从28.0降低到5.0)
STOP_LOSS_CHECK_FREQ = 5

USE_TRAILING_TAKE_PROFIT = True
PROFIT_DRAWDOWN_THRESHOLD = 0.20

# 持仓时长
MIN_HOLD_TIME = 60
CLIP_RESID0 = 800  # 保持不变
BETA_MIN = 0.3
BETA_MAX = 6       # 提高β上限 (从3.0提高到6，对应CLIP_BETA)

# 交易时段
USE_TRADING_HOURS = False
TRADING_START_HOUR = 13
TRADING_END_HOUR = 23

# 回测配置
BACKTEST_START = "2025-10-08"
BACKTEST_END = "2025-10-12"

LOG_LEVEL = "INFO"
SAVE_TRADES = True
SAVE_EQUITY = True
