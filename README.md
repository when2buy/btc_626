# BTC 统计套利策略系统

基于 BTC vs (ETH + SOL) 的统计套利策略，使用动态 β 回归和 Z-score 突破信号。

## 策略概述

### 核心逻辑
1. **回归模型**：BTC_price = α + β1 × ETH_price + β2 × SOL_price + ε
2. **残差计算**：residual = BTC_price - (α + β1 × ETH + β2 × SOL)
3. **Z-score 标准化**：z = (residual - μ) / σ
4. **信号生成**：
   - z < -1.2 → 做多 BTC（残差过低，预期回归）
   - z > +1.2 → 做空 BTC（残差过高，预期回落）
   - |z| < 0.4 → 平仓

### 关键特性
- ✅ **动态 β**：每 5 分钟刷新回归系数
- ✅ **Huber 回归**：应对重尾分布
- ✅ **R² 守门员**：R² < 0.35 时停止交易
- ✅ **波动率自适应**：根据波动率动态调整仓位
- ✅ **熄火机制**：极端波动时自动休眠

## 文件结构

```
btc_stat_arb/
├── README.md
├── 回测/
│   ├── main.py              # 回测主程序
│   └── simple_config.py     # 回测配置
├── 模拟/
│   ├── main.py              # 模拟盘主程序
│   └── simple_config.py     # 模拟盘配置
└── 实盘/
    ├── main.py              # 实盘主程序
    └── simple_config.py     # 实盘配置
```

## 快速开始

### 1. 安装依赖
```bash
pip install numpy pandas scikit-learn okx websockets
```

### 2. 配置 API
编辑 `simple_config.py`：
```python
API_KEY = "your-api-key"
SECRET_KEY = "your-secret-key"
PASSPHRASE = "your-passphrase"
```

### 3. 运行回测
```bash
cd 回测
python main.py
```

## 参数说明

### 回归参数
- `WINDOW`: Z-score 回看窗口（默认 720 分钟 = 12 小时）
- `MIN_WIN`: 最短回归窗口（默认 180 分钟 = 3 小时）
- `BETA_STEP`: β 刷新间隔（默认 5 分钟）

### 信号参数
- `Z_ENTER`: 开仓 Z-score 阈值（默认 1.2）
- `Z_EXIT`: 平仓 Z-score 阈值（默认 0.4）
- `R2_THRES`: R² 最低要求（默认 0.35）

### 风险参数
- `SCALE_BASE`: 基础仓位比例（默认 0.05 = 5%）
- `INV_CAP`: 最大仓位上限（默认 0.15 = 15%）
- `INV_CAP_HV`: 高波动仓位上限（默认 0.07 = 7%）

## 风险提示

⚠️ **本策略仅供学习研究使用**
- 统计套利依赖于历史关系的稳定性
- 市场结构变化可能导致策略失效
- 极端行情下可能出现显著回撤
- 请务必在模拟盘充分测试后再使用实盘

## 版本历史

### V1.0 (2025-01-XX)
- 完成基础回测框架
- 实现动态 β 回归
- 添加 Huber 回归支持
- 实现波动率自适应机制

---

**免责声明**：使用者需自行承担交易风险，作者不对任何损失负责。
