# 科室数据人格算法说明

本文档详细说明「科室数据人格画像」项目中使用的算法原理、计算方法和阈值选择依据。

---

## 一、人格特征维度概述

科室数据人格画像从五个维度刻画科室的数据上报行为特征：

| 维度 | 含义 | 取值范围 | 高分含义 | 低分含义 |
|------|------|----------|----------|----------|
| 保守度 | 数据变化的保守程度 | 0-100 | 小幅微调，变化平缓 | 波动剧烈，经常大幅调整 |
| 激进度 | 数据增长的激进程度 | 0-100 | 持续高增长，快速攀升 | 数据持平或缓慢下降 |
| 稳定性 | 数据修改频率和离散程度 | 0-100 | 波动小，修改频率低 | 波动大，修改频繁 |
| 波动度 | 指标的变异程度 | 0-100 | 数据起伏大，不稳定 | 数据平稳，波动小 |
| 异常回避倾向 | 数据是否刻意平滑异常值 | 0-100 | 过于完美，可能被平滑 | 数据自然，允许异常存在 |

---

## 二、人格特征计算方法

### 2.1 保守度（Conservatism）

**业务含义**：衡量科室数据变化的保守程度。保守的科室倾向于小幅微调，激进的科室则经常大幅调整数据。

**计算步骤**：

1. **环比变化率计算**：对每个指标计算相邻时间点的变化率
   ```
   change_rate = (value_t - value_{t-1}) / value_{t-1}
   ```

2. **变化率变异系数（CV）**：
   ```
   CV = std(change_rates) / |mean(change_rates)|
   ```
   CV 越小说明变化越稳定/保守。

3. **最大回撤幅度**：衡量从峰值到谷底的最大跌幅
   ```
   drawdown = (value - cumulative_max) / cumulative_max
   max_drawdown = |min(drawdown)|
   ```
   最大回撤越小越保守。

4. **保守度评分**：
   ```
   single_score = 100 - min(100, change_rate_CV * 50 + max_drawdown * 30)
   final_score = mean(all_indicators_single_scores)
   ```

---

### 2.2 激进度（Aggression）

**业务含义**：衡量科室数据增长的激进程度。激进科室持续追求高增长，保守科室则持平或下降。

**计算步骤**：

1. **线性趋势拟合**：对每个指标进行线性回归
   ```
   slope, intercept, r_value, p_value, std_err = linregress(x, y)
   ```

2. **平均增长率**：相对于均值的增长速率
   ```
   avg_growth_rate = (slope / mean_value) * 100
   ```

3. **趋势显著性**：基于 p 值的统计显著性
   ```
   trend_significance = -log10(p_value)
   ```

4. **激进度评分**：
   - 斜率为正时：`score = min(100, growth_rate * 20 + significance * 10)`
   - 斜率为负时：`score = max(0, 50 + growth_rate * 20 - significance * 10)`

---

### 2.3 稳定性（Stability）

**业务含义**：衡量数据修改频率和离散程度。高稳定性科室数据波动小、修改频率低。

**计算步骤**：

1. **变异系数（CV）**：
   ```
   CV = std(value) / mean(value)
   ```
   CV 越小越稳定。

2. **离散度（IQR/median）**：
   ```
   discrete = (Q75 - Q25) / median
   ```

3. **连续差异标准差**：衡量相邻时间点差异的波动程度。

4. **稳定性评分**：
   ```
   single_score = max(0, min(100, 100 - CV * 100 - discrete * 50))
   final_score = mean(all_indicators) - freq_penalty
   ```
   其中 `freq_penalty = min(30, modification_freq * 3)`

---

### 2.4 波动度（Volatility）

**业务含义**：衡量指标的标准差/变异系数，反映数据的整体波动程度。

**计算步骤**：

1. **变异系数（CV）**：同稳定性中的 CV 计算。

2. **年化标准差**（假设周数据）：
   ```
   annualized_std = std * sqrt(52)
   ```

3. **极端值比例**：超过 2 个标准差的样本比例
   ```
   extreme_ratio = mean(|z_scores| > 2)
   ```

4. **波动度评分**：
   ```
   single_score = min(100, CV * 100 + extreme_ratio * 50)
   ```

---

### 2.5 异常回避倾向（Anomaly Avoidance）

**业务含义**：衡量数据是否刻意平滑异常值。高回避倾向可能表明数据被人为干预。

**计算步骤**：

1. **峰值/谷值检测**：统计局部极值点数量
   ```
   peak_count = sum(value[i] > value[i-1] and value[i] > value[i+1])
   valley_count = sum(value[i] < value[i-1] and value[i] < value[i+1])
   expected_extrema = n * 0.25
   peak_valley_ratio = (peak_count + valley_count) / expected_extrema
   ```

2. **峰度（Kurtosis）**：
   ```
   kurtosis = kurtosis(values)
   ```
   过低说明数据过于平滑。

3. **平滑度指数**：二阶差分的标准差，越小越平滑（可能被人工干预）。

4. **回避评分**：
   ```
   peak_penalty = (0.5 - peak_valley_ratio) * 50  (if ratio < 0.5)
   kurtosis_penalty = -kurtosis * 10  (if kurtosis < 0)
   single_score = min(100, 50 + peak_penalty + kurtosis_penalty)
   ```

---

## 三、基线建立算法

### 3.1 滑动窗口基线（SlidingWindowBaseline）

**原理**：使用历史 N 个数据点建立滚动基线，以均值作为基线值，以 ±N*std 作为正常范围。

**公式**：
```
baseline = mean(window_data)
upper_bound = baseline + num_std * std(window_data)
lower_bound = baseline - num_std * std(window_data)
```

**参数**：
- `window_size`：窗口大小，默认 12
- `num_std`：标准差倍数，默认 2.0

**适用场景**：适合检测长期趋势变化，数据量要求较低。

---

### 3.2 EMA 基线（EMABaseline）

**原理**：使用指数加权移动平均建立动态基线，对近期数据赋予更高权重。

**公式**：
```
EMA_t = alpha * value_t + (1 - alpha) * EMA_{t-1}
variance = EMA[value^2] - (EMA[value])^2
```

**参数**：
- `alpha`：平滑系数（0-1），默认 0.3，越大越重视近期数据
- `num_std`：标准差倍数，默认 2.0

**适用场景**：适合检测短期波动变化，对近期变化敏感。

---

### 3.3 分位数基线（QuantileBaseline）

**原理**：使用历史分位数建立正常范围，适合非正态分布数据。

**公式**：
```
baseline = median(history)
lower_bound = percentile(history, lower_quantile * 100)
upper_bound = percentile(history, upper_quantile * 100)
```

**参数**：
- `window_size`：窗口大小，默认 50
- `lower_quantile`：下分位数，默认 0.1（10%）
- `upper_quantile`：上分位数，默认 0.9（90%）

**适用场景**：适合非正态分布数据，不受极端值影响。

---

## 四、漂移检测算法

### 4.1 PSI（Population Stability Index）

**原理**：比较两个分布的差异，常用于评分卡模型监控。PSI 值越大表示分布漂移越严重。

**公式**：
```
PSI = sum((Actual% - Expected%) * ln(Actual% / Expected%))
```

其中：
- `Expected%`：基线分布中各箱的比例
- `Actual%`：新数据在各箱中的比例

**阈值选择依据**：
| PSI 范围 | 含义 | 建议动作 |
|----------|------|----------|
| PSI < 0.1 | 无明显漂移 | 无需动作 |
| 0.1 ≤ PSI < 0.2 | 轻度漂移 | 建议关注 |
| PSI ≥ 0.2 | 明显漂移 | 需要处理 |

**参数**：
- `bins`：分箱数量，默认 10
- `threshold`：漂移阈值，默认 0.2

---

### 4.2 KS 检验（Kolmogorov-Smirnov Test）

**原理**：非参数检验，不需要数据服从特定分布。比较两个分布的最大累计偏差。

**公式**：
```
D = max|F_actual(x) - F_expected(x)|
```

其中 F 为累计分布函数。

**假设检验**：
- 原假设 H0：两个分布相同
- 备择假设 H1：两个分布不同
- p-value < α 时拒绝 H0

**阈值选择依据**：
| KS 统计量 | p-value | 含义 |
|-----------|---------|------|
| D < 0.15 | ≥ 0.05 | 无明显漂移 |
| 0.15 ≤ D < 0.3 | < 0.05 | 轻度/中度漂移 |
| D ≥ 0.3 | < 0.05 | 严重漂移 |

**参数**：
- `significance_level`：显著性水平，默认 0.05

---

### 4.3 EWMA 控制图（Exponentially Weighted Moving Average）

**原理**：对近期数据赋予更高权重的移动平均控制图，用于检测持续小幅度漂移。

**公式**：
```
EWMA_t = alpha * value_t + (1 - alpha) * EWMA_{t-1}
z_score = |EWMA_t - target| / sigma_EWMA
control_limit = lambda * sigma_EWMA
```

**漂移判定**：
- z_score > lambda 时认为异常
- 默认 lambda = 2.5（对应约 99% 置信区间）

**参数**：
- `alpha`：平滑系数（0-1），默认 0.1，越大越重视近期数据
- `lambda`：控制图参数，默认 2.5
- `target`：目标值，默认 0.0

**适用场景**：适合检测持续小幅度漂移，对渐进式变化敏感。

---

### 4.4 CUSUM 控制图（Cumulative Sum）

**原理**：累积和控制图，对持续的小偏移敏感。通过累积偏离量检测累积偏移。

**公式**：
```
C+_t = max(0, C+_{t-1} + value_t - target - k)
C-_t = max(0, C-_{t-1} - value_t + target - k)
```

**漂移判定**：
- C+ > h 时检测到正向漂移
- C- > h 时检测到负向漂移

**参数**：
- `k`：参考值（允许的正常波动），默认 0.5
- `h`：检测阈值，默认 5.0
- `target`：目标值，默认 0.0

**适用场景**：适合检测累积偏移，对持续单向漂移敏感。

---

### 4.5 综合漂移评分

**原理**：综合使用多种检测方法，提供更全面的漂移评估。

**公式**：
```
combined_score = 0.3 * PSI + 0.25 * KS + 0.25 * EWMA + 0.2 * CUSUM
```

**判定规则**：
- 至少 2 种方法认为有漂移时，判定为有漂移
- 或 combined_score > 0.3

---

## 五、阈值选择原则

### 5.1 保守度/激进度阈值

| 分数范围 | 人格类型 | 描述 |
|----------|----------|------|
| 0-30 | 极端保守/激进 | 需要重点关注 |
| 30-70 | 正常范围 | 符合预期 |
| 70-100 | 极端保守/激进 | 可能存在异常 |

### 5.2 稳定性/波动度阈值

| 分数范围 | 风险等级 | 描述 |
|----------|----------|------|
| 0-40 | 高风险 | 数据波动剧烈或异常稳定（可能造假） |
| 40-70 | 中等风险 | 需要关注 |
| 70-100 | 低风险 | 数据稳定正常 |

### 5.3 漂移检测阈值

| 方法 | 阈值 | 依据 |
|------|------|------|
| PSI | 0.2 | 业界常用标准（0.1-0.2 为关注区） |
| KS | p < 0.05 | 统计学标准 |
| EWMA | λ = 2.5 | 对应约 99% 置信区间 |
| CUSUM | h = 5.0 | 业界常用标准 |

---

## 六、算法局限与注意事项

1. **数据量要求**：
   - 保守度/稳定性：至少 2 个数据点
   - 激进度：至少 3 个数据点
   - 异常回避：至少 4 个数据点

2. **异常值敏感**：
   - 变异系数对极端值敏感，建议配合分位数基线使用
   - KS 检验对小样本敏感（< 20）

3. **基线方法选择**：
   - 数据量小（< 30）：推荐分位数基线
   - 需要检测趋势：推荐滑动窗口基线
   - 需要快速响应：推荐 EMA 基线

4. **漂移检测组合**：
   - 短期波动：优先看 EWMA
   - 累积偏移：优先看 CUSUM
   - 分布变化：优先看 PSI 和 KS
   - 综合评估：使用 CombinedDriftDetector

---

## 七、参考文献

1. Population Stability Index (PSI): 评分卡模型监控标准方法
2. Kolmogorov-Smirnov Test: 非参数分布拟合检验
3. EWMA Control Chart: Montgomery, D.C. "Introduction to Statistical Quality Control"
4. CUSUM Control Chart: Page, E.S. "Continuous Inspection Schemes"
