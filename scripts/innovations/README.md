# 创新模块说明

本目录按编号保存三个独立创新点。核心数学和实现均位于对应编号文件中，
`__init__.py` 只负责开关解析与最小调用路由。

## 总体数据流

| 序号 | 简称 | 名称 | 阶段 | 开关位置 |
|---|---|---|---|---|
| 01 | CCG | Channel Cooperative Geometry Loss | 训练损失 | `train.py`；`test.py` 选择对应权重 |
| 02 | SCCS | Shapley-Calibrated Cooperative Channel Scoring | 通道评分 | `train.py` 中途评估、`test.py` |
| 03 | CTA | Coherent Tail Aggregation | 图像级聚合 | `train.py` 中途评估、`test.py` |

```text
正常训练特征 f0
  -> 噪声 MSE + 01 CCG
  -> 训练 DiT

测试图 -> backbone -> DDIM 反演 -> z_T (B,272,16,16)
  -> 基线 L2 或 02 SCCS
  -> A_native (B,16,16)
  -> 基线 max-min 或 03 CTA -> 空间异常分数
  -> 与原有 NLL 分支融合

A_native -> bilinear upsample -> 256x256，仅用于定位和像素指标
```

## 01 CCG：通道协作几何损失

文件：`innovation_01_channel_cooperative_geometry_loss.py`

原始扩散损失只逐元素比较真实噪声与预测噪声：

$$
L_{MSE}=\|\hat\varepsilon-\varepsilon\|^2
$$

CCG 使用预测噪声还原干净特征：

$$
\hat f_0=
\frac{x_t-\sqrt{1-\bar\alpha_t}\hat\varepsilon}
{\sqrt{\bar\alpha_t}}
$$

将每条通道的 $16\times16$ 空间响应展平、去均值并归一化，得到通道相关矩阵：

$$
R(F)=U(F)U(F)^T
$$

只比较非对角通道关系：

$$
L_{geo}=\frac{1}{C(C-1)}
\sum_{c\ne d}\left(R_{cd}(\hat f_0)-R_{cd}(f_0)\right)^2
$$

最终训练损失：

$$
L=L_{MSE}+\lambda_{ccg}\bar\alpha_tL_{geo}
$$

`bar_alpha_t` 是当前时刻保留的原始信号功率。低噪声时重点保持通道结构，
高噪声时自动减弱结构项。CCG 不需要异常训练样本，也不增加第二次 DiT 前向。

主要参数：

- `CCG_WEIGHT=0.1`：附加损失强度，建议消融 `0.01/0.05/0.1/0.2`。
- `CCG_EPS=1e-6`：通道归一化稳定项。

## 02 SCCS：Shapley-Calibrated 通道评分

文件：`innovation_02_shapley_calibrated_cooperative_channel_scoring.py`

SCCS 使用对应类别的正常训练 latent 估计均值 `mu`、协方差 `Sigma` 和
精度矩阵 `P=Sigma^{-1}`。令 `x=z-mu`，通道联盟价值为：

$$
v(S)=x_S^TP_{SS}x_S
$$

这个二次博弈具有精确通道 Shapley 解：

$$
\phi_c=x_c(Px)_c
$$

默认异常热力图为：

$$
A(i,j)=\sqrt{\sum_c\max(\phi_c(i,j),0)}
$$

正常参考严格来自训练集 `train` split，不使用测试集正常样本。默认每类使用
32 张训练图；每张图提供 256 个空间观测，因此足以稳定估计 272 通道统计量。

主要参数：

- `SCCS_REFERENCE_SAMPLES=32`：正常训练参考图数量。
- `SCCS_COVARIANCE_SHRINKAGE=0.1`：协方差收缩系数。
- `SCCS_POSITIVE_ONLY=True`：只汇总增加异常证据的贡献。

## 03 CTA：连贯尾部聚合

文件：`innovation_03_coherent_tail_aggregation.py`

CTA 在原生 `16x16` 热力图上选择 Top-K 高值，计算尾部与背景的稳健对比：

$$
\Delta_{tail}=\max(\mu_{tail}-\mu_{bg},0)
$$

Top-K 位置的原始邻接比例记为 $C_{raw}$。随机选择 K 个位置也可能偶然相邻，
因此使用机会校正：

$$
p_0=\frac{K-1}{HW-1},\qquad
C_{tail}=\max\left(\frac{C_{raw}-p_0}{1-p_0},0\right)
$$

最终分数为：

$$
S_{CTA}=\gamma\mu_{global}
+\Delta_{tail}(1+\lambda C_{tail})
$$

当前评估流程已经单独加入 NLL 全局能量，所以 `CTA_GLOBAL_WEIGHT=0.0`，
默认只替换 `max-min` 空间分支，避免重复计算全局能量。

主要参数：

- `CTA_TAIL_RATIO=0.05`：`16x16` 时选择 13 个最高位置。
- `CTA_COHERENCE_WEIGHT=1.0`：连续区域奖励强度。
- `CTA_CONNECTIVITY=8`：支持上下左右及对角连续缺陷。
- CTA 强制输入原生 `16x16`，聚合完成后才允许上采样热力图。

## 开启与关闭

### 训练入口

在 `train.py` 顶部直接修改三个布尔值：

```python
USE_CCG = False   # 只控制训练损失
USE_SCCS = False  # 只控制训练过程的中途评估
USE_CTA = False   # 只控制训练过程的中途评估
```

`USE_CCG=False` 时训练损失严格恢复原始噪声 MSE。训练完成后，应将基线权重
和 CCG 权重保存在不同目录，供 `test.py` 选择。

### 测试入口

在 `test.py` 顶部修改：

```python
BASELINE_SAVE_DIR = "weights/dit_gigant_visa"
CCG_SAVE_DIR = "weights/dit_gigant_visa_ccg"

USE_CCG = False   # False=加载基线 MSE 权重，True=加载 CCG 权重
USE_SCCS = False  # 控制推理通道评分
USE_CTA = False   # 控制图像级聚合
```

`USE_CCG` 在测试阶段只选择已经训练好的模型目录，不会计算 CCG，也不会改变模型
结构。程序会读取所选目录的 `config.yaml`，并在 `ccg_enabled` 与开关冲突时警告。
`USE_SCCS` 和 `USE_CTA` 仍可与任一套训练权重独立组合。

每套训练权重均支持四组推理评分消融：

| SCCS | CTA | 行为 |
|---|---|---|
| False | False | 原始 L2 + max-min |
| True | False | SCCS + max-min |
| False | True | L2 + CTA |
| True | True | SCCS + CTA |

## 验证

```bash
python -m unittest tests/test_anomaly_scoring.py -v
```

测试覆盖 CCG 几何不变性与梯度、精确 Shapley 定义、通道贡献守恒、CTA 连续
区域与分散高点对比、随机机会校正、原生尺寸检查和开关路由。
