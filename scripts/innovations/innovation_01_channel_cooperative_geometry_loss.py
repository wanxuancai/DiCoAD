"""创新点 01：通道协作几何损失（Channel Cooperative Geometry Loss, CCG）。

这个文件只负责训练阶段的附加损失，不参与测试阶段推理。

动机
----
原始扩散损失的逐元素 MSE 只约束预测误差 Δ = ε̂ - ε 的大小，不约束其通道间协方差。
DiT 可能在保持低 MSE 的同时产生系统性通道偏差——对相似视觉特征的通道给出
相关的预测误差。DDIM 反演每步从 ε̂ 重建干净特征：

    f̂₀ = (x_t - √(1-ᾱ_t)·ε̂) / √ᾱ_t

重建误差 f̂₀ - f₀ ∝ Δ，因此 Δ 在通道间的相关结构会随反演迭代累积进入 z_T，
使正常样本的潜在分布偏离标准高斯假设，模糊正常和异常的边界。

CCG 的做法
----------
从预测噪声还原干净特征 f̂₀，比较 f̂₀ 与真实 f₀ 的通道相关矩阵。
要求 R(f̂₀) ≈ R(f₀) 等价于要求 Δ 在通道间去相关——两条真实空间模式相似的通道，
重建后也必须保持相似，这只有在各通道预测误差相互独立时才可能。

对于特征 F in R^(C x HW)，对每个通道去均值、L2 归一化，再定义：

    R(F) = U(F) @ U(F)^T

其中 R[c,d] 是通道 c 与 d 的空间余弦相似度。只比较非对角元素：

    L_geo = mean_{c≠d}((R(f̂₀)[c,d] - R(f₀)[c,d])^2)

最终附加项：

    L_ccg = lambda_ccg * ᾱ_t * L_geo

ᾱ_t 是当前时刻的原始信号功率比例。低噪声时 f̂₀ 可靠，CCG 积极去相关；
高噪声时 f̂₀ 被噪声主导，门控自动关闭，恢复为标准 MSE。
"""

# 延迟解析类型注解，便于使用现代类型写法。
from __future__ import annotations

# PyTorch 提供批量矩阵乘法和自动求导。
import torch
# Tensor 用于类型标注，nn.Module 让损失与模型接口保持一致。
from torch import Tensor, nn
# normalize 用于把每条通道的空间响应归一化为单位向量。
from torch.nn import functional as F


class ChannelCooperativeGeometryLoss(nn.Module):
    """通道协作几何损失：要求重建特征保持原特征的通道相关结构。

    等价于对预测误差 Δ = ε̂ - ε 做跨通道去相关。

    参数说明：
        loss_weight:
            CCG 在总损失中的系数 ``lambda_ccg``。默认 0.1，建议从
            ``0.01 / 0.05 / 0.1 / 0.2`` 做消融。
        eps:
            通道归一化时的数值稳定项，避免常数通道除以 0。
    """

    def __init__(self, *, loss_weight: float = 0.1, eps: float = 1e-6) -> None:
        super().__init__()
        if loss_weight < 0.0:
            raise ValueError("loss_weight 不能小于 0")
        if eps <= 0.0:
            raise ValueError("eps 必须大于 0")

        self.loss_weight = float(loss_weight)
        self.eps = float(eps)

    def _channel_correlation(self, features: Tensor) -> Tensor:
        """计算每个样本的通道相关矩阵，输出形状为 ``(B,C,C)``。"""
        if features.ndim != 4:
            raise ValueError(
                f"features 必须是 (B,C,H,W)，实际得到 {tuple(features.shape)}"
            )

        batch, channels, height, width = features.shape
        if channels < 2:
            raise ValueError("CCG 至少需要两条通道")
        if height * width < 2:
            raise ValueError("CCG 至少需要两个空间位置")

        # 使用 float32 计算相关矩阵，避免 bf16/fp16 累计误差过大。
        flattened = features.float().reshape(batch, channels, height * width)
        # 每条通道减去自己的空间均值，只比较变化形状，不比较固定偏置。
        centered = flattened - flattened.mean(dim=2, keepdim=True)
        # 每条通道除以自己的 L2 范数，得到单位空间方向 U。
        normalized = F.normalize(centered, p=2.0, dim=2, eps=self.eps)
        # R=U U^T；R[c,d] 是两条通道空间响应的余弦相关系数。
        return torch.bmm(normalized, normalized.transpose(1, 2))

    def forward(
        self,
        reference_features: Tensor,
        reconstructed_features: Tensor,
        signal_fraction: Tensor,
    ) -> Tensor:
        """返回每个样本的 CCG 附加损失，形状为 ``(B,)``。

        ``signal_fraction`` 对应扩散公式中的 ``alpha_bar_t``，可传 ``(B,)``
        或任意以 B 为第一维、其余维可广播的张量。
        """
        if reference_features.shape != reconstructed_features.shape:
            raise ValueError(
                "reference_features 与 reconstructed_features 形状必须一致，"
                f"实际为 {tuple(reference_features.shape)} 和 "
                f"{tuple(reconstructed_features.shape)}"
            )

        batch, channels = reference_features.shape[:2]
        if signal_fraction.shape[0] != batch:
            raise ValueError(
                f"signal_fraction 批次为 {signal_fraction.shape[0]}，"
                f"特征批次为 {batch}"
            )

        # 真实正常特征不需要梯度；detach 避免意外反传到冻结 backbone。
        reference_correlation = self._channel_correlation(
            reference_features.detach()
        )
        # 重建特征保留梯度，使结构误差能够更新 DiT。
        reconstructed_correlation = self._channel_correlation(
            reconstructed_features
        )
        correlation_error = reconstructed_correlation - reference_correlation
        squared_error = correlation_error.square()

        # 对角线恒为 1，不提供通道间关系信息，只取非对角元素。
        all_error = squared_error.sum(dim=(1, 2))
        diagonal_error = squared_error.diagonal(dim1=1, dim2=2).sum(dim=1)
        pair_count = channels * (channels - 1)
        # 对全部非对角通道对取平均。
        geometry_loss = (all_error - diagonal_error) / pair_count

        # 把 alpha_bar_t 整理成每个样本一个标量。
        signal_fraction = signal_fraction.reshape(batch, -1)[:, 0]
        signal_fraction = signal_fraction.float().clamp(0.0, 1.0)
        # 返回 lambda * alpha_bar_t * L_geo；保持 (B,) 以兼容原扩散损失。
        return self.loss_weight * signal_fraction * geometry_loss

    def extra_repr(self) -> str:
        """在打印模块时显示可调超参数。"""
        return f"loss_weight={self.loss_weight}, eps={self.eps}"
