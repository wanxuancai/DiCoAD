"""创新点 02：Shapley 校准协作通道评分（SCCS）。

这个文件只负责 C 层的通道评分创新，不负责 DDIM 反演或图像级聚合。

基线做法是在每个空间位置对全部通道直接计算等权 L2：

    A(i, j) = sqrt(sum_c z[c, i, j]^2)

SCCS 先使用正常训练特征估计均值 ``mu`` 和协方差 ``Sigma``，再把通道
之间的相关性写入精度矩阵 ``P = Sigma^{-1}``。对于中心化特征
``x = z - mu``，定义通道联盟 S 的价值为：

    v(S) = x_S^T P_SS x_S

这个二次合作博弈的通道 c 精确 Shapley 值具有闭式解：

    phi_c = x_c * (P x)_c

因此不需要枚举 ``2^272`` 个通道组合，也不需要蒙特卡洛近似。默认只汇总
正 Shapley 贡献，避免负贡献抵消已经出现的强异常证据。
"""

# 让类型注解在运行时延迟解析，避免前向引用造成兼容问题。
from __future__ import annotations

# PyTorch 用于张量计算、协方差估计和线性代数运算。
import torch
# Tensor 提供类型标注，nn.Module 让统计量能随模型一起切换设备和保存。
from torch import Tensor, nn


def _as_trajectory(latents: Tensor) -> Tensor:
    """把终点特征或多时刻特征统一整理成 ``(B,T,C,H,W)``。"""
    # 普通 DiCoAD 只返回终点 z_T，形状是 (B,C,H,W)。
    if latents.ndim == 4:
        # 在第 1 维补一个长度为 1 的时间维，得到 (B,1,C,H,W)。
        return latents.unsqueeze(1)
    # 如果输入已经包含时间维，则保持原状。
    if latents.ndim == 5:
        return latents
    # 其他维数无法确定批次、时间、通道和空间维分别在哪里，因此直接报错。
    raise ValueError(
        "期望输入形状为 (B,C,H,W) 或 (B,T,C,H,W)，"
        f"实际得到 {tuple(latents.shape)}"
    )


class ShapleyCalibratedCooperativeChannelScorer(nn.Module):
    """根据精确通道 Shapley 贡献生成异常热力图。

    参数说明：
        reference_latents:
            只包含正常训练样本的 latent。可以是终点 ``(N,C,H,W)``，也可以
            是多时刻轨迹 ``(N,T,C,H,W)``。传入后会立即拟合正常统计量。
        covariance_shrinkage:
            协方差收缩系数 alpha，范围为 [0,1]。alpha 越大，协方差越接近
            对角稳定矩阵；alpha 越小，保留的通道相关性越多。
        eps:
            加到协方差对角线上的小正数，防止矩阵奇异或数值不稳定。
        positive_only:
            True 时只汇总正 Shapley 贡献；False 时汇总全部贡献，此时结果
            等价于完整的马氏距离能量，可作为消融对照。
    """

    def __init__(
        self,
        reference_latents: Tensor | None = None,
        *,
        covariance_shrinkage: float = 0.1,
        eps: float = 1e-5,
        positive_only: bool = True,
    ) -> None:
        # 初始化 nn.Module，后续 register_buffer 才能正常工作。
        super().__init__()

        # 收缩系数必须位于闭区间 [0,1]。
        if not 0.0 <= covariance_shrinkage <= 1.0:
            raise ValueError("covariance_shrinkage 必须位于 [0, 1]")
        # eps 必须为正，否则无法保证协方差矩阵可逆。
        if eps <= 0.0:
            raise ValueError("eps 必须大于 0")

        # 保存协方差收缩超参数，float() 用于统一外部数值类型。
        self.covariance_shrinkage = float(covariance_shrinkage)
        # 保存数值稳定项。
        self.eps = float(eps)
        # 保存是否只使用正贡献的开关。
        self.positive_only = bool(positive_only)

        # 正常均值形状最终为 (T,C)，初始化为空表示尚未拟合。
        self.register_buffer("normal_mean", torch.empty(0))
        # 正常协方差形状最终为 (T,C,C)，保留它便于检查和可视化。
        self.register_buffer("normal_covariance", torch.empty(0))
        # 精度矩阵 P=Sigma^{-1} 形状为 (T,C,C)，实际评分使用这个矩阵。
        self.register_buffer("normal_precision", torch.empty(0))

        # 如果构造对象时已经给出正常参考特征，就立即完成统计量拟合。
        if reference_latents is not None:
            self.fit(reference_latents)

    @property
    def is_fitted(self) -> bool:
        """返回当前对象是否已经拟合过正常参考统计量。"""
        # normal_mean 非空就说明 fit() 已经成功执行。
        return self.normal_mean.numel() > 0

    @torch.no_grad()
    def fit(self, reference_latents: Tensor) -> "ShapleyCalibratedCooperativeChannelScorer":
        """从正常 latent 中估计每个时刻的均值、协方差和精度矩阵。"""
        # 统一成 (N,T,C,H,W)，并切断梯度，因为统计量不参与网络训练。
        trajectory = _as_trajectory(reference_latents).detach()
        # 协方差只对浮点特征有定义，整数输入通常意味着上游传错数据。
        if not trajectory.is_floating_point():
            raise TypeError("reference_latents 必须是浮点张量")

        # 读取五个维度，便于后续逐时刻估计通道统计量。
        batch, timesteps, channels, height, width = trajectory.shape
        # 每个样本的每个空间位置都视为一条正常通道观测。
        observation_count = batch * height * width
        # 样本协方差分母是 n-1，因此至少需要两条观测。
        if observation_count < 2:
            raise ValueError("至少需要两条正常 latent 观测才能估计协方差")

        # 分别收集每个时刻的均值。
        means = []
        # 分别收集每个时刻的正则化协方差。
        covariances = []
        # 分别收集每个时刻的精度矩阵。
        precisions = []
        # 在线性代数阶段使用 CPU float64，提高 272x272 矩阵求逆的稳定性。
        identity = torch.eye(channels, dtype=torch.float64, device="cpu")

        # 不同时刻的 latent 分布可能不同，因此逐时刻分别估计。
        for timestep in range(timesteps):
            # 取出当前时刻，原形状为 (N,C,H,W)。
            samples = (
                trajectory[:, timestep]
                # 把通道移到最后，得到 (N,H,W,C)。
                .permute(0, 2, 3, 1)
                # 合并样本和空间维，得到 (N*H*W,C)。
                .reshape(observation_count, channels)
                # 在 CPU 上用 float64 计算均值和协方差。
                .to(device="cpu", dtype=torch.float64)
            )
            # mu 是当前时刻每条通道在正常数据上的平均值，形状为 (C,)。
            mean = samples.mean(dim=0)
            # x=z-mu，把正常分布中心移动到原点。
            centered = samples - mean
            # 使用无偏样本协方差 Sigma=X^T X/(n-1)，形状为 (C,C)。
            covariance = centered.T.mm(centered) / (observation_count - 1)

            # 用平均通道方差作为收缩目标的统一尺度。
            scale = covariance.diagonal().mean().clamp_min(self.eps)
            # Sigma_reg=(1-alpha)Sigma+alpha*scale*I+eps*I。
            covariance = (
                (1.0 - self.covariance_shrinkage) * covariance
                + self.covariance_shrinkage * scale * identity
                + self.eps * identity
            )

            try:
                # 首选 Cholesky 分解求逆；对正定矩阵速度快且数值稳定。
                cholesky = torch.linalg.cholesky(covariance)
                # 由 Cholesky 因子计算 P=Sigma_reg^{-1}。
                precision = torch.cholesky_inverse(cholesky)
            except RuntimeError:
                # 极端情况下 Cholesky 失败，则退回对称矩阵特征分解。
                eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
                # 把过小特征值截断到 eps，避免取倒数后无限放大。
                inverse_eigenvalues = eigenvalues.clamp_min(self.eps).reciprocal()
                # 按 P=V diag(1/lambda) V^T 重建精度矩阵。
                precision = (
                    eigenvectors * inverse_eigenvalues.unsqueeze(0)
                ).mm(eigenvectors.T)

            # 保存当前时刻的正常均值。
            means.append(mean)
            # 保存当前时刻的正则化协方差。
            covariances.append(covariance)
            # 消除浮点误差导致的轻微不对称，确保 P=P^T。
            precisions.append((precision + precision.T) * 0.5)

        # 统计完成后把结果移回参考 latent 所在设备，避免评分时频繁搬运。
        target_device = trajectory.device
        # 堆叠后均值形状为 (T,C)，转为 float32 以降低推理开销。
        self.normal_mean = torch.stack(means).float().to(target_device)
        # 堆叠后协方差形状为 (T,C,C)。
        self.normal_covariance = torch.stack(covariances).float().to(target_device)
        # 堆叠后精度矩阵形状为 (T,C,C)。
        self.normal_precision = torch.stack(precisions).float().to(target_device)
        # 返回自身，允许 scorer.fit(reference).score(test) 这种链式写法。
        return self

    def _prepare(self, latents: Tensor) -> Tensor:
        """检查测试 latent 的时间数、通道数和设备，并统一数据类型。"""
        # 未拟合时没有正常基准，Shapley 分数没有定义。
        if not self.is_fitted:
            raise RuntimeError("评分前必须先用正常 reference_latents 调用 fit()")

        # 统一成 (B,T,C,H,W)。
        trajectory = _as_trajectory(latents)
        # 测试轨迹的时刻数必须和正常参考轨迹一致。
        if trajectory.shape[1] != self.normal_mean.shape[0]:
            raise ValueError(
                f"正常参考包含 {self.normal_mean.shape[0]} 个时刻，"
                f"测试输入包含 {trajectory.shape[1]} 个时刻"
            )
        # 测试通道数必须和正常统计量的通道数一致。
        if trajectory.shape[2] != self.normal_mean.shape[1]:
            raise ValueError(
                f"正常参考包含 {self.normal_mean.shape[1]} 条通道，"
                f"测试输入包含 {trajectory.shape[2]} 条通道"
            )
        # latent 和统计量必须在同一设备上，否则 einsum 无法执行。
        if trajectory.device != self.normal_mean.device:
            raise ValueError(
                "评分器统计量与测试 latent 不在同一设备；请先调用 "
                "scorer.to(latents.device)"
            )
        # 使用正常统计量的 dtype 进行评分，通常为 float32。
        return trajectory.to(dtype=self.normal_mean.dtype)

    def channel_contributions(self, latents: Tensor) -> Tensor:
        """返回每条通道的精确 Shapley 值，形状为 ``(B,T,C,H,W)``。"""
        # 完成形状、通道、时刻和设备检查。
        trajectory = self._prepare(latents)
        # x=z-mu；均值通过 None 扩展到批次和空间维。
        centered = trajectory - self.normal_mean[None, :, :, None, None]
        # 计算 P x，输出仍为 (B,T,C,H,W)，其中包含通道间协作信息。
        cooperative_context = torch.einsum(
            "tcd,btdhw->btchw", self.normal_precision, centered
        )
        # 闭式 Shapley 公式 phi_c=x_c*(P x)_c。
        return centered * cooperative_context

    def score(self, latents: Tensor) -> Tensor:
        """把通道贡献聚合成 ``(B,H,W)`` 的 SCCS 异常热力图。"""
        # 先得到每条通道、每个时刻、每个空间位置的 Shapley 贡献。
        contributions = self.channel_contributions(latents)
        # 默认只保留增加异常证据的正贡献。
        if self.positive_only:
            # 在通道维 C 上求和，得到每个时刻的正 Shapley 能量。
            energy = contributions.clamp_min(0.0).sum(dim=2)
        else:
            # 完整求和满足 Shapley 效率公理，等于 x^T P x。
            energy = contributions.sum(dim=2).clamp_min(0.0)
        # 开平方让量纲回到距离，再对时间维取平均，输出 (B,H,W)。
        return energy.sqrt().mean(dim=1)

    def channel_weights(self, latents: Tensor) -> Tensor:
        """返回当前输入上的全局正贡献权重，形状为 ``(C,)``。"""
        # 负贡献不作为“重要异常通道”统计，因此先截断为 0。
        contributions = self.channel_contributions(latents).clamp_min(0.0)
        # 对批次、时间和空间维求平均，只保留通道维 C。
        weights = contributions.mean(dim=(0, 1, 3, 4))
        # 计算全部通道正贡献总量，用于归一化。
        total = weights.sum()
        # 如果所有贡献都为 0，则返回均匀权重，避免除以 0。
        if total <= self.eps:
            return torch.full_like(weights, 1.0 / weights.numel())
        # 正常情况下归一化，使所有通道权重之和等于 1。
        return weights / total

    def extra_repr(self) -> str:
        """在 print(scorer) 时显示关键超参数和拟合状态。"""
        # 保留英文参数名，便于与构造函数参数直接对应。
        return (
            f"covariance_shrinkage={self.covariance_shrinkage}, "
            f"eps={self.eps}, positive_only={self.positive_only}, "
            f"fitted={self.is_fitted}"
        )
