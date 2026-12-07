"""创新点 03：连贯尾部聚合（Coherent Tail Aggregation, CTA）。

这个文件只负责 D 层：把一张原生 ``16x16`` 异常热力图压缩成一个图像级
异常分数。它不改变热力图本身，也不负责把热力图插值到 ``256x256``。

当前代码使用 ``max(A)-min(A)``。这种极差只依赖两个位置，单个异常噪点就
可能控制整张图的分数。基线方法中的 ``sum(A)`` 还会随空间分辨率变化：同一张
``16x16`` 图插值到 ``256x256`` 后没有增加新证据，但求和会显著变大。

CTA 使用下面的分数：

    S = gamma * mu_global + delta_tail * (1 + lambda * C_tail)

其中：

    mu_global = 所有原生位置的平均异常值
    mu_tail   = Top-K% 高异常位置的平均值
    mu_bg     = 其余背景位置的平均值
    delta_tail = max(mu_tail - mu_bg, 0)
    C_raw     = Top-K 位置之间的原始空间相邻比例
    p0        = (K-1)/(H*W-1)，随机选择 K 个位置时的期望相邻比例
    C_tail    = max((C_raw-p0)/(1-p0), 0)，范围为 [0,1]

这个设计分别保留了全局异常能量、局部异常对比度和异常区域连续性，同时让
    所有加法项保持相同量纲。空间一致性只放大局部对比度，不放大全局均值，因此
    均匀热力图中的 Top-K 并列选择不会产生虚假的空间奖励。当前仓库最终分数还会
    单独加入 NLL 全局能量，所以 ``global_weight`` 默认设为 0，避免重复计数；若
    CTA 独立替换完整的 ``max-min+sum``，可把它设为 1。
"""

# 让类型注解延迟解析，便于使用现代联合类型写法。
from __future__ import annotations

# ceil() 用于把 Top-K 比例转换成至少一个整数位置。
import math
# dataclass 用于把每个可解释分量一起返回，方便调试和消融实验。
from dataclasses import dataclass

# PyTorch 提供张量、模块和二维卷积操作。
import torch
# Tensor 用于类型标注，nn.Module 让邻接卷积核可跟随设备移动。
from torch import Tensor, nn
# conv2d 用于统计 Top-K 掩码中每个位置的相邻 Top-K 数量。
from torch.nn import functional as F


@dataclass(frozen=True)
class CTAComponents:
    """保存 CTA 分数及其可解释组成部分。

    所有 Tensor 字段形状均为 ``(B,)``，分别对应一个批次中的每张图。
    ``tail_count`` 是每张图固定选取的 Top-K 位置数量。
    """

    # 最终图像级异常分数。
    score: Tensor
    # 全部空间位置的平均异常值 mu_global。
    global_mean: Tensor
    # Top-K 高异常位置的平均值 mu_tail。
    tail_mean: Tensor
    # 非 Top-K 背景位置的平均值 mu_bg。
    background_mean: Tensor
    # 稳健局部对比度 max(mu_tail-mu_bg, 0)。
    tail_contrast: Tensor
    # 未做随机机会校正的原始空间相邻比例 C_raw。
    raw_coherence: Tensor
    # 经过随机机会校正的空间一致性 C_tail，范围为 [0,1]。
    coherence: Tensor
    # 根据 tail_ratio 实际选取的位置数量 K。
    tail_count: int


class CoherentTailAggregator(nn.Module):
    """把原生异常热力图聚合成空间一致的尾部风险分数。

    参数说明：
        tail_ratio:
            进入异常尾部的位置比例。默认 0.05，表示在 ``16x16`` 的 256 个
            位置中选取 ``ceil(256*0.05)=13`` 个最高值。
        coherence_weight:
            空间一致性系数 lambda。0 表示退化为不使用空间关系的稳健尾部
            对比；数值越大，连续异常区域相对孤立高点获得的奖励越明显。
        global_weight:
            全局均值系数 gamma。当前仓库已有 NLL 全局能量，因此默认 0；若
            CTA 独立替换完整聚合公式，可设为 1 以保留均匀退化证据。
        connectivity:
            网格邻接方式。4 表示上下左右；8 还包含四个对角方向。默认 8，
            这样斜线、裂纹等对角连续缺陷不会被错误视为互不相邻。
        expected_size:
            期望输入空间尺寸。项目默认是 ``(16,16)``，用于阻止误把插值后的
            ``256x256`` 热力图送进聚合模块。传入 None 可关闭尺寸检查。
        eps:
            数值稳定项，用于避免邻接比例分母出现 0。
    """

    def __init__(
        self,
        *,
        tail_ratio: float = 0.05,
        coherence_weight: float = 1.0,
        global_weight: float = 0.0,
        connectivity: int = 8,
        expected_size: tuple[int, int] | None = (16, 16),
        eps: float = 1e-8,
    ) -> None:
        # 初始化 nn.Module，后续才能注册邻接卷积核。
        super().__init__()

        # tail_ratio 不能为 0，否则没有尾部位置；也不能为 1，否则没有背景。
        if not 0.0 < tail_ratio < 1.0:
            raise ValueError("tail_ratio 必须位于开区间 (0, 1)")
        # 空间一致性只能提供非负奖励，负权重会违背模块定义。
        if coherence_weight < 0.0:
            raise ValueError("coherence_weight 不能小于 0")
        # 全局异常能量同样只允许非负权重。
        if global_weight < 0.0:
            raise ValueError("global_weight 不能小于 0")
        # 当前实现明确支持四邻域和八邻域两种网格图。
        if connectivity not in {4, 8}:
            raise ValueError("connectivity 只能取 4 或 8")
        # eps 必须为正，才能在极小网格上稳定计算比例。
        if eps <= 0.0:
            raise ValueError("eps 必须大于 0")

        # 如果启用尺寸检查，则高和宽都必须是正整数。
        if expected_size is not None:
            if len(expected_size) != 2 or min(expected_size) < 1:
                raise ValueError("expected_size 必须是两个正整数，或设为 None")
            # 转成普通 int 元组，避免 numpy 整数等外部类型进入状态。
            expected_size = (int(expected_size[0]), int(expected_size[1]))

        # 保存 Top-K 尾部比例。
        self.tail_ratio = float(tail_ratio)
        # 保存空间一致性奖励系数 lambda。
        self.coherence_weight = float(coherence_weight)
        # 保存全局均值系数 gamma。
        self.global_weight = float(global_weight)
        # 保存邻接方式，便于实验记录和 extra_repr 展示。
        self.connectivity = int(connectivity)
        # 保存期望的原生热力图尺寸。
        self.expected_size = expected_size
        # 保存数值稳定项。
        self.eps = float(eps)

        # 四邻域卷积核只连接上、下、左、右，不包含中心位置。
        if self.connectivity == 4:
            neighbor_kernel = torch.tensor(
                [[0.0, 1.0, 0.0],
                 [1.0, 0.0, 1.0],
                 [0.0, 1.0, 0.0]]
            )
        else:
            # 八邻域先创建全 1 的 3x3 核。
            neighbor_kernel = torch.ones(3, 3)
            # 中心位置不能和自己构成邻接边，因此把中心权重设为 0。
            neighbor_kernel[1, 1] = 0.0

        # conv2d 的卷积核形状必须是 (out_channels,in_channels,3,3)。
        neighbor_kernel = neighbor_kernel.reshape(1, 1, 3, 3)
        # 卷积核不是可训练参数，也不必写入 checkpoint，因此 persistent=False。
        self.register_buffer(
            "_neighbor_kernel", neighbor_kernel, persistent=False
        )

    def _prepare_map(self, anomaly_map: Tensor) -> Tensor:
        """把输入整理成 ``(B,H,W)``，并检查尺寸、有限性和非负性。"""
        # 单张二维热力图 (H,W) 自动补成批次 (1,H,W)。
        if anomaly_map.ndim == 2:
            anomaly_map = anomaly_map.unsqueeze(0)
        # 三维输入已经是标准的 (B,H,W)。
        elif anomaly_map.ndim == 3:
            pass
        # 某些调用方会保留单通道维，形状为 (B,1,H,W)。
        elif anomaly_map.ndim == 4:
            # CTA 只接受一张标量热力图，不能直接聚合多通道特征。
            if anomaly_map.shape[1] != 1:
                raise ValueError(
                    "四维 anomaly_map 的通道数必须为 1，"
                    f"实际得到 {anomaly_map.shape[1]}"
                )
            # 删除长度为 1 的通道维，得到 (B,H,W)。
            anomaly_map = anomaly_map[:, 0]
        else:
            # 其他维数无法明确解释为空间热力图。
            raise ValueError(
                "anomaly_map 必须是 (H,W)、(B,H,W) 或 (B,1,H,W)，"
                f"实际得到 {tuple(anomaly_map.shape)}"
            )

        # 默认严格要求原生 16x16，避免在插值后的伪高分辨率上重复计数。
        if (
            self.expected_size is not None
            and tuple(anomaly_map.shape[-2:]) != self.expected_size
        ):
            raise ValueError(
                "CTA 必须在插值前的原生热力图上计算；"
                f"期望空间尺寸 {self.expected_size}，"
                f"实际得到 {tuple(anomaly_map.shape[-2:])}"
            )

        # 统一使用 float32，避免 bfloat16 下 Top-K 和卷积累计精度不足。
        anomaly_map = anomaly_map.float()
        # NaN 或无穷值会让排序和均值失去意义，因此立即拒绝。
        if not torch.isfinite(anomaly_map).all():
            raise ValueError("anomaly_map 中不能包含 NaN 或无穷值")
        # L2/SCCS 热力图理论上非负；明显负值说明上游评分定义不匹配。
        if torch.any(anomaly_map < -self.eps):
            raise ValueError("CTA 要求 anomaly_map 为非负异常分数")
        # 把浮点误差产生的极小负值截断为 0。
        return anomaly_map.clamp_min(0.0)

    def analyze(self, anomaly_map: Tensor) -> CTAComponents:
        """计算最终分数，并返回全局、尾部、背景和空间一致性分量。"""
        # 输入整理后形状固定为 (B,H,W)。
        anomaly_map = self._prepare_map(anomaly_map)
        # 读取批次和空间尺寸。
        batch, height, width = anomaly_map.shape
        # 把空间网格拉平成 N=H*W 个位置，形状为 (B,N)。
        flat_map = anomaly_map.reshape(batch, -1)
        # 记录每张图的位置总数。
        position_count = flat_map.shape[1]
        # 至少需要一个尾部位置和一个背景位置，因此 N 必须大于 1。
        if position_count < 2:
            raise ValueError("CTA 至少需要两个空间位置")

        # K=ceil(r*N)，确保很小的比例仍至少选择一个位置。
        tail_count = math.ceil(self.tail_ratio * position_count)
        # 同时保证至少留下一个非 Top-K 背景位置。
        tail_count = min(position_count - 1, max(1, tail_count))

        # 取得每张图最大的 K 个异常值及其扁平索引。
        tail_values, tail_indices = flat_map.topk(
            tail_count, dim=1, largest=True, sorted=False
        )
        # Top-K 值求和，用于同时计算尾部均值和背景均值。
        tail_sum = tail_values.sum(dim=1)
        # mu_tail 是高异常尾部的稳健平均强度。
        tail_mean = tail_sum / tail_count
        # mu_global 使用平均而不是求和，因此不会随插值分辨率成倍放大。
        global_mean = flat_map.mean(dim=1)
        # 背景总和等于全图总和减去 Top-K 总和。
        background_sum = flat_map.sum(dim=1) - tail_sum
        # mu_bg 是剩余 N-K 个背景位置的平均异常值。
        background_mean = background_sum / (position_count - tail_count)
        # delta_tail 只保留“尾部高于背景”的正对比度。
        tail_contrast = (tail_mean - background_mean).clamp_min(0.0)

        # 创建与 flat_map 同形状的 0/1 Top-K 掩码。
        tail_mask = torch.zeros_like(flat_map)
        # 把每个 Top-K 索引对应的位置写成 1。
        tail_mask.scatter_(1, tail_indices, 1.0)
        # 恢复二维网格并补单通道维，得到 (B,1,H,W)。
        tail_mask = tail_mask.reshape(batch, 1, height, width)

        # 确保卷积核和当前热力图位于同一设备并使用相同 dtype。
        neighbor_kernel = self._neighbor_kernel.to(
            device=tail_mask.device, dtype=tail_mask.dtype
        )
        # 统计每个位置周围有多少个相邻位置也属于 Top-K。
        selected_neighbor_count = F.conv2d(
            tail_mask, neighbor_kernel, padding=1
        )
        # 计算每个网格位置理论上拥有的有效邻居数；边界位置会自动少一些。
        available_neighbor_count = F.conv2d(
            torch.ones_like(tail_mask), neighbor_kernel, padding=1
        )
        # 分子统计从 Top-K 位置出发、终点仍为 Top-K 的有向邻接边数量。
        coherent_edges = (
            tail_mask * selected_neighbor_count
        ).sum(dim=(1, 2, 3))
        # 分母统计所有从 Top-K 位置出发的可用有向邻接边数量。
        available_edges = (
            tail_mask * available_neighbor_count
        ).sum(dim=(1, 2, 3))
        # C_raw 是内部邻接边比例，理论范围为 [0,1]。
        raw_coherence = coherent_edges / available_edges.clamp_min(self.eps)
        # 随机选择 K 个位置时，任意邻居也被选中的概率是 (K-1)/(N-1)。
        random_coherence = (tail_count - 1) / (position_count - 1)
        # 扣除随机机会基线，再除以剩余可提升空间，把结果重新归一化到 [0,1]。
        coherence = (
            (raw_coherence - random_coherence)
            / max(1.0 - random_coherence, self.eps)
        )
        # 随机或更分散的布局记为 0，连续布局保留正的一致性奖励。
        coherence = coherence.clamp(0.0, 1.0)

        # 全局均值描述大面积或整体退化，不受 Top-K 空间形状影响。
        global_evidence = self.global_weight * global_mean
        # 局部尾部对比度由空间一致性因子放大；孤立点不会获得明显奖励。
        local_evidence = tail_contrast * (
            1.0 + self.coherence_weight * coherence
        )
        # 两类同量纲证据相加，得到最终图像级异常分数。
        score = global_evidence + local_evidence

        # 返回每个分量，方便后续画消融表或检查某张图为什么得分高。
        return CTAComponents(
            score=score,
            global_mean=global_mean,
            tail_mean=tail_mean,
            background_mean=background_mean,
            tail_contrast=tail_contrast,
            raw_coherence=raw_coherence,
            coherence=coherence,
            tail_count=tail_count,
        )

    def score(self, anomaly_map: Tensor) -> Tensor:
        """返回形状为 ``(B,)`` 的 CTA 图像级异常分数。"""
        # analyze() 已完成全部计算，这里只取最终 score 字段。
        return self.analyze(anomaly_map).score

    def forward(self, anomaly_map: Tensor) -> Tensor:
        """支持像普通 ``nn.Module`` 一样通过 ``aggregator(A)`` 调用。"""
        # forward 与 score 保持完全相同的结果。
        return self.score(anomaly_map)

    def extra_repr(self) -> str:
        """在 print(aggregator) 时展示全部关键超参数。"""
        # 参数名保持与构造函数一致，方便直接复制到实验配置中。
        return (
            f"tail_ratio={self.tail_ratio}, "
            f"coherence_weight={self.coherence_weight}, "
            f"global_weight={self.global_weight}, "
            f"connectivity={self.connectivity}, "
            f"expected_size={self.expected_size}"
        )
