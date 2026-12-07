"""创新模块公共接口：统一管理 CCG、SCCS 与 CTA。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .innovation_01_channel_cooperative_geometry_loss import ChannelCooperativeGeometryLoss
from .innovation_02_shapley_calibrated_cooperative_channel_scoring import (
    ShapleyCalibratedCooperativeChannelScorer,
)
from .innovation_03_coherent_tail_aggregation import (
    CTAComponents,
    CoherentTailAggregator,
)


# 用户可以使用完整名称或缩写；内部统一转换成稳定的规范名称。
_ALIASES = {
    "shapley": "shapley",
    "sccs": "shapley",
    "cta": "cta",
}

# 固定顺序保证日志、实验目录名和消融记录不会因集合顺序而变化。
_ORDERED_NAMES = ("shapley", "cta")


def parse_innovations(
    spec: str | bool | Iterable[str] | None,
) -> frozenset[str]:
    """解析 ``all``、``none`` 或逗号分隔的创新模块名称。"""
    # None 和 False 都表示关闭全部创新。
    if spec is None or spec is False:
        return frozenset()
    # True 表示开启当前已经实现的全部创新。
    if spec is True:
        return frozenset(_ORDERED_NAMES)

    # 字符串支持 ``shapley,cta`` 这种写法。
    if isinstance(spec, str):
        normalized = spec.strip().lower()
        # 这些名称都明确表示运行原始基线。
        if normalized in {"", "none", "off", "baseline"}:
            return frozenset()
        # all 和 on 表示开启全部已实现模块。
        if normalized in {"all", "on"}:
            return frozenset(_ORDERED_NAMES)
        # 其余字符串按逗号拆分。
        raw_names = normalized.split(",")
    else:
        # 也允许直接传入名称列表、集合或元组。
        raw_names = spec

    # enabled 保存已经识别出的规范名称。
    enabled = set()
    # unknown 保存无法识别的名称，最后统一给出清晰错误。
    unknown = []
    for raw_name in raw_names:
        # 去掉空格并统一成小写。
        name = str(raw_name).strip().lower()
        # 忽略连续逗号产生的空名称。
        if not name:
            continue
        # 使用别名字典转换成规范名称。
        canonical = _ALIASES.get(name)
        if canonical is None:
            # 未识别的名称暂存起来。
            unknown.append(name)
        else:
            # 集合自动去重，例如 ``cta,cta`` 只开启一次。
            enabled.add(canonical)
    # 存在未知名称时不静默忽略，避免用户以为创新已经开启。
    if unknown:
        raise ValueError(
            f"未知创新模块: {', '.join(unknown)}。"
            "可使用 shapley、cta、all 或 none。"
        )
    # frozenset 防止设置对象创建后被意外修改。
    return frozenset(enabled)


@dataclass(frozen=True)
class InnovationSettings:
    """集中保存创新开关和可消融超参数。"""

    # 创新点 02：是否启用 SCCS 通道评分。
    sccs_scoring: bool = False
    # 创新点 03：是否启用 CTA 图像级聚合。
    cta_aggregation: bool = False

    # SCCS 的协方差收缩系数。
    shapley_covariance_shrinkage: float = 0.1
    # SCCS 的协方差对角稳定项。
    shapley_eps: float = 1e-5
    # SCCS 是否只汇总正 Shapley 贡献。
    shapley_positive_only: bool = True

    # CTA 选取最高异常位置的比例。
    cta_tail_ratio: float = 0.05
    # CTA 的空间一致性奖励系数 lambda。
    cta_coherence_weight: float = 1.0
    # 当前仓库另有 NLL 全局项，因此默认不在 CTA 中重复加入全局均值。
    cta_global_weight: float = 0.0
    # CTA 使用 4 邻域或 8 邻域。
    cta_connectivity: int = 8

    def __post_init__(self) -> None:
        """在设置对象创建时立即验证所有超参数。"""
        if not 0.0 <= self.shapley_covariance_shrinkage <= 1.0:
            raise ValueError("shapley_covariance_shrinkage 必须位于 [0, 1]")
        if self.shapley_eps <= 0.0:
            raise ValueError("shapley_eps 必须大于 0")
        if not 0.0 < self.cta_tail_ratio < 1.0:
            raise ValueError("cta_tail_ratio 必须位于 (0, 1)")
        if self.cta_coherence_weight < 0.0:
            raise ValueError("cta_coherence_weight 不能小于 0")
        if self.cta_global_weight < 0.0:
            raise ValueError("cta_global_weight 不能小于 0")
        if self.cta_connectivity not in {4, 8}:
            raise ValueError("cta_connectivity 只能取 4 或 8")

    @classmethod
    def from_spec(
        cls,
        spec: str | bool | Iterable[str] | None,
        *,
        shapley_covariance_shrinkage: float = 0.1,
        shapley_eps: float = 1e-5,
        shapley_positive_only: bool = True,
        cta_tail_ratio: float = 0.05,
        cta_coherence_weight: float = 1.0,
        cta_global_weight: float = 0.0,
        cta_connectivity: int = 8,
    ) -> "InnovationSettings":
        """根据名称字符串创建已经验证的开关设置。"""
        # 先把用户输入转换成规范名称集合。
        enabled = parse_innovations(spec)
        # 再把集合映射成两个互相独立的布尔开关。
        return cls(
            sccs_scoring="shapley" in enabled,
            cta_aggregation="cta" in enabled,
            shapley_covariance_shrinkage=shapley_covariance_shrinkage,
            shapley_eps=shapley_eps,
            shapley_positive_only=shapley_positive_only,
            cta_tail_ratio=cta_tail_ratio,
            cta_coherence_weight=cta_coherence_weight,
            cta_global_weight=cta_global_weight,
            cta_connectivity=cta_connectivity,
        )

    @property
    def enabled_names(self) -> tuple[str, ...]:
        """按固定顺序返回当前开启的创新名称。"""
        flags = {
            "shapley": self.sccs_scoring,
            "cta": self.cta_aggregation,
        }
        return tuple(name for name in _ORDERED_NAMES if flags[name])

    @property
    def spec(self) -> str:
        """返回适合写入日志和目录名的规范开关字符串。"""
        return ",".join(self.enabled_names) or "none"


def score_latent_map(latents, settings, *, shapley_scorer=None):
    """开启 SCCS 时使用 Shapley 评分，否则保持原始逐位置 L2。"""
    if settings.sccs_scoring:
        if shapley_scorer is None:
            raise ValueError("已开启 Shapley，但没有提供正常参考评分器")
        return shapley_scorer.score(latents)
    if latents.ndim != 4:
        raise ValueError(
            f"基线 L2 期望 (B,C,H,W)，实际得到 {tuple(latents.shape)}"
        )
    return latents.float().square().sum(dim=1).sqrt()


def create_cta_aggregator(
    settings: InnovationSettings,
    *,
    expected_size: tuple[int, int] | None = (16, 16),
) -> CoherentTailAggregator:
    """根据统一设置创建 CTA 聚合器，避免调用处重复填写参数。"""
    return CoherentTailAggregator(
        tail_ratio=settings.cta_tail_ratio,
        coherence_weight=settings.cta_coherence_weight,
        global_weight=settings.cta_global_weight,
        connectivity=settings.cta_connectivity,
        expected_size=expected_size,
    )


def aggregate_spatial_score(
    anomaly_map,
    settings: InnovationSettings,
    *,
    cta_aggregator: CoherentTailAggregator | None = None,
):
    """开启 CTA 时使用新聚合，否则保持当前仓库的 ``max-min``。"""
    if settings.cta_aggregation:
        if cta_aggregator is None:
            raise ValueError("已开启 CTA，但没有提供 CTA 聚合器")
        return cta_aggregator.score(anomaly_map)
    if anomaly_map.ndim != 3:
        raise ValueError(
            f"基线聚合期望 (B,H,W)，实际得到 {tuple(anomaly_map.shape)}"
        )
    flat_map = anomaly_map.reshape(anomaly_map.shape[0], -1)
    return flat_map.max(dim=1).values - flat_map.min(dim=1).values


__all__ = [
    "InnovationSettings",
    "CTAComponents",
    "CoherentTailAggregator",
    "ChannelCooperativeGeometryLoss",
    "ShapleyCalibratedCooperativeChannelScorer",
    "aggregate_spatial_score",
    "create_cta_aggregator",
    "parse_innovations",
    "score_latent_map",
]
