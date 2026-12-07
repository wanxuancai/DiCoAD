"""
┌─────────────────────────────────────────────────────────────────────┐
│         Backbone 特征提取器 — 图像 → 多尺度特征图                     │
├─────────────────────────────────────────────────────────────────────┤
│ 这是 DiCoAD 数据流的第一个环节: 原始 RGB 图像 → 融合多尺度特征。        │
│                                                                     │
│ 数据流 (以 EfficientNet-b4 为例):                                    │
│                                                                     │
│   I (3, 256, 256)                                                   │
│     │                                                               │
│     ▼ EfficientNet-B4 (ImageNet 预训练, 冻结参数)                     │
│   4 层特征图, 不同分辨率/通道数:                                     │
│     layer[1]  (48,  128,128)  stride=2   边缘/纹理细节              │
│     layer[5]  (56,   64,64)   stride=4   局部形状                   │
│     layer[9]  (160,  32,32)   stride=8   中级语义                   │
│     layer[21] (448,  16,16)   stride=16  全局语义                   │
│     │                                                               │
│     ▼ 各层 bilinear 插值到相同分辨率 (16×16)                          │
│     │                                                               │
│     ▼ 通道拼接 (concatenation)                                       │
│   F (272, 16, 16)                                                   │
│   (272 = 48 + 56 + 160 + 448)                                      │
│     │                                                               │
│     ▼ 送入扩散模型 DiT                                               │
│                                                                     │
│ 为什么用多尺度融合?                                                   │
│   - 浅层 (stride 小): 高分辨率 + 少通道 → 纹理/边缘等局部信息          │
│   - 深层 (stride 大): 低分辨率 + 多通道 → 语义/类别等全局信息          │
│   - 融合后 DiT 同时拥有多尺度信息，既能发现小缺陷也能判断整体异常       │
│                                                                     │
│ 为什么 backbone 冻结不训练?                                           │
│   - EfficientNet 已在 ImageNet (120 万张图) 上预训练                  │
│   - 已学到丰富的通用视觉特征 (纹理/形状/边缘检测)                      │
│   - 冻结可以大幅减少训练参数量（只需训练 DiT，不训 backbone）          │
│   - 防止过拟合（MVTec AD 只有几千张图）                               │
│                                                                     │
│ 关键函数:                                                             │
│   get_backbone_feature_shape() → 返回特征图形状 (272, 16, 16)         │
│   get_backbone()              → 返回 BackboneWrapper 实例            │
└─────────────────────────────────────────────────────────────────────┘
"""

import sys
sys.path.append('./src/backbones')    # 兼容旧路径，保留

import torch
import torch.nn as nn

from .efficientnet import build_efficient    # EfficientNet 官方实现


def get_backbone_feature_shape(model_type):
    """
    返回 backbone 输出的特征图形状。

    扩散模型 DiT 的输入不是原始图像，而是 backbone 提取的特征图。
    这个函数返回 (通道数, 高度, 宽度)，用来构造 DiT 的输入层。

    efficientnet-b4 + 输入 256×256 + stride=16 → 输出 16×16 特征图
    4 层多尺度融合后通道数 = 48+56+160+448 = 272

    返回:
        (272, 16, 16)  — 固定值，因为这个项目的 backbone 配置是固定的
    """
    if model_type == "efficientnet-b4":
        return (272, 16, 16)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def get_efficientnet(model_name, **kwargs):
    """根据名称构建 EfficientNet 模型。包装 build_efficient()。"""
    return build_efficient(model_name, **kwargs)


def get_backbone(**kwargs):
    """
    构建完整的特征提取器。

    从 YAML 配置展开参数:
      kwargs = {model_type: "efficientnet-b4", outblocks: [1,5,9,21],
                outstrides: [2,4,8,16], pretrained: True, stride: 16}

    流程:
      1. 构建 EfficientNet-b4 (ImageNet 预训练)
      2. 用 BackboneWrapper 包装，加入多尺度融合

    返回:
        BackboneWrapper(model, scale_factors=[0.125, 0.25, 0.5, 1.0])
    """
    model_name = kwargs['model_type']

    if 'efficientnet' in model_name:
        net = get_efficientnet(model_name, **kwargs)
        # 4 个 scale factor: 把各层输出都缩放到最粗分辨率 (16×16)
        # 0.125 = 1/8  (128→16), 0.25 = 1/4 (64→16), 0.5 = 1/2 (32→16), 1.0 (保持16→16)
        return BackboneWrapper(net, scale_factors=[0.125, 0.25, 0.5, 1.0])
    else:
        raise ValueError(f"Invalid backbone model: {model_name}")


# ╔══════════════════════════════════════════════════════════════════════════
#  BackboneWrapper — 多尺度特征融合的包装器
# ╔══════════════════════════════════════════════════════════════════════════
#  输入: (B, 3, 256, 256)  原始图像批次
#  输出: (B, 272, 16, 16)  融合多尺度特征
#        + 各层原始特征列表 (备用)
#
#  工作原理:
#    1. EfficientNet 前向: 取出 outblocks 指定的 4 层的输出
#       每层分辨率不同: [128, 64, 32, 16] — 越深分辨率越小
#    2. bilinear 插值: 把前 3 层都缩放到第 4 层的尺寸 (16×16)
#    3. 通道拼接: 沿 dim=1 拼接 → (B, 48+56+160+448=272, 16, 16)
#    4. concat_y 送入扩散模型 DiT
#       y (list) 作为各层原始特征保留 (备用)
# ╚══════════════════════════════════════════════════════════════════════════

class BackboneWrapper(nn.Module):
    """
    EfficientNet 的多尺度包装器。

    接在 EfficientNet 后面，做两件事:
      1. 提取指定层 (outblocks) 的输出
      2. 把不同分辨率的特征图缩放到同一尺寸再通道拼接

    参数:
        backbone:      原始的 EfficientNet 模型（传入时已完成 ImageNet 权重加载）
        scale_factors: 各层的缩放因子列表。第 i 层输出 × scale_factors[i] 得到统一尺寸
        target_size:   备选方案: 直接指定目标尺寸（和 scale_factors 二选一）
    """
    def __init__(self, backbone, scale_factors=None, target_size=None):
        super(BackboneWrapper, self).__init__()
        self.backbone = backbone              # 原始 EfficientNet
        self.scale_factors = scale_factors    # 例: [0.125, 0.25, 0.5, 1.0]
        self.target_size = target_size
        assert scale_factors is not None or target_size is not None

        # 为每层输出配一个下采样器 (bilinear 插值)
        # nn.Upsample 可以上采样也可以下采样。scale_factor < 1 就是下采样
        self.downsamples = nn.ModuleList()
        if scale_factors is not None:
            for sf in scale_factors:
                self.downsamples.append(nn.Upsample(scale_factor=sf, mode='bilinear'))
        elif target_size is not None:
            for _ in range(len(self.backbone.outblocks)):
                self.downsamples.append(nn.Upsample(size=target_size, mode='bilinear'))

    def forward(self, x):
        """
        前向传播: 图像 → 多尺度融合特征

        参数:
            x: (B, 3, 256, 256) 归一化后的 RGB 图像批次

        返回:
            concat_y: (B, 272, 16, 16)  融合特征。送入 DiT 扩散模型。
            y:        list of 4 tensors  各层原始特征。shape 分别是:
                        (B,48,128,128), (B,56,64,64), (B,160,32,32), (B,448,16,16)
        """
        # ── 第 1 步: EfficientNet 前向 ──
        out = self.backbone(x)
        if isinstance(out, dict):
            y = out["features"]      # 取出指定层的输出列表
        else:
            y = out

        # ── 第 2 步: 各层缩放 + 通道拼接 ──
        # 例: (B,48,128,128)→(B,48,16,16), (B,56,64,64)→(B,56,16,16), ...
        #     4 层拼接 → (B, 48+56+160+448, 16, 16) = (B, 272, 16, 16)
        concat_y = torch.cat(
            [downsample(y[i]) for i, downsample in enumerate(self.downsamples)],
            dim=1)    # 沿通道维拼接

        return concat_y, y
    # concat_y → 给扩散模型
    # y       → 备用（当前代码中没有使用，但接口保留）
