'''
══════════════════════════════════════════════════════════════════════════════
 Denoiser — DiCoAD 的扩散模型封装层
══════════════════════════════════════════════════════════════════════════════

这个类不自己实现神经网络，而是把 DiT 或 UNet 扩散去噪网络包起来，
外加两套扩散过程（训练用 1000 步，推理用 EVAL_STEP 步 DDIM）。

DiCoAD 的核心就是这里的 ddim_reverse_sample()——把干净特征「反推」成潜在变量，
潜在变量的 L2 范数直接作为异常分数。

关键方法:
  forward(x, cls_label)               → 训练: 随机 t → 加噪 → DiT 预测噪声 → MSE
  ddim_reverse_sample(x, start_t, c)  → ★ 推理: 确定性逆向扩散 (DiCoAD 核心)
  denoise_from_intermediate(x_t, t)   → 从中间态去噪回 f₀
  q_sample(x_0, t, noise)             → 前向加噪 (含噪版本的特征图)
'''

import math
import sys

import numpy as np
import torch
from torch import nn
from torch import Tensor
import enum

from typing import Tuple

from scripts.diffusion import create_diffusion, SpacedDiffusion
from scripts.innovations.innovation_01_channel_cooperative_geometry_loss import (
    ChannelCooperativeGeometryLoss,
)
from scripts.models import create_denising_model
from scripts.models.vision_transformer import PosEmbedding

import logging
logger = logging.getLogger(__name__)     # 模块级 logger，不覆盖全局 basicConfig


# ═════════════════════════════════════════════════════════════════════════
#  Denoiser — DiCoAD 的核心封装类
# ═════════════════════════════════════════════════════════════════════════
# 这个类不自己实现扩散模型——它把 DiT / UNet 去噪网络包起来，
# 提供两套扩散过程接口：
#
#   self.train_diffusion — 训练时用的扩散（1000 步，随机采样 timestep）
#   self.sample_diffusion — 推理时用的扩散（EVAL_STEP 步，DDIM 加速）
#
# 关键方法:
#   forward(x, cls_label)               → 训练: 随机 timestep 去噪, 返回 loss
#   ddim_reverse_sample(x, t, label)    → 推理: f₀ 逆向扩散到 f_T（反演！）
#   ddim_reverse_next(x, t, label)      → 推理: 单步反演
#   denoise_from_intermediate(x, t, ..) → 推理: 从中间态 x_t 去噪回 x₀
#   q_sample(x, t, noise)               → 推理: 前向扩散 x₀ → x_t（加噪）
#
# DiCoAD 的核心就是 ddim_reverse_sample——把干净特征「反推」成潜在变量，
# 潜在变量的 L2 范数直接作为异常分数，完全跳过了重建步骤。
# ═════════════════════════════════════════════════════════════════════════
class Denoiser(nn.Module):
    """扩散去噪器：封装 DiT / UNet + 训练/推理两套扩散过程。

    参数:
        model_type (str):       'dit' / 'unet' / 'mlp' — 去噪网络架构
        num_classes (int):      MVTec AD 共 15 类，用于类别条件嵌入
        input_shape (tuple):    backbone 输出特征图的形状 (C,H,W)，如 (272,16,16)
        z_channels (int):       条件嵌入维度（时间嵌入 + 类别嵌入的融合维度）
        depth (int):            DiT 的 Transformer Block 层数（16=最大, 4=轻量）
        width (int):            DiT 每层的隐藏维度（2048=最大, 256=轻量）
        num_sampling_steps:     推理时的 DDIM 步数（如 "4" 或 "10"）
        patch_size (int):       DiT 的 patch 大小（特征图已很小，通常为 1）
        num_heads (int):        Transformer 多头注意力头数
        mlp_ratio (int):        MLP 隐藏层相对隐藏维度的倍率
        class_dropout_prob:     classifier-free guidance 的类别丢弃概率
        learn_sigma (bool):     是否学习方差（通常 False，只预测均值）
    """
    def __init__(
        self,
        *,
        model_type: str,
        num_classes: int,
        input_shape: Tuple[int, int, int],
        z_channels: int,
        depth: int,
        width: int,
        num_sampling_steps : int,
        num_repeat: int = 1,
        grad_checkpoint=False,
        conditioning_scheme="none",
        pos_embed: PosEmbedding=None,
        patch_size: int,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        class_dropout_prob: float = 0.,
        learn_sigma: bool = False,
        ccg_enabled: bool = False,
        ccg_weight: float = 0.1,
        ccg_eps: float = 1e-6,
        **kwargs
    ):
        super(Denoiser, self).__init__()
        self.model_type = model_type
        self.num_classes = num_classes
        self.in_channels = input_shape[0]     # backbone 输出通道数，efficientnet-b4 → 272
        self.in_res = input_shape[1]           # 特征图空间尺寸，256/16 → 16
        self.z_channels = z_channels
        self.depth = depth
        self.width = width
        self.num_sampling_steps = num_sampling_steps
        self.pos_embed = pos_embed
        self.conditioning_scheme = conditioning_scheme
        self.num_repeat = num_repeat

        # CCG 只在训练前向中使用；关闭时为 None，原始 MSE 路径不增加计算。
        self.ccg_loss = (
            ChannelCooperativeGeometryLoss(loss_weight=ccg_weight, eps=ccg_eps)
            if ccg_enabled
            else None
        )

        # 类别嵌入表: 每个类别编号 → width 维向量，让 DiT 知道在处理哪个类别
        self.cls_embed = nn.Embedding(num_classes, width)

        # 构建底层的去噪网络: DiT / UNet / MLP
        self.net = create_denising_model(
            model_type=model_type,
            in_channels=self.in_channels,
            in_res=self.in_res,
            model_channels=width,
            out_channels=self.in_channels if not learn_sigma else self.in_channels * 2,
            z_channels=z_channels,
            num_blocks=depth,
            grad_checkpoint=grad_checkpoint,
            conditioning_scheme=conditioning_scheme,
            pos_embed=pos_embed,
            patch_size=patch_size,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            class_dropout_prob=class_dropout_prob,
            num_classes=num_classes,
            learn_sigma=learn_sigma,
            **kwargs
        )

        # 训练扩散: 全步数（1000 步），不 respace，每次随机采样 t
        self.train_diffusion: SpacedDiffusion = create_diffusion(
            timestep_respacing="", noise_schedule='linear',
            learn_sigma=learn_sigma, rescale_learned_sigmas=False)

        # 推理扩散: EVAL_STEP 步 DDIM（如 4 步），大步跳跃加速
        self.sample_diffusion: SpacedDiffusion = create_diffusion(
            timestep_respacing=num_sampling_steps, noise_schedule='linear')
    
    def forward(self, x, cls_label=None, batch_mean=True):
        """训练时的一次前向传播：随机选 timestep，让 DiT 预测噪声，返回 MSE loss。

        流程:
          1. 类别编号 → 类别嵌入 (B, width)
          2. 随机采样 timestep t ∈ [0, 999]，对特征图加噪得到 x_t
          3. DiT 输入 (x_t, t, cls_embed)，预测所加的噪声
          4. 与真实噪声比较，计算 MSE loss

        关键: 训练只看正常样本——DiT 只学会「正常特征被噪声扰动后应该恢复成什么样」
        这是 DiCoAD 能检测异常的根本原因：异常特征不在训练分布内，去噪行为异常。
        """
        x = torch.repeat_interleave(x, self.num_repeat, dim=0)

        # 类别嵌入 (B, width)
        cls_embed = None
        if cls_label is not None:
            cls_embed = self.cls_embed(cls_label)
            cls_embed = torch.repeat_interleave(cls_embed, self.num_repeat, dim=0)

        # 随机采样扩散时刻 t: DiT 在随机噪声水平上训练，推理时才能泛化到任意步数
        t = torch.randint(0, self.train_diffusion.num_timesteps, (x.shape[0],), device=x.device)

        # 内部: 1) q_sample 往特征上叠加噪声  2) DiT 预测噪声  3) 与真实噪声求 MSE
        model_kwargs = dict(context=None)
        loss_dict = self.train_diffusion.training_losses(
            self.net,
            x,
            t,
            model_kwargs,
            geometry_loss=self.ccg_loss,
        )
        loss = loss_dict['loss']

        return loss.mean() if batch_mean else loss
    
    def sample(self, input_shape, cls_label=None, temperature=1.0, cfg=1.0, z_vis=None, device=None, strategy="org"):
        if device is None:
            from scripts.utils import get_device
            device = get_device()
        """Denoising step for sampling.
        Args:
            input_shape (Tuple[int, int, int, int]): the input shape (B, C, H, W)
            cls_label (Tensor): the class label (B, )
            temperature (float): the temperature for sampling
            cfg (float): the cfg scale
        Returns:
            Tensor: the denoised image
        """
        cls_embed = None
        if cls_label is not None:
            cls_embed = self.cls_embed(cls_label)  # (B, Z)
        
        if not cfg == 1.0:
            # do classifer free guidance
            noise = torch.randn(*input_shape).to(device)  # (B//2, C)
            noise = torch.cat([noise, noise], dim=0)  # (B, C)
            model_kwargs = dict(c=cls_embed, cfg_scale=cfg)
            sample_fn = self.net.forward_with_cfg
        else:
            noise = torch.randn(*input_shape).to(device)  # (B, C, H, W)
            model_kwargs = dict(context=None)
            sample_fn = self.net.forward
        
        # sampling loop
        if strategy == "org":
            sample = self.sample_diffusion.p_sample_loop(
                sample_fn,
                noise.shape,
                noise, 
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                temperature=temperature,
                device=device
            )
        elif strategy == "ddim":
            sample = self.sample_diffusion.ddim_sample_loop(
                sample_fn,
                noise.shape,
                noise,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=device,
                eta=0.0
            )
        return sample
    
    def q_sample(self, x_start: Tensor, t: Tensor, noise=None) -> Tensor:
        """Sample from q(x_t | x_{t-1})
        Args:
            x_start (Tensor): the starting image (B, c, h, w)
            t (Tensor): the timestep (B, )
            noise (Tensor): the noise tensor (B, c, h, w)
        Returns:
            Tensor: the sampled image (B, c, h, w) representing x_t
        """
        return self.sample_diffusion.q_sample(x_start, t, noise=noise)
    
    def denoise_from_intermediate(self,  x_t: Tensor, t: Tensor, cls_label=None, cfg=1.0, \
        sampler: str="org", eta: float = 0.0, temperature: float = 1.0) -> Tensor:
        """Denoise from intermediate state x_t to x_0
        Args:
            x_t (Tensor): the intermediate diffusion latent variables (B, c, h, w)
            t (Tensor): the timestep (B, )
            cls_label (Tensor): the class label (B, )
            cfg (float): the cfg scale
            sampler (str): the sampler type, "org", "ddim"
            eta (float): the eta value for ddim sampling
            temperature (float): the temperature for sampling
        Returns:
            Tensor: the denoised image (B, c, h, w)
        """
        assert torch.where(t == t[0], 1, 0).sum() == t.shape[0], "All timesteps must be the same"

        cls_embed = None
        if cls_label is not None:
            cls_embed = self.cls_embed(cls_label)  # (B, Z)
            
        if not cfg == 1.0:
            # do classifer free guidance
            model_kwargs = dict(c=cls_embed, cfg_scale=cfg)
            sample_fn = self.net.forward_with_cfg
        else:
            model_kwargs = dict(context=None)
            sample_fn = self.net.forward
            
        indices = list(range(t[0].item()))[::-1]
        for i in indices:
            t = torch.tensor([i] * x_t.shape[0]).to(x_t.device)  # (B, )
            if sampler == "org":
                out = self.sample_diffusion.p_sample(
                    sample_fn,
                    x_t,
                    t,
                    clip_denoised=False,
                    model_kwargs=model_kwargs,
                    temperature=temperature,
                )
                x_t = out["sample"]
            elif sampler == "ddim":
                out = self.sample_diffusion.ddim_sample(
                    sample_fn,
                    x_t,
                    t,
                    clip_denoised=False,
                    model_kwargs=model_kwargs,
                    eta=eta,
                )
                x_t = out["sample"]
            else:
                raise ValueError(f"Invalid sampler type: {sampler}")
        return x_t

    def ddim_reverse_next(self, x_t: Tensor, t: Tensor, cls_label=None, cfg=1.0, eta=0.0) -> Tensor:
        # assert torch.where(t == t[0], 1, 0).sum() == t.shape[0], "All timesteps must be the same"
        
        cls_embed = None
        if cls_label is not None:
            cls_embed = self.cls_embed(cls_label)
        
        if not cfg == 1.0:
            # do classifer free guidance
            model_kwargs = dict(c=cls_embed, cfg_scale=cfg)
            sample_fn = self.net.forward_with_cfg
        else:
            model_kwargs = dict(context=None)
            sample_fn = self.net.forward
        
        out = self.sample_diffusion.ddim_reverse_sample(
            sample_fn,
            x_t,
            t,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            eta=eta
        )
        return out

    def ddim_reverse_sample(self, x_t: Tensor, t: Tensor, cls_label=None, cfg=1.0, eta=0.0) -> Tensor:
        """DiCoAD 的核心操作 —— DDIM 反演（Reverse Diffusion / Inversion）。

        把干净特征 x₀ 逆向扩散成潜在变量 x_T，走 EVAL_STEP 步。

        正常做法（训练时）: 逐步加噪声 x₀ → x₁ → ... → x_T
        DDIM 反演（推理时）: 从 x₀ 出发，用 DiT 预测的噪声「倒退」回 x_T
        这是确定性的（eta=0），与 DDPM 的随机采样不同。

        DiCoAD 为什么需要这步?
        - 扩散模型只见过正常特征: 它对「正常 → 噪声」的逆向路径很熟悉
        - 异常特征在正常分布外: 反演后的 x_T 会偏离标准高斯
        - L2 范数直接量化为异常分数 —— 不需要重建、不需要对比

        参数:
            x_t (Tensor):   起始特征图 (B, C, H, W) — 通常是 backbone 输出 f₀
            t (Tensor):     起始 timestep (B,) — 通常是 0（从干净特征开始）
            cls_label:      类别编号，用于 DiT 的条件嵌入
            cfg (float):     classifier-free guidance 的缩放因子
            eta (float):     0=确定性 DDIM, >0=引入随机性

        返回:
            x_T (Tensor): 扩散过程的终点潜在变量 (B, C, H, W)
        """
        assert torch.where(t == t[0], 1, 0).sum() == t.shape[0], "All timesteps must be the same"

        cls_embed = None
        if cls_label is not None:
            cls_embed = self.cls_embed(cls_label)

        if not cfg == 1.0:
            model_kwargs = dict(c=cls_embed, cfg_scale=cfg)
            sample_fn = self.net.forward_with_cfg
        else:
            # DiT 支持类别条件；对比用的 UNet 是无条件网络，不能接收 y。
            model_kwargs = dict(context=None)
            if getattr(self.net, "num_classes", None) is not None:
                model_kwargs["y"] = cls_label
            sample_fn = self.net.forward

        # 从 start_t 走到 EVAL_STEP，每一步向「噪声」方向走一小步
        # 例: EVAL_STEP=4, start_t=0 → 走 0,1,2,3 四步
        indices = list(range(t[0].item(), int(self.num_sampling_steps)))
        for i in indices:
            t = torch.tensor([i] * x_t.shape[0]).to(x_t.device)
            out = self.sample_diffusion.ddim_reverse_sample(
                sample_fn,
                x_t,
                t,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                eta=eta
            )
            x_t = out["sample"]   # 累积反演，x_t 逐步接近 x_T
        return x_t
    
    def p_sample(self, x_t: Tensor, t: Tensor, cls_label=None, cfg=1.0, return_noise=False) -> Tensor:
        cls_embed = None
        if cls_label is not None:
            cls_embed = self.cls_embed(cls_label)
        
        if not cfg == 1.0:
            # do classifer free guidance
            model_kwargs = dict(c=cls_embed, cfg_scale=cfg)
            sample_fn = self.net.forward_with_cfg
        else:
            model_kwargs = dict(context=None)
            sample_fn = self.net.forward
        
        out = self.sample_diffusion.p_sample(
            sample_fn,
            x_t,
            t,
            clip_denoised=False,
            model_kwargs=model_kwargs
        )
        if not return_noise:
            return out["eps"]
        return out["sample"]
            
    
def get_denoiser(**kwargs) -> Denoiser:
    return Denoiser(**kwargs)
