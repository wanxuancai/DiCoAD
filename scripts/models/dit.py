'''
══════════════════════════════════════════════════════════════════════════════
 Diffusion Transformer (DiT) — DiCoAD 的去噪骨干网络
══════════════════════════════════════════════════════════════════════════════

架构参考: "Scalable Diffusion Models with Transformers" (Peebles & Xie, ICCV 2023)

架构: PatchEmbed → 位置编码 → DiTBlock×depth → FinalLayer → unpatchify
每层 DiTBlock 包含: adaLN 调制 + 多头自注意力 + MLP

关键创新: adaLN (自适应层归一化)
  条件信息 (时间步 t + 类别 y) 通过 adaLN 渗透到每一层，
  modulate(x, shift, scale) = x·(1+scale) + shift
  让 DiT 在不同扩散时刻自动调节每层行为
'''

import numpy as np

import numpy as np
import math
from einops import rearrange
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp

import functools
import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
try:
    torch.backends.cuda.enable_flash_sdp(True)        # SM80+, FP16/BF16
    torch.backends.cuda.enable_mem_efficient_sdp(True)  # fallback for SM75+
except (RuntimeError, AttributeError):
    pass  # MPS / CPU: these backends are not available — F.scaled_dot_product_attention auto-selects


# MPS Conv2d backward can produce non-contiguous gradients that crash downstream
# .view() calls ("view size is not compatible with input tensor's size and stride").
# The CPU fallback computes gradients on CPU where stride handling is correct.
# PyTorch 2.5.1 still has this bug; re-enable when upstream confirms the fix.
_MPS_CONV_NEEDS_CPU_FALLBACK = True


class _MpsConv2dFn(torch.autograd.Function):
    """Legacy MPS Conv2d backward workaround (PyTorch < 2.5 only)."""

    @staticmethod
    def forward(ctx, input, weight, bias, stride, padding, dilation, groups):
        ctx.save_for_backward(input, weight, bias)
        ctx.params = (stride, padding, dilation, groups)
        return F.conv2d(input, weight, bias, stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.params
        dev = grad_output.device
        grad_output = grad_output.to('cpu').contiguous()
        input = input.to('cpu').contiguous()
        weight = weight.to('cpu')
        grad_input = torch.nn.grad.conv2d_input(
            input.shape, weight, grad_output, stride, padding, dilation, groups)
        grad_weight = torch.nn.grad.conv2d_weight(
            input, weight.shape, grad_output, stride, padding, dilation, groups)
        grad_bias = grad_output.sum((0, 2, 3)) if bias is not None else None
        return (grad_input.to(dev), grad_weight.to(dev),
                grad_bias.to(dev) if grad_bias is not None else None,
                None, None, None, None)


class MpsSafePatchEmbed(PatchEmbed):
    """PatchEmbed — post-conv .contiguous() prevents MPS backward stride crashes."""

    def forward(self, x):
        x = x.contiguous()
        if (x.device.type == 'mps' and self.proj.weight.device.type == 'mps'
                and _MPS_CONV_NEEDS_CPU_FALLBACK):
            x = _MpsConv2dFn.apply(
                x, self.proj.weight, self.proj.bias,
                self.proj.stride, self.proj.padding,
                self.proj.dilation, self.proj.groups)
        else:
            x = self.proj(x)
        # Force contiguous after conv — MPS backward can produce gradients with
        # unexpected strides; a contiguous tensor here ensures downstream .view()
        # and .reshape() ops see standard-layout gradients during autograd.
        x = x.contiguous()
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.norm(x)
        return x

from scripts.models.vision_transformer import PosEmbedding, get_unmasked_indices

#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embed_size=256):
        super().__init__()
        self.hidden_size = hidden_size
        self.frequency_embed_size = frequency_embed_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embed_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
    
    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """Create a sinusodial timestep embedding.
        Args:
            t (Tensor): tensor of shape (B, )
            dim (int): embedding dimension
            max_period (int): maximum period
        Returns:
            Tensor: tensor of shape (B, D)
        """
        half = dim // 2
        freqs = torch.exp(
            -1 * math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(t.device)
        args = t.unsqueeze(-1).float() * freqs.unsqueeze(0)  # (B, 2/D)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # (B, D)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)  # (B, D)
        return embedding
    
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embed_size)  # (B, D)
        t_emb = self.mlp(t_freq)
        return t_emb
    
class LabelEmbedder(nn.Module):
    """Embeds class labels into vector representations."""

    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.dropout_prob = dropout_prob
        
        use_cfg_embedding = dropout_prob > 0.0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)  # we add cfg embedding which represent "no class information"
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob
        
    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops label information to enable CFG. 
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob  # (B, )
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_drop_out = train and self.dropout_prob > 0.0
        if use_drop_out or force_drop_ids is not None:
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


class SDPAAttention(nn.Module):
    r"""Multi-Head Attention backed by F.scaled_dot_product_attention."""
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.,
        proj_drop: float = 0.,
    ):
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim  = hidden_size // num_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.attn_drop = attn_drop  # keep for API consistency
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor):
        # x: (B, N, C)
        B, N, C = x.shape
        qkv = self.qkv(x)                                  # (B, N, 3C)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)                        # each (B, N, H, D)

        # (B, H, N, D) -> SDPA expects (B*H, N, D)
        q = q.permute(0,2,1,3).reshape(B*self.num_heads, N, self.head_dim).contiguous()
        k = k.permute(0,2,1,3).reshape(B*self.num_heads, N, self.head_dim).contiguous()
        v = v.permute(0,2,1,3).reshape(B*self.num_heads, N, self.head_dim).contiguous()

        # Manual attention — more portable than SDPA on MPS (PyTorch 2.5)
        scale = self.head_dim ** -0.5
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        if self.training and self.attn_drop > 0:
            attn_weights = F.dropout(attn_weights, p=self.attn_drop)
        attn_out = torch.matmul(attn_weights, v)  # (B*H, N, D)

        attn_out = attn_out.reshape(B, self.num_heads, N, self.head_dim)
        attn_out = attn_out.permute(0,2,1,3).reshape(B, N, C)
        x = self.proj(attn_out)
        x = self.proj_drop(x)
        return x

class DiTBlock(nn.Module):
    r"""
    DiT 的基本构建块，一个 Transformer 层 + adaLN 调制。

    结构:
      ┌────────────────────────────────────────────────────────┐
      │  LayerNorm (无偏置) → modulate → 多头自注意力 → ×gate │
      │  LayerNorm (无偏置) → modulate → MLP            → ×gate │
      └────────────────────────────────────────────────────────┘

    关键创新 — adaLN (自适应层归一化):
      时间/类别嵌入 c 通过一个小 MLP 生成 6 组调制参数:
        (shift_msa, scale_msa, gate_msa)  用于注意力层
        (shift_mlp, scale_mlp, gate_mlp)  用于 MLP 层

      modulate(x, shift, scale) = x · (1 + scale) + shift

      每个 gate 控制该子层对输出的贡献;
      shift 和 scale 控制 LayerNorm 后的仿射变换。

    公式:
      x' = x + gate_msa · Attn( LN(x) · (1+scale_msa) + shift_msa )
      x''= x'+ gate_mlp · MLP(  LN(x') · (1+scale_mlp) + shift_mlp )

    为什么这很重要?
      - 不像传统 Transformer 把条件拼到输入里, DiT 用 adaLN 让条件信息
        渗透到网络的每一层, 每一层都知道「当前在扩散过程的哪个时刻 t」
      - t=0: noise level 低, DiT 需要精细预测
      - t=999: noise level 高, DiT 只需大致轮廓
      - adaLN 让 DiT 在不同时刻自动调节每层的行为
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4., **block_kwargs):
        super().__init__()
        # 两个 LayerNorm, 无 elementwise_affine (仿射参数由 adaLN 生成)
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn  = SDPAAttention(hidden_size, num_heads, **block_kwargs)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        approx_gelu = functools.partial(nn.GELU, approximate="tanh")
        self.mlp   = Mlp(hidden_size, mlp_hidden, act_layer=approx_gelu, drop=0.)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)

        N = x.shape[1]
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa)
        )
        x = x[:, :N]                     # keep original tokens only
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x

class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class DiT(nn.Module):
    """
    Diffusion Transformer expanded for various conditioning schemes.
    """
    def __init__(
        self, 
        input_size=224,
        patch_size=16, 
        in_channels=3, 
        cond_channels=384,
        hidden_size=384,
        depth=4,
        num_heads=8,
        mlp_ratio=4.,
        class_dropout_prob=0.0,
        num_classes=15,
        learn_sigma=False,
        pos_embed: PosEmbedding = None
    ):
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.cond_channels = cond_channels
        self.hidden_size = hidden_size
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.class_dropout_prob = class_dropout_prob
        self.num_classes = num_classes
        self.learn_sigma = learn_sigma
        
        self.x_embedder = MpsSafePatchEmbed(input_size, patch_size, in_channels, hidden_size)
        self.x_embedder_linear = nn.Linear(in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        
        num_patches = self.x_embedder.num_patches
        self.num_patches = num_patches
        # Will use fixed sin-cos embedding:
        if pos_embed is None:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size))
            pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        else:
            assert pos_embed.shape == (1, num_patches, hidden_size), "pos_embed shape must be (1, N, C)"
            self.pos_embed = nn.Parameter(pos_embed)
        
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        
        self.inherit_pos_embed = None
        
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
    
    def unpatchify(self, x):
        """Convert sequence of tokens into image-like tensor.
        Args:
            x (Tensor): tensor of shape (B, N, patch_size*patch_size*in_channels)
        Returns:
            Tensor: tensor of shape (B, C, H, W)
        """
        C = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        
        x = rearrange(x, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', h=h, w=w, p1=p, p2=p, c=C)
        return x

    def forward(self, x, t, y=None, return_tokens=False, **kwargs):
        """Apply model to an input batch.
        Args:
            x (Tensor): input tensor (B, C, H, W)
            t (Tensor): timestep tensor (B, )
            y (Tensor): label tensor (B, )
        Returns:
            Tensor: output tensor (B, C, H, W) or (B, N, C)
        """
        if len(x.shape) == 4:
            # x: (B, C, H, W) -> (B, N, C)
            # Apply patch embedding and add positional embedding
            # we assume this type of input is VAE latents
            # .contiguous() is required for MPS backward compatibility
            x = (self.x_embedder(x.contiguous()) + self.pos_embed).contiguous()
        elif len(x.shape) == 3:
            # x: (B, N, C)
            # We assume this type of input is already patchified image, i.e., MIM model's outputs.
            x = self.x_embedder_linear(x)
            B = x.size(0)
            pos_embed = self.pos_embed.expand(B, -1, -1)  # (B, N, D)
            x = (x + pos_embed).contiguous()
        else:
            raise ValueError(f"Invalid input shape: {x.shape}")
    
        t = self.t_embedder(t)  # (B, D)
        if self.num_classes is not None and y is not None:
            y = self.y_embedder(y, self.training)  # (B, D)
            cond = t + y
        else:
            cond = t
        
        for block in self.blocks:
            x = block(x, cond)  # (B, N, C)
        
        x = self.final_layer(x, cond)  # (B, N, C)
        if return_tokens:
            return x.contiguous()  # (B, N, C)
        else:
            return self.unpatchify(x).contiguous()  # (B, C, H, W)
        
    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)