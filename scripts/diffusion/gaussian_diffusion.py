"""
══════════════════════════════════════════════════════════════════════════════
 扩散过程数学引擎 — DDPM 和 DDIM 的完整实现
══════════════════════════════════════════════════════════════════════════════

数学背景 (3 分钟理解扩散模型):
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 扩散模型 = 先学「破坏」再学「修复」                                    │
  │                                                                     │
  │ 前向扩散 q(x_t | x_0):                                              │
  │   干净的图 → 逐步加随机噪声 → 最后变成纯白噪声                        │
  │   公式: x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε    (ε ~ N(0,I))             │
  │                                                                     │
  │ 逆向去噪 p(x_{t-1} | x_t):                                          │
  │   训练 DiT 预测每一步加了多少噪声 ε̂，然后去掉它                       │
  │   训练目标: L = ||ε̂ - ε||²  (噪声预测误差的均方值)                   │
  │                                                                     │
  │ DiCoAD 流程中的 DDIM 反演 (Reverse):                                  │
  │   推理时不去噪! 走反方向: 干净特征 → 逐步「加」噪 → 潜在变量 f_T       │
  │   正常图: f_T ~ N(0,I)，L2 范数集中                                  │
  │   异常图: f_T 偏离 N(0,I)，L2 范数离散 → 检测到异常                   │
  └─────────────────────────────────────────────────────────────────────┘

这个文件的作用: 定义扩散过程的所有数学操作，被 training.py 和 evaluation.py 调用。

关键类: GaussianDiffusion — 封装前向/逆向扩散
关键方法:
  q_sample(x_0, t)              → ① 前向加噪 (训练用)
  training_losses(model, x, t)  → ② 训练损失 (MSE of ε-prediction)
  p_mean_variance(model, x, t)  → ③ 用 DiT 预测分布参数
  p_sample(model, x_t, t)       → ④ DDPM 逆向去噪 (随机, 慢)
  ddim_sample(model, x_t, t)    → ⑤ DDIM 去噪 (确定性, 快)
  ddim_reverse_sample(x_t, t)   → ⑥ ★ DDIM 反演 (反演推理核心!)
"""

import math
import numpy as np
import torch
from torch import nn
from torch import Tensor
import enum
from typing import Tuple

from .utils import *                    # normal_kl, discretized_gaussian_log_likelihood
from .tensor import extract_into_tensor, mean_flat
from .schedulers import *              # get_named_beta_schedule


# ═══════════════════════════════════════════════════════════════════════════
#  三个枚举类 — 定义扩散模型的行为配置
# ═══════════════════════════════════════════════════════════════════════════

class ModelMeanType(enum.Enum):
    """DiT 最后一层输出「什么」作为均值。EPSILON=预测噪声, START_X=预测原图, PREVIOUS_X=预测上一步"""
    PREVIOUS_X = enum.auto()      # 预测 x_{t-1}
    START_X    = enum.auto()      # 预测干净特征 x_0
    EPSILON    = enum.auto()      # 预测添加的噪声 ε  ← DiCoAD 默认用这个

class ModelVarType(enum.Enum):
    """方差策略。FIXED_LARGE/SMALL=用解析解, LEARNED=让模型学。DiCoAD 默认 FIXED_LARGE"""
    LEARNED       = enum.auto()   # 模型输出方差
    FIXED_SMALL   = enum.auto()   # 固定方差 (后验下界)
    FIXED_LARGE   = enum.auto()   # 固定方差 (β_t 本身)
    LEARNED_RANGE = enum.auto()   # 模型预测方差的插值因子 ∈ [-1,1], 在 SMALL~LARGE 间插值

class LossType(enum.Enum):
    """损失函数类型。MSE = 噪声预测的均方误差, KL = KL 散度变分下界。DiCoAD 默认 MSE"""
    MSE         = enum.auto()   # L_simple = ||ε̂ - ε||²  ← DDPM 推荐的简单损失
    RESCALED_MSE= enum.auto()   # MSE + 缩放的 VLB
    KL          = enum.auto()   # 变分下界 (ELBO)
    RESCALED_KL = enum.auto()   # 缩放的 KL

    def is_vb(self):
        return self in [LossType.KL, LossType.RESCALED_KL]


class GaussianDiffusion:
    """
    扩散过程的主类。构造函数预计算所有时间步相关的系数，避免每次调用时重复计算。
    """
    def __init__(self, *, betas: np.ndarray, model_mean_type: ModelMeanType,
                 model_var_type: ModelVarType, loss_type: LossType):
        """
        参数:
            betas: 噪声调度 β₁, β₂, ..., β_T。T=1000 时 betas 是长度 1000 的数组。
                   β_t 越大 → 这一步加的噪声越多 → 图像被破坏得越厉害。
                   linear 调度: β_t 从 1e-4 线性增到 0.02
        """
        self.betas = np.array(betas, dtype=np.float64)
        self.model_mean_type = model_mean_type
        self.model_var_type  = model_var_type
        self.loss_type       = loss_type

        assert len(self.betas.shape) == 1, "betas must be 1D"
        assert (self.betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])   # T, 通常=1000

        # ━━━ 预计算系数 (全部是 numpy 数组, 长度 T) ━━━
        # 这些系数来源于 DDPM 的 reparameterization，一次算好反复用

        # α_t = 1 - β_t — 这一步还保留多少「干净信号」
        alphas = 1.0 - self.betas

        # ᾱ_t = Π_{s=1}^{t} α_s — 从 0 到 t 累积保留的干净信号
        # ᾱ₀=1, ᾱ_T≈0 (T 够大时接近 0 → x_T ≈ 纯噪声)
        self.alphas_cumprod = np.cumprod(alphas, axis=0)          # (T,)
        # ᾱ_{t-1}: 往前一时刻的累积干净信号（取 0→T-2, 前面补 1.0）
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        # ᾱ_{t+1}: 往后一时刻（取 1→T-1, 后面补 0.0）
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        assert self.alphas_cumprod.shape == (self.num_timesteps,)

        # ── 前向扩散 q(x_t | x_0) 的系数 ──
        # x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)               # √(ᾱ_t)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)# √(1-ᾱ_t)
        self.log_one_minus_alphas_cumprod  = np.log(1.0 - self.alphas_cumprod) # log(1-ᾱ_t)

        # ── 从 x_t 反推 x_0 的系数 ──
        # x_0 = (x_t - √(1-ᾱ_t)·ε) / √(ᾱ_t)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)   # 1/√(ᾱ_t)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)  # √(1/ᾱ_t - 1)

        # ── 后验 q(x_{t-1} | x_t, x_0) 的系数 ──
        # 后验方差: σ_t² = β_t · (1-ᾱ_{t-1}) / (1-ᾱ_t)
        self.posterior_variance = (self.betas * (1.0 - self.alphas_cumprod_prev)
                                    / (1.0 - self.alphas_cumprod))
        # 后验方差的对数（clip 过: t=0 时后验方差=0，取 t=1 的值代替）
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        ) if len(self.posterior_variance) > 1 else np.array([])

        # 后验均值的两个系数:
        # μ_{t-1} = coef1 · x_0 + coef2 · x_t
        self.posterior_mean_coef1 = (betas * np.sqrt(self.alphas_cumprod_prev)
                                      / (1.0 - self.alphas_cumprod))
        self.posterior_mean_coef2 = (np.sqrt(alphas) * (1.0 - self.alphas_cumprod_prev)
                                      / (1.0 - self.alphas_cumprod))
    
    def q_mean_variance(self, x_start: Tensor, t: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Get the distribution of q(x_t | x_{t-1}).
        Args:
            x_start (Tensor): tensor of shape (b, c, h, w)
            t (Tensor): tensor of shape (b, ) representing the time indices.
        Returns:
            Tuple[Tensor, Tensor, Tensor]: mean, variance, log_variance of q(x_t | x_{t-1})
        """
        mean = extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        variance = extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = extract_into_tensor(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance
        
    def q_sample(self, x_start: Tensor, t: Tensor, noise=None) -> Tensor:
        """
        前向扩散: 向干净特征 x_0 加噪声，得到 x_t。

        公式 (DDPM 重参数化技巧):
          q(x_t | x_0) = N(x_t; √(ᾱ_t)·x_0, (1-ᾱ_t)·I)

          即: x_t = √(ᾱ_t) · x_0  +  √(1-ᾱ_t) · ε    其中 ε ~ N(0,I)

        参数: x_start — 干净特征图 f₀     (B, C, H, W)
              t       — 扩散步索引        (B,)
        返回: x_t     — 含噪特征图        (B, C, H, W)
              噪声越大 (t 越大)，x_t 越接近纯白噪声
              噪声越小 (t=0)，x_t ≈ x_start (干净)
        """
        if noise is None:
            noise = torch.randn_like(x_start)    # ε ~ N(0,I)
        assert noise.shape == x_start.shape
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )
    
    def q_posterior_mean_variance(self, x_start: Tensor, x_t: Tensor, t: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Get the posterior distribution of q(x_{t-1} | x_t).
        Args:
            x_start (Tensor): tensor of shape (b, c, h, w)
            x_t (Tensor): tensor of shape (b, c, h, w)
            t (Tensor): tensor of shape (b, ) representing the time indices.
        Returns:
            Tuple[Tensor, Tensor, Tensor]: mean, variance, log_variance of q(x_{t-1} | x_t)
        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
            extract_into_tensor(self.posterior_mean_coef1, t, x_start.shape) * x_start
            + extract_into_tensor(self.posterior_mean_coef2, t, x_start.shape) * x_t
        )
        posterior_variance = extract_into_tensor(self.posterior_variance, t, x_start.shape)
        posterior_log_variance_clipped = extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_start.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped
    
    def _predict_xstart_from_eps(self, x_t: Tensor, t: Tensor, eps: Tensor) -> Tensor:
        """Predict x_0 from x_t and noise.
        """
        assert x_t.shape == eps.shape
        return (
            extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (
            extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - pred_xstart
        ) / extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def p_mean_variance(self, model: nn.Module, x: Tensor, t: Tensor, clip_denoised: bool = True, denoised_fn=None, model_kwargs=None):
        """"""
        if model_kwargs is None:
            model_kwargs = {}
        
        B, C = x.shape[:2]
        assert t.shape == (B, )
        model_output = model(x, t, **model_kwargs)
        if isinstance(model_output, tuple):
            model_output, extra = model_output
        else:
            extra = None
        
        # For both variance, the posterior variance is at least beta_t, and is scaled by \bar{beta}_{t-1} / \bar{beta}_t.
        # TODO: 
        if self.model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
            assert model_output.shape == (B, C * 2, *x.shape[2:])  # Model should output mean and variance
            model_mean_values, model_var_values = torch.split(model_output, C, dim=1)
            min_log = extract_into_tensor(self.posterior_log_variance_clipped, t, x.shape)  # 
            max_log = extract_into_tensor(np.log(self.betas), t, x.shape)  
            
            # We assume model var values are in the range [-1, 1]
            frac = (model_var_values + 1) / 2    # (B, C, H, W)
            model_log_variance = frac * max_log + (1 - frac) * min_log  # (B, C, H, W)
            model_variance = torch.exp(model_log_variance)
        else:
            model_mean_values = model_output
            model_variances, model_log_variances = {
                ModelVarType.FIXED_LARGE: (
                    np.append(self.posterior_variance[1], self.betas[1:]),
                    np.log(np.append(self.posterior_variance[1], self.betas[1:]))
                ),
                ModelVarType.FIXED_SMALL: (
                    self.posterior_variance,
                    self.posterior_log_variance_clipped
                ),
            }[self.model_var_type]
            model_variance = extract_into_tensor(model_variances, t, x.shape)
            model_log_variance = extract_into_tensor(model_log_variances, t, x.shape)
        
        def process_xstart(x: Tensor) -> Tensor:
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                x = torch.clamp(x, -1, 1)
            return x

        if self.model_mean_type == ModelMeanType.START_X:
            pred_xstart = process_xstart(model_mean_values)
        else:
            pred_xstart = process_xstart(
                self._predict_xstart_from_eps(x_t=x, t=t, eps=model_mean_values)
            )
        model_mean, _, _ = self.q_posterior_mean_variance(x_start=pred_xstart, x_t=x, t=t)
        
        assert model_mean.shape == model_log_variance.shape == x.shape == pred_xstart.shape
        return {
            'mean': model_mean,
            'variance': model_variance,
            'log_variance': model_log_variance,
            'pred_xstart': pred_xstart,
            'extra': extra,
            'eps': model_mean_values,
        }
    
    def condition_mean(self, cond_fn: nn.Module, p_mean_var: dict, x: Tensor, t: Tensor, model_kwargs=None) -> Tensor:
        """Compute the mean for the previous step, given a function cond_fn that computes the gradient of a 
        conditional log probability with respect to x. In particular, cond_fn computes grad(log(p(y|x))), and we want to
        condition on y. i.e., classifier-guidance.
        Args:
            cond_fn (nn.Module): function that computes the gradient of a conditional log probability with respect to x.
            p_mean_var (dict): dictionary containing the mean and variance of the previous step.
            x (Tensor): tensor of shape (B, C, H, W)
            t (Tensor): tensor of shape (B, ) representing the time indices.
            model_kwargs (dict): additional arguments for the cond_fn.
        Returns:
            Tensor: tensor of shape (B, C, H, W) representing the new mean.
        """
        gradient = cond_fn(x, t, **model_kwargs)  # (B, C, H, W)
        new_mean = p_mean_var['mean'].float() + p_mean_var['variance'] * gradient.float()
        return new_mean
    
    def conditional_score(self, cond_fn: nn.Module, p_mean_var: dict, x: Tensor, t: Tensor, model_kwargs=None) -> dict:
        """Compute what the p_mean_variance output would have been if the model had been conditioned by cond_fn.
        Args:
            cond_fn (nn.Module): function that computes the gradient of a conditional log probability with respect to x.
            p_mean_var (dict): dictionary containing the mean and variance of the previous step.
            x (Tensor): tensor of shape (B, C, H, W)
            t (Tensor): tensor of shape (B, ) representing the time indices.
            model_kwargs (dict): additional arguments for the cond_fn.
        Returns:
            dict: dictionary containing the mean and variance of the previous step.
        """
        alpha_bar = extract_into_tensor(self.alphas_cumprod, t, x.shape)  # (B, C, H, W)
        
        eps = self._predict_eps_from_xstart(x_t=x, t=t, pred_xstart=p_mean_var['pred_xstart'])
        eps = eps - (1 - alpha_bar).sqrt() * cond_fn(x, t, **model_kwargs)
        
        out = p_mean_var.copy()
        out['pred_xstart'] = self._predict_xstart_from_eps(x_t=x, t=t, eps=eps)
        out['mean'], _, _ = self.q_posterior_mean_variance(x_start=out['pred_xstart'], x_t=x, t=t)
        return out

    def p_sample(
        self, 
        model: nn.Module,
        x: Tensor,
        t: Tensor,
        clip_denoised: bool = True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        temperature: float = 1.0,
    ) -> dict:
        """Sample x_{t-1} from the model at time t.
        Args:
            model (nn.Module): model that predicts the previous step.
            x (Tensor): tensor of shape (B, C, H, W) representing the current step.
            t (Tensor): tensor of shape (B, ) representing the time indices.
            clip_denoised (bool): whether to clip the denoised output.
            denoised_fn: function that denoises the output.
            cond_fn: function that computes the gradient of a conditional log probability with respect to x.
            model_kwargs (dict): additional arguments for the model.
            temperature (float): temperature for sampling.
        Returns:
            dict: dictionary containing the sampled x_{t-1} and the predicted x_0.
        """
        # Predict the mean and variance of the previous step
        out = self.p_mean_variance(model, x, t, clip_denoised, denoised_fn, model_kwargs)
        
        noise = torch.randn_like(x)  # (B, C, H, W)
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))  
        ) # (B, 1, 1, 1), no noise for t=0
        
        # conditioning
        if cond_fn is not None:
            # Compute the conditional score 
            out["mean"] = self.condition_mean(cond_fn, out, x, t, model_kwargs=model_kwargs)
        
        # sampling
        sample = out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise * temperature
        return {
            "posterior_mean": out["mean"],
            "posterior_variance": torch.exp(0.5 * out["log_variance"]),
            "eps": out["eps"],
            "sample": sample,
            "pred_xstart": out["pred_xstart"],  # TODO: this is not conditioned
        }
        
    def p_sample_loop_progressive(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        noise: Tensor=None,
        clip_denoised: bool=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress: bool=False,
        temperature: float=1.0,
    ):
        """Generate samples from the model and yield intermediate samples from each timesteps of the diffusion chain.
        Args:
            model (nn.Module): model that predicts the previous step.
            shape (Tuple[int, int, int, int]): shape of the input tensor.
            noise (Tensor): tensor of shape (B, C, H, W) representing the noise. If None, a new noise tensor is created.
            clip_denoised (bool): whether to clip the denoised output.
            denoised_fn: function that denoises the output.
            cond_fn: function that computes the gradient of a conditional log probability with respect to x.
            model_kwargs (dict): additional arguments for the model.
            device: device to use.
            progress (bool): whether to show progress bar.
            temperature (float): temperature for sampling.
        Yields:
            dict: dictionary containing the sampled x_{t-1} and the predicted x_0.
        """
        assert isinstance(shape, (tuple, list))
        
        # sample x_T
        if noise is not None:
            img = noise  # (B, C, H, W)
        else:
            img = torch.randn(shape, device=device)  # (B, C, H, W)
        indices = list(range(self.num_timesteps))[::-1]  # [T-1, T-2, ..., 0]
        
        if progress:
            from tqdm.auto import tqdm
            
            indices = tqdm(indices)
        
        for i in indices:
            t = torch.tensor([i] * shape[0]).to(device)  # (B, )
            with torch.no_grad():
                out = self.p_sample(
                    model,
                    img, 
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    temperature=temperature
                )
                yield out
                img = out["sample"]  # update x_t to x_{t-1}
        
    def p_sample_loop(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        noise: Tensor=None,
        clip_denoised: bool=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress: bool=False,
        temperature: float=1.0,
    ):
        """Generate samples from the model and return the final sample.
        Args:
            model (nn.Module): model that predicts the previous step.
            shape (Tuple[int, int, int, int]): shape of the input tensor.
            noise (Tensor): tensor of shape (B, C, H, W) representing the noise. If None, a new noise tensor is created.
            clip_denoised (bool): whether to clip the denoised output.
            denoised_fn: function that denoises the output.
            cond_fn: function that computes the gradient of a conditional log probability with respect to x.
            model_kwargs (dict): additional arguments for the model.
            device: device to use.
            progress (bool): whether to show progress bar.
            temperature (float): temperature for sampling.
        Returns:
            Tensor: tensor of shape (B, C, H, W) representing the final sample.
        """
        final: Tensor = None
        for sample in self.p_sample_loop_progressive(
            model,
            shape, 
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            temperature=temperature
        ):
            final = sample
        return final["sample"]

    def ddim_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        Sample x_{t-1} from the model using DDIM.
        Same usage as p_sample().
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)

        # Usually our model outputs epsilon, but we re-derive it
        # in case we used x_start or x_prev prediction.
        # eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])
        eps = out["eps"]

        alpha_bar = extract_into_tensor(self.alphas_cumprod, t, x.shape)
        alpha_bar_prev = extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        sigma = (
            eta
            * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
            * torch.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        # Equation 12.
        noise = torch.randn_like(x)
        mean_pred = (
            out["pred_xstart"] * torch.sqrt(alpha_bar_prev)
            + torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
        )
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )  # no noise when t == 0
        sample = mean_pred + nonzero_mask * sigma * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    def ddim_reverse_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        ★ DDIM 逆向 (Reverse / Inversion) 的核心数学 ★

        推导自 DDIM (Song et al., ICLR 2021) Equation 12 的反向:

        正向 DDIM 采样 (去噪方向, t+1 → t):
          x_t = √(ᾱ_t) · x̂₀  +  √(1-ᾱ_t) · ε̂             (1)

        逆向 DDIM (加噪方向, t → t+1) — 就是 DiCoAD 用的:
          把 x̂₀ 和 ε̂ 从式 (1) 反解出来:
            ε̂ = (x_t - √(ᾱ_t)·x̂₀) / √(1-ᾱ_t)             (2)  ← 反推噪声
            x_{t+1} = √(ᾱ_{t+1}) · x̂₀ + √(1-ᾱ_{t+1}) · ε̂    (3)  ← 用反推的噪声走向下一时刻

        其中:
          ᾱ_t   = Π_{s=1}^{t} (1-β_s)    累积干净信号系数 (alphas_cumprod)
          x̂₀    = DiT 预测的干净特征       (来自 p_mean_variance)
          ε̂     = DiT 预测的噪声           (来自 p_mean_variance 的模型输出)

        为什么 eta=0 必须?
          - DDIM 正向采样允许 η>0 引入随机性 (与 DDPM 混合)
          - 逆向必须确定性的 (η=0)，否则做不到精确的反演
          - 反演路径不唯一时，latent 的 L2 范数无法稳定反映异常程度

        参数:
          x (Tensor):  当前状态 x_t    (B, C, H, W)
          t (Tensor):  当前时间步       (B,) 例如 [2,2,2,2]
          model:       DiT 去噪网络
          返回 x_{t+1}: 下一时间步       (B, C, H, W)
        """
        assert eta == 0.0, "Reverse ODE only for deterministic path"

        # 第1步: 用 DiT 预测当前时刻的均值、方差和干净特征 x̂₀
        out = self.p_mean_variance(model, x, t,
            clip_denoised=clip_denoised, denoised_fn=denoised_fn,
            model_kwargs=model_kwargs)
        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)

        # 第2步: 从 DiT 的输出反推噪声 ε̂ = (x - √(ᾱ)·x̂₀) / √(1-ᾱ)
        #   用到的系数: sqrt_recip_alphas_cumprod = 1/√(ᾱ_t)
        #              sqrt_recipm1_alphas_cumprod = √(1/ᾱ_t - 1) = √(1-ᾱ_t)/√(ᾱ_t)
        eps = (
            extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
            - out["pred_xstart"]
        ) / extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x.shape)

        # 第3步: 用反推的噪声走向下一个时刻 t+1
        #   公式: x_{t+1} = √(ᾱ_{t+1}) · x̂₀ + √(1-ᾱ_{t+1}) · ε̂
        alpha_bar_next = extract_into_tensor(self.alphas_cumprod_next, t, x.shape)
        mean_pred = (out["pred_xstart"] * torch.sqrt(alpha_bar_next)
                     + torch.sqrt(1 - alpha_bar_next) * eps)

        return {"sample": mean_pred, "pred_xstart": out["pred_xstart"], "eps": eps}

    def ddim_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
    ):
        """
        Generate samples from the model using DDIM.
        Same usage as p_sample_loop().
        """
        final = None
        for sample in self.ddim_sample_loop_progressive(
            model,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            eta=eta,
        ):
            final = sample
        return final["sample"]

    def ddim_sample_loop_progressive(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
    ):
        """
        Use DDIM to sample from the model and yield intermediate samples from
        each timestep of DDIM.
        Same usage as p_sample_loop_progressive().
        """
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = torch.randn(*shape, device=device if device is not None else 'cpu')
        indices = list(range(self.num_timesteps))[::-1]

        if progress:
            # Lazy import so that we don't depend on tqdm.
            from tqdm.auto import tqdm

            indices = tqdm(indices)

        for i in indices:
            t = torch.tensor([i] * shape[0], device=(device if device is not None else 'cpu'))
            with torch.no_grad():
                out = self.ddim_sample(
                    model,
                    img,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    eta=eta,
                )
                yield out
                img = out["sample"]

    def _vb_terms_bpd(
        self, 
        model: nn.Module,
        x_start: Tensor,
        x_t: Tensor,
        t: Tensor,
        clip_denoised: bool=True,
        denoised_fn=None,
    ) -> dict:
        """Get a term for the variational lower-bound. The resulting units are bits.
        Args:
            model (nn.Module): model that predicts the previous step.
            x_start (Tensor): tensor of shape (B, C, H, W) representing the start step.
            x_t (Tensor): tensor of shape (B, C, H, W) representing the current step.
            t (Tensor): tensor of shape (B, ) representing the time indices.
            clip_denoised (bool): whether to clip the denoised output.
            denoised_fn: function that denoises the output.
        Returns:
            dict: dictionary containing the output and the predicted x_0.
        """
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(x_start=x_start, x_t=x_t, t=t)
        out = self.p_mean_variance(
            model,
            x_t,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn
        )
        kl = normal_kl(true_mean, true_log_variance_clipped, out["mean"], out["log_variance"])  # (B, C, H, W)
        kl = mean_flat(kl) / np.log(2.0)  # (B, )  # TODO: why log(2.0)?
        
        decoder_nll = -discretized_gaussian_log_likelihood(
            x_start, means=out["mean"], log_scales=out["log_variance"] * 0.5
        )  # (B, C, H, W)
        assert decoder_nll.shape == x_start.shape
        decoder_nll = mean_flat(decoder_nll) / np.log(2.0)  # (B, )
        
        # For the first timestep, we only have the decoder NLL
        output = torch.where((t == 0), decoder_nll, kl)  # (B, )
        return {
            "output": output,
            "pred_xstart": out["pred_xstart"],
        }
        
    def training_losses(
        self,
        model: nn.Module,
        x_start: Tensor,
        t: Tensor,
        model_kwargs=None,
        noise=None,
        geometry_loss=None,
    ) -> dict:
        """
        训练损失 — DiCoAD 训练目标: L_simple = ||ε - ε̂||²

        流程:
          1. 随机采样噪声 ε ~ N(0,I)
          2. 前向加噪: x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε     (q_sample)
          3. DiT 预测: ε̂ = DiT(x_t, t, cls_embed)
          4. 计算 MSE: L = ||ε̂ - ε||²

        为什么训练 DiT 预测噪声 ε 而不是预测 x_0?
          - 预测噪声更简单: ε 是独立同分布的 N(0,I)
          - 而 x_0 的分布很复杂 (取决于训练图像)
          - 这是 DDPM 的核心发现: Epsilon-prediction works better

        返回: {'loss': MSE_loss, 'mse': ...}
        Args:
            model (nn.Module): model that predicts the previous step.
            x_start (Tensor): tensor of shape (B, C, H, W) representing the start step.
            t (Tensor): tensor of shape (B, ) representing the time indices.
            model_kwargs (dict): additional arguments for the model.
            noise (Tensor): tensor of shape (B, C, H, W) representing the noise. If None, a new noise tensor is created.
            geometry_loss: 可选的 CCG 模块；None 时保持原始 MSE，不增加任何计算。
        Returns:
            dict: dictionary containing the loss.
        """
        if model_kwargs is None:
            model_kwargs = {}
        
        if noise is None:
            noise = torch.randn_like(x_start)  # (B, C, H, W)
        x_t = self.q_sample(x_start, t, noise)  # (B, C, H, W)
        
        terms = {}
        
        if self.loss_type == LossType.KL or self.loss_type == LossType.RESCALED_KL:
            terms["loss"] = self._vb_terms_bpd(
                model,
                x_start,
                x_t,
                t,
                **model_kwargs
            )["output"]
            if self.loss_type == LossType.RESCALED_KL:
                terms["loss"] *= self.num_timesteps  # rescale the KL loss
        elif self.loss_type == LossType.MSE or self.loss_type == LossType.RESCALED_MSE:
            model_output = model(x_t, t, **model_kwargs)

            if self.model_var_type in [
                ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE
            ]:
                B, C = x_t.shape[:2]
                assert model_output.shape == (B, C * 2, *x_t.shape[2:])
                model_mean_values, model_var_values = torch.split(model_output, C, dim=1)
                
                # learn the variance using the ELBO, but don't let it affect our mean prediction.
                frozen_out = torch.cat([model_mean_values.detach(), model_var_values], dim=1)
                terms["vb"] = self._vb_terms_bpd(
                    model=lambda *args, r=frozen_out: r,
                    x_start=x_start,
                    x_t=x_t,
                    t=t,
                    clip_denoised=False,
                )["output"]
                if self.loss_type == LossType.RESCALED_MSE:
                    terms["vb"] *= self.num_timesteps / 1000.0  # rescale the KL loss without this, the MSE term is too small than vb.
            else:
                model_mean_values = model_output
            
            target = {
                ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(
                    x_start=x_start, x_t=x_t, t=t
                )[0],
                ModelMeanType.START_X: x_start,
                ModelMeanType.EPSILON: noise,
            }[self.model_mean_type]
            assert model_mean_values.shape == target.shape == x_start.shape
            terms["mse"] = mean_flat((target - model_mean_values) ** 2)

            # CCG 需要从预测噪声还原 x_0，因此只适用于当前项目的 ε-prediction。
            if geometry_loss is not None:
                if self.model_mean_type != ModelMeanType.EPSILON:
                    raise ValueError("CCG 目前只支持 epsilon-prediction 扩散模型")
                # 使用扩散模型现有的精确公式从 x_t 和 ε̂ 还原干净特征 f̂_0。
                reconstructed_x_start = self._predict_xstart_from_eps(
                    x_t=x_t,
                    t=t,
                    eps=model_mean_values,
                )
                # ᾱ_t 是当前时刻保留的原始信号功率比例，形状可广播到特征图。
                signal_fraction = extract_into_tensor(
                    self.alphas_cumprod,
                    t,
                    x_start.shape,
                )
                # CCG 返回每个样本一个附加损失，形状与 terms["mse"] 相同。
                terms["ccg"] = geometry_loss(
                    x_start,
                    reconstructed_x_start,
                    signal_fraction,
                )

            if "vb" in terms:
                terms["loss"] = terms["mse"] + terms["vb"]
            else:
                terms["loss"] = terms["mse"]
            # 只有显式开启 CCG 时才把结构项加入总损失。
            if "ccg" in terms:
                terms["loss"] = terms["loss"] + terms["ccg"]
        else:
            raise NotImplementedError(f"Loss type {self.loss_type} not implemented.")

        return terms
