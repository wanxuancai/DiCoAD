'''
══════════════════════════════════════════════════════════════════════════════
 评估管线 — DiCoAD 推理 + 指标计算 + 可视化
══════════════════════════════════════════════════════════════════════════════

核心函数 evaluate_inv() 实现了 DiCoAD 的完整推理流程:
  图像 → backbone → f₀ → DDIM 反演 → f_T → L2 范数 → 异常热力图 → 分数

两个评估策略:
  inversion:      DDIM 反演 → L2 范数 (推荐的 DiCoAD 方案)
  reconstruction: 加噪 → 去噪重建 → MSE (基线方法)

输出指标: Image-AUROC, Pixel-AUROC, AP, PRO, F1Max, mAD

使用: 被 test.py / training.py 调用，或独立运行 python -m scripts.evaluation
'''

import os
import sys
import copy
import torch
from torch.utils.data import DataLoader

# ── 终端美化 ──
from rich.console import Console as _RConsole
from rich.panel import Panel as _RPanel
from rich.table import Table as _RTable
_console = _RConsole(highlight=False)

import numpy as np
from numpy import ndarray
import pandas as pd

from tqdm import tqdm

import time
import argparse
import yaml

from scripts.datasets import build_dataset
from scripts.models.denoiser import get_denoiser, Denoiser
from scripts.backbones import get_backbone, get_backbone_feature_shape

from skimage import measure
from sklearn.metrics import roc_auc_score, average_precision_score, auc
from scripts.utils import AverageMeter, get_device, empty_cache, max_memory_allocated, get_autocast_context

from torch.utils.data import ConcatDataset
from torch.nn import functional as F

from scripts.innovations import (
    InnovationSettings,
    ShapleyCalibratedCooperativeChannelScorer,
    aggregate_spatial_score,
    create_cta_aggregator,
    score_latent_map,
)

# ── 中文字体 / 英文切换 ──
# matplotlib 默认字体不支持中文。这里自动检测 CJK 字体, 同时保留英文回退。
import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

def _setup_plot_font():
    """自动检测 CJK 字体, 设置 matplotlib 全局字体。找到中文→中英混合, 没找到→纯英文。"""
    _CJK = ["STHeiti", "Heiti TC", "PingFang HK", "Arial Unicode MS",
            "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
    _names = {f.name for f in fm.fontManager.ttflist}
    for _f in _CJK:
        if _f in _names:
            plt.rcParams["font.sans-serif"] = [_f, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True   # 中文可用
    return False          # 无 CJK 字体

_HAS_CJK_FONT = _setup_plot_font()

# 图表标签: 有中文字体→中文, 无→英文。通过这两个函数统一取标签
def _L(cn, en):
    return cn if _HAS_CJK_FONT else en 

from scripts.adeval.eval_utils import (
    calculate_img_metrics,
    calculate_px_metrics,
    divide_by_class,
    extract_features,
    aggregate_px_values,
    SUPPORTED_METRICS
)

import logging
logger = logging.getLogger(__name__)   # 模块级 logger，不覆盖全局 basicConfig

# ── 噪声抑制 ──
import warnings
warnings.filterwarnings("ignore", message=".*MPS autocast.*")
warnings.filterwarnings("ignore", message=".*MallocStackLogging.*")
warnings.filterwarnings("ignore", message=".*Glyph.*missing.*")      # CJK 字体缺失
warnings.filterwarnings("ignore", message=".*findfont.*")            # 字体查找失败
logging.getLogger("global_logger").setLevel(logging.WARNING)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

def extract_into_tensor(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def parse_args():
    parser = argparse.ArgumentParser(description="DiCoAD Inference")
    
    parser.add_argument('--eval_strategy', type=str, default='inversion', choices=['inversion', 'reconstruction'], help='Evaluation strategy: inversion or reconstruction')
    parser.add_argument('--save_dir', type=str, default=None, help='Path to the directory contais results')
    parser.add_argument('--eval_step', type=int, default=-1, help='Number of steps for evaluation')
    parser.add_argument('--noise_step', type=int, default=8, help='Number of noise steps for evaluation')
    parser.add_argument('--use_ema_model', action='store_true', help='Use EMA model for evaluation')
    parser.add_argument('--use_best_model', action='store_true', help='Use best model for evaluation')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--category', type=str, default=None, help='Category to evaluate on')
    parser.add_argument('--visualize_samples', action='store_true', help='Visualize samples during evaluation')
    
    args = parser.parse_args()
    assert sum([args.use_best_model, args.use_ema_model]) < 2, "Please specify either --use_best_model or --use_ema_model"
    return args

def denormalize(x):
    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    x = x * imagenet_std + imagenet_mean
    return x.clamp(0, 1)

def postprocess(x):
    x = x / 2 + 0.5
    return x.clamp(0, 1)

def convert2image(x):
    if x.dim() == 3:
        return x.permute(1, 2, 0).cpu().numpy()
    elif x.dim() == 4:
        return x.permute(0, 2, 3, 1).cpu().numpy()
    else:
        return x.cpu().numpy()

def main(config, args, model=None, feature_extractor=None):
    import sys

    # ── Header ──
    S = "─" * 62
    model_id = os.path.basename(args.save_dir.rstrip("/"))
    cat_str  = args.category or config['data'].get('category', 'all')
    _console.print()
    _console.print(_RPanel.fit(
        f"模型: [bold]{model_id}[/bold]   │   类别: [bold cyan]{cat_str}[/bold cyan]   │   "
        f"策略: {args.eval_strategy}   │   DDIM: {args.eval_step} 步",
        title="[bold]DiCoAD 异常检测评估[/bold]",
        border_style="blue", padding=(0, 2)))

    # For reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    assert args.save_dir is not None, "Please provide a save directory"

    dataset_config = config['data']
    device = get_device(config['meta'].get('device', 'cuda'))

    # ── 推理批次大小 ──
    batch_size = getattr(args, 'batch_size', None) or \
                 config.get('data', {}).get('batch_size', None) or 1
    # Mac multiprocessing spawn 模式 num_workers>0 必崩 → 强制 0
    num_workers = 0 if device.type in ("cpu", "mps") else \
                  config.get('data', {}).get('num_workers', 4)
    print(f"  推理设备: {device.type}  |  批量={batch_size}  进程数={num_workers}\n")

    if args.category is not None:
        dataset_config['category'] = args.category
        dataset_config['dataset_name'] = dataset_config['dataset_name'].split('_all')[0]

    # ── 图像级评估模式：不加载 mask，跳过像素指标 ──
    # ── 数据 ──
    dataset_config['train'] = False
    dataset_config['normal_only'] = False
    dataset_config['anom_only'] = True
    anom_dataset = build_dataset(**dataset_config)
    dataset_config['anom_only'] = False
    dataset_config['normal_only'] = True
    normal_dataset = build_dataset(**dataset_config)

    is_multi_class = isinstance(normal_dataset, ConcatDataset) or isinstance(anom_dataset, ConcatDataset)
    if is_multi_class:
        anom_loader = [DataLoader(ds, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, drop_last=False)
                       for ds in anom_dataset.datasets]
        normal_loader = [DataLoader(ds, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, drop_last=False)
                         for ds in normal_dataset.datasets]
    else:
        cat = anom_dataset.category
        n_anom, n_norm = len(anom_dataset), len(normal_dataset)
        print(f"  [{cat}]  异常: {n_anom} 张  正常: {n_norm} 张  共 {n_anom+n_norm} 张\n")
        anom_loader = [DataLoader(anom_dataset, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, drop_last=False)]
        normal_loader = [DataLoader(normal_dataset, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, drop_last=False)]

    # ── 模型（若已预加载则复用，避免每个类别重复加载 5GB 权重）──
    diff_in_sh = get_backbone_feature_shape(model_type=config['backbone']['model_type'])

    if model is not None and feature_extractor is not None:
        pass  # 复用 test.py 预加载的模型和 backbone
    else:
        print(f"  {S}")
        model: Denoiser = get_denoiser(**config['diffusion'], input_shape=diff_in_sh)

        _candidates = (['model_ema_latest.pth', 'model_ema.pth'] if args.use_ema_model else
                       ['model_best.pth', 'model_best_latest.pth'] if args.use_best_model else
                       ['model_latest.pth', 'model.pth', 'model_ema_latest.pth'])
        checkpoint_path = None
        for name in _candidates:
            p = os.path.join(args.save_dir, name)
            if os.path.exists(p): checkpoint_path = p; break
        if checkpoint_path is None:
            raise FileNotFoundError(f"No checkpoint (.pth) found in {args.save_dir}")

        print(f"  加载权重: {os.path.basename(checkpoint_path)}  "
              f"({os.path.getsize(checkpoint_path)/1e9:.1f} GB)")
        model_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if 'module.' in list(model_ckpt.keys())[0]:
            model_ckpt = {k.replace('module.', ''): v for k, v in model_ckpt.items()}
        model.load_state_dict(model_ckpt, strict=True)
        model.to(device).eval()

        backbone_kwargs = config['backbone']
        feature_extractor = get_backbone(**backbone_kwargs).to(device).eval()

    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    _bb_name = config['backbone']['model_type']
    if not any(arg.startswith("复用") for arg in (getattr(args,'_reuse_note',''),)):
        print(f"  {S}")
        print(f"  DiT: {num_params:.0f}M  |  backbone: {_bb_name}")
        print(f"  {S}\n")

    # ── 评估 ──
    t0 = time.time()
    if args.eval_strategy == 'reconstruction':
        assert args.noise_step < args.eval_step
        metrics_dict = evaluate_recon(model, feature_extractor, anom_loader, normal_loader,
                                      config, diff_in_sh, "Eval",
                                      args.eval_step if args.eval_step != -1
                                      else config["evaluation"]["eval_step"],
                                      args.noise_step, device)
    else:
        metrics_dict = evaluate_inv(model, feature_extractor, anom_loader, normal_loader,
                                    config, diff_in_sh, "Eval",
                                    config["evaluation"]["eval_step"] if args.eval_step == -1
                                    else args.eval_step, device, args)

    elapsed = time.time() - t0

    # ── 结果 ──
    if is_multi_class:
        cats = list(metrics_dict.keys())
        ia = np.mean([metrics_dict[c]["I-AUROC"] for c in cats])
        pa = np.mean([metrics_dict[c]["P-AUROC"] for c in cats])
        ip = np.mean([metrics_dict[c]["I-AP"]    for c in cats])
        pp = np.mean([metrics_dict[c]["P-AP"]    for c in cats])
        i1 = np.mean([metrics_dict[c]["I-F1Max"] for c in cats])
        p1 = np.mean([metrics_dict[c]["P-F1Max"] for c in cats])
        mad = np.mean([ia, pa, ip, pp, i1, p1])
        _m_color = "green" if mad >= 0.7 else ("yellow" if mad >= 0.5 else "red")
        _console.print()
        _console.print(_RPanel.fit(
            f"Image-Level:   AUROC={ia:.4f}   AP={ip:.4f}   F1Max={i1:.4f}\n"
            f"Pixel-Level:   AUROC={pa:.4f}   AP={pp:.4f}   F1Max={p1:.4f}\n"
            f"综合得分:  [bold {_m_color}]mAD = {mad:.4f}[/bold {_m_color}]",
            title=f"[bold]多分类平均指标[/bold] ({len(cats)} 类)",
            border_style="blue", padding=(1, 2)))
    else:
        _cat_key = list(metrics_dict.keys())[0]
        avg_ms = metrics_dict[_cat_key].get("latency", 0)
        n_total = n_anom + n_norm
        avg_s = avg_ms / 1000 if avg_ms else elapsed / max(n_total, 1)
        _console.print(f"  [dim]平均每张耗时 │ {avg_s:.2f} 秒    共 {n_total} 张[/dim]")

    print(f"\n  总耗时: {int(elapsed//60)} 分 {int(elapsed%60)} 秒\n")
        
    
def init_denoiser(num_inference_steps, device, config, in_sh, inherit_model=None):
    """创建推理用去噪器。
    GPU: 复制一份模型（两份内存）。
    CPU/MPS: 不复制模型，只修改采样步数（省一份权重内存）。
    """
    import gc
    config["diffusion"]["num_sampling_steps"] = str(num_inference_steps)

    if device.type in ("cpu", "mps") and inherit_model is not None:
        # 不复制模型，直接改采样步数（Mac 内存不够两份 5GB）
        from scripts.diffusion import create_diffusion
        inherit_model.num_sampling_steps = str(num_inference_steps)
        inherit_model.sample_diffusion = create_diffusion(
            timestep_respacing=str(num_inference_steps), noise_schedule='linear')
        return inherit_model

    model: Denoiser = get_denoiser(**config['diffusion'], input_shape=in_sh)
    if inherit_model is not None:
        for p, p_inherit in zip(model.parameters(), inherit_model.parameters()):
            p.data.copy_(p_inherit.data)
    model.to(device).eval()
    return model

def calculate_log_pdf(x):
    """
    计算标准高斯分布 N(0, I) 的对数概率密度: log p(x)

    公式:
      log p(x) = -½ Σ ( xᵢ² + log(2π) )
               = -½ ( ||x||²₂ + D·log(2π) )     其中 D 是所有维度总数

    这段代码分两步:
      (1) 逐元素: log p(xᵢ) = -½ · (xᵢ² + log(2π))
      (2) 求和:    sum over (C, H, W) → 每个样本一个标量 log-likelihood

    为什么用 log_pdf 作为辅助分数?
      - DiCoAD 假设 f_T 服从 N(0,I)。对正常图, latents 接近高斯, log_pdf 大 (即 -nll 小)
      - 异常图的 latents 偏离高斯 → log_pdf 小 → nll (= -log_pdf) 大 → 异常分数大

    返回:
      (B,) 每个样本的 log-likelihood。负值, 越大越接近标准高斯。
    """
    ll = -0.5 * (x ** 2 + np.log(2 * np.pi))   # 逐元素高斯 log-prob: -½(x² + log(2π))
    ll = ll.sum(dim=(1, 2, 3))                  # 通道+空间求和 → (B,) 每个样本一个数
    return ll

def calculate_log_pdf_spatial(x):
    # Calculate log pdf for each spatial dimension
    ll = -0.5 * (x ** 2 + np.log(2 * np.pi))
    ll = ll.sum(dim=1)  # Sum over the channel dimension
    return ll

@torch.no_grad()
def evaluate_recon(denoiser, feature_extractor, anom_loaders, normal_loaders, config, in_sh, epoch, eval_step, noise_step, device):
    denoiser.eval()
    feature_extractor.eval()
    
    eval_denoiser = init_denoiser(eval_step, device, config, in_sh, inherit_model=denoiser)
    roc_dict = {}
    for normal_loader, anom_loader in zip(normal_loaders, anom_loaders):
        category = anom_loader.dataset.category if hasattr(anom_loader.dataset, 'category') else 'unknown'
        logger.info(f"[{category}] Evaluating on {len(anom_loader)} anomalous samples and {len(normal_loader)} normal samples")
        
        
        
        losses = []
        mses = []
        mses_sp = []
        noise_steps = torch.tensor([noise_step] * 1, device=device, dtype=torch.long)
        noise = torch.randn((1, *in_sh), device=device, dtype=torch.float32)
        for i, batch in enumerate(normal_loader):
            images = batch["samples"].to(device)
            labels = batch["clslabels"].to(device)
            
            features, features_list = feature_extractor(images)
            loss = denoiser(features, labels)
            losses.append(loss.cpu().numpy())
            
            # Perturb to x_t
            x_t = eval_denoiser.q_sample(features, noise_steps, noise=noise)
            
            # Reconstruct
            x_rec = eval_denoiser.denoise_from_intermediate(x_t, noise_steps, labels, sampler="ddim")
            
            mse = torch.mean((x_rec - features) ** 2, dim=(1, 2, 3))  # (bs, )
            min_mse_spatial = mse.view(mse.shape[0], -1).min(dim=1)[0]  # (bs, )
            max_mse_spatial = mse.view(mse.shape[0], -1).max(dim=1)[0]  # (bs, )
            mse_sp = torch.abs(min_mse_spatial - max_mse_spatial)  # (bs, )
            mses_sp.extend(mse_sp.cpu().numpy())
            mses.extend(mse.cpu().numpy())
        
        for i, batch in enumerate(anom_loader):
            images = batch["samples"].to(device)
            labels = batch["clslabels"].to(device)
            
            features, features_list = feature_extractor(images)
            loss = denoiser(features, labels)
            losses.append(loss.cpu().numpy())
            
            # Perturb to x_t
            x_t = eval_denoiser.q_sample(features, noise_steps, noise=noise)
            
            # Reconstruct
            x_rec = eval_denoiser.denoise_from_intermediate(x_t, noise_steps, labels, sampler="ddim")
            
            mse = torch.mean((x_rec - features) ** 2, dim=(1, 2, 3))
            min_mse_spatial = mse.view(mse.shape[0], -1).min(dim=1)[0]  # (bs, )
            max_mse_spatial = mse.view(mse.shape[0], -1).max(dim=1)[0]  # (bs, )
            mse_sp = torch.abs(min_mse_spatial - max_mse_spatial)  # (bs, )
            mses_sp.extend(mse_sp.cpu().numpy())
            mses.extend(mse.cpu().numpy())
            
        losses = np.array(losses)
        logger.info(f"[{category}] 损失 Loss: {losses.mean():.4f} at epoch {epoch}")
        mses = np.array(mses)
        logger.info(f"[{category}] MSE: {mses.mean():.4f} at epoch {epoch}")
        
        normal_mses = mses[:len(normal_loader.dataset)]
        anomaly_mses = mses[len(normal_loader.dataset):]
        normal_mses_sp = mses_sp[:len(normal_loader.dataset)]
        anomaly_mses_sp = mses_sp[len(normal_loader.dataset):]
        normal_mses = np.array(normal_mses)
        anomaly_mses = np.array(anomaly_mses)
        normal_mses_sp = np.array(normal_mses_sp)
        anomaly_mses_sp = np.array(anomaly_mses_sp)
        mses_min = np.min([normal_mses.min(), anomaly_mses.min()])
        mses_max = np.max([normal_mses.max(), anomaly_mses.max()])
        mses_sp_min = np.min([normal_mses_sp.min(), anomaly_mses_sp.min()])
        mses_sp_max = np.max([normal_mses_sp.max(), anomaly_mses_sp.max()])
        eps = 1e-8
        normal_mses = (normal_mses - mses_min) / (mses_max - mses_min + eps)
        anomaly_mses = (anomaly_mses - mses_min) / (mses_max - mses_min + eps)
        normal_mses_sp = (normal_mses_sp - mses_sp_min) / (mses_sp_max - mses_sp_min + eps)
        anomaly_mses_sp = (anomaly_mses_sp - mses_sp_min) / (mses_sp_max - mses_sp_min + eps)

        y_true = np.concatenate([np.zeros(len(normal_mses)), np.ones(len(anomaly_mses))])
        normal_scores = normal_mses + normal_mses_sp
        anomaly_scores = anomaly_mses + anomaly_mses_sp
        y_score = np.concatenate([normal_scores, anomaly_scores])
        from sklearn.metrics import roc_auc_score
    
        roc_auc = roc_auc_score(y_true, y_score)
        roc_dict[category] = roc_auc
        
        logger.info(f"[{category}] AUROC: {roc_auc:.4f} at epoch {epoch}")
        
    logger.info("评估完成")
    return roc_dict

# ═══════════════════════════════════════════════════════════════════════════
#  核心评估函数：DiCoAD 基于反演的异常检测（反演评分流程）
# ═══════════════════════════════════════════════════════════════════════════
# 完整数据流:
#   输入图像 (3,256,256)
#     │
#     ▼ backbone (EfficientNet-b4, 冻结)
#   特征图 f₀ (272,16,16)   ← 扩散模型的输入不是原始图像！
#     │
#     ▼ DDIM 反演 (确定性逆向扩散, eta=0)
#   潜在变量 f_T = latents (272,16,16)   ← 沿扩散过程走的 T 步
#     │
#     ▼ 逐通道 L2 范数
#   异常热力图 (16,16) → 双线性上采样 → (256,256)
#     │
#     ▼ 空间范围 score = max(热力图) - min(热力图)
#   图像级异常分数 (标量)
#
# 为什么「反演」能检测异常?
#   - 扩散模型只在正常样本上训练：它学的是「正常特征经过噪声过程后应该长什么样」
#   - 正常图：f₀ 在训练分布内 → DDIM 反演得到的 f_T 服从标准高斯，L2 范数集中
#   - 异常图：f₀ 偏离训练分布 → 反演后的 f_T 偏离标准高斯，某些位置 L2 显著增大
#   - 不需要「重建-对比」这一步（Reconstruction-Free），直接靠 latent 的范数判断
# ═══════════════════════════════════════════════════════════════════════════
def _get_innovation_value(args, config, name, default):
    """优先读取入口参数，缺失时回退到训练配置中的创新设置。"""
    if args is not None and hasattr(args, name):
        return getattr(args, name)
    return config.get("innovations", {}).get(name, default)


def _build_innovation_settings(args, config):
    """把 train.py/test.py 的布尔开关整理成统一推理设置。"""
    spec = _get_innovation_value(args, config, "innovations", None)
    if spec is None:
        spec = config.get("innovations", {}).get("eval_spec", "none")
    return InnovationSettings.from_spec(
        spec,
        shapley_covariance_shrinkage=_get_innovation_value(
            args, config, "shapley_covariance_shrinkage", 0.1
        ),
        shapley_positive_only=_get_innovation_value(
            args, config, "shapley_positive_only", True
        ),
        cta_tail_ratio=_get_innovation_value(
            args, config, "cta_tail_ratio", 0.05
        ),
        cta_coherence_weight=_get_innovation_value(
            args, config, "cta_coherence_weight", 1.0
        ),
        cta_global_weight=_get_innovation_value(
            args, config, "cta_global_weight", 0.0
        ),
        cta_connectivity=_get_innovation_value(
            args, config, "cta_connectivity", 8
        ),
    )


@torch.no_grad()
def _fit_shapley_reference_scorer(
    eval_denoiser,
    feature_extractor,
    config,
    category,
    device,
    settings,
    args,
):
    """只使用当前类别的正常训练集拟合 SCCS 参考统计量。"""
    # 默认使用 32 张正常训练图估计通道均值与协方差。
    reference_size = int(
        _get_innovation_value(args, config, "shapley_reference_samples", 32)
    )
    if reference_size < 1:
        raise ValueError("shapley_reference_samples 必须至少为 1")

    # evaluation.main 会把 data 配置切到 test，因此这里深拷贝后恢复 train split。
    reference_config = copy.deepcopy(config["data"])
    reference_config["dataset_name"] = reference_config["dataset_name"].split(
        "_all"
    )[0]
    reference_config["category"] = category
    reference_config["train"] = True
    reference_config.pop("anom_only", None)
    reference_config.pop("normal_only", None)

    # 三个数据集的 train split 都只包含正常样本。
    reference_dataset = build_dataset(**reference_config)
    if len(reference_dataset) == 0:
        raise ValueError(f"类别 {category} 的正常训练集为空，无法拟合 SCCS")

    # CPU/MPS 固定单进程，避免 macOS DataLoader spawn 问题。
    requested_batch = getattr(args, "batch_size", None) if args is not None else None
    reference_batch_size = min(
        reference_size,
        int(requested_batch or config["data"].get("batch_size", 1)),
    )
    reference_batch_size = max(1, reference_batch_size)
    num_workers = 0 if device.type in ("cpu", "mps") else config["data"].get(
        "num_workers", 4
    )
    reference_loader = DataLoader(
        reference_dataset,
        batch_size=reference_batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    # 收集当前模型反演得到的正常 z_T，达到设定数量后立即停止。
    reference_latents = []
    collected = 0
    for batch in reference_loader:
        images = batch["samples"].to(device)
        labels = batch["clslabels"].to(device)
        with get_autocast_context(device, dtype=torch.bfloat16):
            features, _ = feature_extractor(images)
            start_t = torch.zeros(images.shape[0], device=device, dtype=torch.long)
            latents = eval_denoiser.ddim_reverse_sample(
                features, start_t, labels, eta=0.0
            )

        # 最后一批只保留尚缺的数量，避免超过 reference_size。
        remaining = reference_size - collected
        latents = latents[:remaining].detach().cpu()
        reference_latents.append(latents)
        collected += latents.shape[0]
        if collected >= reference_size:
            break

    # SCCS 在 CPU float64 上拟合统计量，完成后移动到实际推理设备。
    scorer = ShapleyCalibratedCooperativeChannelScorer(
        torch.cat(reference_latents, dim=0),
        covariance_shrinkage=settings.shapley_covariance_shrinkage,
        eps=settings.shapley_eps,
        positive_only=settings.shapley_positive_only,
    ).to(device)
    print(f"  [{category}] SCCS 正常参考: {collected} 张训练图")
    return scorer


@torch.no_grad()
def evaluate_inv(denoiser, feature_extractor, anom_loaders, normal_loaders, config, in_sh, epoch, eval_step, device, args=None):
    """
    DiCoAD 反演异常检测评估。

    参数:
        denoiser (Denoiser):        训练好的扩散去噪模型（DiT）
        feature_extractor (nn.Module): backbone 特征提取器，冻结
        anom_loaders (list[DataLoader]): 异常样本 DataLoader 列表
        normal_loaders (list[DataLoader]): 正常样本 DataLoader 列表
        config (dict):              YAML 配置
        in_sh (tuple):              backbone 输出特征形状 (C,H,W)
        epoch:                      当前 epoch 编号（仅用于日志）
        eval_step (int):            DDIM 反演步数（4=快, 10=精细）
        device (torch.device):      推理设备
        args:                       命令行参数（包含 visualize_samples 开关等）

    返回:
        metrics_dict (dict):  {类别名: {I-AUROC, P-AUROC, I-AP, P-AP, PRO, I-F1Max, P-F1Max, mAD, latency, memory}}
    """
    denoiser.eval()
    feature_extractor.eval()

    eval_denoiser = init_denoiser(eval_step, device, config, in_sh, inherit_model=denoiser)

    # 推理创新通过入口布尔开关组合；none 时完整保持原始 L2 + max-min。
    innovation_settings = _build_innovation_settings(args, config)
    cta_aggregator = None
    if innovation_settings.cta_aggregation:
        cta_aggregator = create_cta_aggregator(
            innovation_settings,
            expected_size=(in_sh[-2], in_sh[-1]),
        ).to(device)
    print(f"  推理创新: {innovation_settings.spec}")

    metrics_dict = {}
    for normal_loader, anom_loader in zip(normal_loaders, anom_loaders):

        samples_dict = {}
        category = anom_loader.dataset.category if hasattr(anom_loader.dataset, 'category') else 'unknown'
        if category not in metrics_dict:
            metrics_dict[category] = {}
        if category not in samples_dict:
            samples_dict[category] = {}
        logger.info(f"[{category}] 异常样本: {len(anom_loader.dataset)}  正常样本: {len(normal_loader.dataset)}")

        # 每个类别单独使用自己的正常训练集拟合 SCCS 通道统计量。
        shapley_scorer = None
        if innovation_settings.sccs_scoring:
            shapley_scorer = _fit_shapley_reference_scorer(
                eval_denoiser,
                feature_extractor,
                config,
                category,
                device,
                innovation_settings,
                args,
            )



        # start_t 在每个 batch 内按实际样本数创建，兼容任意 BATCH_SIZE 和最后一批。
        normal_diffs = []
        normal_nlls = []
        normal_maps = []
        normal_gt_masks = []
        normal_files = []       # 每张正常图的文件名
        losses = []
        time_meter = AverageMeter()    # 计时器：统计每张图的推理耗时
        memory_meter = AverageMeter()  # 内存计数器：记录峰值显存/内存
        c = 0

        # ── 遍历所有正常样本，做 DDIM 反演 ──
        #
        # ╔══════════════════════════════════════════════════════════════════════╗
        # ║  DiCoAD 推理公式 — 每一步都在干什么                                   ║
        # ╠══════════════════════════════════════════════════════════════════════╣
        # ║                                                                      ║
        # ║  ① 特征提取:                                                         ║
        # ║     f₀ = backbone(I)              I∈R^(3×256×256) → f₀∈R^(272×16×16) ║
        # ║                                                                      ║
        # ║  ② DDIM 确定性反演 (Reverse Diffusion, eta=0):                         ║
        # ║     f_{t+1} = √(ᾱ_{t+1}) · f̂₀  +  √(1-ᾱ_{t+1}) · ε̂                  ║
        # ║     where:                                                            ║
        # ║       f̂₀ = (f_t - √(1-ᾱ_t)·ε̂) / √(ᾱ_t)         ← 预测的干净特征    ║
        # ║       ε̂  = DiT(f_t, t, cls_embed)              ← DiT 预测的噪声     ║
        # ║       ᾱ_t = Π_{s=1}^{t} (1-β_s)                ← t 时刻的累积信噪比  ║
        # ║     走 EVAL_STEP 步 (如 4 步): t=0 → t=1 → t=2 → t=3 → f_T          ║
        # ║                                                                      ║
        # ║  ③ 异常热力图 = L2 范数 (逐空间位置):                                 ║
        # ║     A(i,j) = ||f_T(:, i, j)||₂                                       ║
        # ║            = sqrt( Σ_c f_T[c, i, j]² )                                ║
        # ║     A ∈ R^(16×16) → bilinear upsample → R^(H×W)                     ║
        # ║                                                                      ║
        # ║  ④ 图像级异常分数:                                                    ║
        # ║     s = A_max - A_min  ∈ R                                           ║
        # ║     正常图: A 整体低且均匀 → s 小                                     ║
        # ║     异常图: 缺陷区域 A 显著高于背景 → s 大                            ║
        # ║                                                                      ║
        # ║  ⑤ 联合分数:                                       ║
        # ║     S_final = s_diff (归一化) + s_nll (归一化)                        ║
        # ║     s_diff = max - min 范围的差异度量                                 ║
        # ║     s_nll  = -log p(f_T; N(0,I))  ← 偏离高斯的程度                   ║
        # ║                                                                      ║
        # ╚══════════════════════════════════════════════════════════════════════╝
        org_h = org_w = 256    # 兜底值（正常样本为0时不崩溃）
        _total_norm = len(normal_loader)
        _t0_norm = time.perf_counter()
        for _bi, batch in enumerate(normal_loader):
            _pct = (_bi + 1) / _total_norm * 100
            _bar = "█" * int(_pct // 5) + "░" * (20 - int(_pct // 5))
            _elapsed = time.perf_counter() - _t0_norm
            _eta = _elapsed / (_bi + 1) * (_total_norm - _bi - 1) if _bi > 0 else 0
            _fn = os.path.basename(batch["filenames"][0])      # 当前文件名

            print(f"\r  正常 [{_bar}] {_pct:.0f}% ({_bi+1}/{_total_norm})  "
                  f"{int(_elapsed//60)}m{int(_elapsed%60)}s/{int(_eta//60)}m{int(_eta%60)}s  {_fn:<30s}",
                  end="", flush=True)

            images = batch["samples"].to(device)         # (B, 3, 256, 256) 归一化图像
            org_h, org_w = images.shape[2], images.shape[3]
            paths = batch["filenames"]                    # 图片文件路径
            labels = batch["clslabels"].to(device)        # 类别编号 (B,)，用于 DiT 的条件嵌入
            anom_labels = batch["labels"]                 # 真实标签: 0=正常, 1=异常
            normal_gt_masks.append(batch["masks"])        # GT 像素标注

            s_time = time.perf_counter()
            # ① backbone 提取特征 f₀: 冻结参数，只做前向
            #    EfficientNet-b4 输出多层特征 → BackboneWrapper 多尺度融合 → (B,272,16,16)
            features, _ = feature_extractor(images)

            # ② DDIM 确定性反演 (eta=0): f₀ 沿扩散逆向走 EVAL_STEP 步 → f_T
            #    autocast 混合精度可以加速，但 MPS 只支持 bfloat16 (PyTorch 2.5 限制)
            with get_autocast_context(device, dtype=torch.bfloat16):
                start_t = torch.zeros(
                    features.shape[0], device=device, dtype=torch.long
                )
                latents_last = eval_denoiser.ddim_reverse_sample(
                    features, start_t, labels, eta=0.0
                )
            # latents_last = f_T 形状 (B, 272, 16, 16)
            # 对于正常图: f_T ~ N(0, I)，每个元素接近标准高斯，L2 范数集中在 √272≈16.5
            # 对于异常图: f_T 偏离 N(0, I)，某些通道/位置 L2 显著增大

            # ③ 通道评分：关闭 SCCS 时为原始 L2，开启时为 Shapley 协作通道评分。
            #    两种路径都输出原生异常图 (B,16,16)。
            native_anomaly_map = score_latent_map(
                latents_last,
                innovation_settings,
                shapley_scorer=shapley_scorer,
            )

            # ④ 每个样本的图像级异常分数 — 两种互补度量:
            #
            #   (a) 空间差异分数 s_diff = max(A) - min(A)
            #       正常图: A(i,j) 整体均匀 → range 小
            #       异常图: 缺陷区域 A↑ → range 大
            diffs = aggregate_spatial_score(
                native_anomaly_map,
                innovation_settings,
                cta_aggregator=cta_aggregator,
            )
            #
            #   (b) 负对数似然 s_nll = -log p(f_T | N(0,I))
            #       f_T 越接近标准高斯 → log_pdf 越大 → nll 越小
            #       异常图 f_T 偏离高斯 → log_pdf 小 → nll 大
            nll = calculate_log_pdf(latents_last.cpu()) * -1
            e_time = time.perf_counter()
            time_meter.update(e_time - s_time, n=1)

            normal_map = F.interpolate(
                native_anomaly_map.unsqueeze(1),
                size=(org_h, org_w),
                mode='bilinear',
                align_corners=False,
            ).squeeze(1)
            normal_maps.append(normal_map.cpu().numpy())
            normal_nlls.extend(nll.cpu().numpy())
            normal_diffs.extend(diffs.cpu().numpy())
            normal_files.extend(paths)         # 记录文件名

            memory_meter.update(
                max_memory_allocated(device) / (1024 * 1024), n=latents_last.shape[0]
            )

            # Save the samples for visualization
            org_imgs = images.cpu()
            org_imgs = denormalize(org_imgs)
            org_imgs = convert2image(org_imgs)
            normal_map = normal_map.cpu().numpy()
            for i in range(len(org_imgs)):
                samples_dict[f"{category}"].update({
                    f"{paths[i]}": {
                        "image": org_imgs[i],
                        "anomaly_map": normal_map[i],
                        "gt_mask": batch["masks"][i].cpu().numpy()
                    }
                })
                if anom_labels[i] == 1:
                    logger.info(f"Found anomalous sample: {paths[i]}")

        print()  # 正常样本进度条换行

        anomaly_diffs = []
        anomaly_nlls = []
        anomaly_maps = []
        anomaly_gt_masks = []
        anomaly_files = []      # 每张异常图的文件名
        
        _total_anom = len(anom_loader)
        _t0_anom = time.perf_counter()
        for _bi, batch in enumerate(anom_loader):
            _pct = (_bi + 1) / _total_anom * 100
            _bar = "█" * int(_pct // 5) + "░" * (20 - int(_pct // 5))
            _fn = os.path.basename(batch["filenames"][0])
            _elapsed = time.perf_counter() - _t0_anom
            _eta = _elapsed / (_bi + 1) * (_total_anom - _bi - 1) if _bi > 0 else 0
            print(f"\r  异常 [{_bar}] {_pct:.0f}%  ({_bi+1}/{_total_anom})  "
                  f"{int(_elapsed//60)}m{int(_elapsed%60)}s/{int(_eta//60)}m{int(_eta%60)}s  {_fn:<30s}",
                  end="", flush=True)
            images = batch["samples"].to(device)
            labels = batch["clslabels"].to(device)
            anomaly_gt_masks.append(batch["masks"])
            anom_labels = batch["labels"]
            paths = batch["filenames"]                    # 图片文件路径

            s_time = time.perf_counter()
            features, _ = feature_extractor(images)

            with get_autocast_context(device, dtype=torch.bfloat16):
                start_t = torch.zeros(
                    features.shape[0], device=device, dtype=torch.long
                )
                latents_last = eval_denoiser.ddim_reverse_sample(
                    features, start_t, labels, eta=0.0
                )
            native_anomaly_map = score_latent_map(
                latents_last,
                innovation_settings,
                shapley_scorer=shapley_scorer,
            )
            diffs = aggregate_spatial_score(
                native_anomaly_map,
                innovation_settings,
                cta_aggregator=cta_aggregator,
            )
            nll = calculate_log_pdf(latents_last.cpu()) * -1
            e_time = time.perf_counter()
            
            time_meter.update(e_time - s_time, n=1)
    
            anomaly_map = F.interpolate(
                native_anomaly_map.unsqueeze(1),
                size=(org_h, org_w),
                mode='bilinear',
                align_corners=False,
            ).squeeze(1)
            anomaly_maps.append(anomaly_map.cpu().numpy())
            anomaly_nlls.extend(nll.cpu().numpy())
            anomaly_diffs.extend(diffs.cpu().numpy())
            anomaly_files.extend(paths)        # 记录文件名

            memory_meter.update(
                max_memory_allocated(device) / (1024 * 1024), n=latents_last.shape[0]
            )

            # Save the samples for visualization
            org_imgs = images.cpu()
            org_imgs = denormalize(org_imgs)
            org_imgs = convert2image(org_imgs)
            anomaly_map = anomaly_map.cpu().numpy()
            for i in range(len(org_imgs)):
                samples_dict[f"{category}"].update({
                    f"{paths[i]}": {
                        "image": org_imgs[i],
                        "anomaly_map": anomaly_map[i],
                        "gt_mask": batch["masks"][i].cpu().numpy()
                    }
                })
                
                if anom_labels[i] == 0:
                    logger.info(f"Found normal sample: {paths[i]}")

        print()  # 异常样本进度条换行

        logger.info(f"[{category}] 平均每张耗时: {time_meter.avg*1000:.4f} [ms]")
        logger.info(f"[{category}] 平均内存占用: {memory_meter.avg:.2f} [MB]")
        metrics_dict[category]["latency"] = time_meter.avg * 1000  # Convert to milliseconds
        metrics_dict[category]["memory"] = memory_meter.avg  # in MB
        
        normal_diffs = np.array(normal_diffs)
        anomaly_diffs = np.array(anomaly_diffs)
        normal_nlls = np.array(normal_nlls)
        anomaly_nlls = np.array(anomaly_nlls)
        normal_maps = np.concatenate(normal_maps, axis=0)
        anomaly_maps = np.concatenate(anomaly_maps, axis=0)
        normal_gt_masks = torch.cat(normal_gt_masks, dim=0)
        anomaly_gt_masks = torch.cat(anomaly_gt_masks, dim=0)

        # ── Min-Max 归一化 —— 把两种分数都压缩到 [0,1] 区间 ──
        # 为什么归一化?
        #   s_diff 和 s_nll 的量纲/尺度不同 (L2 range vs log-likelihood)
        #   归一化后两者都在 [0,1]，相加才有意义，避免一个主导另一个
        # ⚠ 保存原始值供 per_image CSV 使用（归一化会覆盖变量）
        _diff_raws_all = np.concatenate([normal_diffs, anomaly_diffs])
        _nll_raws_all  = np.concatenate([normal_nlls, anomaly_nlls])
        diffs_min = np.min([normal_diffs.min(), anomaly_diffs.min()])
        diffs_max = np.max([normal_diffs.max(), anomaly_diffs.max()])
        nlls_min = np.min([normal_nlls.min(), anomaly_nlls.min()])
        nlls_max = np.max([normal_nlls.max(), anomaly_nlls.max()])
        eps = 1e-8
        # s_diff_norm = (s_diff - min) / (max - min)  →  [0, 1]
        normal_diffs = (normal_diffs - diffs_min) / (diffs_max - diffs_min + eps)
        anomaly_diffs = (anomaly_diffs - diffs_min) / (diffs_max - diffs_min + eps)
        normal_nlls = (normal_nlls - nlls_min) / (nlls_max - nlls_min + eps)
        anomaly_nlls = (anomaly_nlls - nlls_min) / (nlls_max - nlls_min + eps)

        # ── ⑤ 联合异常分数 (Weighted sum of normalized scores) ──
        #   y_score[i] = α * s_diff_norm[i] + s_nll_norm[i]
        #   α 控制空间分支（SCCS/CTA）相对 NLL 的权重
        #   正常: 两个都小 → y_score 小
        #   异常: 至少一个大 → y_score 大
        _fusion_alpha = float(_get_innovation_value(args, config, "fusion_alpha", 1.0))
        y_true = np.concatenate([np.zeros(len(normal_diffs)), np.ones(len(anomaly_diffs))])
        normal_scores = _fusion_alpha * normal_diffs + normal_nlls
        anomaly_scores = _fusion_alpha * anomaly_diffs + anomaly_nlls
        y_score = np.concatenate([normal_scores, anomaly_scores])
        img_metrics = calculate_img_metrics(
            gt_labels=y_true,
            pred_scores=y_score,
            metrics=['img_auroc', 'img_aupr', 'img_f1max', 'img_ap'],
        )
        img_auroc = img_metrics["img_auroc"]
        img_ap = img_metrics["img_ap"]
        img_f1max = img_metrics["img_f1max"]
        
        metrics_dict[category]["I-AUROC"] = img_auroc
        metrics_dict[category]["I-AP"] = img_ap
        metrics_dict[category]["I-F1Max"] = img_f1max
        
        # Calculate Metics for pixel-level
        y_true_px = np.concatenate([
            normal_gt_masks.cpu().numpy().flatten(),
            anomaly_gt_masks.cpu().numpy().flatten()
        ])
        y_true_map = np.concatenate([
            normal_gt_masks.cpu().squeeze(1).numpy(),
            anomaly_gt_masks.cpu().squeeze(1).numpy()
        ])
        y_true_map = np.where(y_true_map > 0., 1, 0)  # Convert masks to binary
        y_score_map = np.concatenate([
            normal_maps, 
            anomaly_maps
        ])
        y_true_px = np.where(y_true_px > 0., 1, 0)  # Convert masks to binary
        
        px_metrics = calculate_px_metrics(
            gt_masks=y_true_map,
            pred_scores=y_score_map,
            metrics=['px_auroc', 'px_aupr', 'px_f1max', 'px_ap', 'px_aupro']
        )
        px_auroc = px_metrics["px_auroc"]
        px_ap = px_metrics["px_ap"]
        px_f1max = px_metrics["px_f1max"]
        px_pro = px_metrics["px_aupro"]
        
        metrics_dict[category]["P-AUROC"] = px_auroc
        metrics_dict[category]["P-AP"] = px_ap
        metrics_dict[category]["PRO"] = px_pro
        metrics_dict[category]["P-F1Max"] = px_f1max
        # ═══════════════════════════════════════════════════════════════
        # mAD (mean Anomaly Detection score) — DiCoAD 的综合指标
        # mAD = (I-AUROC + P-AUROC + I-AP + P-AP + PRO + I-F1 + P-F1) / 7
        # 把图像级和像素级的 7 个指标取平均，一个数概括模型整体性能
        # AUROC: 排序能力 (1=完美, 0.5=随机)
        # AP:    精度-召回曲线下面积
        # PRO:   Per-Region Overlap (缺陷区域级别的重叠率)
        # F1:    最优阈值下的精确率-召回率调和平均
        mad = np.mean([img_auroc, px_auroc, img_ap, px_ap, px_pro, img_f1max, px_f1max])
        metrics_dict[category]["mAD"] = mad
        
        logger.info(f"[{category}] 图像级 AUROC: {img_auroc:.4f} at {epoch}")
        logger.info(f"[{category}] 像素级 AUROC: {px_auroc:.4f} at {epoch}")
        logger.info(f"[{category}] 图像级 AP: {img_ap:.4f} at {epoch}")
        logger.info(f"[{category}] 像素级 AP: {px_ap:.4f} at {epoch}")
        logger.info(f"[{category}] PRO: {px_pro:.4f} at {epoch}")
        logger.info(f"[{category}] 图像级 F1Max: {img_f1max:.4f} at {epoch}")
        logger.info(f"[{category}] 像素级 F1Max: {px_f1max:.4f} at {epoch}")
        logger.info(f"[{category}] 综合得分 mAD: {mad:.4f} at {epoch}")
        # MPS empty_cache 很慢，只在 CUDA 上调用（CUDA 需要释放显存碎片）

        # ═══════════════════════════════════════════════════════════════════
        #  终端结果展示 — 图像级 + 像素级分区
        # ═══════════════════════════════════════════════════════════════════
        # ── Rich 面板输出指标 ──
        _i_color = "green" if img_auroc >= 0.8 else ("yellow" if img_auroc >= 0.5 else "red")
        _p_color = "green" if px_auroc >= 0.8 else ("yellow" if px_auroc >= 0.5 else "red")
        _m_color = "green" if mad >= 0.7 else ("yellow" if mad >= 0.5 else "red")

        _console.print()
        _console.print(_RPanel.fit(
            f"AUROC = [bold {_i_color}]{img_auroc:.4f}[/bold {_i_color}]   "
            f"AP = [bold {_i_color}]{img_ap:.4f}[/bold {_i_color}]   "
            f"F1Max = [bold {_i_color}]{img_f1max:.4f}[/bold {_i_color}]",
            title="[bold]Image-Level[/bold] — 图像级指标（整张图是否异常）",
            border_style="blue", padding=(0, 2)))

        _console.print(_RPanel.fit(
            f"AUROC = [bold {_p_color}]{px_auroc:.4f}[/bold {_p_color}]   "
            f"AP = [bold {_p_color}]{px_ap:.4f}[/bold {_p_color}]   "
            f"PRO = [bold {_p_color}]{px_pro:.4f}[/bold {_p_color}]   "
            f"F1Max = [bold {_p_color}]{px_f1max:.4f}[/bold {_p_color}]",
            title="[bold]Pixel-Level[/bold] — 像素级指标（缺陷定位是否准确）",
            border_style="blue", padding=(0, 2)))

        _n_total = _total_norm + _total_anom
        _lat = metrics_dict[category]["latency"]
        _mem = metrics_dict[category]["memory"]

        _console.print(_RPanel.fit(
            f"[bold {_m_color}]mAD = {mad:.4f}[/bold {_m_color}]  "
            f"({_n_total} 张图  |  平均 {_lat/1000:.2f}s/张  |  内存 {_mem:.0f} MB)",
            title="[bold]综合得分[/bold] (Image+Pixel 七指标均值)",
            border_style="magenta", padding=(0, 2)))

        # ═══════════════════════════════════════════════════════════════════
        #  评估报告 — 按子目录整理输出
        # ═══════════════════════════════════════════════════════════════════
        import json as _json, csv as _csv
        from PIL import Image as _PILImage

        _root = config.get("logging", {}).get("save_dir", "output/test")

        # 子目录 — 多类评估时每个类别独立隔离，防止 overwrite
        _prefix = f"{category}/" if _total_norm + _total_anom > 1 else ""
        _dir_data   = os.path.join(_root, f"{_prefix}per_image")
        _dir_maps   = os.path.join(_root, f"{_prefix}anomaly_maps")
        _dir_viz    = os.path.join(_root, f"{_prefix}visualizations")
        for _d in [_dir_data, _dir_maps, _dir_viz]:
            os.makedirs(_d, exist_ok=True)

        # ── 合并正常+异常数据 ──
        _all_diffs  = list(normal_diffs) + list(anomaly_diffs)
        _all_nlls   = list(normal_nlls) + list(anomaly_nlls)
        _all_maps   = list(normal_maps) + list(anomaly_maps)
        _all_files  = list(normal_files) + list(anomaly_files)
        _all_labels = [0]*len(normal_diffs) + [1]*len(anomaly_diffs)
        _total = len(_all_diffs)

        # ── per_image/per_image.json + per_image/per_image.csv ──
        _per_image = []
        for _idx in range(_total):
            _diff_raw = float(_diff_raws_all[_idx])
            _nll_raw  = float(_nll_raws_all[_idx])
            _amap = _all_maps[_idx]
            _per_image.append({
                "index": _idx + 1,
                "filename": os.path.basename(_all_files[_idx]) if _idx < len(_all_files) else f"img_{_idx:04d}",
                "full_path": _all_files[_idx] if _idx < len(_all_files) else "",
                "true_label": "normal" if _all_labels[_idx] == 0 else "anomaly",
                "true_label_code": _all_labels[_idx],
                "score_diff_raw": round(_diff_raw, 6),
                "score_diff_norm": round(float(
                    (_diff_raw - diffs_min) / (diffs_max - diffs_min + 1e-8)), 6),
                "score_nll_raw": round(_nll_raw, 6),
                "score_nll_norm": round(float(
                    (_nll_raw - nlls_min) / (nlls_max - nlls_min + 1e-8)), 6),
                "anomaly_score": round(float(
                    (_diff_raw - diffs_min) / (diffs_max - diffs_min + 1e-8) +
                    (_nll_raw - nlls_min) / (nlls_max - nlls_min + 1e-8)), 6),
                "anomaly_map_stats": {
                    "min": round(float(_amap.min()), 6),
                    "max": round(float(_amap.max()), 6),
                    "mean": round(float(_amap.mean()), 6),
                    "std": round(float(_amap.std()), 6),
                    "range": round(float(_amap.max() - _amap.min()), 6),
                },
            })
        _per_image.sort(key=lambda x: x["anomaly_score"])

        with open(os.path.join(_dir_data, "per_image.json"), "w", encoding="utf-8") as _f:
            _json.dump(_per_image, _f, ensure_ascii=False, indent=2)

        with open(os.path.join(_dir_data, "per_image.csv"), "w", newline="", encoding="utf-8-sig") as _f:
            _w = _csv.writer(_f)
            _w.writerow(["序号","文件名","真实标签","异常分数","diff(原始)","diff(归一化)",
                         "nll(原始)","nll(归一化)","预测"])
            for _r in _per_image:
                _pred = "正常" if _r["anomaly_score"] < 0.5 else "异常"
                _w.writerow([_r["index"],_r["filename"],_r["true_label"],
                             _r["anomaly_score"],_r["score_diff_raw"],_r["score_diff_norm"],
                             _r["score_nll_raw"],_r["score_nll_norm"],_pred])
        print(f"  [{category}] per_image/ (JSON+CSV, {_total} 张)")

        # ── anomaly_maps/ — 每张图的异常热力图 ──
        for _r in _per_image:
            _i = _r["index"] - 1
            _amap = _all_maps[_i]
            _u8 = ((_amap - _amap.min()) / (_amap.max() - _amap.min() + 1e-8) * 255).astype(np.uint8)
            _base = os.path.splitext(_r["filename"])[0]
            _PILImage.fromarray(_u8).save(os.path.join(_dir_maps, f"{_base}.png"))
        print(f"  [{category}] anomaly_maps/ ({_total} 张)")

        # ── summary.json（根目录，image/pixel 分节）──
        _ns = [r["anomaly_score"] for r in _per_image if r["true_label_code"] == 0]
        _as = [r["anomaly_score"] for r in _per_image if r["true_label_code"] == 1]
        _summary = {
            "category": category, "eval_step": eval_step, "device": str(device),
            "total": _total, "normal": len(_ns), "anomaly": len(_as),
            "score_distribution": {
                "normal": {"mean":round(float(np.mean(_ns)),6) if _ns else None,
                           "std":round(float(np.std(_ns)),6) if _ns else None,
                           "min":round(float(np.min(_ns)),6) if _ns else None,
                           "max":round(float(np.max(_ns)),6) if _ns else None,
                           "median":round(float(np.median(_ns)),6) if _ns else None},
                "anomaly":{"mean":round(float(np.mean(_as)),6) if _as else None,
                           "std":round(float(np.std(_as)),6) if _as else None,
                           "min":round(float(np.min(_as)),6) if _as else None,
                           "max":round(float(np.max(_as)),6) if _as else None,
                           "median":round(float(np.median(_as)),6) if _as else None},
            },
            "normalization":{"diff_range":[round(float(diffs_min),6),round(float(diffs_max),6)],
                             "nll_range":[round(float(nlls_min),6),round(float(nlls_max),6)]},
            "image_level": {
                "auroc": round(float(img_auroc),6),
                "ap":    round(float(img_ap),6),
                "f1max": round(float(img_f1max),6),
            },
            "pixel_level": {
                "auroc": round(float(px_auroc),6),
                "ap":    round(float(px_ap),6),
                "pro":   round(float(px_pro),6),
                "f1max": round(float(px_f1max),6),
            },
            "mad": round(float(mad),6),
            "latency":{"avg_ms_per_sample":round(float(time_meter.avg*1000),2),
                       "total_seconds":round(float(time_meter.sum),2)},
            "memory":{"avg_mb":round(float(memory_meter.avg),2)},
        }
        with open(os.path.join(_root, "summary.json"), "w", encoding="utf-8") as _f:
            _json.dump(_summary, _f, ensure_ascii=False, indent=2)
        print(f"  [{category}] summary.json")

        # ── visualizations/ — 每页 8 张四列对比图 ──
        if args is not None and args.visualize_samples:
            from mpl_toolkits.axes_grid1 import make_axes_locatable
            logger.info(f"[{category}] 可视化（每页 8 张）...")

            items = list(samples_dict[category].items())
            items.sort(key=lambda kv: float(kv[1]["anomaly_map"].max() - kv[1]["anomaly_map"].min()))

            PAGE_SIZE, ncols = 8, 4
            total_pages = (len(items) + PAGE_SIZE - 1) // PAGE_SIZE

            for page in range(total_pages):
                start, end = page * PAGE_SIZE, min((page+1)*PAGE_SIZE, len(items))
                page_items = items[start:end]
                nrows = len(page_items)

                fig, axes = plt.subplots(nrows, ncols, figsize=(5.2*ncols, 4.0*nrows), facecolor="white")
                if nrows == 1: axes = axes[None, :]

                for row, (path, sample) in enumerate(page_items):
                    image = sample["image"]; amap = sample["anomaly_map"]
                    mask = sample.get("gt_mask", np.zeros_like(amap))
                    score = float(amap.max() - amap.min())
                    label = 1 if (mask > 0).any() else 0
                    fn = path.split(".png")[0].replace("/", "_")
                    amap_n = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
                    tc = "#2e7d32" if label == 0 else "#c62828"

                    axes[row,0].imshow(image); axes[row,0].axis("off")
                    axes[row,0].text(0.96, 0.04,
                        f"[{_L('正常','Normal') if label==0 else _L('异常','Anomaly')}] {score:.3f}",
                        transform=axes[row,0].transAxes, fontsize=9, color="white",
                        fontweight="bold", ha="right", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.35", facecolor=tc, edgecolor="none", alpha=0.88))
                    axes[row,0].set_title(_L("原 图","Original"), fontsize=10, fontweight="bold")

                    im2 = axes[row,1].imshow(amap, cmap="inferno"); axes[row,1].axis("off")
                    axes[row,1].set_title(_L("异常热力图","Anomaly Map"), fontsize=10, fontweight="bold")
                    d2 = make_axes_locatable(axes[row,1])
                    plt.colorbar(im2, cax=d2.append_axes("right", size="5%", pad=0.08), format="%.2f")

                    axes[row,2].imshow(image); axes[row,2].imshow(amap_n, cmap="inferno", alpha=0.55)
                    axes[row,2].axis("off")
                    axes[row,2].set_title(_L("叠加视图","Overlay"), fontsize=10, fontweight="bold")

                    axes[row,3].imshow(mask, cmap="binary", vmin=0, vmax=1); axes[row,3].axis("off")
                    axes[row,3].set_title(_L("真值标注","Ground Truth"), fontsize=10, fontweight="bold")

                    axes[row,0].set_ylabel(
                        f"{_L('正常','Normal') if label==0 else _L('异常','Anomaly')} {score:.3f} {fn[:30]}",
                        fontsize=8, fontweight="bold", color=tc, labelpad=18, rotation=0, ha="right", va="center")

                fig.suptitle(_L(
                    f"DiCoAD 异常检测 | {category} | {page+1}/{total_pages} ({start+1}-{end}/{len(items)})",
                    f"DiCoAD Anomaly Detection | {category} | {page+1}/{total_pages} ({start+1}-{end}/{len(items)})"),
                    fontsize=13, fontweight="bold", y=0.995)
                plt.subplots_adjust(left=0.22, right=0.98, top=0.96, bottom=0.02, wspace=0.22, hspace=0.18)
                plt.savefig(os.path.join(_dir_viz, f"page_{page+1:02d}.png"), dpi=200,
                            bbox_inches="tight", facecolor="white")
                plt.close(fig)
            logger.info(f"[{category}] visualizations/ 全部 {total_pages} 页完成")

    logger.info("评估完成")
    return metrics_dict

import torch.distributed as dist
@torch.no_grad()
def concat_all_gather(array, world_size):
    world_size = dist.get_world_size()
    gather_list = [None] * world_size
    dist.all_gather_object(gather_list, array)  # Gather the arrays from all processes
    return np.concatenate(gather_list, axis=0)

@torch.no_grad()
def evaluate_dist(denoiser, feature_extractor, anom_loader, normal_loader, config, in_sh, epoch, eval_step, device, world_size, rank):
    denoiser.eval()
    feature_extractor.eval()
    category = anom_loader.dataset.category
    
    eval_denoiser = init_denoiser(eval_step, device, config, in_sh, inherit_model=denoiser)
    
    logger.info(f"[{category}] 异常样本: {len(anom_loader.dataset)}  正常样本: {len(normal_loader.dataset)}")
    
    
    
    start_t = torch.tensor([0] * 8, device=device, dtype=torch.long)
    normal_diffs = []
    normal_nlls = []
    normal_maps = []
    normal_gt_masks = []
    losses = []
    for i, batch in enumerate(normal_loader):
        images = batch["samples"].to(device)
        labels = batch["clslabels"].to(device)
        normal_gt_masks.append(batch["masks"])
        
        features, _ = feature_extractor(images)
        loss = denoiser(features, labels)
        losses.append(loss.cpu().numpy())
        
        latents_last = eval_denoiser.ddim_reverse_sample(
            features, start_t, labels, eta=0.0
        )
        latents_last_l2 = torch.sum(latents_last ** 2, dim=1).sqrt()
        min_diffs_spatial = latents_last_l2.view(latents_last_l2.shape[0], -1).min(dim=1)[0]  # (bs, )
        max_diffs_spatial = latents_last_l2.view(latents_last_l2.shape[0], -1).max(dim=1)[0]  # (bs, )
        diffs = min_diffs_spatial - max_diffs_spatial  # (bs, )
        nll = calculate_log_pdf(latents_last) * -1
        
        normal_map = F.interpolate(latents_last_l2.unsqueeze(0), size=(images.shape[2], images.shape[3]), mode='bilinear', align_corners=False).squeeze(0)
        normal_maps.append(normal_map.cpu())
    
        normal_nlls.append(nll.cpu())
        normal_diffs.append(diffs.cpu())
    dist.barrier()  # Ensure all processes have completed the normal data processing
        
    anomaly_diffs = []
    anomaly_nlls = []
    anomaly_maps = []
    anomaly_gt_masks = []
    for i, batch in enumerate(anom_loader):
        images = batch["samples"].to(device)
        labels = batch["clslabels"].to(device)
        anomaly_gt_masks.append(batch["masks"])
        
        features, _ = feature_extractor(images)
        loss = denoiser(features, labels)
        losses.append(loss.cpu().numpy())
        latents_last = eval_denoiser.ddim_reverse_sample(
            features, start_t, labels, eta=0.0
        )
        latents_last_l2 = torch.sum(latents_last ** 2, dim=1).sqrt()
        min_diffs_spatial = latents_last_l2.view(latents_last_l2.shape[0], -1).min(dim=1)[0]
        max_diffs_spatial = latents_last_l2.view(latents_last_l2.shape[0], -1).max(dim=1)[0]
        diffs = min_diffs_spatial - max_diffs_spatial
        nll = calculate_log_pdf(latents_last) * -1
        
        anomaly_map = F.interpolate(latents_last_l2.unsqueeze(0), size=(images.shape[2], images.shape[3]), mode='bilinear', align_corners=False).squeeze(0)
        anomaly_maps.append(anomaly_map.cpu())
        anomaly_nlls.append(nll.cpu())
        anomaly_diffs.append(diffs.cpu())
        del latents_last, latents_last_l2, diffs, nll
        empty_cache(device)                     
    dist.barrier()  # Ensure all processes have completed the anomaly data processing
    
    losses = np.array(losses)
    logger.info(f"[{category}] 损失 Loss: {losses.mean():.4f} at epoch {epoch}")
    
    normal_diffs = torch.cat(normal_diffs, dim=0)  
    anomaly_diffs = torch.cat(anomaly_diffs, dim=0)
    normal_nlls = torch.cat(normal_nlls, dim=0)
    anomaly_nlls = torch.cat(anomaly_nlls, dim=0)
    normal_maps = torch.cat(normal_maps, dim=0)
    anomaly_maps = torch.cat(anomaly_maps, dim=0)
    normal_gt_masks = torch.cat(normal_gt_masks, dim=0).squeeze(1)  # Assuming masks are in shape (bs, 1, h, w)
    anomaly_gt_masks = torch.cat(anomaly_gt_masks, dim=0).squeeze(1)  # Assuming masks are in shape (bs, 1, h, w)
    
    # Gather results from all processes
    def to_numpy(tensor):
        return tensor.cpu().numpy() if tensor.is_cuda else tensor.numpy()
    normal_diffs = concat_all_gather(normal_diffs, world_size)
    anomaly_diffs = concat_all_gather(anomaly_diffs, world_size)
    normal_nlls = concat_all_gather(normal_nlls, world_size)
    anomaly_nlls = concat_all_gather(anomaly_nlls, world_size)
    normal_maps = concat_all_gather(normal_maps, world_size)
    anomaly_maps = concat_all_gather(anomaly_maps, world_size)
    normal_gt_masks = concat_all_gather(normal_gt_masks, world_size)
    anomaly_gt_masks = concat_all_gather(anomaly_gt_masks, world_size)
    
    if rank != 0:
        return None
    
    logger.info(f"[{category}] 正常样本数: {len(normal_diffs)}")
    logger.info(f"[{category}] 异常样本数: {len(anomaly_diffs)}")
    diffs_min = np.min([normal_diffs.min(), anomaly_diffs.min()])
    diffs_max = np.max([normal_diffs.max(), anomaly_diffs.max()])
    nlls_min = np.min([normal_nlls.min(), anomaly_nlls.min()])
    nlls_max = np.max([normal_nlls.max(), anomaly_nlls.max()])
    eps = 1e-8  # Small constant to avoid division by zero
    normal_diffs = (normal_diffs - diffs_min) / (diffs_max - diffs_min + eps) 
    anomaly_diffs = (anomaly_diffs - diffs_min) / (diffs_max - diffs_min + eps) 
    normal_nlls = (normal_nlls - nlls_min) / (nlls_max - nlls_min + eps)
    anomaly_nlls = (anomaly_nlls - nlls_min) / (nlls_max - nlls_min + eps)

    y_true = np.concatenate([np.zeros(len(normal_diffs)), np.ones(len(anomaly_diffs))])
    # 分布式评估也支持融合权重
    _fusion_alpha_d = float(config.get("innovations", {}).get("fusion_alpha", 1.0))
    normal_scores = _fusion_alpha_d * normal_diffs + normal_nlls
    anomaly_scores = _fusion_alpha_d * anomaly_diffs + anomaly_nlls
    y_score = np.concatenate([normal_scores, anomaly_scores])
    
    # Image-level metrics
    img_metrics = calculate_img_metrics(
        gt_labels=y_true,
        pred_scores=y_score,
        metrics=['img_auroc', 'img_aupr', 'img_f1max', 'img_ap'],
    )
    roc_auc = img_metrics["img_auroc"]
    ap = img_metrics["img_ap"]
    f1max_score = img_metrics["img_f1max"]
    logger.info(f"[{category}] AUROC: {roc_auc:.4f} at epoch {epoch}")
    
    metrics_dict = {
        "I-AUROC": roc_auc,
        "I-AP": ap,
        "I-F1Max": f1max_score
    }
    
    # Pixel-level metrics
    y_true_px = np.concatenate([
        normal_gt_masks.flatten(),
        anomaly_gt_masks.flatten()
    ])
    y_true_map = np.concatenate([
        normal_gt_masks,
        anomaly_gt_masks
    ])
    y_true_map = np.where(y_true_map > 0.5, 1, 0)
    y_score_map = np.concatenate([
        normal_maps, 
        anomaly_maps
    ])
    y_true_px = np.where(y_true_px > 0.5, 1, 0)
    y_score_px = np.concatenate([
        normal_maps.flatten(),
        anomaly_maps.flatten()
    ])
    px_metrics = calculate_px_metrics(
        gt_masks=y_true_map,
        pred_scores=y_score_map,
        metrics=['px_auroc', 'px_aupr', 'px_f1max', 'px_ap', 'px_aupro']
    )
    roc_auc_px = px_metrics["px_auroc"]
    ap_px = px_metrics["px_ap"]
    f1max_px_score = px_metrics["px_f1max"]
    pro = px_metrics["px_aupro"]
    
    logger.info(f"[{category}] 像素级指标: AUC: {roc_auc_px:.4f}, AP: {ap_px:.4f}, PRO: {pro:.4f}, F1Max: {f1max_px_score:.4f} at epoch {epoch}")
    mad = np.mean([roc_auc, roc_auc_px, ap, ap_px, pro, f1max_score, f1max_px_score])
    logger.info(f"[{category}] 综合得分 mAD: {mad:.4f} at {epoch}")
    metrics_dict.update({
        "P-AUROC": roc_auc_px,
        "P-AP": ap_px,
        "PRO": pro,
        "P-F1Max": f1max_px_score,
        "mAD": mad,
    })
    
    return {category: metrics_dict}

if __name__ == "__main__":
    args = parse_args()
    def load_config(config_path):
        with open(config_path, 'r') as stream:
            try:
                config = yaml.safe_load(stream)
            except yaml.YAMLError as exc:
                print(exc)
        return config
    
    config = load_config(os.path.join(args.save_dir, "config.yaml"))
    main(config, args)
