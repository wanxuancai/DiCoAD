"""
══════════════════════════════════════════════════════════════════════════════
 DiCoAD 训练主循环 — 扩散模型在正常样本上学习去噪
══════════════════════════════════════════════════════════════════════════════

训练做的事:
  ┌──────────────────────────────────────────────────────────────┐
  │ 每一步训练 = 以下 5 个操作的循环:                              │
  │                                                              │
  │  ① Backbone 提取特征 (冻结, 不计算梯度)                       │
  │     正常图像 (B,3,256,256) → f₀ (B,272,16,16)                │
  │                                                              │
  │  ② 随机采样扩散时刻 t ∈ [0,999]                               │
  │     前向加噪: f_t = √(ᾱ_t)·f₀ + √(1-ᾱ_t)·ε                  │
  │                                                              │
  │  ③ DiT 预测噪声: ε̂ = DiT(f_t, t, cls_embed)                   │
  │                                                              │
  │  ④ 计算损失: L = ||ε̂ - ε||²                                  │
  │                                                              │
  │  ⑤ 反向传播 ← optimizer.step() ← 更新 DiT 参数                │
  │     + EMA 更新: θ_ema = λ·θ_ema + (1-λ)·θ                    │
  └──────────────────────────────────────────────────────────────┘

关键设计:
  - Backbone 冻结: ImageNet 预训练权重，不参与梯度
  - 训练只看正常样本: DiT 学会「正常特征在噪声过程中应该长什么样」
  - 这就是 DiCoAD 能检测异常的原因 —— 异常特征不在训练分布内
  - EMA (指数移动平均): 维护一份平滑模型，推理时比原始模型更稳定
"""

import os
import torch
from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
from tqdm import tqdm
from pathlib import Path

import copy                 # deepcopy: 复制一份模型做 EMA
import argparse
import yaml
from pprint import pprint   # 漂亮打印配置

# ── 项目内部模块 ──
from scripts.datasets import build_dataset
from scripts.utils import get_optimizer, get_lr_scheduler, get_device, manual_seed, get_autocast_context
from scripts.models.denoiser import get_denoiser, Denoiser
from scripts.backbones import get_backbone, get_backbone_feature_shape
from scripts.evaluation import evaluate_inv      # 训练中途的评估

import time
from contextlib import nullcontext
from sklearn.metrics import roc_curve, roc_auc_score

# ── 终端美化 ──
from rich.console import Console as _RichConsole
from rich.rule import Rule as _RichRule
from rich.panel import Panel as _RichPanel
from rich.table import Table as _RichTable
from rich.text import Text as _RichText
from rich import box as _RichBox
_console = _RichConsole(highlight=False)

# ── 可视化 ──
import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore", message=".*Glyph.*missing.*")
warnings.filterwarnings("ignore", message=".*findfont.*")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

def _setup_plot_font():
    """自动检测 CJK 字体, 设置 matplotlib 全局字体。"""
    _CJK = ["STHeiti", "Heiti TC", "PingFang HK", "Arial Unicode MS",
            "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
    _names = {f.name for f in fm.fontManager.ttflist}
    for _f in _CJK:
        if _f in _names:
            plt.rcParams["font.sans-serif"] = [_f, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False

def _L(cn, en):
    return cn if _has_cjk else en
_has_cjk = _setup_plot_font()

import wandb
from dotenv import load_dotenv

# ── 加载 .env 环境变量 (Wandb API key) ──
# 如果不想用 Wandb，不设 WANDB_API_KEY 就行，代码不会报错
try:
    load_dotenv()
    use_wandb = (os.getenv("WANDB_API_KEY") is not None)
    if use_wandb:
        wandb.login(key=os.getenv("WANDB_API_KEY"))
except ImportError:
    use_wandb = False    # dotenv 没装也没关系


# ═══════════════════════════════════════════════════════════════════════════
#  辅助函数
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    """解析命令行参数（保留接口兼容性）。"""
    parser = argparse.ArgumentParser(description="DiCoAD Training")
    parser.add_argument('--config_path', type=str, default='config/config.yaml')
    return parser.parse_args()


def postprocess(x):
    """[-1,1] → [0,1] 范围变换。用于可视化时还原像素值。"""
    x = x / 2 + 0.5
    return x.clamp(0, 1)


def convert2image(x):
    """Tensor (C,H,W) → numpy (H,W,C)，转成 matplotlib 可显示的格式。"""
    if x.dim() == 3:
        return x.permute(1, 2, 0).cpu().numpy()
    elif x.dim() == 4:
        return x.permute(0, 2, 3, 1).cpu().numpy()
    else:
        return x.cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════
#  TrainingVisualizer — 专业训练监控可视化
# ═══════════════════════════════════════════════════════════════════════════

# 全局 matplotlib 样式（一次设置，所有图共享）
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.15,
    "grid.linestyle": "-",
    "grid.linewidth": 0.5,
    "figure.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

# ── 学术配色（色盲友好）──
C_BLUE   = "#2171B5"   # 主曲线 / 正常
C_ORANGE = "#D94801"   # 对比 / 异常
C_GREEN  = "#238B45"   # LR / 辅助
C_RED    = "#CB181D"   # 标注
C_GREY   = "#636363"   # 参考线 / 次要

class TrainingVisualizer:
    def __init__(self, save_dir, category, n_epoch, n_step, device):
        self.root_dir   = Path(save_dir)
        self.curves_dir = self.root_dir / "curves"
        self.curves_dir.mkdir(parents=True, exist_ok=True)
        self.category   = category
        self.n_epoch    = n_epoch
        self.n_step     = n_step
        self.device     = str(device)

        self.step_losses  = []
        self.step_lrs     = []
        self.eval_epochs  = []
        self.eval_mads    = []
        self.eval_details = []   # [{I-AUROC, P-AUROC, I-AP, P-AP, PRO, I-F1, P-F1}, ...]
        self.global_step  = 0

    def record_step(self, step_loss, lr):
        self.step_losses.append((self.global_step, step_loss))
        if lr is not None:
            self.step_lrs.append((self.global_step, lr))
        self.global_step += 1

    def record_eval(self, epoch, mad, metrics_dict):
        self.eval_epochs.append(epoch)
        self.eval_mads.append(mad)
        # 提取单类详细指标（多类取均值）
        _d = {}
        for k in ["I-AUROC","P-AUROC","I-AP","P-AP","PRO","I-F1Max","P-F1Max"]:
            vals = [v.get(k, 0) for v in metrics_dict.values() if isinstance(v, dict)]
            _d[k] = float(np.mean(vals)) if vals else 0.0
        self.eval_details.append(_d)

        # ── 保存每类指标 CSV（累加，用于绘制各类别曲线）──
        _cats = sorted([k for k, v in metrics_dict.items() if isinstance(v, dict)])
        if len(_cats) > 1:
            _csv_path = self.root_dir / "per_class_metrics.csv"
            _is_new = not _csv_path.exists()
            with open(_csv_path, "a", newline="") as _f:
                import csv
                _w = csv.writer(_f)
                if _is_new:
                    _w.writerow(["epoch","category","I-AUROC","P-AUROC","I-AP","P-AP",
                                 "PRO","I-F1Max","P-F1Max","mAD"])
                for _cat in _cats:
                    _m = metrics_dict[_cat]
                    _w.writerow([epoch, _cat,
                        round(_m.get("I-AUROC",0),6), round(_m.get("P-AUROC",0),6),
                        round(_m.get("I-AP",0),6),    round(_m.get("P-AP",0),6),
                        round(_m.get("PRO",0),6),      round(_m.get("I-F1Max",0),6),
                        round(_m.get("P-F1Max",0),6),  round(_m.get("mAD",0),6)])

    # ═══════════════════════ 内部辅助 ═══════════════════════

    def _style(self, ax, title="", xl="", yl=""):
        if title: ax.set_title(title, fontweight="bold", pad=8)
        if xl:    ax.set_xlabel(xl, color=C_GREY)
        if yl:    ax.set_ylabel(yl, color=C_GREY)
        ax.tick_params(colors=C_GREY)
        ax.grid(True)

    # ═══════════════════════ 曲线图 ═══════════════════════

    def plot_training_curves(self, epoch=None):
        """Loss + LR 双面板，左右并排（单轴，不双 Y 轴）。"""
        if not self.step_losses:
            return
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        steps, losses = zip(*self.step_losses)

        # ── Loss ──
        ax1.plot(steps, losses, color=C_BLUE, linewidth=0.4, alpha=0.55, rasterized=True)
        if len(losses) >= 50:
            w = max(len(losses)//40, 5)
            s = np.convolve(losses, np.ones(w)/w, mode="valid")
            ax1.plot(range(w-1, len(losses)), s, color=C_RED, linewidth=1.3, label=f"EMA (w={w})")
            ax1.legend(frameon=True, edgecolor="#ddd", loc="upper right")
        self._style(ax1, "Training Loss", "Global Step", "MSE")
        ax1.set_ylim(0, max(losses[:200])*1.15 if len(losses)>=200 else None)

        # ── LR ──
        if self.step_lrs:
            sl, vl = zip(*self.step_lrs)
            if len(sl) > 8000:
                k = len(sl)//2000; sl, vl = sl[::k], vl[::k]
            ax2.plot(sl, vl, color=C_GREEN, linewidth=1.0)
            ax2.fill_between(sl, 0, vl, color=C_GREEN, alpha=0.06)
        self._style(ax2, "Learning Rate", "Global Step", "LR")
        ax2.ticklabel_format(style="scientific", axis="y", scilimits=(0,0))

        _tag = f"  (ep {epoch})" if epoch else ""
        fig.suptitle(f"DiCoAD Training Progress — {self.category}{_tag}",
                     fontweight="bold", fontsize=12, y=1.01)
        fig.tight_layout()
        p = self.curves_dir / "loss_curve.png"
        fig.savefig(p); plt.close(fig); return p

    def plot_eval_metrics(self):
        """评估指标面板：图像级 3 行 + 像素级 3 行 + mAD，7 个子图。"""
        if not self.eval_details:
            return
        # 兼容旧 checkpoint 没有 eval_details：确保长度一致
        if len(self.eval_details) != len(self.eval_epochs):
            return

        names_img = ["I-AUROC", "I-AP", "I-F1Max"]
        names_pix = ["P-AUROC", "P-AP", "PRO", "P-F1Max"]
        # 重排：7 图 = 图像×3 + 像素×4
        keys = names_img + names_pix
        colors = [C_BLUE]*3 + [C_ORANGE]*4
        labels = ["Image AUROC","Image AP","Image F1Max",
                  "Pixel AUROC","Pixel AP","PRO","Pixel F1Max"]

        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        axes_flat= list(axes[0]) + list(axes[1])

        for i, (k, c, lb) in enumerate(zip(keys, colors, labels)):
            ax = axes_flat[i]
            vals = [d[k] for d in self.eval_details]
            ax.plot(self.eval_epochs, vals, color=c, linewidth=1.5, marker=".",
                    markersize=5, markerfacecolor="white", markeredgewidth=1.2,
                    markeredgecolor=c)
            # 最佳点
            bi = np.argmax(vals)
            ax.scatter([self.eval_epochs[bi]], [vals[bi]], s=50, c=c,
                       marker="*", zorder=5, edgecolors="white", linewidths=0.5)
            ax.annotate(f"{vals[bi]:.4f}", (self.eval_epochs[bi], vals[bi]),
                        textcoords="offset points", xytext=(0,8), fontsize=7,
                        ha="center", color=c, fontweight="bold")
            self._style(ax, lb, "Epoch", "")
            ax.set_ylim(max(0, min(vals)-0.08), min(1.0, max(vals)+0.05))

        # ── mAD（第 8 格）──
        ax_mad = axes_flat[7]
        ax_mad.plot(self.eval_epochs, self.eval_mads, color="#525252", linewidth=2,
                    marker="D", markersize=5, markerfacecolor="white",
                    markeredgewidth=1.5, markeredgecolor="#525252")
        bi = np.argmax(self.eval_mads)
        ax_mad.scatter([self.eval_epochs[bi]], [self.eval_mads[bi]], s=80,
                       c=C_RED, marker="*", zorder=5, edgecolors="white",
                       linewidths=0.8)
        ax_mad.annotate(f"Best {self.eval_mads[bi]:.4f}",
                        (self.eval_epochs[bi], self.eval_mads[bi]),
                        textcoords="offset points", xytext=(0,10), fontsize=7.5,
                        ha="center", color=C_RED, fontweight="bold")
        self._style(ax_mad, "mAD (composite)", "Epoch", "")
        ax_mad.set_ylim(max(0, min(self.eval_mads)-0.05), min(1.0, max(self.eval_mads)+0.05))

        fig.suptitle(f"Evaluation Metrics — {self.category}", fontweight="bold",
                     fontsize=13, y=1.01)
        fig.tight_layout()
        p = self.curves_dir / "eval_metrics.png"
        fig.savefig(p); plt.close(fig); return p

    @staticmethod
    def plot_per_class_metrics(save_dir, n_epoch):
        """多类训练时，从 per_class_metrics.csv 画每类别 mAD + I-AUROC 曲线。"""
        import csv
        _csv_path = Path(save_dir) / "per_class_metrics.csv"
        if not _csv_path.exists():
            return

        # 读取 CSV
        data = {}
        with open(_csv_path) as f:
            for row in csv.DictReader(f):
                cat = row["category"]
                if cat not in data:
                    data[cat] = {"epoch":[], "I-AUROC":[], "mAD":[]}
                data[cat]["epoch"].append(int(row["epoch"]))
                data[cat]["I-AUROC"].append(float(row["I-AUROC"]))
                data[cat]["mAD"].append(float(row["mAD"]))

        cats = sorted(data.keys())
        n_cats = len(cats)
        if n_cats == 0:
            return

        # 网格布局
        ncols = min(5, n_cats)
        nrows = (n_cats + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 2.8*nrows),
                                 facecolor="white", squeeze=False)

        for i, cat in enumerate(cats):
            ax = axes[i//ncols][i%ncols]
            d = data[cat]
            # I-AUROC
            ax.plot(d["epoch"], d["I-AUROC"], color=C_BLUE, linewidth=1.3,
                    marker=".", markersize=4, label="I-AUROC")
            # mAD
            ax.plot(d["epoch"], d["mAD"], color=C_ORANGE, linewidth=1.3,
                    marker=".", markersize=4, label="mAD")
            # 最佳标注
            if d["mAD"]:
                bi = np.argmax(d["mAD"])
                ax.scatter([d["epoch"][bi]], [d["mAD"][bi]], s=40, c=C_RED, marker="*",
                           zorder=5, edgecolors="white", linewidths=0.5)
                ax.annotate(f"{d['mAD'][bi]:.3f}", (d["epoch"][bi], d["mAD"][bi]),
                            textcoords="offset points", xytext=(0,6), fontsize=6,
                            ha="center", color=C_RED)
            ax.set_title(cat, fontsize=9, fontweight="bold")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.15)
            ax.tick_params(labelsize=7)

        # 隐藏空子图
        for i in range(n_cats, nrows*ncols):
            axes[i//ncols][i%ncols].set_visible(False)

        fig.suptitle(f"Per-Class Metrics — {n_epoch} epochs", fontweight="bold",
                     fontsize=12, y=1.01)
        # 统一图例
        fig.legend(["I-AUROC (blue)", "mAD (orange)"], loc="lower center",
                   ncol=2, fontsize=7, frameon=True, edgecolor="#ddd")
        fig.subplots_adjust(bottom=0.08, top=0.94, hspace=0.4, wspace=0.25)
        p = Path(save_dir) / "per_class_metrics.png"
        fig.savefig(p, dpi=150); plt.close(fig); return p

    @staticmethod
    def plot_score_distribution(save_dir, category, epoch, normal_scores, anomaly_scores):
        """正常 vs 异常分数分布直方图。"""
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bins = max(15, min(40, int((len(normal_scores)+len(anomaly_scores))**0.5*2)))
        ax.hist(normal_scores, bins=bins, color=C_GREEN, alpha=0.5, edgecolor=C_GREEN,
                linewidth=0.3, label=f"Normal (n={len(normal_scores)})", density=True)
        ax.hist(anomaly_scores, bins=bins, color=C_ORANGE, alpha=0.5, edgecolor=C_ORANGE,
                linewidth=0.3, label=f"Anomaly (n={len(anomaly_scores)})", density=True)
        ax.legend(frameon=True, edgecolor="#ddd")
        ax.set_title(f"Score Distribution — {category}  Epoch {epoch}", fontweight="bold", pad=8)
        ax.set_xlabel("Anomaly Score (normalized)", color=C_GREY)
        ax.set_ylabel("Density", color=C_GREY)
        ax.tick_params(colors=C_GREY)
        fig.tight_layout()
        p = Path(save_dir) / "score_distribution.png"
        fig.savefig(p); plt.close(fig); return p

    @staticmethod
    def plot_sample_detections(save_dir, category, epoch, samples, device,
                               feature_extractor, eval_denoiser):
        """2 行×4 列样本检测图。"""
        import torch.nn.functional as F
        from torchvision import transforms as T

        _transform = T.Compose([
            T.Resize((256,256)), T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
        _mean_t = torch.tensor([0.485,0.456,0.406]).view(3,1,1)
        _std_t  = torch.tensor([0.229,0.224,0.225]).view(3,1,1)
        start_t = torch.tensor([0], device=device, dtype=torch.long)

        results = []
        for pil_img, label, path in samples:
            t = _transform(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat, _ = feature_extractor(t)
                lat = eval_denoiser.ddim_reverse_sample(
                    feat, start_t, torch.tensor([0],device=device), eta=0.0)
                l2 = (lat**2).sum(dim=1).sqrt()
                amap = F.interpolate(l2.unsqueeze(1), size=(256,256),
                                     mode="bilinear",align_corners=False).squeeze().cpu().numpy()
                score = float(amap.max() - amap.min())
            orig = (t.squeeze(0).cpu()*_std_t.clone()+_mean_t.clone()
                    ).clamp(0,1).permute(1,2,0).numpy()
            amap_n = (amap - amap.min())/(amap.max()-amap.min()+1e-8)
            results.append((orig, amap, amap_n, score, label, os.path.basename(path)))

        n = len(results)
        if n == 0: return None

        fig, axes = plt.subplots(n, 4, figsize=(16, 3.2*n), squeeze=False)
        for row,(orig,amap,amap_n,score,label,fname) in enumerate(results):
            tc = C_GREEN if label=="normal" else C_ORANGE
            axes[row,0].imshow(orig); axes[row,0].axis("off")
            axes[row,0].set_title("Original", fontsize=8, fontweight="bold")
            im=axes[row,1].imshow(amap,cmap="inferno"); axes[row,1].axis("off")
            axes[row,1].set_title("Anomaly Map", fontsize=8, fontweight="bold")
            plt.colorbar(im, ax=axes[row,1], fraction=0.04, pad=0.04, format="%.1f")
            axes[row,2].imshow(orig); axes[row,2].imshow(amap_n,cmap="inferno",alpha=0.5)
            axes[row,2].axis("off"); axes[row,2].set_title("Overlay",fontsize=8,fontweight="bold")
            axes[row,3].imshow(amap,cmap="jet"); axes[row,3].axis("off")
            axes[row,3].set_title("Jet",fontsize=8,fontweight="bold")
            axes[row,0].set_ylabel(f"[{label}] {fname[:22]}  score={score:.2f}",
                                    fontsize=6.5, color=tc, fontweight="bold",
                                    rotation=0, ha="right", va="center", labelpad=10)
        fig.suptitle(f"Sample Detections — {category}  Epoch {epoch}",
                     fontweight="bold", fontsize=11)
        fig.subplots_adjust(left=0.18, right=0.97, top=0.94, bottom=0.04,
                            wspace=0.22, hspace=0.18)
        p = Path(save_dir) / "sample_detection.png"
        fig.savefig(p, dpi=150); plt.close(fig); return p

    @staticmethod
    def plot_gantt(save_dir, category, n_epoch, n_step, warmup_epochs,
                   eval_interval, save_interval):
        """训练计划甘特图 — 一目了然看到 warmup / eval / save 节点分布。"""
        import matplotlib.patches as mpatches

        fig, ax = plt.subplots(figsize=(14, max(4, n_epoch//80 + 2)))
        total_step = n_epoch * n_step

        # ── 主训练条 ──
        ax.barh(0, n_epoch, height=0.55, left=0, color="#E3F2FD", edgecolor="#90CAF9",
                linewidth=0.6, zorder=1)
        ax.text(n_epoch/2, 0, f"Training — {n_epoch} epochs ({total_step:,} steps)",
                ha="center", va="center", fontsize=10, fontweight="bold", color="#1565C0")

        # ── Warmup 区域 ──
        ax.axvspan(0, warmup_epochs, ymin=0.15, ymax=0.85, facecolor="#FFF3E0",
                   edgecolor="#FFB74D", linewidth=0.5, alpha=0.5, zorder=0)
        ax.text(warmup_epochs/2, 0.52, f"Warmup\n{warmup_epochs} ep",
                ha="center", va="bottom", fontsize=7, color="#E65100", fontweight="bold")

        # ── Eval 节点 (scatter) ──
        eval_eps = list(range(eval_interval, n_epoch+1, eval_interval))
        ax.scatter(eval_eps, [0]*len(eval_eps), s=35, c="#D32F2F", marker="v",
                   zorder=5, edgecolors="white", linewidths=0.5)
        for i, ep in enumerate(eval_eps[:25]):  # 最多标 25 个
            ax.annotate(f"{ep}", (ep, -0.08), fontsize=5.5, ha="center", color="#B71C1C",
                        rotation=90 if len(eval_eps) > 15 else 0)

        # ── Save 节点 (scatter) ──
        save_eps = list(range(save_interval, n_epoch+1, save_interval))
        ax.scatter(save_eps, [0.25]*len(save_eps), s=25, c="#2E7D32", marker="^",
                   zorder=5, edgecolors="white", linewidths=0.5)

        # ── 图例 ──
        legend_elements = [
            mpatches.Patch(facecolor="#E3F2FD", edgecolor="#90CAF9", label=f"Training ({n_epoch} ep)"),
            mpatches.Patch(facecolor="#FFF3E0", alpha=0.5, edgecolor="#FFB74D",
                          label=f"Warmup ({warmup_epochs} ep)"),
            plt.Line2D([0],[0], marker="v", color="w", markerfacecolor="#D32F2F",
                       markersize=8, label=f"Eval ({len(eval_eps)}×, every {eval_interval} ep)"),
            plt.Line2D([0],[0], marker="^", color="w", markerfacecolor="#2E7D32",
                       markersize=7, label=f"Save ({len(save_eps)}×, every {save_interval} ep)"),
        ]
        ax.legend(handles=legend_elements, loc="lower center", ncol=4,
                  fontsize=7, frameon=True, edgecolor="#ddd", bbox_to_anchor=(0.5, -0.35))

        # ── 样式 ──
        ax.set_xlim(-n_epoch*0.02, n_epoch*1.02)
        ax.set_ylim(-0.35, 0.7)
        ax.set_yticks([])
        ax.set_xlabel("Epoch", fontsize=9, color=C_GREY)
        ax.tick_params(colors=C_GREY, labelsize=8)
        ax.spines["left"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.12)

        ax.set_title(f"Training Plan — {category}  ({n_epoch} ep × {n_step} step/epoch"
                     f" = {total_step:,} total steps)",
                     fontsize=12, fontweight="bold", pad=12)

        fig.tight_layout()
        p = Path(save_dir) / "training_gantt.png"
        fig.savefig(p, dpi=200); plt.close(fig); return p


# ═══════════════════════════════════════════════════════════════════════════
#  训练主函数
# ═══════════════════════════════════════════════════════════════════════════

def main(config, resume=None):
    """
    DiCoAD 训练入口。config 是根目录 train.py 传入的 YAML 字典。

    参数 (config 里的关键字段):
        config['data']          — 数据集配置 (batch_size, category, data_root…)
        config['diffusion']     — 扩散模型架构 (depth, width, z_channels…)
        config['backbone']      — backbone 配置 (efficientnet-b4, outblocks…)
        config['optimizer']     — 优化器 + 调度器 (init_lr, peak_lr, warmup…)
        config['logging']       — 日志频率 + 保存路径
        config['evaluation']    — 评估间隔 + 步数
        config['meta']          — 随机种子 + 设备

        resume (dict): {"path": str, "mode": "full"|"weights"}, None=从头训练
    """
    pprint(config)    # 打印完整配置，方便核对

    # ── Wandb 初始化 (可选) ──
    if use_wandb:
        project = os.environ.get("WANDB_PROJECT")
        entity  = os.environ.get("WANDB_ENTITY")
        if project is None:
            raise ValueError("Please set the WANDB_PROJECT environment variable.")
        if entity is None:
            raise ValueError("Please set the WANDB_ENTITY environment variable.")
        wandb.init(project=project, entity=entity, config=config)

    # ── 随机种子 + 设备 ──
    seed = config['meta']['seed']
    device = get_device(config['meta'].get('device', 'cuda'))
    manual_seed(seed, device)           # CPU + GPU 都设种子
    np.random.seed(seed)                # numpy 的种子（数据 shuffle 用）

    # ── 数据集 ──
    batch_size = config['data']['batch_size']

    # 训练集: 只看正常样本（Diffusion 训练的隐式前提）
    train_dataset = build_dataset(**config['data'])

    # 评估集: deepcopy 防止修改 config['data']（否则 config.yaml 被污染，续训练崩）
    dataset_config = copy.deepcopy(config['data'])
    dataset_config['train'] = False     # 切换到测试模式
    dataset_config['anom_only'] = True   # 只要异常
    anom_dataset = build_dataset(**dataset_config)
    dataset_config['anom_only'] = False  # 只要正常
    dataset_config['normal_only'] = True
    normal_dataset = build_dataset(**dataset_config)

    is_multi = isinstance(normal_dataset, ConcatDataset) or isinstance(anom_dataset, ConcatDataset)

    # 评估用 DataLoader: batch=1, 不 shuffle（顺序: normal 在前, anomaly 在后）
    # Mac 上 multiprocessing 用 spawn 模式，num_workers>0 必崩 → 强制 0
    _ev_nw = 0 if device.type in ("cpu", "mps") else config['data'].get('num_workers', 1)
    if is_multi:
        # 多类别: 每类独立 DataLoader（evaluate_inv 期望 list of loaders）
        anom_loader = [DataLoader(ds, batch_size=1, shuffle=False, num_workers=_ev_nw)
                       for ds in anom_dataset.datasets]
        normal_loader = [DataLoader(ds, batch_size=1, shuffle=False, num_workers=_ev_nw)
                         for ds in normal_dataset.datasets]
    else:
        anom_loader   = [DataLoader(anom_dataset, batch_size=1, shuffle=False, num_workers=_ev_nw)]
        normal_loader = [DataLoader(normal_dataset, batch_size=1, shuffle=False, num_workers=_ev_nw)]

    # 训练用 DataLoader: shuffle=True → 每个 epoch 随机打乱
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True,
        pin_memory=config['data']['pin_memory'],
        num_workers=config['data']['num_workers'],
        drop_last=True)    # 丢弃最后不完整 batch

    # ── 构建模型 ──
    # 扩散模型输入形状 = backbone 输出形状
    diff_in_sh = get_backbone_feature_shape(model_type=config['backbone']['model_type'])

    # 构建 train.py 选择的 DiT / UNet；CCG 通过独立布尔开关注入训练前向。
    innovation_config = config.get("innovations", {})
    model: Denoiser = get_denoiser(
        **config['diffusion'],
        input_shape=diff_in_sh,
        ccg_enabled=innovation_config.get("ccg_enabled", False),
        ccg_weight=innovation_config.get("ccg_weight", 0.1),
        ccg_eps=innovation_config.get("ccg_eps", 1e-6),
    )

    # EMA 副本: 独立的一份权重，推理时不更新，只做移动平均
    ema_decay = config['diffusion']['ema_decay']              # 通常 0.999
    model_ema = copy.deepcopy(model)                          # 完全复制一份
    model.to(device)
    model_ema.to(device)

    # backbone: ImageNet 预训练，冻结参数
    backbone_kwargs = config['backbone']
    print(f"特征空间重建 backbone: {backbone_kwargs['model_type']}")
    feature_extractor = get_backbone(**backbone_kwargs)
    feature_extractor.to(device).eval()    # eval() = 关闭 dropout / BatchNorm 更新

    # ── 优化器 + 学习率调度 ──
    # 只优化扩散去噪网络的参数，不包括 backbone
    optimizer = get_optimizer([model], **config['optimizer'])
    if config['optimizer']['scheduler_type'] == 'none':
        scheduler = None    # 不做学习率调度
    else:
        scheduler = get_lr_scheduler(optimizer, **config['optimizer'],
                                      iter_per_epoch=len(train_loader))

    # ── 保存目录 ──
    save_dir = Path(config['logging']['save_dir'])
    ckpt_dir = save_dir / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── 断点续训：加载 checkpoint 恢复 ──
    start_epoch = 0
    best_mad = 0
    if resume:
        resume_cp = resume["path"]
        resume_md = resume["mode"]
        model.to(device)
        model_ema.to(device)

        if resume_md == "full" and os.path.isfile(resume_cp):
            print(f"\n  📂 加载完整 checkpoint: {resume_cp}")
            ckpt = torch.load(resume_cp, map_location="cpu", weights_only=True)

            model.load_state_dict(ckpt["model"])
            model_ema.load_state_dict(ckpt["model_ema"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if scheduler is not None and ckpt.get("scheduler") is not None:
                scheduler.load_state_dict(ckpt["scheduler"])

            start_epoch  = ckpt.get("epoch", 0)
            best_mad     = ckpt.get("best_mad", 0)
            _resume_step = ckpt.get("global_step", 0)

            # AdamW momentum/variance → 设备
            _opt_state = optimizer.state_dict()
            for pg in _opt_state["state"].values():
                for k, v in pg.items():
                    if isinstance(v, torch.Tensor):
                        pg[k] = v.to(device)
            optimizer.load_state_dict(_opt_state)

            print(f"     已恢复: Epoch {start_epoch}/{config['optimizer']['num_epochs']}  "
                  f"步数 {_resume_step}  best_mAD {best_mad:.4f}\n")

        elif resume_md == "weights" and os.path.isfile(resume_cp):
            print(f"\n  📂 加载模型权重: {resume_cp}")
            ckpt = torch.load(resume_cp, map_location="cpu", weights_only=True)
            # model_latest.pth 或 checkpoint 里的 "model" key
            if isinstance(ckpt, dict) and "model" in ckpt:
                model.load_state_dict(ckpt["model"])
                model_ema.load_state_dict(ckpt.get("model_ema", ckpt["model"]))
            else:
                model.load_state_dict(ckpt)
                model_ema.load_state_dict(ckpt)
            print(f"     仅恢复模型权重，优化器/调度器从头开始\n")

        else:
            print(f"  ⚠ 续训文件未找到 ({resume_cp})，从头开始训练\n")

    # 保存一份配置副本，以后想复现直接看这个文件
    with open(save_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f)
    print(f"Config saved to {save_dir / 'config.yaml'}")

    # ── 训练启动横幅 ──
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_train  = len(train_dataset)       # 训练样本数（只有正常图）
    n_eval   = len(anom_dataset) + len(normal_dataset)
    n_batch  = len(train_loader)        # 每 ep 的 batch 数
    n_epoch  = config['optimizer']['num_epochs']
    log_int  = config["logging"]["log_interval"]
    save_int = config["logging"]["save_interval"]
    eval_int = config["evaluation"]["eval_interval"]
    lr_name  = config['optimizer'].get('scheduler_type', 'none')
    lr_peak  = config['optimizer'].get('peak_lr', config['optimizer'].get('init_lr', '?'))
    sched_str = f"{lr_name} (峰值 {lr_peak})" if lr_name != 'none' else "固定"
    _cat_str = "all ×15" if is_multi else config['data'].get('category', '?')
    _ccg_state = "ON" if innovation_config.get("ccg_enabled", False) else "OFF"
    _eval_innovation_state = innovation_config.get("eval_spec", "none")
    _denoiser_type = config['diffusion'].get('model_type', 'dit').lower()
    if _denoiser_type == "dit":
        _network_line = (
            f"扩散网络: DiT   depth={config['diffusion']['depth']}  "
            f"width={config['diffusion']['width']}"
        )
    elif _denoiser_type == "unet":
        _network_line = (
            "扩散网络: UNet (DDPM)   "
            f"base={config['diffusion'].get('unet_model_channels', 512)}  "
            f"res_blocks={config['diffusion'].get('unet_num_res_blocks', 2)}"
        )
    else:
        _network_line = f"扩散网络: {_denoiser_type}"

    # ── 训练启动面板 ──
    _console.print()
    _console.print(_RichPanel.fit(
        f"设备: [bold]{device}[/bold]   │   类别: [bold cyan]{_cat_str}[/bold cyan]   │   "
        f"{_network_line}\n"
        f"参数量: [bold]{n_params:.0f}M[/bold]   │   backbone: {backbone_kwargs['model_type']} (冻结)\n"
        f"训练集: [bold]{n_train}[/bold] 张（仅正常）   │   "
        f"验证集: {n_eval} 张（[green]{len(normal_dataset)}[/green] 正常 + [red]{len(anom_dataset)}[/red] 异常）\n"
        f"总轮数: [bold]{n_epoch} ep[/bold] × {n_batch} step = [bold]{n_epoch*n_batch:,}[/bold] step   │   "
        f"学习率: {sched_str}   EMA: {ema_decay}\n"
        f"创新: CCG={_ccg_state}   │   中途评估={_eval_innovation_state}\n"
        f"日志: 每 {log_int} step   │   保存: 每 {save_int} ep   │   评估: 每 {eval_int} ep",
        title="DiCoAD 训练配置",
        border_style="blue", padding=(1, 2)))

    # ── 加速选项 ──
    _use_amp  = config.get("meta", {}).get("amp", False)
    _grad_acc = config.get("meta", {}).get("grad_accum", 1)
    _grad_acc = max(1, int(_grad_acc))
    _amp_ctx  = get_autocast_context(device, dtype=torch.bfloat16) if _use_amp else nullcontext()
    _scaler   = torch.amp.GradScaler() if _use_amp and device.type == "cuda" else None
    m_eff = batch_size * _grad_acc
    if _grad_acc > 1 or _use_amp:
        _amp_label = "bf16" if _use_amp else "fp32"
        _acc_label = f"梯度累积 {_grad_acc} step → 等效 batch={m_eff}" if _grad_acc > 1 else "不累积"
        _console.print(f"  [dim]⚡ {_amp_label}  │  {_acc_label}[/dim]")

    # ── 初始化训练可视化器 ──
    visualizer = TrainingVisualizer(str(save_dir), _cat_str,
                                    n_epoch, n_batch, device)
    if resume and resume_md == "full" and start_epoch > 0:
        visualizer.global_step = ckpt.get("global_step", 0)
        visualizer.step_losses  = ckpt.get("step_losses", [])
        visualizer.step_lrs     = ckpt.get("step_lrs", [])
        visualizer.eval_epochs  = ckpt.get("eval_epochs", [])
        visualizer.eval_mads    = ckpt.get("eval_mads", [])
        visualizer.eval_details = ckpt.get("eval_details", [])

    # ── 生成训练甘特图 ──
    _warmup_ep = config['optimizer'].get('warmup_epochs', 2)
    TrainingVisualizer.plot_gantt(str(save_dir), _cat_str, n_epoch, n_batch,
                                  _warmup_ep, eval_int, save_int)

    model.train()           # DiT 进入训练模式（启用 dropout）
    total_t0 = time.time()  # 全流程计时起点
    running_loss = 0.0      # 滑动平均 loss（用于日志平滑）
    _loss_smooth = 0.92     # 平滑系数（越高越平滑，越低躁点越多）

    for epoch in range(start_epoch, n_epoch):
        ep_t0 = time.time()
        ep_loss = 0.0

        # ── Epoch 分隔 — 进度条宽度从 30 增长到 78，翻看时一眼识别进度 ──
        _s_total = n_epoch * n_batch
        _s_done  = epoch * n_batch
        _s_pct   = _s_done / _s_total * 100
        _bar_w   = 30 + int(48 * _s_pct / 100)
        _bar     = "━" * _bar_w

        _console.print()
        _console.print(_RichRule(
            f"EPOCH  {epoch+1} / {n_epoch}",
            style="bold cyan", characters="━"))
        _console.print(_RichPanel.fit(
            f"[dim]{_s_done:,} / {_s_total:,} step  ({_s_pct:.1f}% 完成)"
            f"   │   {n_batch} step/epoch   │   等效 batch={m_eff}"
            f"{'   │   bf16' if _use_amp else ''}"
            f"{'   │   梯度累积 ×'+str(_grad_acc) if _grad_acc>1 else ''}",
            border_style="cyan", padding=(0, 2)))

        # ── 内层循环 ──
        optimizer.zero_grad()
        for i, data in enumerate(train_loader):
            img    = data["samples"].to(device)       # (B,3,256,256) 归一化图像
            labels = data["clslabels"].to(device)     # (B,) 类别编号 0-14

            # ① Backbone 冻结提取特征 → f₀ (B,272,16,16)
            with torch.no_grad():
                x, _ = feature_extractor(img)

            # ② DiT 前向 + 反向: AMP autocast 自动用 bf16/fp16
            with _amp_ctx:
                loss = model(x, labels)

            # ③ 反向 — 梯度累积: loss/=N 让 N step 的梯度加一起等于一次大 batch
            _step_loss_raw = loss.item()
            _scaled_loss = loss / _grad_acc
            if _scaler is not None:
                _scaler.scale(_scaled_loss).backward()   # CUDA fp16: GradScaler
            else:
                _scaled_loss.backward()                  # bf16/fp32: 直接 backward

            # 梯度累积完成 → 更新权重
            if (i + 1) % _grad_acc == 0:
                # 梯度裁剪 (对整个累积的梯度)
                if config['optimizer']['grad_clip']:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   config['optimizer']['grad_clip'])
                # scaler.step / scaler.update（CUDA fp16 专用），bf16 直接 step
                if _scaler is not None:
                    _scaler.step(optimizer)
                    _scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()

                # ④ 学习率调整（warmup → cosine）
                if scheduler is not None:
                    scheduler.step()

                # ⑤ EMA 更新: θ_ema = λ·θ_ema + (1-λ)·θ
                for ema_p, model_p in zip(model_ema.parameters(), model.parameters()):
                    ema_p.data.mul_(ema_decay).add_(model_p.data, alpha=1.0 - ema_decay)

            # ── 记录到可视化器 ──
            _lr = scheduler.get_last_lr() if scheduler else lr_peak
            visualizer.record_step(_step_loss_raw, _lr)

            # ── 动态进度条: 每 step 更新（同行覆盖，不刷屏）──
            ep_loss += _step_loss_raw
            running_loss = (_loss_smooth * running_loss + (1 - _loss_smooth) * _step_loss_raw
                            if running_loss else _step_loss_raw)

            _pct  = (i + 1) / n_batch * 100
            _bar  = "█" * int(_pct // 5) + "░" * (20 - int(_pct // 5))
            _elap = time.time() - ep_t0
            _eta  = _elap / (i + 1) * (n_batch - i - 1) if i > 0 else 0
            _i_acc = (i + 1) % _grad_acc or _grad_acc
            _grad_tag = f" ⚡Acc{_i_acc}/{_grad_acc}" if _grad_acc > 1 else ""

            print(f"\r  Epoch {epoch+1:3d}/{n_epoch} | [{_bar}] {_pct:3.0f}%  "
                  f"{i+1:4d}/{n_batch} | 已耗时 {int(_elap//60)}m{int(_elap%60):02d}s  "
                  f"剩余 {int(_eta//60)}m{int(_eta%60):02d}s | Loss {_step_loss_raw:.4f}  "
                  f"平滑 {running_loss:.4f}{_grad_tag}  LR {_lr:.2e}",
                  end="", flush=True)

        # ── 梯度累积收尾 ──
        if _grad_acc > 1 and (n_batch % _grad_acc) != 0:
            if config['optimizer']['grad_clip']:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               config['optimizer']['grad_clip'])
            if _scaler is not None:
                _scaler.step(optimizer); _scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None: scheduler.step()
            for ema_p, model_p in zip(model_ema.parameters(), model.parameters()):
                ema_p.data.mul_(ema_decay).add_(model_p.data, alpha=1.0 - ema_decay)

        print()  # 覆盖进度条残余，换行

        # ── Epoch 收尾 ──
        ep_sec = time.time() - ep_t0
        avg_loss = ep_loss / n_batch
        _console.print(_RichRule("✓ 完成", style="green", characters="─"))
        _console.print(
            f"[green]  耗时 {int(ep_sec//60)}m{int(ep_sec%60):02d}s"
            f"   │   平均 Loss {avg_loss:.4f}   │   平滑 Loss {running_loss:.4f}[/green]")

        # ── 保存检查点 ──
        if (epoch + 1) % save_int == 0:
            ckpt_t0 = time.time()
            torch.save(model.state_dict(), ckpt_dir / "model_latest.pth")
            torch.save(model_ema.state_dict(), ckpt_dir / "model_ema_latest.pth")
            # 统一断点续训文件：包含模型/优化器/调度器/epoch/可视化历史
            torch.save({
                "model":      model.state_dict(),
                "model_ema":  model_ema.state_dict(),
                "optimizer":  optimizer.state_dict(),
                "scheduler":  scheduler.state_dict() if scheduler else None,
                "epoch":      epoch + 1,
                "best_mad":   best_mad,
                "global_step": visualizer.global_step,
                "step_losses": visualizer.step_losses,
                "step_lrs":    visualizer.step_lrs,
                "eval_epochs": visualizer.eval_epochs,
                "eval_mads":   visualizer.eval_mads,
                "eval_details": visualizer.eval_details,
            }, ckpt_dir / "checkpoint.pth")
            print(f"  💾 检查点已保存（{time.time() - ckpt_t0:.1f}s）→ {ckpt_dir}/")

        # ── 中途评估 ──
        if (epoch + 1) % eval_int == 0:
            _console.print()
            _console.print(_RichRule(
                f"📊 评估 Epoch {epoch+1}   |   DDIM {config['evaluation']['eval_step']} 步"
                f"   |   {n_eval} 张测试图   |   推理中…",
                style="yellow", characters="─"))
            ev_t0 = time.time()
            model.eval()

            # 评估结果输出到 evals/ep{N}/ 子目录
            _eval_dir = save_dir / "evals" / f"ep{epoch+1:03d}"
            _eval_dir.mkdir(parents=True, exist_ok=True)
            config["logging"]["save_dir"] = str(_eval_dir)

            # 传 args 启用可视化（per_image + anomaly_maps + visualizations）
            _ev_args = argparse.Namespace(
                save_dir=str(save_dir), eval_strategy="inversion",
                category=config['data'].get('category','bottle'),
                eval_step=config["evaluation"]["eval_step"],
                noise_step=8, seed=config['meta']['seed'],
                visualize_samples=True, use_ema_model=False, use_best_model=False,
                innovations=innovation_config.get("eval_spec", "none"),
                shapley_reference_samples=innovation_config.get(
                    "shapley_reference_samples", 32
                ),
                shapley_covariance_shrinkage=innovation_config.get(
                    "shapley_covariance_shrinkage", 0.1
                ),
                shapley_positive_only=innovation_config.get(
                    "shapley_positive_only", True
                ),
                cta_tail_ratio=innovation_config.get("cta_tail_ratio", 0.05),
                cta_coherence_weight=innovation_config.get(
                    "cta_coherence_weight", 1.0
                ),
                cta_global_weight=innovation_config.get(
                    "cta_global_weight", 0.0
                ),
                cta_connectivity=innovation_config.get("cta_connectivity", 8),
            )

            metrics_dict = evaluate_inv(
                model, feature_extractor, anom_loader, normal_loader,
                config, diff_in_sh, epoch + 1,
                config["evaluation"]["eval_step"], device, args=_ev_args)

            # 恢复 save_dir
            config["logging"]["save_dir"] = str(save_dir)

            # 多类别: 取各类 mAD 均值
            if is_multi:
                current_mad = float(np.mean([v["mAD"] for v in metrics_dict.values()]))
            else:
                current_mad = metrics_dict[config['data'].get('category', 'bottle')]["mAD"]

            if current_mad > best_mad:
                best_mad = current_mad
                torch.save(model.state_dict(), ckpt_dir / "model_best.pth")
                torch.save({
                    "model":model.state_dict(),"model_ema":model_ema.state_dict(),
                    "optimizer":optimizer.state_dict(),
                    "scheduler":scheduler.state_dict() if scheduler else None,
                    "epoch":epoch+1,"best_mad":best_mad,
                    "global_step":visualizer.global_step,
                    "step_losses":visualizer.step_losses,"step_lrs":visualizer.step_lrs,
                    "eval_epochs":visualizer.eval_epochs,"eval_mads":visualizer.eval_mads,"eval_details":visualizer.eval_details,
                }, ckpt_dir / "checkpoint.pth")
                _flag = "✨ 新纪录！"
            else:
                _flag = f"（最佳 {best_mad:.4f}）"

            if use_wandb:
                wandb.log({"mAD": current_mad, "epoch": epoch + 1})

            ev_sec = time.time() - ev_t0
            _console.print(_RichRule(
                f"📈 mAD = {current_mad:.4f}  {_flag}   |   耗时 {int(ev_sec//60)}m{int(ev_sec%60):02d}s",
                style="yellow", characters="─"))

            # ── 记录 + 生成曲线 ──
            visualizer.record_eval(epoch + 1, current_mad, metrics_dict)
            _ok = []
            if visualizer.plot_training_curves(epoch=epoch+1): _ok.append("Loss/LR")
            if visualizer.plot_eval_metrics(): _ok.append("7 metrics")
            if is_multi:
                if TrainingVisualizer.plot_per_class_metrics(
                        str(save_dir), epoch+1): _ok.append("15 classes")

            # ── 分数分布（多类时取第一个类的 per_image 数据）──
            try:
                import json
                _jp = _eval_dir / "per_image" / "per_image.json"
                # 多类 eval 时 per_image 在子目录 {category}/per_image/ 下
                if not _jp.exists() and is_multi:
                    _first_cat_dir = next(_eval_dir.glob("*/per_image/"), None)
                    if _first_cat_dir:
                        _jp = _first_cat_dir / "per_image.json"
                if _jp.exists():
                    with open(_jp) as f:
                        _pd = json.load(f)
                    _ns = [r["anomaly_score"] for r in _pd if r["true_label_code"]==0]
                    _as = [r["anomaly_score"] for r in _pd if r["true_label_code"]==1]
                    if _ns and _as:
                        TrainingVisualizer.plot_score_distribution(
                            str(_eval_dir), _cat_str, epoch+1, _ns, _as)
                        _ok.append("分布")
            except Exception: pass

            # ── 样本检测 ──
            try:
                from PIL import Image as PILImage
                _sp = []
                for _k in range(min(2, len(normal_dataset))):
                    _it = normal_dataset[_k]
                    _sp.append((PILImage.open(_it["filenames"]).convert("RGB"),
                                "normal", _it["filenames"]))
                for _k in range(min(2, len(anom_dataset))):
                    _it = anom_dataset[_k]
                    _sp.append((PILImage.open(_it["filenames"]).convert("RGB"),
                                "anomaly", _it["filenames"]))
                if _sp:
                    from scripts.evaluation import init_denoiser
                    _ev = init_denoiser(config["evaluation"]["eval_step"], device,
                                       config, diff_in_sh, inherit_model=model)
                    TrainingVisualizer.plot_sample_detections(
                        str(_eval_dir), _cat_str, epoch+1, _sp, device,
                        feature_extractor, _ev)
                    _ok.append("样本")
            except Exception: pass

            if _ok:
                print(f"      {' · '.join(_ok)} → curves/  &  {_eval_dir.name}/")
            print()
            model.train()

    # ── 训练结束 ──
    total_sec = time.time() - total_t0
    _console.print()
    _console.print(_RichPanel.fit(
        f"[bold green]✅  训练完成！[/bold green]\n\n"
        f"共 {n_epoch} ep   |   "
        f"{int(total_sec//3600)}h{int(total_sec%3600//60)}m{int(total_sec%60)}s   |   "
        f"最佳 mAD = [bold yellow]{best_mad:.4f}[/bold yellow]",
        border_style="green", padding=(1, 3)))

    torch.save(model.state_dict(), ckpt_dir / "model_latest.pth")
    torch.save(model_ema.state_dict(), ckpt_dir / "model_ema_latest.pth")
    # 最终 checkpoint.pth（用于断点续训）
    torch.save({
        "model":      model.state_dict(),
        "model_ema":  model_ema.state_dict(),
        "optimizer":  optimizer.state_dict(),
        "scheduler":  scheduler.state_dict() if scheduler else None,
        "epoch":      n_epoch,
        "best_mad":   best_mad,
        "global_step": visualizer.global_step,
        "step_losses": visualizer.step_losses,
        "step_lrs":    visualizer.step_lrs,
        "eval_epochs": visualizer.eval_epochs,
        "eval_mads":   visualizer.eval_mads,
                "eval_details": visualizer.eval_details,
    }, ckpt_dir / "checkpoint.pth")
    print(f"\n  最终模型 → {ckpt_dir}/")
    print(f"      model_latest.pth  model_ema_latest.pth  checkpoint.pth")
    if best_mad > 0:
        print(f"      model_best.pth  (mAD={best_mad:.4f})")
    print()


if __name__ == "__main__":
    args = parse_args()
    main(args)
