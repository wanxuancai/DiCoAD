"""
┌─────────────────────────────────────────────────────────────────────┐
│                         utils.py — 工具函数集                         │
├─────────────────────────────────────────────────────────────────────┤
│ 这个文件是 DiCoAD 项目的「基础设施层」。所有其他模块都从这里导入         │
│ 设备管理、随机种子、优化器、学习率调度器等训练所需的基础组件。          │
│                                                                     │
│ 核心函数一览:                                                        │
│   get_device()          → 自动检测 CUDA / MPS / CPU                │
│   manual_seed()         → 跨设备设置随机种子（保证可复现）            │
│   synchronize()         → 等待设备上所有操作完成                     │
│   empty_cache()         → 清空设备显存/内存缓存                      │
│   get_autocast_context()→ 混合精度推理（自动选择 amp 后端）           │
│   init_distributed()    → 分布式训练进程组初始化                     │
│   get_optimizer()       → 构建 Adam / AdamW / SGD 优化器            │
│   get_lr_scheduler()    → 构建学习率调度器（cosine / warmup_cosine） │
│   AverageMeter          → 移动平均计数器（统计 loss、耗时等）         │
└─────────────────────────────────────────────────────────────────────┘
"""

import os
import torch
import torch.distributed as dist      # 多 GPU 分布式训练的通信后端
import math
from torch import nn
from torch.optim import Adam, AdamW, SGD
from typing import Any, Dict, List, Tuple, Optional, Union

import logging
logger = logging.getLogger(__name__)   # 每个模块独立的日志记录器


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                           设备管理 (Device Management)                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def get_device(user_preference: Optional[Union[str, torch.device]] = None) -> torch.device:
    """
    自动检测并返回最佳可用设备。

    检测优先级: CUDA (NVIDIA GPU) > MPS (Apple GPU) > CPU
    如果用户明确指定了设备类型，且该设备可用，则优先使用。

    为什么需要这个函数?
      - PyTorch 默认用 CPU，但训练/推理需要 GPU 加速
      - 不同操作系统的 GPU 后端不同: Linux → CUDA, macOS → MPS
      - 这个函数让代码在 Mac / Linux / Windows 上都能自动跑，不需要手动改设备

    参数:
        user_preference: 用户偏好的设备。
            "cuda" / "cuda:0" → 指定 NVIDIA GPU
            "mps"             → 指定 Apple GPU
            "cpu"             → 指定 CPU（Mac 大模型推理时推荐）
            "auto" / None     → 自动检测
            torch.device 对象  → 直接返回 .type

    返回:
        torch.device: 实际使用的设备对象。例如 torch.device('cuda') 或 torch.device('cpu')

    使用示例:
        >>> device = get_device()           # Mac 上返回 mps, Linux+GPU 返回 cuda
        >>> device = get_device("cpu")       # 强制 CPU
        >>> model.to(device)                 # 模型搬到对应设备
    """
    # ---- 第 1 步: 解析用户输入 ----
    # 把字符串 "cuda" / "mps" / "cpu" 或 torch.device 对象统一成类型名
    if isinstance(user_preference, torch.device):
        # 如果传入的就是 torch.device 对象，直接取它的 type 属性
        requested_type = user_preference.type        # 例: "cuda", "mps", "cpu"
    elif isinstance(user_preference, str) and user_preference not in ('', 'auto'):
        # 如果传入字符串 "cuda:0"，只取冒号前的部分 → "cuda"
        requested_type = user_preference.split(':')[0]
    else:
        # 没传入或传入 "auto" → 走自动检测
        requested_type = None

    # ---- 第 2 步: 按用户请求分配 ----
    # CPU 直接返回，不需要检查 is_available()
    if requested_type == 'cpu':
        return torch.device('cpu')

    # NVIDIA GPU: 检查 torch.cuda.is_available()
    # 注意: 即使装了 PyTorch CUDA 版本，没有 NVIDIA 驱动也会返回 False
    if requested_type == 'cuda' and torch.cuda.is_available():
        # 保留用户指定的具体设备编号，如 "cuda:1"
        device_str = user_preference if (isinstance(user_preference, str) and user_preference != 'cuda') else 'cuda'
        return torch.device(device_str)

    # Apple GPU (MPS): 检查 torch.backends.mps.is_available()
    # 需要 macOS 12.3+ 且 Apple Silicon (M1/M2/M3/M4/M5) 芯片
    if requested_type == 'mps' and torch.backends.mps.is_available():
        return torch.device('mps')

    # ---- 第 3 步: 自动检测（用户没有指定时）----
    # 优先级: CUDA > MPS > CPU
    if torch.cuda.is_available():
        return torch.device('cuda')                # NVIDIA GPU
    elif torch.backends.mps.is_available():
        return torch.device('mps')                 # Apple Silicon GPU
    else:
        return torch.device('cpu')                 # 既没有 NVIDIA 也没有 Apple GPU → CPU


def manual_seed(seed: int, device: torch.device) -> None:
    """
    设置随机种子，保证训练/推理结果可复现。

    为什么重要?
      深度学习中有很多随机性: 权重初始化、dropout、数据 shuffle、扩散采样噪声
      不固定种子的话，每次跑结果都会略有不同，无法对比实验。

    参数:
        seed:   整数种子，通常用 42（业界惯例，来自《银河系漫游指南》）
        device: 目标设备。CUDA 需要单独设种子，MPS 不需要。
    """
    # PyTorch CPU 随机种子: 影响权重初始化、数据 shuffle 等
    torch.manual_seed(seed)

    # NVIDIA GPU 需要额外设置——CUDA 有自己独立的随机数生成器
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)       # 当前 GPU
        torch.cuda.manual_seed_all(seed)   # 所有 GPU（多卡场景）

    # Apple MPS 没有单独的 manual_seed API，torch.manual_seed 已经覆盖了


def synchronize(device: torch.device) -> None:
    """
    等待设备上所有排队的操作执行完毕。

    GPU 操作是异步的——调用一个 CUDA/MPS kernel 后，Python 代码继续往下跑，
    kernel 可能在后台还没执行完。synchronize() 强制等待，确保计时准确。

    主要用在: 记录推理耗时之前，避免把 GPU 排队时间也算进去。

    参数:
        device: 要同步的设备
    """
    if device.type == 'cuda':
        torch.cuda.synchronize()           # 等待所有 CUDA stream 完成
    elif device.type == 'mps':
        torch.mps.synchronize()            # 等待所有 MPS 命令完成
    # CPU 操作默认同步，不需要额外等待


def empty_cache(device: torch.device) -> None:
    """
    清空设备的显存/内存缓存。

    PyTorch 为了效率会缓存已分配的显存，即使 tensor 已经不用了也不立即还给系统。
    这导致 nvidia-smi 看到的显存占用比实际需要的多。empty_cache() 强制释放缓存。

    主要用在: 推理完一批数据后，防止缓存累积导致 OOM (Out Of Memory)。

    参数:
        device: 要清理缓存的设备
    """
    if device.type == 'cuda':
        torch.cuda.empty_cache()           # 释放 CUDA 缓存
    elif device.type == 'mps':
        torch.mps.empty_cache()            # 释放 MPS 缓存（macOS 12.3+）


def max_memory_allocated(device: torch.device) -> float:
    """
    返回设备上已分配内存的峰值（字节）。

    用于统计推理时的内存占用，方便调 batch_size 或判断是否会 OOM。

    参数:
        device: 要查询的设备

    返回:
        float: 峰值分配内存（字节）。如果设备不支持查询，返回 0.0。
    """
    if device.type == 'cuda':
        # CUDA 有完整的显存统计 API
        return torch.cuda.max_memory_allocated()
    elif device.type == 'mps':
        # MPS 不提供 max_memory 统计，只能查当前已分配的
        try:
            return torch.mps.current_allocated_memory()
        except AttributeError:
            return 0.0      # 旧版 PyTorch 没有这个 API
    return 0.0


def get_autocast_context(device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """
    返回一个混合精度自动转换 (AMP) 的上下文管理器。

    混合精度 = 用低精度 (bfloat16/float16) 做前向/反向传播，节省显存、加速计算。
    PyTorch 的 torch.amp.autocast 会自动决定哪些操作用低精度、哪些保持高精度。

    为什么默认用 bfloat16?
      - bfloat16 的指数位和 float32 一样多，不容易溢出
      - NVIDIA A100/H100 和 Apple M 系列都原生支持 bfloat16
      - float16 在 MPS 上不稳定，bfloat16 更安全

    参数:
        device: 推理设备
        dtype:  混合精度目标类型，默认 torch.bfloat16

    返回:
        上下文管理器，用 with 包裹:
            with get_autocast_context(device):
                output = model(input)

    MPS 特别处理:
      PyTorch 2.5 的 MPS autocast 只支持 bfloat16，传其他 dtype 会报警告。
      这里检测到不支持的 dtype 时直接返回空上下文，避免红色警告刷屏。
    """
    if device.type == 'cuda':
        # NVIDIA GPU: 全能 autocast，支持 float16 和 bfloat16
        return torch.amp.autocast('cuda', dtype=dtype)
    elif device.type == 'mps':
        # Apple GPU: 2.5 版本只支持 bfloat16
        if dtype == torch.bfloat16:
            return torch.amp.autocast('mps', dtype=torch.bfloat16)
        else:
            # 不支持的类型 → 不做混合精度，直接全精度推理
            from contextlib import nullcontext
            return nullcontext()
    else:
        # CPU: 尝试 amp，不支持就跳过
        try:
            return torch.amp.autocast('cpu', dtype=dtype)
        except RuntimeError:
            from contextlib import nullcontext
            return nullcontext()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        分布式训练 (Distributed Training)                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def init_distributed(port=12345, rank_and_world_size=(None, None)):
    """
    初始化 PyTorch 分布式进程组。

    分布式训练 = 多张 GPU 同时训练同一个模型。
    每张 GPU 跑一个进程，处理不同的数据分片，梯度在进程间同步。

    这个函数尝试多种方式获取 rank（当前进程编号）和 world_size（总进程数）:
      1. 如果已经有初始化好的进程组，直接返回
      2. 尝试从 SLURM 环境变量读取（集群调度器 HPC 场景）
      3. 都失败 → 回退到单进程模式 (world_size=1, rank=0)

    参数:
        port:                进程组通信端口。多组实验同时跑时需要用不同端口。
        rank_and_world_size: (rank, world_size) 手动指定。单进程场景传入 (0, 1)。

    返回:
        (world_size, rank): 总进程数和当前进程编号

    Mac 注意事项:
      NCCL 是 NVIDIA 的 GPU 通信库，Mac 上没有。这里检测到无 CUDA 时自动切到
      Gloo 后端（CPU 通信），避免 "NCCL support is not compiled" 的红色警告。
    """
    # 如果已经有初始化好的进程组（训练中途重复调用），直接拿现有的
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()

    rank, world_size = rank_and_world_size
    os.environ['MASTER_ADDR'] = 'localhost'   # 所有进程在同一台机器上

    # 尝试从 SLURM（集群任务调度器）获取分布式参数
    if (rank is None) or (world_size is None):
        try:
            # SLURM_NTASKS = 总任务数, SLURM_PROCID = 当前任务 ID
            world_size = int(os.environ['SLURM_NTASKS'])
            rank = int(os.environ['SLURM_PROCID'])
            os.environ['MASTER_ADDR'] = os.environ['HOSTNAME']
        except Exception:
            # 不是 SLURM 环境 → 单进程模式
            logger.info('SLURM vars not set (distributed training not available)')
            world_size, rank = 1, 0
            return world_size, rank

    # 初始化进程组
    try:
        os.environ['MASTER_PORT'] = str(port)

        # 选通信后端: 有 CUDA → NCCL (GPU 直连, 最快)
        #             无 CUDA → Gloo (CPU 通信, 兼容性好)
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'

        torch.distributed.init_process_group(
            backend=backend,
            world_size=world_size,
            rank=rank)
    except Exception as e:
        world_size, rank = 1, 0
        logger.info(f'distributed training not available: {e}')

    return world_size, rank


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                             张量工具 (Tensor Utils)                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def patchify(imgs, p):
    """
    把图像切成不重叠的小块 (patches)，用于 ViT / DiT 的输入。

    例如: 32×32 图像, p=2 → 切成 16×16=256 个 2×2 的 patch
    每个 patch 展平后得到 (256, 2×2×3=12) 的张量。

    参数:
        imgs: (N, 3, H, W) 批次图像
        p:    patch 大小 (像素)

    返回:
        (N, L, p²×3) 其中 L = (H/p) × (W/p) 是 patch 数量

    这个函数在当前 DiCoAD 代码中没有直接使用（DiT 用 timm 的 PatchEmbed），
    保留作为参考实现。
    """
    # H 和 W 必须相等且能被 p 整除
    assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

    h = w = imgs.shape[2] // p     # 每行/列的 patch 数

    # reshape + einsum 技巧:
    # (N,3,H,W) → (N,3,h,p,w,p) → (N,h,w,p,p,3) → (N,h×w,p×p×3)
    x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
    x = torch.einsum('nchpwq->nhwpqc', x)    # 重排维度
    x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * 3))
    return x


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          计数器 (Meters)                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class AverageMeter(object):
    """
    移动平均计数器 — 统计任意标量序列的累计均值。

    使用场景:
      - 统计每个 batch 的平均 loss
      - 统计每张图的平均推理耗时
      - 统计峰值显存的滑动均值

    工作原理:
      内部维护 sum (加权和) 和 count (样本总数)。
      每次 update(val, n) 相当于加了 n 个值为 val 的样本。
      avg = sum / count

    使用示例:
        >>> meter = AverageMeter()
        >>> meter.update(1.0, n=2)   # 加两个值 = 1.0 的样本
        >>> meter.update(2.0, n=3)   # 加三个值 = 2.0 的样本
        >>> meter.get_avg()           # (1.0*2 + 2.0*3) / (2+3) = 8.0/5 = 1.6
    """

    def __init__(self):
        self.reset()          # 创建时自动清零

    def reset(self):
        """重置所有统计量为 0。通常在每个 epoch 开始时调用。"""
        self.val = 0          # 最近一次的值
        self.avg = 0          # 加权平均
        self.sum = 0          # 加权和
        self.count = 0        # 样本总数

    def update(self, val, n=1):
        """
        加入一个新数据点。

        参数:
            val: 本次观测值 (标量)
            n:   这个值代表的样本数 (默认 1, batch_size 时传 batch 大小)
        """
        self.val = val
        self.sum += val * n          # 累积加权和
        self.count += n              # 累积样本数
        self.avg = self.sum / self.count   # 重新计算平均

    def get_avg(self):
        """返回当前的加权平均值。"""
        return self.avg


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        学习率调度器 (LR Schedulers)                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class CosineAnnealingScheduler:
    """
    余弦退火学习率调度器 — 让学习率从初始值按余弦曲线逐渐降到最小值。

    公式:
      lr(t) = min_lr + 0.5 × (init_lr - min_lr) × (1 + cos(π × t / T))

    其中 t 是当前步数, T 是总步数。
    训练初期 lr 大 (接近 init_lr)，后期 lr 小 (接近 min_lr)。

    为什么用余弦退火?
      - 训练初期大步走 (高 lr)，快速收敛到最优解附近
      - 训练后期小步走 (低 lr)，精细调整参数
      - 余弦曲线比线性下降更平滑，不容易震荡

    参数:
        optimizer: PyTorch 优化器对象
        t_total:   总训练步数
        init_lr:   初始学习率（第 0 步的值）
        min_lr:    最小学习率（最后一步的值）
    """
    def __init__(self, optimizer, t_total: int, init_lr: float, min_lr: float):
        self.optimizer = optimizer
        self.t_total = t_total
        self.init_lr = init_lr
        self.min_lr = min_lr
        self.step_num = 0       # 当前步数计数

        # 初始化时就把 lr 设到 init_lr，确保从正确的值开始
        self._set_lr(init_lr)

    def _set_lr(self, lr: float):
        """内部方法: 把优化器里所有参数组的学习率改成 lr。"""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        self.last_lr = lr      # 记录最后一次设的 lr，供 get_last_lr() 查询

    def step(self):
        """每训练一步调用一次，lr 沿余弦曲线下降。"""
        self.step_num += 1

        # progress ∈ [0, 1]，0=刚开始, 1=最后一步
        progress = self.step_num / max(1, self.t_total)

        # 余弦退火公式: 1+cos(π·progress) 在 progress=0 时为 2, progress=1 时为 0
        lr = self.min_lr + 0.5 * (self.init_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        self._set_lr(lr)

    def get_last_lr(self):
        """返回最后一次设的 lr 值。用于日志和 Wandb 记录。"""
        return self.last_lr

    def state_dict(self):
        return {"step_num": self.step_num, "init_lr": self.init_lr,
                "t_total": self.t_total, "min_lr": self.min_lr,
                "last_lr": self.last_lr}

    def load_state_dict(self, sd):
        self.step_num = sd["step_num"]
        self.init_lr  = sd["init_lr"]
        self.t_total  = sd["t_total"]
        self.min_lr   = sd["min_lr"]
        self._set_lr(sd["last_lr"])


class WarmupCosineAnnealingScheduler:
    """
    预热 + 余弦退火学习率调度器 — DiCoAD 训练默认使用的策略。

    训练分两阶段:
      ┌────────────────────────────────────────────────────────┐
      │  第 1 阶段: Linear Warmup (线性预热)                    │
      │    lr 从 init_lr 线性增长到 peak_lr                    │
      │    持续 warmup_steps 步                                │
      │    目的: 模型刚开始训练时参数是随机的，太大的 lr 会炸    │
      │          用小 lr 慢慢起步，等参数稳定了再加速            │
      ├────────────────────────────────────────────────────────┤
      │  第 2 阶段: Cosine Annealing (余弦退火)                 │
      │    lr 从 peak_lr 按余弦曲线降到 min_lr (1e-6)          │
      │    持续 (t_total - warmup_steps) 步                    │
      │    目的: 逐渐收窄学习率，让模型精细收敛                  │
      └────────────────────────────────────────────────────────┘

    公式:
      预热阶段:  lr = init_lr + (peak_lr - init_lr) × step/warmup       线性
      退火阶段:  lr = min_lr + 0.5×(peak_lr - min_lr)×(1+cos(π×progress)) 余弦

    DiCoAD 配置:
      warmup_epochs = 40, num_epochs = 300
      → 前 40 轮慢慢升到 peak_lr=5e-5, 后 260 轮余弦降到 1e-6

    参数:
        optimizer:     PyTorch 优化器
        warmup_steps:  预热持续步数
        t_total:       总训练步数
        init_lr:       预热开始时的学习率
        peak_lr:       预热结束 / 退火开始时的学习率（整个训练的最高 lr）
    """
    def __init__(self, optimizer, warmup_steps: int, t_total: int, init_lr: float, peak_lr: float):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.t_total = t_total
        self.init_lr = init_lr
        self.peak_lr = peak_lr
        self.min_lr = 1e-6        # 退火终点，固定为 0.000001
        self.step_num = 0

        self._set_lr(init_lr)     # 从 init_lr 开始

    def _set_lr(self, lr: float):
        """内部方法: 设所有参数组的学习率。"""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        self.last_lr = lr

    def step(self):
        """每步调一次。根据当前步数判断在预热阶段还是退火阶段。"""
        self.step_num += 1

        if self.step_num < self.warmup_steps:
            # ── 预热: lr 线性爬升 ──
            # 例: warmup=40步, step=10 → 完成了 10/40=25% → lr=init+0.25×(peak-init)
            lr = self.init_lr + (self.peak_lr - self.init_lr) * (self.step_num / self.warmup_steps)
        else:
            # ── 退火: lr 余弦下降 ──
            # progress ∈ [0,1], 0=刚过预热, 1=最后一步
            progress = (self.step_num - self.warmup_steps) / max(1, (self.t_total - self.warmup_steps))
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))  # 2→0
            lr = self.min_lr + (self.peak_lr - self.min_lr) * cosine_decay

        self._set_lr(lr)

    def get_last_lr(self):
        """返回最后一次设置的 lr 值。"""
        return self.last_lr

    def state_dict(self):
        return {
            "step_num":    self.step_num,
            "init_lr":     self.init_lr,
            "peak_lr":     self.peak_lr,
            "warmup_steps": self.warmup_steps,
            "t_total":     self.t_total,
            "last_lr":     self.last_lr,
        }

    def load_state_dict(self, sd):
        self.step_num = sd["step_num"]
        self.init_lr  = sd["init_lr"]
        self.peak_lr  = sd["peak_lr"]
        self.warmup_steps = sd["warmup_steps"]
        self.t_total  = sd["t_total"]
        self._set_lr(sd["last_lr"])


class ConstScheduler:
    """
    恒定学习率调度器 — lr 永远不变。

    用在你不想调 lr 的时候（消融实验、debug 时快速验证）。
    """
    def __init__(self, optimizer, init_lr: float):
        self.optimizer = optimizer
        self.init_lr = init_lr
        self.step_num = 0
        self._set_lr(init_lr)

    def _set_lr(self, lr: float):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        self.last_lr = lr

    def step(self):
        self.step_num += 1
        self._set_lr(self.init_lr)    # 永远设回 init_lr，不变

    def get_last_lr(self):
        return self.last_lr

    def state_dict(self):
        return {"step_num": self.step_num, "init_lr": self.init_lr}

    def load_state_dict(self, sd):
        self.step_num = sd["step_num"]
        self.init_lr  = sd["init_lr"]
        self._set_lr(self.init_lr)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                    优化器 & 调度器工厂函数 (Factory)                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def get_optimizer(
    models: List[nn.Module],
    *,
    optimizer_name: str,
    init_lr: float,
    weight_decay: float,
    **kwargs: Any,
):
    """
    根据名称字符串构建优化器。

    支持: Adam / RAdam / AdamW / SGD

    为什么把这封装成函数?
      YAML 配置文件里只能写字符串，不能写 Python 对象。
      这个函数把 "adamw" 翻译成 torch.optim.AdamW 实例。

    参数:
        models:          模型列表。会把所有模型的参数收集起来一起优化。
        optimizer_name:  优化器名称 "adam" | "radam" | "adamw" | "sgd"
        init_lr:         初始学习率。YAML 里可能是字符串，这里自动转 float。
        weight_decay:    权重衰减 (L2 正则化系数)。防止过拟合，让权重不要太大。
        **kwargs:        额外参数，如 betas=(0.9, 0.999) 传给 Adam。

    返回:
        torch.optim.Optimizer 实例

    DiCoAD 默认: optimizer_name="adamw", betas=(0.9, 0.999)
      - AdamW = Adam + decoupled weight decay
      - Adam 的改进版，把 L2 正则化和自适应学习率解耦，训练更稳定
    """
    # 收集所有模型的参数到一个 list
    params = []
    for model in models:
        params += list(model.parameters())

    # YAML 里的 init_lr 可能是字符串 "1e-6"，转成 Python float
    if isinstance(init_lr, str):
        init_lr = float(init_lr)

    # 根据名称构建对应的优化器
    if optimizer_name == "adam":
        optimizer = Adam(params, lr=init_lr, weight_decay=weight_decay)
    elif optimizer_name == "radam":
        from torch.optim import RAdam       # Rectified Adam，Adam 的改进版
        optimizer = RAdam(params, lr=init_lr, weight_decay=weight_decay,
                          betas=kwargs.get("betas", (0.9, 0.999)))
    elif optimizer_name == "adamw":
        optimizer = AdamW(params, lr=init_lr, weight_decay=weight_decay,
                          betas=kwargs.get("betas", (0.9, 0.999)))
    elif optimizer_name == "sgd":
        optimizer = SGD(params, lr=init_lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Invalid optimizer: {optimizer_name}")

    return optimizer


def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_type: str,
    init_lr: float,
    peak_lr: float,
    warmup_epochs: int,
    num_epochs: int,
    iter_per_epoch: int,
    **kwargs: Any,
):
    """
    根据名称字符串构建学习率调度器。

    支持: cosine / warmup_cosine / const

    参数:
        optimizer:       优化器对象
        scheduler_type:  调度器类型 "cosine" | "warmup_cosine" | "const"
        init_lr:         初始学习率
        peak_lr:         峰值学习率（预热后）
        warmup_epochs:   预热持续多少个 epoch
        num_epochs:      总训练 epoch 数
        iter_per_epoch:  每个 epoch 有多少步
        **kwargs:        额外参数，如 final_lr（cosine 的终点）

    返回:
        调度器对象（有 step() 和 get_last_lr() 方法）

    DiCoAD 默认: scheduler_type="warmup_cosine"
      warmup_epochs=40, num_epochs=300
    """
    if scheduler_type == "cosine":
        # 纯余弦退火，没有预热阶段
        return CosineAnnealingScheduler(
            optimizer=optimizer,
            t_total=num_epochs * iter_per_epoch,    # 总步数 = 轮数 × 每轮步数
            init_lr=init_lr,
            min_lr=kwargs.get("final_lr", 1e-6),
        )
    elif scheduler_type == "warmup_cosine":
        # 预热 + 余弦退火（DiCoAD 默认）
        return WarmupCosineAnnealingScheduler(
            optimizer=optimizer,
            warmup_steps=warmup_epochs * iter_per_epoch,
            t_total=num_epochs * iter_per_epoch,
            init_lr=init_lr,
            peak_lr=peak_lr,
        )
    elif scheduler_type == "const":
        # 恒定学习率，不调度
        return ConstScheduler(optimizer=optimizer, init_lr=init_lr)
    else:
        raise ValueError(f"Invalid scheduler: {scheduler_type}")
