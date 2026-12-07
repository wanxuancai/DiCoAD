"""
train.py — DiCoAD 扩散模型异常检测 · 训练入口
=============================================
跑法：改下面「TODO」参数 → 点运行 / python train.py

内部调用 scripts/training.py（项目官方训练主循环），你只管改参数。

训练做的事（扩散模型在正常样本上学习去噪）：
  1. 加载配置 → 构建训练集（只看正常图）+ 评估集（正常+异常）
  2. backbone EfficientNet-b4（冻结）提取多尺度特征 f₀ (272,16,16)
  3. 随机采样扩散时刻 t ∈ [0,999]，前向加噪：f_t = √(ᾱ_t)·f₀ + √(1-ᾱ_t)·ε
  4. 扩散去噪网络（DiT / UNet）输入 (f_t, t)，预测所加噪声 ε̂
  5. 计算 MSE 损失 L = ||ε̂ - ε||² → 反向传播 → 更新去噪网络参数
  6. EMA 指数移动平均更新平滑模型副本
  7. 每 eval_interval 轮中途评估一次（跑 DiCoAD 推理 → 计算 mAD）
  8. 保存 .pth 检查点（model_latest + model_ema_latest + model_best）

关键设计：
  - backbone 冻结: ImageNet 预训练权重不参与梯度，只训练扩散去噪网络
  - 训练只看正常: 去噪网络学会「正常特征在噪声过程中应该长什么样」
    推理时异常特征不在训练分布内 → 去噪行为异常 → 被检测到
  - EMA: 维护平滑模型副本 θ_ema = 0.999·θ_ema + 0.001·θ，推理更稳定
  - 梯度裁剪: 防止单 batch 梯度爆炸
  - warmup+c 的学习率: 小→大→小，训练更稳定

输出到: output/train/{时间戳}_{数据集}_{类别}/
  - model_latest.pth        ← 最新模型权重
  - model_ema_latest.pth    ← EMA 平滑模型（推理用这个精度更高）
  - model_best.pth          ← 历史 mAD 最高的模型
  - config.yaml             ← 本次运行的完整配置副本（可复现）
  - train.log               ← 完整终端日志（tee_output 双写）

配置文件:
  config/mvtec_ad/default.yml   ← 通用基准参数（warmup / 学习率 / 日志 等）
  config/mvtec_ad/all.yml   ← 全 15 类（warmup=40, batch=8）
  config/mvtec_ad/single.yml← 单类模板
  ⚠ 去噪网络由 TODO 2 选择；DiT 的规模再由 TODO 2A 的 SCALE 决定

数据集要求:
  datasets/mvtec_ad/{类别}/train/good/   ← 训练集（只要正常样本！）
  datasets/mvtec_ad/{类别}/test/         ← 测试集（正常+异常，用于中途评估）
"""

# ── 导入模块 ──
import os                     # 路径拼接（os.path.join）、创建文件夹（os.makedirs）
import yaml                   # 读取 YAML 配置文件（config/mvtec_ad/xxx.yml）
from datetime import datetime # 生成时间戳字符串，命名输出文件夹


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              超参数 —— 你只需要改这里                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# TODO 1：配置文件 — 训练基础参数（学习率 / 优化器 / 日志 / 评估间隔 …）
#   config/mvtec_ad/default.yml      ← 通用基准（warmup=15, eval_interval=5, num_workers=0）
#   config/mvtec_ad/all.yml      ← MVTec AD 全 15 类（warmup=40, eval_interval=25, batch=8）
#   config/visa/all.yml          ← VisA 全 12 类
#
# ⚠ 切换数据集时必须同时检查：
#   (a) CONFIG 指向正确的 YAML（visa vs mvtec_ad）
#   (b) 对应 YAML 中 num_workers=0（macOS spawn 模式 >0 必崩）
#   (c) 对应 YAML 中 num_classes 与数据集类别数一致（VisA=12, MVTec=15）
#   (d) 对应 YAML 中 data_root / dataset_name 与数据集匹配
CONFIG = "config/mvtec_ad/default.yml"    # 字符串：YAML 配置文件路径

# TODO 2：扩散去噪网络 — 在对比的 DiT 与 UNet 之间切换
#   "dit"  = 使用 DiT；当下面 SCALE="full" 时就是当前 DiT-gigant（1223.83M）
#   "unet" = 使用对比实验中的 DDPM UNet（1433.71M，固定配置）
#   两种网络共用相同的扩散过程、训练损失、CCG 开关和 DDIM 评估流程。
#   ⚠ 两种网络的 .pth 结构不同，不能互相加载；测试时要选择对应训练目录。
DIFFUSION_NETWORK = "dit"               # 字符串："dit" / "unet"

# TODO 2A：DiT 规模 — 仅 DIFFUSION_NETWORK="dit" 时生效
#   选 DiT 的大小，自动换算 depth / width / z_channels。
#   架构和官方完全一致（PatchEmbed + adaLN Transformer Blocks + FinalLayer），只是层数/宽度不同
#   ┌────────────┬────────┬────────┬────────┬─────────────┬──────────────────────────┐
#   │ SCALE      │ depth  │ width  │ z_ch   │ 参数量      │ 训练峰值 (AdamW, MPS)    │
#   ├────────────┼────────┼────────┼────────┼─────────────┼──────────────────────────┤
#   │ "micro"    │   4    │  256   │  128   │    5.28M    │ ~2 GB                    │
#   │ "small"    │   8    │  512   │  256   │   39.30M    │ ~4 GB                    │
#   │ "medium"   │  12    │  768   │  384   │  130.36M    │ ~8 GB                    │
#   │ "large"    │  14    │ 1024   │  512   │  269.00M    │ ~12 GB                   │
#   │ "full"     │  16    │ 2048   │  768   │ 1223.83M    │ ~20 GB   ✅ 48GB Mac 够  │
#   └────────────┴────────┴────────┴────────┴─────────────┴──────────────────────────┘
#   "full" = 和官方预训练权重完全一样的架构 (1224M, depth=16, width=2048)。
#   RTX 4090 48G / 48GB Mac (MPS 40GB): full+AdamW≈20GB → ✅ 直接跑
#   16GB Mac (MPS 13GB) / 小显存 GPU: full 必 OOM → 用 SGD 或降 SCALE
#   ⚠ 不同 SCALE 的 .pth 不能互换加载。推理用 test.py + 官方预训练权重。
SCALE = "full"                       # 字符串："micro" / "small" / "medium" / "large" / "full"

# TODO 3：训练类别 — 训练数据来自 MVTec AD 的哪个（些）类别
#   "bottle" → 单类训练     "all" → 15 类一起训练
#   可选值: bottle / cable / capsule / carpet / grid / hazelnut / leather /
#           metal_nut / pill / screw / tile / toothbrush / transistor / wood / zipper
CATEGORY = "all"                  # 字符串：类别名（或 "all"）

# TODO 4：训练轮数 — 整个训练集遍历多少轮（参考配置 300）
#   5-10  = 快速验证流程是否通    50   = 初步看效果
#   100   = 有参考价值的结果       300   = 参考配置，需 GPU
EPOCHS = 100                          # 整数：训练轮数

# TODO 5：批次大小 — 每次前向传播同时处理多少张图
#   参考配置: batch=8（需要 ≥24GB 显存 GPU）
#   RTX 4090 48G: batch 可更大；48GB Mac MPS: batch=2 安全，batch=4 边界
#   16GB Mac: 只能 batch=1
#   若 OOM: 降为 2，开 AMP=True，用 GRAD_ACCUM=4 补偿（等效 batch=8）
BATCH = 16                            # 整数：每批次的样本数

# TODO 6：评估间隔 — 每多少轮跑一次评估（算 AUROC / AP / F1Max / PRO / mAD + 生成可视化曲线）
#   参考配置: 每 25 ep（300 ep 训练共评估 12 次）
#   单类验证: 5-10 ep（评估快，可以频繁观察趋势）
#   全类验证: 25 ep（1725 张测试图，评估耗时长）
#   ⚠ 评估会在 evals/ep{N}/ 子目录生成 per_image CSV/JSON + anomaly_maps + visualizations
EVAL_INTERVAL = 10                   # 整数：每隔多少 epoch 评估一次

# TODO 7：DDIM 评估步数 — 评估时的反演步数（不影响训练，只影响评估精度和速度）
#   默认: 4 步（1000→4 DDIM 压缩，标准评估）
#   步数越多推理越精细: 4=标准, 10=高精度（慢 ~3 倍）
EVAL_STEP = 4                        # 整数：评估用 DDIM 步数

# ── 以下为扩展功能（默认关闭）──

# TODO 8：断点续训 — 从之前中断的训练目录继续
#   "" (空字符串)        → 从零开始训练
#   "output/train/xxx/"  → 读目录下的 config.yaml + checkpoints/checkpoint.pth
#   自动恢复: 模型权重 + 优化器状态 + 学习率调度器 + epoch 计数 + 可视化历史
#   ⚠ DIFFUSION_NETWORK / SCALE / CATEGORY 均以续训目录的 config.yaml 为准
RESUME = ""  # 续训目录，"": 从头开始

# TODO 9：混合精度训练 AMP — 用 bf16/fp16 做矩阵运算，省内存 + 加速
#   False = 全精度 fp32（最稳）
#   True  = bf16 混合精度（快 ~1.5×，省 ~30% 内存）
#   MPS 仅支持 bf16；CUDA 用 fp16 + GradScaler 防溢出
#   建议 BATCH=8 时开 True 避免 OOM
AMP = False                            # 布尔值：True=混合精度加速，False=全精度 fp32

# TODO 10：梯度累积 — 多步梯度叠加后统一更新，模拟更大的 batch
#   1 = 不累积（每一步立即更新参数）
#   4 = 每 4 step 更新一次（BATCH=2 时等效 batch=8）
#   等效 batch = BATCH × GRAD_ACCUM
#   代价: 同样 epoch 数下有效更新次数减少，需要相应增加 epoch
GRAD_ACCUM = 1                         # 整数：累积多少步才更新权重，1=不使用

# TODO 11：优化器选择 — AdamW vs SGD
#   "adamw" = Adam + decoupled weight decay（参考配置，收敛快，1224M 需 ~10GB 优化器状态）
#   "sgd"   = 带动量的 SGD（省内存，1224M 仅 ~1GB 状态，但收敛慢 3-5 倍）
#   RTX 4090 48G / 48GB Mac → adamw 完全够用
#   16GB Mac → full 只能 sgd，或降 SCALE
OPTIMIZER = "adamw"                   # 字符串："adamw" = 推荐，"sgd" = 省内存

# TODO 12：三个创新点总开关
#   CCG 只影响训练损失；SCCS 和 CTA 只影响训练过程中的中途评估。
#   False = 完全恢复对应基线，True = 开启该创新。
USE_CCG = True                         # 01 CCG：协作几何损失（仅训练）
USE_SCCS = True                        # 02 SCCS：Shapley-Calibrated 通道评分（中途评估）
USE_CTA = True                         # 03 CTA：连贯尾部聚合（中途评估）

# CCG 参数：总损失 = 原始 MSE + CCG_WEIGHT * ᾱ_t * 通道几何误差
CCG_WEIGHT = 0.1                        # 建议消融：0.01 / 0.05 / 0.1 / 0.2
CCG_EPS = 1e-6                          # 通道归一化数值稳定项

# SCCS 参数：正常参考来自训练集，不使用测试集正常标签
SCCS_REFERENCE_SAMPLES = 32             # 每类用于估计正常通道统计量的训练图数量
SCCS_COVARIANCE_SHRINKAGE = 0.1         # 协方差收缩系数，范围 [0,1]
SCCS_POSITIVE_ONLY = True               # True=只汇总正 Shapley 贡献

# CTA 参数：在原生 16×16 热力图上聚合
CTA_TAIL_RATIO = 0.05                    # 最高 5%，16×16 时 K=13
CTA_COHERENCE_WEIGHT = 1.0               # 连续区域奖励强度
CTA_GLOBAL_WEIGHT = 0.0                  # 已有 NLL 全局项，默认避免重复计数
CTA_CONNECTIVITY = 8                     # 4=上下左右，8=再包含对角方向

# 融合权重：空间分支（SCCS/CTA）与 NLL 分支的融合系数
#   α=1.0 等权相加 → 兼容当前基线；α=2.0 强化空间；α=0.5 强化 NLL
FUSION_ALPHA = 1.0                        # 建议消融: 0.5 / 1.0 / 2.0 / 4.0

# TODO 13：运行设备 — auto = 自动识别（CUDA > MPS > CPU），也可强制指定
#   "auto" = 推荐：Linux/Windows + NVIDIA 用 CUDA，Mac 用 MPS，无 GPU 用 CPU
#   "cuda" / "mps" / "cpu" = 强制指定（不可用时自动回退）
DEVICE = "auto"


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 0 步：扩散网络选择与 DiT 规模换算                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# 根据 SCALE 字符串查表，得到 depth / width / z_channels
_SCALE_TABLE = {
    "micro":  {"depth": 4,  "width": 256,  "z_channels": 128},
    "small":  {"depth": 8,  "width": 512,  "z_channels": 256},
    "medium": {"depth": 12, "width": 768,  "z_channels": 384},
    "large":  {"depth": 14, "width": 1024, "z_channels": 512},
    "full":   {"depth": 16, "width": 2048, "z_channels": 768},
}
_network = DIFFUSION_NETWORK.strip().lower()
if _network not in {"dit", "unet"}:
    raise ValueError(
        f"未知的 DIFFUSION_NETWORK: {DIFFUSION_NETWORK}。可选: ['dit', 'unet']"
    )

# UNet 使用固定配置，不读取 SCALE；DiT 才需要查表换算规模。
_scale = _SCALE_TABLE.get(SCALE) if _network == "dit" else None
if _network == "dit" and _scale is None:
    raise ValueError(f"未知的 SCALE: {SCALE}。可选: {list(_SCALE_TABLE.keys())}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 1 步：硬件自检 — 不需要模型文件，启动前先看看能用什么设备                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import torch                    # PyTorch 核心：检查 CUDA/MPS 可⽤性
from scripts.utils import get_device  # 统一设备选择（auto/cuda/mps/cpu）

# 检查 CUDA 是否可用（NVIDIA GPU）
cuda_ok = torch.cuda.is_available()

# 检查 MPS 是否可用（Apple Silicon GPU）
# hasattr 先确认 torch.backends 有 mps 属性（旧版本 PyTorch 没有）
mps_ok = torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False

# 按 DEVICE 选择设备：auto → CUDA > MPS > CPU；也可强制 cuda/mps/cpu
dev = get_device(DEVICE).type

# 内存自检: 只在内存不足时切 CPU
# DiT-gigant 和对比 UNet 都是十亿参数级网络，16GB Mac / 小显存 GPU 容易 OOM。
import platform as _plat, os as _os
_ram_gb = 0
try:
    if _plat.system() == "Darwin":
        _ram_gb = _os.sysconf("SC_PAGE_SIZE") * _os.sysconf("SC_PHYS_PAGES") / (1024**3)
except Exception:
    pass
_is_billion_scale = _network == "unet" or (_network == "dit" and SCALE == "full")
if _is_billion_scale and dev == "mps" and OPTIMIZER == "adamw" and _ram_gb < 32:
    dev = "cpu"
    _network_name = "UNet" if _network == "unet" else "DiT-gigant"
    print(f"  ⚠ 内存 {_ram_gb:.0f}GB < 32GB，{_network_name}+AdamW 在 MPS 上容易 OOM，已自动切 CPU")
    print(f"     → 改 OPTIMIZER='sgd' (~11GB) 可在 MPS 上跑\n")

# 打印硬件信息
print(f"  设备: {dev}  PyTorch {torch.__version__}  "
      f"CUDA={'✅' if cuda_ok else '❌'}  MPS={'✅' if mps_ok else '❌'}"
      f"  RAM {_ram_gb:.0f}GB\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 2 步：解析配置文件 → 构造输出目录 → 注入用户参数                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# 读取 YAML 配置文件，转为 Python 字典
# config/mvtec_ad/default.yml 等文件定义了三块内容:
#   data:       数据路径、类别、batch_size、num_workers
#   diffusion:  DiT 架构（depth/width/z_channels/patch_size…）
#   backbone:   特征提取器（efficientnet-b4, outblocks=[1,5,9,21]）
#   optimizer:  学习率、warmup、梯度裁剪、调度器选择
#   logging:    日志间隔、保存间隔
#   evaluation: 评估间隔、DDIM 步数
#   meta:       随机种子

resume_mode = resume_ckpt = None  # 提前声明，消除 IDE 警告

if RESUME:
    # ── 断点续训：从已有训练目录恢复 ──
    resume_dir = RESUME.rstrip("/")
    # 兼容 .pth 文件路径: 自动取父目录
    if os.path.isfile(resume_dir):
        resume_dir = os.path.dirname(resume_dir)

    resume_config = os.path.join(resume_dir, "config.yaml")
    if not os.path.isfile(resume_config):
        raise FileNotFoundError(f"续训目录缺少 config.yaml: {resume_dir}")

    with open(resume_config) as f:
        cfg = yaml.safe_load(f)                     # 用续训目录的配置，保证参数一致
    _resume_network = cfg.get("diffusion", {}).get("model_type", "dit").lower()
    if _resume_network != _network:
        print(
            f"  ⚠ 续训目录使用 {_resume_network}，已忽略当前 "
            f"DIFFUSION_NETWORK={DIFFUSION_NETWORK}"
        )
    _network = _resume_network                       # 续训必须保持原网络结构
    save_dir = resume_dir                            # 输出到同一个目录

    # 优先找 checkpoints/checkpoint.pth（新结构），其次根目录 checkpoint.pth（旧结构）
    _full_ckpt = os.path.join(resume_dir, "checkpoints", "checkpoint.pth")
    if not os.path.isfile(_full_ckpt):
        _full_ckpt = os.path.join(resume_dir, "checkpoint.pth")
    # 备选：只有模型权重（旧目录无完整 checkpoint）
    _weight_only = os.path.join(resume_dir, "model_latest.pth")
    _alt_weight  = os.path.join(resume_dir, "checkpoints", "model_latest.pth")

    if os.path.isfile(_full_ckpt):
        resume_mode = "full"
        resume_ckpt = _full_ckpt
        print(f"  📂 断点续训: {resume_dir}")
        print(f"     checkpoint → {_full_ckpt}\n")
    elif os.path.isfile(_alt_weight):
        resume_mode = "weights"
        resume_ckpt = _alt_weight
        print(f"  📂 断点续训: {resume_dir}")
        print(f"  ⚠ 未找到 checkpoint.pth，仅恢复模型权重，优化器/学习率从头开始")
        print(f"     模型权重 → {_alt_weight}\n")
    elif os.path.isfile(_weight_only):
        resume_mode = "weights"
        resume_ckpt = _weight_only
        print(f"  📂 断点续训: {resume_dir}")
        print(f"  ⚠ 未找到 checkpoint.pth，仅恢复模型权重，优化器/学习率从头开始")
        print(f"     模型权重 → {_weight_only}\n")
    else:
        raise FileNotFoundError(
            f"续训目录缺少模型文件: {resume_dir}")
else:
    # ── 从零训练：读 YAML 配置文件 ──
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)

    # 生成时间戳 — 命名输出目录
    # 格式: 2026-07-03_14-30（年月日_时-分）
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M")

    # 构造输出目录路径 — 包含 epoch 数和网络名称，方便区分 DiT / UNet 实验
    # 例: output/train/2026-07-03_14-30_mvtec_ad_bottle_ep30_dit_full/
    _ds_name = cfg['data']['dataset_name']
    if CATEGORY != "all":
        _ds_name = _ds_name.replace("_all", "")  # 单类时去掉 _all 后缀
    _network_tag = f"dit_{SCALE}" if _network == "dit" else "unet"
    save_dir = os.path.join(
        "output", "train",
        f"{ts}_{_ds_name}_{CATEGORY}_ep{EPOCHS}_{_network_tag}"
    )

os.makedirs(save_dir, exist_ok=True)     # 递归创建，已存在也不报错

# 开启终端日志双写 — 之后的 print() 和 logger.info() 都会同时输出到屏幕 + train.log
from scripts.check_hardware import tee_output
if not RESUME:
    tee_output(save_dir, prefix="train")

# 把用户指定的参数注入 YAML 配置字典 — training.py 内部只读 config，不关心命令行
cfg["meta"]["device"]          = dev      # 推荐设备（cuda/mps/cpu）
cfg["evaluation"]["eval_step"]     = EVAL_STEP
cfg["evaluation"]["eval_interval"] = EVAL_INTERVAL
# 加速选项
cfg["meta"]["amp"]           = AMP
cfg["meta"]["grad_accum"]    = GRAD_ACCUM

# 创新配置统一写进 config.yaml，确保训练、续训和中途评估可以复现。
_eval_innovations = []
if USE_SCCS:
    _eval_innovations.append("shapley")
if USE_CTA:
    _eval_innovations.append("cta")
cfg["innovations"] = {
    "ccg_enabled": USE_CCG,
    "ccg_weight": CCG_WEIGHT,
    "ccg_eps": CCG_EPS,
    "eval_spec": ",".join(_eval_innovations) or "none",
    "shapley_reference_samples": SCCS_REFERENCE_SAMPLES,
    "shapley_covariance_shrinkage": SCCS_COVARIANCE_SHRINKAGE,
    "shapley_positive_only": SCCS_POSITIVE_ONLY,
    "cta_tail_ratio": CTA_TAIL_RATIO,
    "cta_coherence_weight": CTA_COHERENCE_WEIGHT,
    "cta_global_weight": CTA_GLOBAL_WEIGHT,
    "cta_connectivity": CTA_CONNECTIVITY,
    "fusion_alpha": FUSION_ALPHA,
}

if not RESUME:
    # 从零训练：写入所选扩散网络。测试程序会从 config.yaml 自动恢复同一结构。
    cfg["diffusion"]["model_type"] = _network

    # DiT 使用 SCALE 表；UNet 使用对比实验的固定 1433.71M 配置。
    if _network == "dit":
        cfg["diffusion"]["depth"] = _scale["depth"]
        cfg["diffusion"]["width"] = _scale["width"]
        cfg["diffusion"]["z_channels"] = _scale["z_channels"]
    else:
        cfg["diffusion"].update({
            "unet_model_channels": 512,
            "unet_num_res_blocks": 2,
            "unet_num_heads": 8,
            "unet_channel_mult": [1, 2, 3, 4],
            "unet_attention_resolutions": [2, 4, 8],
        })

    # 从零训练：注入通用训练参数
    cfg["data"]["batch_size"]      = BATCH    # 批次大小
    cfg["optimizer"]["num_epochs"] = EPOCHS   # 训练轮数
    cfg["logging"]["save_dir"]     = save_dir # 输出目录

    # 优化器注入
    cfg["optimizer"]["optimizer_name"] = OPTIMIZER

    # 全类训练: 切换数据集名称为 _all 后缀 → build_dataset 内部遍历 15 类拼成 ConcatDataset
    if CATEGORY == "all":
        cfg["data"]["dataset_name"] = cfg["data"]["dataset_name"].replace("_all", "") + "_all"
        cfg["data"].pop("category", None)                     # _all 不传 category
    else:
        cfg["data"]["category"] = CATEGORY                    # 训练类别

    # 评估间隔: 每 EVAL_INTERVAL 轮评估一次（用户可设）
else:
    # 续训：save_dir 沿用原目录，但可以覆盖 EPOCHS 增加更多训练轮数
    cfg["logging"]["save_dir"] = save_dir
    if EPOCHS > cfg["optimizer"].get("num_epochs", EPOCHS):
        cfg["optimizer"]["num_epochs"] = EPOCHS  # 用户想多训几轮

# 保存一份配置副本到输出目录 — 以后想复现训练，直接看这个 config.yaml
with open(os.path.join(save_dir, "config.yaml"), "w") as f:
    yaml.dump(cfg, f)                    # Python dict → YAML 文本写入文件


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 3 步：启动训练 — 调用官方的训练主循环                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# training.main(config) 内部做了以下事情（详见 scripts/training.py）:
#   ① 设置随机种子 + 设备
#   ② 构建 DataLoader（训练集只看正常，评估集正常+异常各一个 loader）
#   ③ 构建模型：所选去噪网络 + 副本做 EMA + backbone EfficientNet-b4（冻结）
#   ④ 构建优化器 + 学习率调度器（warmup_cosine）
#   ⑤ 训练循环:
#       for epoch:
#         for batch:
#            backbone 提取特征 f₀ → 随机 t → 加噪 → 去噪网络预测噪声 → MSE loss
#           → backward → 梯度裁剪 → optimizer.step → EMA 更新 → scheduler.step
#         if 到评估轮: evaluate_inv() 跑推理 → 算 mAD → 如果最优则保存 model_best.pth
#       end: 保存 model_latest.pth + model_ema_latest.pth
from scripts.training import main
_resume = None
if RESUME:
    _resume = {"path": resume_ckpt, "mode": resume_mode}
main(cfg, resume=_resume)
