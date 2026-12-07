"""
detect.py — DiCoAD 扩散模型异常检测 · 单张/批量图片推理
========================================================

跑法：
  python detect.py                           → 检测 input/mvtec_ad_detect/ 下所有图片
  python detect.py --path /some/image.png     → 检测单张图片
  python detect.py --path /some/folder        → 检测整个文件夹

做的事（特征提取 → DDIM 反演 → 异常评分）:
  1. 加载预训练模型（DiT 去噪器 + EfficientNet-b4 特征提取器）
  2. 对每张图: backbone 提取特征 → DDIM 反演 → latent L2 范数 → 异常热力图
  3. 生成四列专业对比图（原图 | 热力图+colorbar | 叠加 | Jet）
  4. 另存单独异常热力图 PNG，可直接贴报告/PPT

输出到: output/detect/{时间戳}_{模型名}/
  - visualizations/*.png   ← 四列对比图，每张被测图一个
  - anomaly_maps/*.png     ← 单独的异常热力图（灰度 uint8）
  - detect.log             ← 完整终端日志
"""

# ══════════════════════ 导入模块 ══════════════════════

import os                     # 路径拼接 (os.path.join)、创建文件夹 (os.makedirs)、文件检查
import sys                    # sys.exit() 提前终止程序
import argparse               # 把超参数打包成命令行式的 Namespace 对象
import yaml                   # 读取模型的 config.yaml 配置文件（YAML → Python dict）
import glob                   # 通配符匹配：收集文件夹下所有 .png/.jpg 文件
import gc                     # 手动垃圾回收，每张图推理完释放 5GB 级 tensor 的内存
from datetime import datetime # 生成时间戳字符串，命名输出文件夹

import numpy as np                    # 热力图转为 numpy 数组进行统计
import torch                          # PyTorch 核心
import torch.nn.functional as F       # F.interpolate 双线性插值，把 16x16 热力图放大到 256x256

from PIL import Image                 # 读取任意格式图片（PNG / JPG / BMP / TIFF）
from torchvision import transforms    # 组合 Resize + ToTensor + Normalize 预处理管道

# ── matplotlib 后端配置 ──
# Agg 是无图形界面的纯文件渲染后端，不弹窗不依赖显示器
# 适合远程服务器、后台脚本、Mac 无外接显示器等场景
import matplotlib
matplotlib.use("Agg")                  # 必须在 import pyplot 之前调用
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm   # 检查系统安装了哪些字体
from mpl_toolkits.axes_grid1 import make_axes_locatable  # 在热力图右侧贴 colorbar


# ══════════════════════ 中文字体检测 ══════════════════════
# 如果系统有中文字体就用中文标签，没有就回退英文
_CJK = ["STHeiti", "Heiti TC", "PingFang HK", "Arial Unicode MS",
        "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
# 遍历 matplotlib 注册表，看本机装了哪些字体
_names = {f.name for f in fm.fontManager.ttflist}
_HAS_CJK = False
for _f in _CJK:
    if _f in _names:
        plt.rcParams["font.sans-serif"] = [_f, "DejaVu Sans"]  # 优先用中文字体，字符缺失时回退 DejaVu
        plt.rcParams["axes.unicode_minus"] = False              # 防止负号显示为方块
        _HAS_CJK = True
        break


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         超参数 —— 你只需要改这里                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# TODO 1：模型目录 — 指向包含 config.yaml 和 .pth 权重的文件夹
#   预训练（官方）: weights/dit_gigant_mvtecad  (MVTec AD, 15 类通用)
#                   weights/dit_gigant_visa     (VisA)
#                   weights/dit_gigant_mpdd     (MPDD)
MODEL_DIR = "weights/dit_gigant_mvtecad"   # 字符串：模型目录路径

# TODO 2：类别编号 — 告诉模型「你在看哪类产品」
#   15 类对应的编号（也可用名称）:
#     0=bottle  1=cable  2=capsule  3=carpet  4=grid
#     5=hazelnut  6=leather  7=metal_nut  8=pill  9=screw
#     10=tile  11=toothbrush  12=transistor  13=wood  14=zipper
#   "auto" → 自动用全部 15 类各跑一次 DDIM，选异常分数最低的那个
#            ⚠️ auto 模式慢 15 倍，仅在不确知类别时使用
CATEGORY = "0"                          # 字符串或整数：类别编号(0-14)、名称、"auto"

# TODO 3：推理设备 — 在哪块芯片/CPU 上跑
#   "auto" = 自动识别（CUDA > MPS > CPU，推荐；Mac/Linux/Windows 通用）
#   "cuda" = NVIDIA GPU（如 RTX 4090 48G），速度最快
#   "mps"  = Apple Silicon GPU 加速
#   "cpu"  = 最稳，慢但内存够用
DEVICE = "auto"                            # 字符串：推理设备

# TODO 4：DDIM 反演步数 — 干净特征 f₀ 逆向走到含噪 f_T 需要多少步
#   4  = 快（每张 ~5 秒 CPU），默认，日常够用
#   10 = 精细，慢 ~2.5 倍
EVAL_STEP = 4                              # 整数：DDIM 确定性反演的步数

# TODO 5：异常判定阈值 — 所有图片分数归一化后，超过此值判为"异常"
#   0.5  = 中位阈值（推荐，正常/异常各半）
#   0.3  = 偏严（宁可多报，不漏缺陷）
#   0.7  = 偏松（减少误报，只报明显缺陷）
THRESHOLD = 0.5                            # 浮点数：归一化后 [0,1] 的判定阈值


# ══════════════════════ 命令行参数 ══════════════════════
# 如果通过命令行传了参数（python detect.py --path xxx --device mps），
# 则命令行值覆盖文件顶部的默认值

parser = argparse.ArgumentParser(description="DiCoAD 单张/批量图片异常检测")
parser.add_argument("--path", type=str, default=f'input/mvtec_ad_detect',
                    help="图片或文件夹路径。默认 input/mvtec_ad_detect/")
parser.add_argument("--device", type=str, default=DEVICE,
                    help="推理设备: auto / cuda / mps / cpu")
parser.add_argument("--steps", type=int, default=EVAL_STEP,
                    help="DDIM 反演步数（4=快, 10=精细）")
parser.add_argument("--category", type=str, default=str(CATEGORY),
                    help="MVTec AD 类别编号(0-14)、名称、或 auto")
_cmd_args = parser.parse_args()            # 解析终端传入的参数

# 覆盖：命令行传了什么就用什么，没传就用文件顶部的默认值
DEVICE    = _cmd_args.device               # 设备字符串（auto/cuda/mps/cpu）
EVAL_STEP = _cmd_args.steps               # DDIM 步数
if _cmd_args.category is not None:
    CATEGORY = _cmd_args.category          # 类别


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 1 步：加载模型                                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── 导入项目模块 ──
from scripts.models.denoiser import get_denoiser       # 扩散去噪器（DiT 的包装类）
from scripts.backbones import get_backbone, get_backbone_feature_shape  # backbone 工厂 + 输出形状查询
from scripts.diffusion import create_diffusion          # 创建推理用的 DDIM 时间步序列
from scripts.utils import get_device                   # 统一设备选择（auto/cuda/mps/cpu）

device = get_device(DEVICE)                            # 解析成 torch.device

# ── 读取 YAML 配置 ──
# 预训练模型目录下的 config.yaml 记录了训练时的所有参数:
#   模型架构 (depth=16, width=2048, z_channels=768…)
#   backbone 配置 (efficientnet-b4, outblocks…)
config_path = os.path.join(MODEL_DIR, "config.yaml")
with open(config_path, "r", encoding="utf-8") as f:
    _cfg = yaml.safe_load(f)               # YAML 文本 → Python dict

# ── 构建 backbone ──
# 输入: 原始图像 (B, 3, 256, 256)
# 输出: 多尺度融合特征 (B, 272, 16, 16)
# get_backbone_feature_shape 返回 (C, H, W) = (272, 16, 16)
in_shape = get_backbone_feature_shape("efficientnet-b4")

# ── 构建 DiT 去噪器 ──
# ** 操作符把 _cfg["diffusion"] 字典展开为关键字参数:
#   model_type="dit", depth=16, width=2048, num_classes=15, …
model    = get_denoiser(**_cfg["diffusion"], input_shape=in_shape)  # DiT 包装类
backbone = get_backbone(**_cfg["backbone"])  # EfficientNet-b4 + BackboneWrapper

# ── 自动找权重文件 ──
# 优先级: model.pth（官方预训练）→ model_latest.pth（自训练最新）→ model_ema_latest.pth
_ckpt = None                                # 权重字典，加载后立即赋值
_ckpt_size = 0                              # 权重文件大小 (GB)，用于启动横幅显示
for _try_name in ["model.pth", "model_latest.pth", "model_ema_latest.pth"]:
    _try_path = os.path.join(MODEL_DIR, _try_name)
    if os.path.exists(_try_path):
        # map_location="cpu": 不管权重是在 GPU 还是 CPU 保存的，都加载到 CPU
        # weights_only=True: 安全模式，只加载 tensor 不加载 Python 代码
        _ckpt = torch.load(_try_path, map_location="cpu", weights_only=True)
        _ckpt_size = os.path.getsize(_try_path) / 1e9  # 字节 → GB
        break
if _ckpt is None:
    raise FileNotFoundError(f"{MODEL_DIR} 里没有 .pth 权重文件。尝试了: model.pth, model_latest.pth, model_ema_latest.pth")

# ── 去掉分布式训练的 "module." 前缀 ──
# 多 GPU 训练保存的 key 是 "module.net.xxx"，单卡推理需要去掉 "module."
if any(k.startswith("module.") for k in _ckpt.keys()):
    _ckpt = {k.replace("module.", ""): v for k, v in _ckpt.items()}

# ── 加载权重 ──
model.load_state_dict(_ckpt, strict=True)    # strict=True: 确保所有 key 完全匹配
del _ckpt                                     # 删掉权重字典引用，释放 5GB 内存
gc.collect()                                  # 强制 Python 回收垃圾

# ── 模型移到目标设备 + 推理模式 ──
model.to(device).eval()                      # eval() 关闭 dropout / batch norm 的随机性
backbone.to(device).eval()

# ── 配置 DDIM 推理步数 ──
# 训练用 1000 步扩散；推理时用 DDIM 非马尔可夫性质，4 步就行
# ⚠️ num_sampling_steps 必须和 sample_diffusion 的步数一致，否则 ddim_reverse 循环会越界
model.num_sampling_steps = str(EVAL_STEP)    # "4" → 反演循环走 4 步
model.sample_diffusion = create_diffusion(
    timestep_respacing=str(EVAL_STEP),        # 1000 步压缩到 4 步
    noise_schedule="linear")                 # 线性噪声调度 (β 从 1e-4 到 0.02)

# ── 统计参数量 ──
n_params = sum(p.numel() for p in model.parameters()) / 1e6  # 参数个数 → 百万 (M)

# ── 静默第三方日志 ──
# denoiser 等模块导入时会打 global_logger 日志，这里在模型加载完毕后补一刀
import logging
logging.getLogger("global_logger").setLevel(logging.WARNING)   # 只打印 WARNING 及以上


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 2 步：图片预处理                                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── torchvision 预处理管道 ──
# 三步骤依次执行:
#   Resize(256)  → 缩放，无论输入图片多大都统一为 256×256
#   ToTensor()   → PIL Image (H,W,C) → Tensor (C,H,W) ∈ [0,1]
#   Normalize()  → 按 ImageNet 均值和标准差做标准化
# 这样做是为了和 backbone 训练时的预处理保持一致
_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],         # ImageNet 训练集的 RGB 均值
        std=[0.229, 0.224, 0.225]),         # ImageNet 训练集的 RGB 标准差
])

# ── 反归一化常量 ──
# 推理完后要把图像转回人眼可看的 [0,1] 区间，公式: x_vis = x_norm * std + mean
# 用 (3, 1, 1) 形状避免和 (3, H, W) 图像做计算时产生多余的维度广播
_mean_t = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)     # 均值 (3,1,1)
_std_t  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)     # 标准差 (3,1,1)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 3 步：找输入图片                                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── 确定搜索路径 ──
# 命令行 --path 传了就用命令行的，没传就用 "input/mvtec_ad_detect"
_search_path = _cmd_args.path or "input/mvtec_ad_detect"

# ── 收集所有图片文件 ──
if os.path.isfile(_search_path):
    # 用户传了单张图片路径 → 只检测这一张
    image_paths = [_search_path]            # 单元素列表
elif os.path.isdir(_search_path):
    # 用户传了文件夹 → glob 匹配所有常见格式
    # sorted() 保证按文件名排序，结果可复现
    image_paths = sorted(
        glob.glob(os.path.join(_search_path, "*.png"))   +
        glob.glob(os.path.join(_search_path, "*.jpg"))   +
        glob.glob(os.path.join(_search_path, "*.jpeg"))  +
        glob.glob(os.path.join(_search_path, "*.bmp"))   +
        glob.glob(os.path.join(_search_path, "*.tiff")))
else:
    print(f"\n  ❌ 路径不存在: {_search_path}\n")
    sys.exit(1)                             # 非零退出码表示程序异常终止

if not image_paths:
    print(f"\n  ❌ {_search_path} 内没有图片 (.png/.jpg/.jpeg/.bmp/.tiff)\n")
    sys.exit(1)

# ── 解析类别 ──
_CLASS_NAMES = ["bottle","cable","capsule","carpet","grid","hazelnut",
                "leather","metal_nut","pill","screw","tile",
                "toothbrush","transistor","wood","zipper"]  # MVTec AD 的 15 个产品名
_auto_mode = (str(CATEGORY).lower() == "auto")  # 布尔值: True=自动模式, False=手动指定
if _auto_mode:
    cls_ids = list(range(15))               # [0,1,2,…,14] 全部 15 个编号
elif isinstance(CATEGORY, str) and CATEGORY.isdigit():
    cls_ids = [int(CATEGORY)]               # "0" / "5" / "14" → 纯数字字符串 → 直接转整数
elif isinstance(CATEGORY, str):
    cls_ids = [_CLASS_NAMES.index(CATEGORY.lower())]  # "bottle" / "screw" → 类别名 → 查表
else:
    cls_ids = [int(CATEGORY)]               # 用户传了整数编号如 0

_cat_str = "auto ×15" if _auto_mode else _CLASS_NAMES[cls_ids[0]]


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 4 步：启动横幅 + 输出目录                                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── 创建输出目录 ──
# 格式: output/detect/2026-07-03_14-30_dit_gigant_mvtecad/
ts = datetime.now().strftime("%Y-%m-%d_%H-%M")          # 时间戳
model_name = os.path.basename(MODEL_DIR.rstrip("/"))    # 取目录名，如 "dit_gigant_mvtecad"
out_dir = os.path.join("output", "detect", f"{ts}_{model_name}")
os.makedirs(out_dir, exist_ok=True)                     # 递归创建，目录已存在也不报错

# ── 终端日志双写 ──
# tee_output 把之后的所有 print() 和 logger 输出同时保存到 detect.log
from scripts.check_hardware import tee_output
tee_output(out_dir, prefix="detect")

# ── 静默 ──
for _m in ["matplotlib","PIL","global_logger"]:
    logging.getLogger(_m).setLevel(logging.WARNING)

# ── 启动横幅 ──
print(f"\n  ╔{'═'*62}╗")
print(f"  ║  DiCoAD 异常检测                                       ║")
print(f"  ║  模型 │ {os.path.basename(MODEL_DIR):<49s} ║")
print(f"  ║  设备 │ {str(device):<49s} ║")
print(f"  ║  类别 │ {_cat_str:<49s} ║")
print(f"  ║  步数 │ {EVAL_STEP:<49d} ║")
print(f"  ║  图片 │ {len(image_paths):<49d} ║")
print(f"  ║  权重 │ {_ckpt_size:.1f} GB  ({n_params:.0f}M)                         ║")
print(f"  ╚{'═'*62}╝\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 5 步：逐张推理                                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── 推理时的固定 tensor ──
# start_t = [0] 表示从 t=0（完全干净的特征 f₀）出发开始反演
# 所有图片共用这个，不用在循环里反复建
start_t = torch.tensor([0], device=device, dtype=torch.long)  # 标量 0，形状 (1,)

# ── 结果收集 ──
_all_score_list = []        # 纯分数列表，用于底部的 [min…mean…max] 统计
_all_results    = []        # (文件名, 分数) 的 pair 列表，用于排序表格输出

# ── Auto 模式提示（只打印一次）──
_auto_note_shown = False    # 第一次打印格式说明后设为 True，后续不再重复


# ── 主循环：遍历每一张输入图片 ──
for idx, img_path in enumerate(image_paths):

    # ── 从路径提取文件名 ──
    fname = os.path.basename(img_path)            # 纯文件名，如 "bottle_broken.png"
    name  = os.path.splitext(fname)[0]             # 去掉 .png 后缀，如 "bottle_broken"

    # ── 构建进度条 ──
    _pct = (idx + 1) / len(image_paths) * 100     # 百分比 (浮点数, 0~100)
    _bar = "█" * int(_pct // 5) + "░" * (20 - int(_pct // 5))
    # █ 是已完成部分，░ 是剩余部分，共 20 格，每格 5%

    # 打印进度行（\r 回到行首，会覆盖上一次的输出）
    print(f"\r  [{_bar}] {int(_pct):3d}%  {idx+1}/{len(image_paths)}  {fname:<40s}",
          end="", flush=True)


    # ═══════════════════════ 5a. 加载 + 预处理 ═══════════════════════
    pil_img = Image.open(img_path).convert("RGB")    # PIL 读图片，强制转 RGB（防灰度/CMYK/PNG alpha）
    tensor = _transform(pil_img)                     # Resize → ToTensor → Normalize → (3,256,256)
    tensor = tensor.unsqueeze(0).to(device)           # (3,256,256) → (1,3,256,256) 加 batch 维度，搬设备


    # ═══════════════════════ 5b. 核心推理 ═══════════════════════
    with torch.no_grad():        # 不计算梯度，省内存 + 加速
        feat, _ = backbone(tensor)                     # ① 提取特征 f₀ (1,272,16,16)（多尺度融合后）

        # ── 遍历指定的类别编号列表 ──
        # 手动模式: cls_ids 只有 1 个元素，跑 1 次
        # auto 模式: cls_ids 有 15 个元素，跑 15 次（每类一次 DDIM 反演）
        all_scores = []            # 存 (分数, 类别编号, 异常热力图)
        for _try_cls in cls_ids:
            cls_t = torch.tensor([_try_cls], device=device)     # 类别编号 → tensor

            # ② DDIM 确定性反演: f₀ 逆向走到 f_T（EVAL_STEP 步，eta=0 确定性）
            lat = model.ddim_reverse_sample(feat, start_t, cls_t, eta=0.0)

            # ③ 异常热力图 = latent 每个空间位置的 L2 范数
            #    lat (1,272,16,16) → 通道维平方和开根 → (1,16,16)
            l2 = (lat ** 2).sum(dim=1).sqrt()

            # ④ 上采样回 256×256（latent 空间分辨率是 16×16）
            amap = F.interpolate(
                l2.unsqueeze(1),            # (1,1,16,16)
                size=(256, 256),
                mode="bilinear",             # 双线性插值，输出平滑无锯齿
                align_corners=False
            ).squeeze().cpu().numpy()        # → (256, 256) numpy 数组

            # ⑤ 图像级异常分数 = 热力图的空间范围 (max - min)
            #     正常: 16×16 区域都接近 16.5 → range 小
            #     异常: 缺陷区域 L2 冲到 30+ → range 大
            all_scores.append((float(amap.max() - amap.min()), _try_cls, amap))

        # ── 按分数排升序: 分数最低的 = 模型认为最像「正常」的类别 ──
        all_scores.sort(key=lambda x: x[0])

        # 最优类别 = 最低分的那个
        best_score, best_cls, best_amap = all_scores[0]
        # best_score = 最低的异常分数（浮点数）
        # best_cls   = 该分数对应的类别编号（整数 0-14）
        # best_amap  = 该类别跑出来的热力图 (256,256) numpy 数组

    # ── 保存结果 ──
    amap  = best_amap                      # (256,256) 最优的异常热力图
    score = best_score                     # 标量：最优的异常分数
    _all_score_list.append(score)           # 收集到全局列表
    _all_results.append((fname, score))     # 收集 (文件名, 分数) pair


    # ═══════════════════════ 5c. 终端输出 ═══════════════════════
    if _auto_mode:
        # ── Auto 模式: 打印进度行 + 全部 15 类表格 + 选定结论 ──

        # 进度行
        print(f"\r  [{_bar}] {int(_pct):3d}%  {fname}  → 异常分数 {score:.2f}  [{_CLASS_NAMES[best_cls]}]")

        # 构建 tabulate 表格的每一行
        _rows = []
        for _s, _c, _ in all_scores:         # _s=分数, _c=类别编号
            _gap = _s - best_score            # 该类别与最优类别的分数差距
            if _gap < 1e-6:
                _gap_s, _note = "—", "✓ 最优"         # 这就是最优类别本身
            elif _gap < 0.05:
                _gap_s, _note = f"+{_gap:.2f}", "极接近"
            elif _gap < 0.15:
                _gap_s, _note = f"+{_gap:.2f}", "接近"
            elif _gap < 0.50:
                _gap_s, _note = f"+{_gap:.2f}", "有差距"
            else:
                _gap_s, _note = f"+{_gap:.2f}", "较大"
            _rows.append([_CLASS_NAMES[_c], f"{_s:.2f}", _gap_s, _note])

        # 用 tabulate 库渲染专业网格表格
        from tabulate import tabulate as _tb
        print(_tb(_rows,
                  headers=["类别", "异常分数", "差距", "说明"],
                  tablefmt="grid",
                  stralign="center", numalign="center",
                  colalign=("left", "right", "right", "center")))

        # 第一张图时打印一次格式说明
        if not _auto_note_shown:
            _auto_note_shown = True
            print(f"\n  💡 异常分数越低 → 模型越认为「在这个类别里是正常的」")
            print(f"     差距 = 该类别分数 − 最优类别分数")
            print(f"     ⚠️ 本模型（DiT）训练和推理都使用类别条件，auto 模式通过 backbone 余弦距离猜测类别，非模型原生判断，仅供参考\n")

        # 最终结论
        print(f"  → 本图最可能类别: {_CLASS_NAMES[best_cls]} （分数 {score:.2f}）\n")

    else:
        # ── 手动模式: 只打印一行 ──
        # \r 回到行首覆盖进度条，多打一些空格清掉旧内容
        print(f"\r  [{_bar}] {int(_pct):3d}%  {fname}  → {score:.2f}                                ",
              flush=True)


    # ═══════════════════════ 5d. 反归一化原图 ═══════════════════════
    # ImageNet 归一化的逆操作: x = (x_norm * std + mean).clamp(0,1)
    # 然后再从 (3,256,256) permute 成 (256,256,3) 给 matplotlib 的 imshow
    orig = (tensor.squeeze(0).cpu() * _std_t.clone() + _mean_t.clone()
            ).clamp(0, 1).permute(1, 2, 0).numpy()     # → (256, 256, 3) [0,1]

    # ── 异常热力图归一化 ──
    # 归一化到 [0,1]，用于叠加视图的半透明 alpha 通道
    amap_norm = ((amap - amap.min()) /
                 (amap.max() - amap.min() + 1e-8))     # 加 1e-8 防除零


    # ═══════════════════════ 5e. 保存四列可视化 ═══════════════════════
    # 创建一个 1 行 4 列的画布: 原图 | 热力图+colorbar | 叠加 | Jet

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor="white")

    # -- 列1: 原始图像 + 分数徽章 --
    axes[0].imshow(orig)
    axes[0].set_title("Original 原图", fontsize=11, fontweight="bold")
    axes[0].axis("off")
    # 右下角叠加红色圆角分数徽章
    axes[0].text(
        0.96, 0.04, f"异常分数={score:.4f}",
        transform=axes[0].transAxes,               # 用相对坐标 (0,0)左下角 → (1,1)右上角
        fontsize=10, color="white", fontweight="bold",
        ha="right", va="bottom",                    # 水平右对齐，垂直底对齐
        bbox=dict(boxstyle="round,pad=0.35",        # 圆角矩形背景
                  facecolor="#c62828", alpha=0.88)  # 深红色，88% 不透明
    )

    # -- 列2: 异常热力图 (inferno: 黑 → 深红 → 橙 → 黄) --
    im2 = axes[1].imshow(amap, cmap="inferno")
    axes[1].set_title("异常热力图 Anomaly Map", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    # 在热力图右侧贴 colorbar，显示 L2 范数的实际数值
    divider2 = make_axes_locatable(axes[1])
    cax2 = divider2.append_axes("right", size="5%", pad=0.08)
    plt.colorbar(im2, cax=cax2, format="%.2f")

    # -- 列3: 半透明叠加（原图 + 55% 透明度热力图）--
    axes[2].imshow(orig)
    axes[2].imshow(amap_norm, cmap="inferno", alpha=0.55)  # alpha 控制透明度
    axes[2].set_title("叠加视图 Overlay", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    # -- 列4: Jet 配色热力图（蓝 → 青 → 绿 → 黄 → 红）--
    axes[3].imshow(amap, cmap="jet")
    axes[3].set_title("Jet 视图", fontsize=11, fontweight="bold")
    axes[3].axis("off")
    divider4 = make_axes_locatable(axes[3])
    cax4 = divider4.append_axes("right", size="5%", pad=0.08)
    plt.colorbar(axes[3].images[0], cax=cax4, format="%.2f")

    # -- 总标题 --
    fig.suptitle(
        f"DiCoAD 异常检测 — {fname}  (异常分数={score:.4f})",
        fontsize=13, fontweight="bold")
    plt.tight_layout()

    # -- 保存 --
    _viz_dir = os.path.join(out_dir, "visualizations")   # 四列图存在 visualizations/ 子目录
    os.makedirs(_viz_dir, exist_ok=True)
    plt.savefig(os.path.join(_viz_dir, f"{name}.png"),
                dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)                                        # 关闭画布，释放 matplotlib 内存


    # ═══════════════════════ 5f. 单独保存热力图 ═══════════════════════
    # 存一张纯热力图（8 位灰度 PNG），可以直接贴 word/ppt
    _map_dir = os.path.join(out_dir, "anomaly_maps")
    os.makedirs(_map_dir, exist_ok=True)

    # 归一化到 [0,255] → uint8
    amap_u8 = ((amap - amap.min()) /
               (amap.max() - amap.min() + 1e-8) * 255).astype(np.uint8)
    Image.fromarray(amap_u8).save(os.path.join(_map_dir, f"{name}.png"))


    # ═══════════════════════ 5g. 释放中间 tensor ═══════════════════════
    # Python 的引用计数不会在大循环里自动释放 GPU tensor
    # 手动 del + gc.collect() 防止 5GB 模型 + 中间变量把内存吃光
    del tensor, feat, lat, l2
    gc.collect()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 6 步：汇总输出                                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print()   # 保留最后一张文件名不被覆盖

# ── 分数归一化 + 判定 ──
_all_score_list.sort()                                              # 升序排列
_smin  = _all_score_list[0]                                        # 最低分（最正常的图）
_smax  = _all_score_list[-1]                                       # 最高分（最异常的图）
_smean = sum(_all_score_list) / len(_all_score_list)               # 平均分

# 把所有原始分数 min-max 归一化到 [0,1]，再用阈值做二分类
_score_range = _smax - _smin
if _score_range < 1e-8:
    # 所有图分数完全一样 → 全部判为正常（没有差异无法区分）
    _norm_map = {f: 0.0 for f, _ in _all_results}
else:
    _norm_map = {f: (s - _smin) / _score_range for f, s in _all_results}

# 统计正常/异常数量
_n_normal = sum(1 for v in _norm_map.values() if v < THRESHOLD)
_n_anomaly = len(_norm_map) - _n_normal

# ── 按分数排序的检测结果表（低分在左 = 正常，高分在右 = 异常）──
_all_results.sort(key=lambda x: x[1])    # 按分数升序
_n = len(_all_results)

if _n > 1:
    _half = (_n + 1) // 2                # 上半部分的数量，用于左右分列
    print(f"\n  ╔{'═'*62}╗")
    print(f"  ║  检测结果（按异常分数 {_all_results[0][1]:.1f} ~ {_all_results[-1][1]:.1f}）{' '*22}║")
    print(f"  ╠{'═'*30}╤{'═'*32}╣")
    print(f"  ║  正常 ({_n_normal} 张) {' '*22}│  异常 ({_n_anomaly} 张) {' '*22}║")
    print(f"  ╠{'═'*30}╪{'═'*32}╣")
    for _i in range(_half):
        _lo = _all_results[_i]          # 低分侧: 从开头取
        _hi = _all_results[-_i - 1] if _i < _n - _i - 1 else None  # 高分侧: 从未尾取
        _lo_norm = _norm_map[_lo[0]]
        _lo_tag = "✓ 正常" if _lo_norm < THRESHOLD else "✗ 异常"
        _lo_str = f"{_lo[0]:<16s} {_lo[1]:7.2f} {_lo_tag}"
        if _hi:
            _hi_norm = _norm_map[_hi[0]]
            _hi_tag = "✓ 正常" if _hi_norm < THRESHOLD else "✗ 异常"
            _hi_str = f"{_hi[0]:<16s} {_hi[1]:7.2f} {_hi_tag}"
        else:
            _hi_str = f"{' ' * 16} {' ' * 7} {' ' * 6}"
        print(f"  ║  {_lo_str:<30s}│  {_hi_str:<32s}║")
    print(f"  ╚{'═'*30}╧{'═'*32}╝")

# ── 汇总 ──
print(f"\n  💡 判定阈值 = {THRESHOLD:.2f}（归一化后），可改文件顶部 TODO 5 调整。")
print(f"     阈值越小越严（多报异常），越大越松（少报异常）。")
print(f"  {'─'*62}")
print(f"  完成  |  {len(image_paths)} 张  |  正常 {_n_normal} 张  异常 {_n_anomaly} 张")
print(f"  原始分数 [{_smin:.2f} … {_smean:.2f} … {_smax:.2f}]")
print(f"  结果 → {out_dir}/")
print(f"  {'─'*62}\n")
