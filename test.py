"""
test.py — DiCoAD 扩散模型异常检测 · 评估入口
=============================================
跑法：改下面「TODO」参数 → 点运行 / python test.py

内部调用 scripts/evaluation.py（项目官方评估流程），你只管改参数。

评估做的事（DiCoAD 推理与指标计算）：
  1. 加载预训练模型（DiT/UNet + EfficientNet-b4 backbone），自动选设备
  2. 对测试集每张图做 DDIM 反演：特征 f₀ → 逆向扩散 → f_T
  3. 计算 latent 的 L2 范数作为异常热力图（正常区域低，异常区域高）
  4. 输出 Image-Level + Pixel-Level 指标（AUROC / AP / F1Max / mAD）
  5. 可选：生成全部样本的四列专业对比图，每页 8 张

输出到: output/test/{时间戳}_{数据集}_{类别}/
  - per_image/per_image.json     ← 每张图的 15 个评估字段
  - per_image/per_image.csv      ← Excel 可开的逐张分数表
  - summary.json                 ← 汇总报告（image/pixel 分节）
  - anomaly_maps/*.png           ← 每张图单独的异常热力图
  - visualizations/page_*.png    ← 四列对比图，每页 8 张
  - run.log                      ← 完整终端日志
  - config.yaml                  ← 本次运行的配置副本

预训练模型位置:
  weights/dit_gigant_mvtecad/   ← MVTec AD（你现在用它）
  weights/dit_gigant_visa/      ← VisA
  weights/dit_gigant_mpdd/      ← MPDD
  weights/dit_gigant_*_ccg/     ← 使用 01 CCG 损失训练的对应模型
"""

# ── 导入模块 ──
import os                     # 路径拼接（os.path.join）、创建文件夹（os.makedirs）、检查文件存在
import argparse               # 把超参数打包成 argparse.Namespace 对象传给 evaluate 函数
import copy                   # copy.deepcopy() 深拷贝配置字典，避免多类别间串扰
from datetime import datetime # 生成时间戳字符串，用于命名输出文件夹


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              超参数 —— 你只需要改这里                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# TODO 1：选择数据集和对应的预训练模型
#   "mvtecad" = MVTec AD 工业缺陷（15 类: bottle ~ zipper）
#   "visa"    = VisA 工业缺陷（12 类: candle ~ pipe_fryum）
#   "mpdd"    = MPDD 金属零件（6 类: bracket_black ~ tubes）
#   或用自定义路径指向自己训练的模型目录
#   DiT / UNet 不在测试时另设开关，程序会读取所选目录的 config.yaml 自动识别网络。
#
# ⚠ 切换模型时必须确保：
#   (a) SAVE_DIR 指向正确的训练输出目录（包含 config.yaml + .pth）
#   (b) .pth 可能在根目录或 checkpoints/ 子目录，程序会自动搜索
#   (c) USE_CCG 必须与训练时一致（看 config.yaml 中 innovation.ccg_enabled）
#   (d) 如果 USE_CCG=True 但 CCG_SAVE_DIR 为空，SAVE_DIR 会变成空字符串导致报错
#   (e) 数据集切换：改 DATASET + 确认 SAVE_DIR 的 config.yaml 中 dataset_name 匹配
DATASET = "mvtecad"                        # 字符串：数据集名称
BASELINE_SAVE_DIR = "weights/dit_gigant_mvtecad"  # 预训练权重目录，或改成你自己的训练输出目录
CCG_SAVE_DIR = ""                                        # 暂无 CCG 模型

# TODO 2：测试类别 — 告诉程序评估哪个（些）类别
#   单类:  "bottle"                      → 只测一个类别
#   多类:  "bottle,hazelnut,carpet"      → 逗号分隔，依次测完
#   全类:  "all"                         → 自动遍历全部类别，每类独立输出
#   MVTec AD 可选值:
#     bottle / cable / capsule / carpet / grid / hazelnut / leather /
#     metal_nut / pill / screw / tile / toothbrush / transistor / wood / zipper
#   VisA 可选值:
#     candle / capsules / cashew / chewinggum / fryum /
#     macaroni1 / macaroni2 / pcb1 / pcb2 / pcb3 / pcb4 / pipe_fryum
CATEGORY = "all"                     # 字符串：要评估的类别名（或逗号分隔列表，或 "all"）

# TODO 3：DDIM 反演步数 — 从 f₀ 逆推到 f_T 走多少步
#   步数越少 = 推理越快，精度略降    步数越多 = 推理越精细，但更慢
#   4  ≈ 每张 3 秒 (CPU)，默认值，日常够用
#   10 ≈ 每张 7 秒 (CPU)，追求极致精度时用
EVAL_STEP = 4                            # 整数：DDIM 确定性反演的步数

# TODO 4：噪声步数 — 给特征加噪声再反演的步数（inversion 策略通常不用这个值）
NOISE_STEP = 8                           # 整数：reconstruction 策略的噪声步数，仅 reconstruction 模式生效

# TODO 5：随机种子 — 保证每次运行结果可复现
SEED = 42                                # 整数：任何值都可以，42 是业界惯（《银河系漫游指南》梗）

# TODO 6：是否画可视化对比图 — 评估完成后是否自动生成全部样本的四列对比图
#   True  → 生成所有样本（每页 8 张），保存到 visualizations/ 子目录
#   False → 只输出数字指标和 JSON/CSV，不画图
VIS = True                               # 布尔值：True=画图  False=只出数字

# TODO 7：推理批次大小 — 每次同时推理多少张图
#   默认和训练 BATCH 一致（8），评估只有前向无梯度，内存压力远小于训练
#   48GB Mac: 1-8 均可   GPU: 可设更大
#   若 MPS 崩: 降为 1-2
BATCH_SIZE = 8                           # 整数：推理批次大小，默认和训练一致

# TODO 8：训练损失权重与推理创新开关
#   USE_CCG 只选择哪套已训练权重，测试时不会重新计算训练损失。
#   USE_SCCS 和 USE_CTA 控制推理评分公式，三个开关可以独立组合做消融。
USE_CCG = False                        # 01 CCG：当前模型未开 CCG
USE_SCCS = True                        # 02 SCCS：Shapley-Calibrated 通道评分，替换逐通道 L2
USE_CTA = True                         # 03 CTA：连贯尾部聚合，替换 max-min

# 根据 USE_CCG 自动选择模型目录；切换损失权重时只需要改上面的一个布尔值。
SAVE_DIR = CCG_SAVE_DIR if USE_CCG else BASELINE_SAVE_DIR

# SCCS 参数：参考统计量只从对应类别的训练集正常样本中估计
SCCS_REFERENCE_SAMPLES = 32              # 每类使用多少张正常训练图
SCCS_COVARIANCE_SHRINKAGE = 0.1          # 协方差收缩系数，范围 [0,1]
SCCS_POSITIVE_ONLY = True                # True=只汇总正 Shapley 贡献

# 融合权重：空间分支（SCCS/CTA）与 NLL 分支的融合系数
#   α=1.0 等权相加 → 兼容当前基线；α=2.0 强化空间分支；α=0.5 强化 NLL
FUSION_ALPHA = 1.0                        # 建议消融: 0.5 / 1.0 / 2.0 / 4.0

# CTA 参数：始终在插值前的原生 16×16 热力图上计算
CTA_TAIL_RATIO = 0.05                     # 最高 5%，16×16 时 K=13
CTA_COHERENCE_WEIGHT = 1.0                # 连续区域奖励强度
CTA_GLOBAL_WEIGHT = 0.0                   # 已有 NLL 全局项，默认避免重复计数
CTA_CONNECTIVITY = 8                      # 4=上下左右，8=再包含对角方向

# TODO 9：运行设备 — auto = 自动识别（CUDA > MPS > CPU），也可强制指定
#   "auto" = 推荐：Linux/Windows + NVIDIA 用 CUDA，Mac 用 MPS，无 GPU 用 CPU
#   "cuda" / "mps" / "cpu" = 强制指定（不可用时自动回退）
DEVICE = "auto"

# 规范化后的组合名称会写入输出 config.yaml 和运行日志。
_INNOVATION_SPEC = ",".join(
    name for name, enabled in (
        ("shapley", USE_SCCS),
        ("cta", USE_CTA),
    ) if enabled
) or "none"

# ======================================================================


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 1 步：硬件自检 — 必须先看模型配置再解析类别                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# 临时读取模型 config 获取数据集名称，确定正确的类别列表
import yaml as _yaml
_model_cfg_path = os.path.join(SAVE_DIR, "config.yaml")
if os.path.exists(_model_cfg_path):
    with open(_model_cfg_path) as _f:
        _model_cfg = _yaml.safe_load(_f)
    _ds_name = _model_cfg.get("data", {}).get("dataset_name", "mvtec_ad")
    # 根据数据集名称选择对应的类别列表
    if "visa" in _ds_name:
        _ALL_CLASSES = ["candle","capsules","cashew","chewinggum","fryum",
                       "macaroni1","macaroni2","pcb1","pcb2","pcb3","pcb4","pipe_fryum"]
    elif "mpdd" in _ds_name:
        _ALL_CLASSES = ["bracket_black","bracket_brown","bracket_white","connector",
                       "metal_plate","tubes"]
    else:
        _ALL_CLASSES = ["bottle","cable","capsule","carpet","grid","hazelnut",
                       "leather","metal_nut","pill","screw","tile",
                       "toothbrush","transistor","wood","zipper"]
else:
    _ALL_CLASSES = ["bottle","cable","capsule","carpet","grid","hazelnut",
                    "leather","metal_nut","pill","screw","tile",
                    "toothbrush","transistor","wood","zipper"]

# 根据 CATEGORY 字符串构建实际要跑的类别列表
if CATEGORY == "all":
    categories = _ALL_CLASSES
elif "," in CATEGORY:
    categories = [c.strip() for c in CATEGORY.split(",")]
else:
    categories = [CATEGORY]

from scripts.check_hardware import check
# 用第一个类别名做校验（现在 _ALL_CLASSES 已和模型匹配，first 类别不会错）
dev, config = check(SAVE_DIR, categories[0], device=DEVICE)
config["meta"]["device"] = dev                          # 把推荐设备写进配置，传给评估函数

# 核对训练配置中的损失类型，防止开关名称与实际加载的权重不一致。
_trained_ccg = config.get("innovations", {}).get("ccg_enabled")
if _trained_ccg is None:
    # 旧版官方基线配置没有 innovations 字段；基线模式下按原始 MSE 权重兼容处理。
    if USE_CCG:
        print("  ⚠ 已选择 CCG 权重，但模型 config.yaml 没有 ccg_enabled 记录，无法验证训练损失。\n")
elif bool(_trained_ccg) != USE_CCG:
    print(
        "  ⚠ CCG 权重开关与模型配置不一致："
        f"USE_CCG={USE_CCG}，config.yaml 中 ccg_enabled={bool(_trained_ccg)}。\n"
    )

print(f"  测试权重 │ {'01 CCG' if USE_CCG else '基线 MSE'}  ({SAVE_DIR})\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 3 步：静默第三方库的日志输出                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# matplotlib / PIL / timm 等库在导入和运行时会产生大量的调试信息
# 这里把它们的日志级别调到 ERROR，只在真正出问题的时候才打印
import logging                                          # Python 标准日志库
for m in ["matplotlib","PIL","global_logger"]:
    logging.getLogger(m).setLevel(logging.ERROR)         # ERROR 及以上才输出，滤掉 INFO/WARNING


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  第 4 步：逐个类别评估                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# 导入项目官方的评估主函数
# evaluation.main(config, args) 接收 YAML 配置和 argparse 参数，完成全部评估
import scripts.evaluation as ev                         # 评估管线（加载模型→推理→指标→可视化）

# ── 多类别评估时提前加载模型和 backbone，只加载一次 ──
_preloaded_model = None
_preloaded_backbone = None
if len(categories) > 1:
    print(f"\n  ⏳ 预加载模型和 backbone（{len(categories)} 个类别共享，仅此一次）…")
    from scripts.models.denoiser import get_denoiser
    from scripts.backbones import get_backbone, get_backbone_feature_shape
    import torch as _torch
    _in_sh = get_backbone_feature_shape(model_type=config['backbone']['model_type'])
    _preloaded_model = get_denoiser(**config['diffusion'], input_shape=_in_sh)
    _ckpt_path = None
    for _name in ["model.pth", "model_latest.pth", "model_ema_latest.pth"]:
        for _prefix in ["", "checkpoints/"]:
            _p = os.path.join(SAVE_DIR, _prefix, _name)
            if os.path.exists(_p): _ckpt_path = _p; break
        if _ckpt_path: break
    _ckpt = _torch.load(_ckpt_path, map_location="cpu", weights_only=True)
    if any(k.startswith("module.") for k in _ckpt.keys()):
        _ckpt = {k.replace("module.", ""): v for k, v in _ckpt.items()}
    _preloaded_model.load_state_dict(_ckpt, strict=True)
    _preloaded_model.to(dev).eval()
    del _ckpt
    _preloaded_backbone = get_backbone(**config['backbone']).to(dev).eval()
    print(f"  ✅ 预加载完成，后续类别直接复用\n")

# 循环每个类别
for _cidx, _cat in enumerate(categories):               # _cidx: 当前类别的序号, _cat: 类别名

    # ── 从配置中提取数据集名称 ──
    # config["data"]["dataset_name"] 可能是 "mvtec_ad_all"
    # 这里去掉 _all 后缀，得到干净的 "mvtec_ad"
    ds_n = config["data"]["dataset_name"].replace("_all", "")

    # ── 生成时间戳 ──
    # 格式: 2026-07-03_14-30 （年月日_时-分）
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M")

    # ── 多类别提示 ──
    # 如果跑了超过 1 个类别，在每次类别开始时打印醒目提示
    if len(categories) > 1:
        print(f"\n  ★ [{_cidx+1}/{len(categories)}] 类别: {_cat}\n")

    # ── 创建输出目录 ──
    # 目录命名: output/test/2026-07-03_14-30_mvtec_ad_bottle/
    out_dir = os.path.join("output", "test",
                            f"{ts}_{ds_n}_{_cat}")      # 例: "output/test/2026-07-03_14-30_mvtec_ad_bottle"
    os.makedirs(out_dir, exist_ok=True)                  # 递归创建，已存在也不报错

    # ── 深拷贝配置 ──
    # copy.deepcopy() 确保每个类别拿到的 config 是独立副本，
    # 避免循环中修改 config 后影响下一轮
    _cfg = copy.deepcopy(config)                         # 深拷贝 YAML 配置字典

    # ── 把输出路径写进配置 ──
    # evaluation.py 内部的绘图、JSON/CSV 保存都会从 config["logging"]["save_dir"] 读取路径
    _cfg.setdefault("logging", {})                       # 如果没有 logging 键，创建一个空字典
    _cfg["logging"]["save_dir"] = out_dir                # 指定输出目录给评估管线
    _cfg.setdefault("innovations", {}).update({
        "selected_ccg_weights": USE_CCG,
        "eval_spec": _INNOVATION_SPEC,
        "fusion_alpha": FUSION_ALPHA,
        "shapley_reference_samples": SCCS_REFERENCE_SAMPLES,
        "shapley_covariance_shrinkage": SCCS_COVARIANCE_SHRINKAGE,
        "shapley_positive_only": SCCS_POSITIVE_ONLY,
        "cta_tail_ratio": CTA_TAIL_RATIO,
        "cta_coherence_weight": CTA_COHERENCE_WEIGHT,
        "cta_global_weight": CTA_GLOBAL_WEIGHT,
        "cta_connectivity": CTA_CONNECTIVITY,
    })

    # ── 开启终端日志捕获 ──
    # tee_output() 把之后所有的 print() 和 logger.info() 同步写入 run.log 文件
    # 参数: prefix="run" → 文件名为 run.log
    from scripts.check_hardware import tee_output        # 终端输出双写（屏幕 + 文件）
    tee_output(out_dir, prefix="run")                    # 启动日志捕获

    # ── 打包评估参数 ──
    # argparse.Namespace 就像一个轻量的配置对象，把下面这些键值对打包
    # 传给 evaluation.main() 的 args 参数
    args = argparse.Namespace(
        save_dir          = SAVE_DIR,                    # 模型目录的路径
        eval_strategy     = "inversion",                 # 评估策略: "inversion" = DDIM 反演（推荐）
        category          = _cat,                        # 当前正在评估的类别名
        eval_step         = EVAL_STEP,                   # DDIM 反演步数
        noise_step        = NOISE_STEP,                  # 噪声步数
        seed              = SEED,                        # 随机种子
        batch_size        = BATCH_SIZE,                  # 推理批次大小（Mac 建议 1-2，GPU 可 8+）
        use_ema_model     = False,                       # False = 用原始权重, True = 用 EMA 平滑权重
        use_best_model    = False,                       # False = 用最新权重, True = 用 best 权重
        visualize_samples = VIS,                         # 是否生成可视化对比图
        selected_ccg_weights = USE_CCG,                  # False=基线 MSE 权重，True=CCG 权重
        innovations       = _INNOVATION_SPEC,             # 推理创新组合
        shapley_reference_samples = SCCS_REFERENCE_SAMPLES,
        shapley_covariance_shrinkage = SCCS_COVARIANCE_SHRINKAGE,
        shapley_positive_only = SCCS_POSITIVE_ONLY,
        cta_tail_ratio = CTA_TAIL_RATIO,
        cta_coherence_weight = CTA_COHERENCE_WEIGHT,
        cta_global_weight = CTA_GLOBAL_WEIGHT,
        cta_connectivity = CTA_CONNECTIVITY,
        fusion_alpha = FUSION_ALPHA,
    )

    # ── 调用评估主函数 ──
    # 这会触发完整的评估流程:
    #   加载模型 → 构建 DataLoader → DDIM 反演推理 →
    #   计算 Image-Level + Pixel-Level 指标 → 输出 JSON/CSV → 可视化
    ev.main(_cfg, args, model=_preloaded_model, feature_extractor=_preloaded_backbone)
