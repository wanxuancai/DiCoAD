'''
══════════════════════════════════════════════════════════════════════════════
 硬件自检模块 — 启动时自动检测 OS/Python/PyTorch/GPU/内存
══════════════════════════════════════════════════════════════════════════════

check(model_dir, category) → (推荐设备, 修复后的config)
被 train.py / test.py / detect.py 统一调用。
'''

import os, sys, platform


def tee_output(log_dir, prefix="run"):
    """把终端输出（stdout + stderr）同步保存到 {log_dir}/{prefix}.log 文件。

    用法：在 train.py / test.py / detect.py 的 main 开头，创建好输出目录后调用一次即可。
    之后所有 print() 和 logger.info() 的内容都会同时显示在终端和写入文件。
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{prefix}.log")

    class _Tee:
        def __init__(self, *files):
            self.files = files

        def write(self, text):
            for f in self.files:
                f.write(text)
                f.flush()

        def flush(self):
            for f in self.files:
                f.flush()

    _f = open(log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, _f)
    sys.stderr = _Tee(sys.stderr, _f)

    print(f"终端输出同步保存到: {log_path}\n")


def check(model_dir, category, device="auto"):
    """返回推荐/指定的 torch.device。如果数据集/权重不存在则打印提示后退出。

    参数:
        model_dir (str):  模型目录（如 "weights/dit_gigant_mvtecad"）
        category  (str):  MVTec AD 类别名（如 "bottle"）
        device    (str):  "auto"（CUDA > MPS > CPU）或 "cuda"/"mps"/"cpu"

    返回:
        tuple[str, dict]: (设备名, YAML 配置字典)
    """
    print("🔍 正在检测运行环境 …\n")

    # ── 1. 系统信息 ──
    os_name = platform.system()
    print(f"  操作系统 │ {os_name} {platform.release()}")
    print(f"  Python  │ {'.'.join(str(x) for x in sys.version_info[:3])}")

    # ── 2. PyTorch + GPU ──
    import torch
    tv = torch.__version__
    cuda_ok = torch.cuda.is_available()
    mps_ok  = torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False
    print(f"  PyTorch │ {tv}    CUDA={'✅' if cuda_ok else '❌'}  MPS={'✅' if mps_ok else '❌'}")

    # ── 3. 权重文件 ──
    ckpt_path = None
    for name in ["model.pth", "model_latest.pth", "model_ema_latest.pth"]:
        for prefix in ["", "checkpoints/"]:
            p = os.path.join(model_dir, prefix, name)
            if os.path.exists(p): ckpt_path = p; break
        if ckpt_path: break
    if ckpt_path is None:
        print(f"\n  ❌ 未找到权重文件！{model_dir}/ 或 {model_dir}/checkpoints/ 内需要 .pth")
        print(f"  下载预训练模型: Google Drive 链接见 README.md")
        sys.exit(1)

    ckpt_gb = os.path.getsize(ckpt_path) / 1e9
    print(f"  模型   │ {ckpt_gb:.1f} GB  ({os.path.basename(ckpt_path)})")
    print(f"  类别   │ {category}\n")

    # ── 4. 设备选择（auto 自动识别；也可强制 cuda/mps/cpu）──
    peak_gb = ckpt_gb * 1.8
    from scripts.utils import get_device
    dev = get_device(device).type

    if dev == "cuda":
        note = "NVIDIA GPU ✅  将使用 CUDA 推理"
    elif dev == "mps":
        note = "Apple GPU 加速（MPS）"
    else:
        note = "无可用 GPU，CPU 推理"

    # ── 步数建议 ──
    if dev in ("cpu", "mps"):
        print(f"  💡 提示: CPU/MPS 推理较慢。可按需减小 EVAL_STEP（4→2 约快一倍，精度略降）\n")

    print(f"  ╔{'═'*62}╗")
    print(f"  ║  硬件检测结论                                         ║")
    print(f"  ╠{'═'*62}╣")
    print(f"  ║  推荐设备 │ {dev:<47s} ║")
    print(f"  ║  估计峰值 │ ~{peak_gb:.0f} GB                                          ║")
    print(f"  ║  {note:<52s} ║")
    print(f"  ╚{'═'*62}╝\n")

    # ── 5. 数据集 ──
    import yaml
    config_path = os.path.join(model_dir, "config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # 旧配置路径修复
    data_root = config["data"]["data_root"]
    data_root = data_root.replace("data/", "datasets/")
    config["data"]["data_root"] = data_root

    if not os.path.isdir(data_root):
        print(f"\n  ❌ 数据集路径不存在: {data_root}")
        print(f"  下载 MVTec AD: https://www.mvtec.com/company/research/datasets/mvtec-ad")
        sys.exit(1)

    cat_dir = os.path.join(data_root, category)
    if not os.path.isdir(cat_dir):
        avail = sorted(d for d in os.listdir(data_root)
                       if os.path.isdir(os.path.join(data_root, d)) and not d.startswith("."))
        print(f"\n  ❌ 类别 '{category}' 不在 {data_root}/ 中")
        print(f"  可用类别: {', '.join(avail)}")

        # ── 智能诊断：检测模型和类别是否来自不同数据集 ──
        _mvtec_classes = ["bottle","cable","capsule","carpet","grid","hazelnut",
                         "leather","metal_nut","pill","screw","tile","toothbrush",
                         "transistor","wood","zipper"]
        _visa_classes  = ["candle","capsules","cashew","chewinggum","fryum",
                         "macaroni1","macaroni2","pcb1","pcb2","pcb3","pcb4","pipe_fryum"]
        _mpdd_classes  = ["bracket_black","bracket_brown","bracket_white","connector",
                         "metal_plate","tubes"]

        if category in _mvtec_classes and any(c in avail for c in _visa_classes):
            print(f"\n  💡 提示: '{category}' 是 MVTec AD 的类别，但你加载的是 VisA 模型")
            print(f"     → 改 test.py 里 SAVE_DIR = 'weights/dit_gigant_mvtecad'")
            print(f"     → 或改 CATEGORY = '{avail[0]}' (VisA 中的类)")
        elif category in _visa_classes and any(c in avail for c in _mvtec_classes):
            print(f"\n  💡 提示: '{category}' 是 VisA 的类别，但你加载的是 MVTec AD 模型")
            print(f"     → 改 SAVE_DIR = 'weights/dit_gigant_visa'")
        elif category in _mvtec_classes and any(c in avail for c in _mpdd_classes):
            print(f"\n  💡 提示: '{category}' 是 MVTec AD 的类别，但你加载的是 MPDD 模型")
            print(f"     → 改 SAVE_DIR = 'weights/dit_gigant_mvtecad'")
        sys.exit(1)

    print(f"  数据集 │ {data_root}/ ✅")
    print(f"  类别   │ {category}/ ✅")

    # ── 数据集元数据完整性 ──
    _ds_name = config.get("data", {}).get("dataset_name", "")
    if "visa" in _ds_name:
        _visa_csv = os.path.join(data_root, "split_csv", "1cls.csv")
        if not os.path.isfile(_visa_csv):
            print(f"\n  ⚠ VisA 数据集缺少 split_csv/1cls.csv（训练/测试划分文件）")
            print(f"     评估可用，训练不可用。下载: https://github.com/amazon-science/spot-diff")
    print()

    return dev, config
