"""
┌─────────────────────────────────────────────────────────────────────┐
│              MVTec AD 数据集加载器 (Dataset Loader)                  │
├─────────────────────────────────────────────────────────────────────┤
│ MVTec AD 是工业异常检测的标准基准数据集，包含 15 个类别的 5354 张图。  │
│ 每个类别都有「正常」样本和多种「异常」样本（划痕、凹痕、污染等）。      │
│                                                                     │
│ 目录结构 (以 bottle 为例):                                           │
│   datasets/mvtec_ad/bottle/                                         │
│     ├── train/good/          ← 训练: 只包含正常样本 (209 张)         │
│     ├── test/                                                     │
│     │   ├── good/            ← 正常测试样本 (20 张)                 │
│     │   ├── broken_large/    ← 异常: 大破损 (20 张)                 │
│     │   ├── broken_small/    ← 异常: 小破损                         │
│     │   └── contamination/   ← 异常: 污染                           │
│     └── ground_truth/                                               │
│         ├── broken_large/    ← 像素级缺陷标注 mask                  │
│         ├── broken_small/                                           │
│         └── contamination/                                          │
│                                                                     │
│ 为什么训练只用正常样本?                                              │
│   DiCoAD 的核心假设: 扩散模型学的是「正常特征在噪声过程中的行为」。     │
│   异常特征是「没见过」的，所以反演时会偏离正常轨迹。                   │
│   → 不需要异常样本训练，这就是「无监督/自监督」异常检测。             │
│                                                                     │
│ 返回的每个样本是一个字典:                                            │
│   "samples"   → (3, 256, 256) torch.Tensor   归一化到 ImageNet 分布 │
│   "labels"    → int          0=正常, 1=异常 (仅 test 集)            │
│   "clslabels" → int          0-14 类别编号 (bottle=12, screw=9...)  │
│   "masks"     → (H, W) torch.Tensor  像素级 GT 标注 (仅 test 集)   │
│   "filenames" → str          图片完整路径                            │
│   "anom_type" → str          缺陷类型名 (如 "broken_large")          │
└─────────────────────────────────────────────────────────────────────┘
"""

import os
from pathlib import Path
from typing import *              # Optional, List 等类型标注

import numpy as np
from PIL import Image             # Python Imaging Library: 读取 jpg/png/bmp...

import torch
from torch.utils.data import Dataset   # PyTorch 数据集基类
from torchvision import transforms     # 图像预处理: Resize, Normalize 等
from torchvision.transforms import functional as InterpolationMode


# ── MVTec AD 全部 15 个类别 ──
# 按类别编号排序。编号由 YAML 配置中的 num_classes=15 决定。
# 这个顺序不能随便改——它定义了 cls_embed 的索引映射。
AD_CLASSES = [
    "metal_nut",      # 0  — 金属螺母
    "tile",           # 1  — 瓷砖
    "screw",          # 2  — 螺丝
    "zipper",         # 3  — 拉链
    "grid",           # 4  — 网格
    "pill",           # 5  — 药片
    "capsule",        # 6  — 胶囊
    "transistor",     # 7  — 晶体管
    "toothbrush",     # 8  — 牙刷
    "cable",          # 9  — 电缆
    "carpet",         # 10 — 地毯
    "wood",           # 11 — 木材
    "bottle",         # 12 — 瓶子
    "leather",        # 13 — 皮革
    "hazelnut"        # 14 — 榛子
]


class MVTecAD(Dataset):
    """
    PyTorch Dataset 子类，对接 MVTec AD 数据集的文件系统。

    PyTorch 的 DataLoader 通过 __len__ 和 __getitem__ 来遍历数据。
    我们只需要实现这两个方法，DataLoader 就能自动处理 batch、shuffle、多进程加载。

    参数:
        data_root:   数据集根目录，如 "datasets/mvtec_ad"
        category:    类别名，如 "bottle"
        input_res:   图像缩放到这个尺寸（默认 256）
        split:       "train" 或 "test"  — 训练集或测试集
        transform:   torchvision 预处理管道
        is_mask:     是否返回像素级 GT 标注
        cls_label:   是否返回类别编号（DiT 的类别条件嵌入需要）
        anom_only:   只返回异常样本（评估时分开正常/异常）
        normal_only: 只返回正常样本
    """
    def __init__(self,
        data_root: str,
        category: str,
        input_res: int,
        split: str,
        transform: Optional[transforms.Compose] = None,
        is_mask=False,
        cls_label=False,
        anom_only=False,
        normal_only=False,
        **kwargs
    ):
        self.data_root = data_root
        self.category = category
        self.input_res = input_res
        self.split = split
        self.custom_transforms = transform     # 用户传入的图像预处理
        self.is_mask = is_mask                 # 是否返回 mask
        self.cls_label = cls_label             # 是否返回类别编号
        self.anom_only = anom_only             # 只返回异常
        self.normal_only = normal_only         # 只返回正常

        # 安全检查: 数据路径必须存在
        assert Path(self.data_root).exists(), f"Path {self.data_root} does not exist"
        assert self.split == 'train' or self.split == 'test'

        # ── 扫描目录，收集所有图片文件路径 ──
        self.img_files = self.get_files()

        # 训练集: 全是正常样本，label 全是 0
        self.labels = [0] * len(self.img_files)

        if self.split == 'test':
            # ── 测试集的 mask 预处理 ──
            # mask 是灰度图 (0=背景, 255=缺陷)，转成 LongTensor
            def mask_to_tensor(img):
                return torch.from_numpy(np.array(img, dtype=np.uint8)).long()
            self.mask_transform = transforms.Compose([
                transforms.Resize((input_res, input_res)),
                transforms.Lambda(mask_to_tensor)
            ])

            # ── 解析每张图的标签 ──
            # 文件路径中包含子目录名: .../test/good/001.png → "good" → label=0
            #                          .../test/broken_large/001.png → "broken_large" → label=1
            self.labels = []
            for file in self.img_files:
                status = str(file).split(os.path.sep)[-2]    # 取倒数第二层目录名
                if status == 'good':
                    self.labels.append(0)                     # 正常
                else:
                    self.labels.append(1)                     # 异常

            # 预计算正常/异常样本的索引，方便 anom_only / normal_only 快速筛选
            self.normal_indices = [i for i, label in enumerate(self.labels) if label == 0]
            self.anom_indices   = [i for i, label in enumerate(self.labels) if label == 1]

        self.num_classes = len(AD_CLASSES)   # 15


    def __getitem__(self, index):
        """
        取第 index 个样本。DataLoader 通过这个方法来读取数据。

        返回格式因 split 不同而有差异:
          训练集: {"samples": tensor, "clslabels": int, "filenames": str, ...}
          测试集: 同上 + "labels": 0/1 + "masks": tensor + "anom_type": str
        """
        inputs = {}

        # ── 根据 anom_only / normal_only 筛选 ──
        # 原 index 是基于全量数据的，这里映射到子集
        if self.anom_only:
            img_file = self.img_files[self.anom_indices[index]]
            label = self.labels[self.anom_indices[index]]
        elif self.normal_only:
            img_file = self.img_files[self.normal_indices[index]]
            label = self.labels[self.normal_indices[index]]
        else:
            img_file = self.img_files[index]
            label = self.labels[index]

        # ── 读图（含 iCloud 驱逐重试）──
        # iCloud Drive 会驱逐不常用文件；训练时读到驱逐文件会 timeout
        # 最多重试 5 次，间隔递增 (5s/10s/20s/…) 等 iCloud 下载完成
        cls_name = str(img_file).split("/")[-4]
        img = None
        import time as _time
        for _retry in range(5):
            try:
                with open(img_file, 'rb') as f:
                    img = Image.open(f)
                    img = img.convert('RGB')
                    img.load()               # 强制读完全部像素（iCloud 懒加载）
                break
            except (TimeoutError, OSError, IOError) as _e:
                if _retry < 4:
                    _wait = min(5 * (2 ** _retry), 60)  # 5s → 10s → 20s → 40s → 60s
                    print(f"\n  ⏳ iCloud 文件下载中: {os.path.basename(img_file)}"
                          f"  (重试 {_retry+1}/5, 等 {_wait}s)        ", end="", flush=True)
                    _time.sleep(_wait)
                else:
                    raise RuntimeError(f"iCloud 文件 5 次重试后仍不可读: {img_file}") from _e
        if img is None:
            raise RuntimeError(f"无法读取图片: {img_file}")

        # ── 填元数据 ──
        inputs["clsnames"]  = cls_name                                      # 类别名
        inputs["clslabels"] = AD_CLASSES.index(cls_name)                    # 类别编号 0-14
        inputs["filenames"] = str(img_file)                                 # 完整路径

        # ── 图像预处理 ──
        # Resize(256) → ToTensor [0,1] → Normalize(ImageNet mean/std)
        sample = self.custom_transforms(img)

        if self.split == 'train' or self.split == 'val':
            # 训练集: 只返回图像和类别信息（不需要 label 和 mask）
            inputs["samples"] = sample
            return inputs
        else:
            # 测试集: 额外返回标签、缺陷类型、GT mask
            inputs["samples"] = sample
            inputs["labels"]  = label

            # 缺陷类型: "good" 或 "broken_large" 等
            if "good" in str(img_file):
                inputs["anom_type"] = "good"
            else:
                inputs["anom_type"] = str(img_file).split("/")[-2]

            # ── 加载 GT mask (像素级标注) ──
            if self.is_mask:
                # mask 路径: .../ground_truth/{缺陷类型}/{文件名}_mask.png
                mask_dir  = img_file.parent.parent.parent / 'ground_truth' / img_file.parent.name
                mask_file = mask_dir / img_file.name.replace('.png', '_mask.png')

                if 'good' == img_file.parent.name:
                    # 正常样本没有真实缺陷 → 全零 mask
                    mask = Image.new('L', (self.input_res, self.input_res), 0)
                elif mask_file.is_file():
                    # 异常样本: 读取灰度 mask（含 iCloud 驱逐重试）
                    for _mr in range(3):
                        try:
                            with open(mask_file, 'rb') as f:
                                mask = Image.open(f)
                                mask = mask.convert('L')
                                mask.load()
                            break
                        except (TimeoutError, OSError, IOError):
                            if _mr < 2:
                                _time.sleep(5 * (2 ** _mr))
                            else:
                                mask = Image.new('L', (self.input_res, self.input_res), 0)
                else:
                    # mask 文件不存在（数据集不完整）→ 零 mask 兜底
                    mask = Image.new('L', (self.input_res, self.input_res), 0)
                mask = self.mask_transform(mask)      # resize + to tensor
                inputs["masks"] = mask

            return inputs


    def __len__(self):
        """
        返回数据集总样本数。DataLoader 用这个值来判断一个 epoch 何时结束。
        """
        if self.anom_only:
            return len(self.anom_indices)
        elif self.normal_only:
            return len(self.normal_indices)
        else:
            return len(self.img_files)


    def get_files(self):
        """
        递归扫描数据目录，用 glob 收集所有 .png 文件路径。

        返回:
            按字母序排列的文件路径列表。
            测试集顺序: 所有 normal 在前，anomalous 在后。
            （这个顺序很重要——evaluate_inv 依赖前 N 个是正常样本）
        """
        if self.split == 'train':
            # 训练集: 只有 train/good/ 这一个子目录
            files = sorted(Path(os.path.join(
                self.data_root, self.category, 'train', 'good')).glob('*.png'))

        elif self.split == 'test':
            # 测试集: 先收集所有 normal 样本
            normal_img_files = sorted(Path(os.path.join(
                self.data_root, self.category, 'test', 'good')).glob('*.png'))

            # 再收集所有异常样本（排除 good 子目录）
            anomalous_img_files = []
            anomalous_dirs = sorted(Path(os.path.join(
                self.data_root, self.category, 'test')).glob('*'))
            for anomalous_dir in anomalous_dirs:
                if "good" in str(anomalous_dir):
                    continue                                      # 跳过 normal 目录
                anomalous_img_files += sorted(anomalous_dir.glob('*.png'))
            anomalous_img_files = sorted(anomalous_img_files)

            # normal 在前，anomaly 在后 → 前 len(normal) 个是正常，后面是异常
            files = normal_img_files + anomalous_img_files

        return files
