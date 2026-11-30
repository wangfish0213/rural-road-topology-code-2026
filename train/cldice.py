"""clDice 拓扑感知损失（Shit et al., CVPR 2021）作为同 backbone 的对照 baseline。

用途只有一个：回答审稿人最可能问的那句话——"你说的连通性提升，是不是只要
换一个拓扑感知的损失就能拿到？" 因此这里严格保持其他变量不变：同一个 U-Net
backbone、同一份源域（城市）训练数据、同一套 crop/batch/epoch、同一份评测脚本，
只把损失函数换掉。

实现说明（与原文的差异，写论文时要如实交代）：
  1. 原文的 soft-clDice 在整个 batch 上求和；这里默认按样本计算再取均值
     （per_sample=True）。batch=4 时两者数值差异小于 1%，但按样本平均不会被
     单张大图主导，训练更稳。需要严格复现原文时传 --cld-batch-sum。
  2. 软骨架的迭代次数取原文默认的 3。
  3. 总损失 = bce_w*BCE + dice_w*Dice + cld_w*(1 - clDice)，默认 cld_w=0.5。
     原文（血管分割）用 L_dice + L_cldice 且不设权；这里的权重沿用本文
     BCEDiceLoss 的 BCE+Dice 组合，再加半权重的拓扑项，避免拓扑项压过像素项
     而让对照变成"一个调坏的 baseline"。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_erode(x: torch.Tensor) -> torch.Tensor:
    """3x3 min-pooling，用两次 1x3 / 3x1 的负最大值池化取小实现。"""
    p1 = -F.max_pool2d(-x, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-x, (1, 3), (1, 1), (0, 1))
    return torch.minimum(p1, p2)


def soft_dilate(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(x, (3, 3), (1, 1), (1, 1))


def soft_open(x: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(x))


def soft_skel(x: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """可微的形态学骨架：反复"开运算后与原图的差"，再累加。"""
    x1 = soft_open(x)
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = soft_erode(x)
        x1 = soft_open(x)
        delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(pred: torch.Tensor, target: torch.Tensor, iters: int = 3,
                smooth: float = 1.0, per_sample: bool = True) -> torch.Tensor:
    """返回 clDice 相似度（越大越好），pred 为 sigmoid 后的概率。"""
    skel_pred = soft_skel(pred, iters)
    skel_target = soft_skel(target, iters)

    if per_sample:
        dims = (1, 2, 3)
        tprec = ((skel_pred * target).sum(dims) + smooth) / (skel_pred.sum(dims) + smooth)
        tsens = ((skel_target * pred).sum(dims) + smooth) / (skel_target.sum(dims) + smooth)
        score = 2.0 * tprec * tsens / (tprec + tsens)
        return score.mean()

    tprec = ((skel_pred * target).sum() + smooth) / (skel_pred.sum() + smooth)
    tsens = ((skel_target * pred).sum() + smooth) / (skel_target.sum() + smooth)
    return 2.0 * tprec * tsens / (tprec + tsens)


class CLDiceLoss(nn.Module):
    """BCE(pos_weight) + Dice + w*(1 - clDice)，接口与 unet.BCEDiceLoss 一致。"""

    def __init__(self, pos_weight: float = 6.0, dice_w: float = 1.0, bce_w: float = 1.0,
                 cld_w: float = 0.5, iters: int = 3, eps: float = 1.0,
                 per_sample: bool = True):
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.dice_w = float(dice_w)
        self.bce_w = float(bce_w)
        self.cld_w = float(cld_w)
        self.iters = int(iters)
        self.eps = float(eps)
        self.per_sample = bool(per_sample)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = torch.as_tensor([self.pos_weight], dtype=logits.dtype, device=logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)

        p = torch.sigmoid(logits)
        num = 2 * (p * target).sum(dim=(1, 2, 3)) + self.eps
        den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + self.eps
        dice = (1 - num / den).mean()

        # 软骨架在 fp32 上算：fp16 的 min/max 池化叠 relu 会让骨架整块塌成 0
        cld = 1.0 - soft_cldice(p.float(), target.float(), iters=self.iters,
                                per_sample=self.per_sample)

        return self.bce_w * bce + self.dice_w * dice + self.cld_w * cld
