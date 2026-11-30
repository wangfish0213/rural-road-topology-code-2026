# -*- coding: utf-8 -*-
"""clDice 实现的正确性单测与耗时基准。

torch 正在重装时 import 会失败，所以先跑 --check（纯 argparse 校验），
装好后再跑默认模式。

用法：
    python tools/test_cldice.py            # 单测 + CPU 基准
    python tools/test_cldice.py --device cuda --bench   # 在 GPU 上测单步耗时
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))

import torch  # noqa: E402

from cldice import CLDiceLoss, soft_cldice, soft_dilate, soft_erode, soft_skel  # noqa: E402

FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {name}{('  ' + detail) if detail else ''}")
    else:
        print(f"  FAIL  {name}{('  ' + detail) if detail else ''}")
        FAILED.append(name)


def t_morphology() -> None:
    print("[1] 形态学算子")
    x = torch.zeros(1, 1, 9, 9)
    x[0, 0, 4, 4] = 1.0
    check("单点 3x3 腐蚀后消失", float(soft_erode(x).sum()) == 0.0)
    check("单点 3x3 膨胀后成 3x3 块（9 个像素）",
          abs(float(soft_dilate(x).sum()) - 9.0) < 1e-6,
          f"sum={float(soft_dilate(x).sum()):.1f}")

    # 1 px 宽的线：开运算会把它抹掉，所以骨架应等于自身
    line = torch.zeros(1, 1, 32, 32)
    line[0, 0, :, 15] = 1.0
    sk = soft_skel(line, 3)
    check("1 px 线段的骨架等于自身", abs(float(sk.sum()) - 32.0) < 1e-4,
          f"骨架像素 {float(sk.sum()):.1f} / 原线 32")

    # 5 px 宽的条：骨架应被削到中心列附近
    bar = torch.zeros(1, 1, 40, 40)
    bar[0, 0, 5:35, 14:19] = 1.0
    sk = soft_skel(bar, 6)
    cols = (sk[0, 0] * torch.arange(40).view(1, -1)).sum() / sk.sum()
    wmax = sk[0, 0].sum(dim=1).max()
    check("5 px 条的骨架落在中心列（期望 16）", abs(float(cols) - 16.0) < 0.6,
          f"加权列 {float(cols):.2f}")
    check("骨架不超过 3 px 宽", float(wmax) <= 3.0 + 1e-4, f"最大行宽 {float(wmax):.2f}")


def _make_pair(n: int = 64, bs: int = 2):
    target = torch.zeros(bs, 1, n, n)
    target[:, :, 8:n - 8, 20:23] = 1.0     # 3 px 宽的竖路
    target[:, :, 30:33, 8:n - 8] = 1.0     # 一条横路，形成交叉
    return target


def t_scores() -> None:
    print("[2] clDice 数值行为")
    target = _make_pair()
    good = torch.where(target > 0.5, 6.0, -6.0)        # 近乎完美预测
    bad = torch.full_like(target, -12.0)               # 全背景
    pg, pb = torch.sigmoid(good), torch.sigmoid(bad)

    s_good = float(soft_cldice(pg, target))
    s_bad = float(soft_cldice(pb, target))
    check("完美预测 clDice > 0.95", s_good > 0.95, f"clDice={s_good:.4f}")
    check("全背景预测 clDice < 0.05", s_bad < 0.05, f"clDice={s_bad:.4f}")
    check("clDice 对称", abs(s_good - float(soft_cldice(target, pg))) < 1e-5)

    # 空标注不能产生 NaN（数据集里存在空掩膜瓦片）
    empty = torch.zeros_like(target)
    s_empty = float(soft_cldice(pb, empty))
    check("空标注 + 空预测不产生 NaN", s_empty == s_empty, f"clDice={s_empty:.4f}")

    # per-sample 与原文 batch-sum 的差异
    s_bs = float(soft_cldice(pg, target, per_sample=False))
    check("按样本平均与 batch 求和的差异 < 0.05", abs(s_bs - s_good) < 0.05,
          f"{s_good:.4f} vs {s_bs:.4f}")


def t_loss_grad() -> None:
    print("[3] 损失与梯度")
    target = _make_pair(bs=4)
    logits = torch.randn(4, 1, 64, 64, requires_grad=True)
    crit = CLDiceLoss(pos_weight=6.0, cld_w=0.5)
    loss = crit(logits, target)
    check("损失是有限标量", bool(torch.isfinite(loss)) and loss.dim() == 0,
          f"loss={float(loss.detach()):.4f}")
    loss.backward()
    g = logits.grad
    check("梯度存在且全部有限", g is not None and bool(torch.isfinite(g).all()))
    check("梯度非全零", g is not None and float(g.abs().sum()) > 0.0)

    # 权重为 0 时应退回 BCE+Dice
    crit0 = CLDiceLoss(pos_weight=6.0, cld_w=0.0)
    t2 = _make_pair(bs=4)
    l2 = torch.randn(4, 1, 64, 64)
    from unet import BCEDiceLoss
    ref = BCEDiceLoss(pos_weight=6.0)
    check("cld_w=0 时与 BCEDiceLoss 等价",
          abs(float(crit0(l2, t2)) - float(ref(l2, t2))) < 1e-5,
          f"{float(crit0(l2, t2)):.5f} vs {float(ref(l2, t2)):.5f}")


def t_bench(device: str, size: int, bs: int, iters: int) -> None:
    print(f"[4] 耗时基准（{device}, {size}x{size}, batch {bs}）")
    dev = torch.device(device)
    target = torch.zeros(bs, 1, size, size, device=dev)
    target[:, :, size // 8:size // 8 + 3, :] = 1.0
    logits = torch.randn(bs, 1, size, size, device=dev, requires_grad=True)
    base = torch.nn.BCEWithLogitsLoss()
    crit = CLDiceLoss(pos_weight=6.0, cld_w=0.5).to(dev)

    def timeit(fn, n=5):
        for _ in range(2):                        # 预热
            fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    def run_base():
        loss = base(logits, target)
        loss.backward()

    def run_cld():
        loss = crit(logits, target)
        loss.backward()

    tb = timeit(run_base)
    tc = timeit(run_cld)
    print(f"  BCE 前向+反向 {tb*1000:.1f} ms | clDice 前向+反向 {tc*1000:.1f} ms "
          f"| 损失部分多花 {(tc-tb)*1000:.1f} ms")
    print(f"  注：真实训练里损失只占单步的一小部分，整体增幅约 {(tc-tb)/tb*100:.0f}% 上界")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--bench", action="store_true", help="只跑耗时基准")
    args = ap.parse_args()

    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()}")
    if not args.bench:
        t_morphology()
        t_scores()
        t_loss_grad()
    t_bench(args.device, args.size, args.batch, 5)

    print()
    if FAILED:
        print(f"FAILED {len(FAILED)} 项：{', '.join(FAILED)}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
