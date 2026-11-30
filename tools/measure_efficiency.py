# -*- coding: utf-8 -*-
"""Measure parameters, FLOPs and CPU inference latency for every model in the pipeline.

The manuscript states in its limitations that parameter counts, FLOPs and latency
were not measured. That sentence is a standing invitation for a reviewer to ask
for exactly the comparison a remote-sensing journal expects of a method paper,
and it costs almost nothing to replace with measurements. This script produces
them from the checkpoints that are already in the repository, so the numbers are
tied to the models that generated the reported results rather than to a
re-implementation.

What it measures, and on what basis:

* parameters: counted on the built module, not read from a log;
* FLOPs: one forward pass on a 3x256x256 input, counted with torch's
  FlopCounterMode (multiply-add counted as two operations, the usual convention);
* latency: median of N forward passes on CPU with a fixed thread count. CPU is
  used because the MX450 that produced the results is not a representative
  deployment target and timing a 2 GB laptop GPU would invite the wrong
  comparison. The figure is a relative cost indicator, not a deployment claim.

Outputs:
    runs/efficiency.json                        raw measurements
    manuscript/tables/efficiency_numbers.tex    macros for prose and table
    manuscript/tables/table7_efficiency.tex     the table itself

Usage:
    python tools/measure_efficiency.py
    python tools/measure_efficiency.py --size 512 --repeat 7
"""
from __future__ import annotations

import argparse
import json
import datetime
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

SEG_MODELS = [
    # label, checkpoint, short macro name
    ("U-Net", ROOT / "runs/e1_unet/best.pt", "UNet"),
    ("DeepLabv3-MV3", ROOT / "runs/e1_deeplab_mv3/best.pt", "DeepLab"),
    ("LR-ASPP-MV3", ROOT / "runs/e1_lraspp_mv3/best.pt", "Lraspp"),
    ("M1 (U-Net + orientation)", ROOT / "runs/m1_ori_e1b/best.pt", "Mone"),
]
M2_LINK = ROOT / "github_repo/weights/m2_link_net.pt"


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def flops_of(fn, *inputs) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        fn(*inputs)
    return float(counter.get_total_flops())


def latency_of(fn, *inputs, repeat: int, threads: int) -> float:
    torch.set_num_threads(threads)
    with torch.no_grad():
        for _ in range(2):  # warm-up, includes lazy allocation
            fn(*inputs)
        times = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn(*inputs)
            times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def build_seg(ckpt: Path):
    """Rebuild a segmentation model exactly as predict.py does."""
    from predict import build_model

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model, kind = build_model(ck)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, kind


def build_linker(ckpt: Path):
    """Rebuild the M2 patch classifier, inferring its shape from the weights."""
    from m2_correction import PatchCNN

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    cin = sd["conv.0.weight"].shape[1]
    n_scalar = sd["fc.0.weight"].shape[1] - 48
    net = PatchCNN(cin, n_scalar)
    net.load_state_dict(sd)
    net.eval()
    return net, cin, n_scalar


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256, help="square input side for FLOPs/latency")
    ap.add_argument("--repeat", type=int, default=9)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", default=str(ROOT / "runs/efficiency.json"))
    args = ap.parse_args()

    rows = []
    x = torch.randn(1, 3, args.size, args.size)

    for label, ckpt, macro in SEG_MODELS:
        if not ckpt.exists():
            print(f"SKIP  {label}: {ckpt} not found")
            continue
        model, kind = build_seg(ckpt)
        n = count_params(model)
        gflops = flops_of(lambda t: model(t), x) / 1e9
        ms = latency_of(lambda t: model(t), x, repeat=args.repeat, threads=args.threads)
        rows.append({"name": label, "macro": macro, "type": "learned",
                     "kind": kind, "params": n, "gflops": gflops, "ms": ms,
                     "input": f"3x{args.size}x{args.size}"})
        print(f"{label:28s} {n/1e6:7.3f} M  {gflops:7.2f} GFLOPs  {ms:7.1f} ms")

    if M2_LINK.exists():
        net, cin, n_scalar = build_linker(M2_LINK)
        n = count_params(net)
        px = torch.randn(1, cin, 32, 32)
        sc = torch.randn(1, n_scalar)
        gflops = flops_of(lambda a, b: net(a, b), px, sc) / 1e9
        ms = latency_of(lambda a, b: net(a, b), px, sc,
                        repeat=args.repeat * 20, threads=args.threads)
        rows.append({"name": "M2 endpoint linker", "macro": "MtwoLink", "type": "learned",
                     "kind": "patch-cnn", "params": n, "gflops": gflops, "ms": ms,
                     "input": f"1x{cin}x32x32 + {n_scalar} scalars"})
        print(f"{'M2 endpoint linker':28s} {n/1e6:7.3f} M  {gflops:7.2f} GFLOPs  "
              f"{ms:7.3f} ms (per candidate)")

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"basis": f"CPU, {args.threads} threads, input {args.size}px",
                               "torch": torch.__version__, "rows": rows}, indent=2),
                   encoding="utf-8", newline="\n")

    # Macros: one line each so the prose never types a measurement by hand.
    # Latency deliberately stays out of the LaTeX: repeated runs on this machine
    # moved the same model by up to 60% (other processes on a shared laptop), so
    # the figure is not stable enough to print. It is kept in the JSON for the
    # record, and the paper uses FLOPs as the cost proxy instead.
    macro_lines = [
        "% AUTO-GENERATED by tools/measure_efficiency.py -- DO NOT EDIT",
        f"% basis: parameters counted from the checkpoints; FLOPs are one forward",
        f"% pass on a 3x{args.size}x{args.size} input, multiply-add counted as two",
        f"% operations. Measured {datetime.date.today().isoformat()}.",
    ]
    for r in rows:
        m = r["macro"]
        macro_lines.append(f"\\newcommand{{\\Eff{m}Params}}{{{r['params']/1e6:.2f}}}")
        macro_lines.append(f"\\newcommand{{\\Eff{m}Gflops}}{{{r['gflops']:.2f}}}")
    # 不再输出 ParamMin/ParamMax/MsMin/MsMax：链接器是 per-candidate 计时，
    # 与 per-pixel 的骨干网络混在一个区间里会产生错误的比较。
    # How much capacity the orientation head actually adds to the U-Net. This is
    # the number behind the sentence "the connectivity gain is not bought with
    # capacity", so it is computed rather than asserted.
    by_macro = {r["macro"]: r for r in rows}
    if "UNet" in by_macro and "Mone" in by_macro:
        overhead = (by_macro["Mone"]["params"] / by_macro["UNet"]["params"] - 1.0) * 100.0
        macro_lines.append(f"\\newcommand{{\\EffOriOverheadPct}}{{{overhead:.1f}}}")
    (ROOT / "manuscript/tables/efficiency_numbers.tex").write_text(
        "\n".join(macro_lines) + "\n", encoding="utf-8", newline="\n")

    body = []
    for r in rows:
        body.append(f"{r['name']} & {r['type']} & {r['params']/1e6:.2f} & "
                    f"{r['gflops']:.2f} \\\\")
    body.append("size-aware pruning rule & deterministic & 0 & 0 \\\\")
    table = r"""% AUTO-GENERATED by tools/measure_efficiency.py -- DO NOT EDIT
\begin{table}[htbp]
\centering
\caption{Size of each component, counted on the checkpoints that produced the
reported results. FLOPs are one forward pass on a 3$\times$""" + str(args.size) + r"""$\times$""" + str(args.size) + r""" input,
with a multiply--add counted as two operations. Wall-clock latency is not
tabulated: repeated timings on the available laptop moved by more than half for
the same model, so FLOPs are used as the cost proxy instead of a number that
would depend on what else the machine was doing. The linker is scored per
candidate patch rather than per pixel, so its cost scales with the number of
candidate endpoints, not with image area.}
\label{tab:efficiency}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccr}
\toprule
Component & Type & Params (M) & GFLOPs \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (ROOT / "manuscript/tables/table7_efficiency.tex").write_text(
        table, encoding="utf-8", newline="\n")

    print(f"\nwrote {out}")
    print("wrote manuscript/tables/efficiency_numbers.tex")
    print("wrote manuscript/tables/table7_efficiency.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
