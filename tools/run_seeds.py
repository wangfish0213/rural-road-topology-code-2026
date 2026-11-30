# -*- coding: utf-8 -*-
"""Run the main chain under several random seeds and record every stage.

Why this exists: the manuscript reports the M2 correction as adding 0.0042 APLS
and reduces the component-count ratio by 74.9%, but each configuration is a
single training run. Reviewers of a methods paper are entitled to ask whether a
delta of that size survives a different seed, and the limitation section already
admits it does not know. Three seeds turn that admission into a measured
standard deviation.

Seed 0 is already published as the runs in `runs/e1_unet`, `runs/e1_deeplab_mv3`
and `runs/m1_ori_e1b`; this script therefore starts at seed 1 and writes to
`runs/seeds/<config>_s<seed>/`, leaving the reported runs untouched.

Every stage is skipped when its output already exists, so the script can be
stopped and restarted without losing work. Status is written after each stage.

Usage:
    # print the exact commands without running anything
    python tools/run_seeds.py --dry-run
    # prove the plumbing with a tiny run on CPU (minutes, not hours)
    python tools/run_seeds.py --configs unet --seeds 9 --smoke
    # the real thing, one config at a time, overnight
    python tools/run_seeds.py --configs unet deeplab m1 --seeds 1 2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "train"
OUT_ROOT = ROOT / "runs" / "seeds"
STATUS = OUT_ROOT / "status.json"
DRY = False  # 由 --dry-run 置位；见 save_status

# The training scripts need torch; the interpreter running this file may not have it.
_VENV = ROOT / "venv" / "Scripts" / "python.exe"
PY = str(_VENV) if _VENV.exists() else sys.executable

MANIFEST_TRAIN = ROOT / "manifests" / "whu_road_1m_train.csv"
MANIFEST_VAL = ROOT / "manifests" / "whu_road_1m_val.csv"
MANIFEST_TEST = ROOT / "manifests" / "whu_rroad_test.csv"
GT_DIR = ROOT / "datasets" / "WHU-RRoad" / "test"
IMAGE_DIR = GT_DIR  # 影像与掩膜同目录
M2 = TRAIN / "m2_correction.py"

CONFIGS = {
    "unet": ["train_unet.py"],
    "cldice": ["train_unet.py", "--loss", "cldice", "--cld-weight", "0.5"],
    "deeplab": ["train_tv.py", "--arch", "deeplabv3_mobilenet_v3_large"],
    "lraspp": ["train_tv.py", "--arch", "lraspp_mobilenet_v3_large"],
    "m1": ["train_ori.py", "--ori-weight", "0.5", "--workers", "2"],
}


def load_status() -> dict:
    if STATUS.is_file():
        return json.loads(STATUS.read_text(encoding="utf-8"))
    return {}


def save_status(st: dict) -> None:
    if DRY:
        # --dry-run 只打印命令，绝不能落盘：否则下一次真跑会看到「已完成」而整段跳过。
        return
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(st, indent=2, sort_keys=True), encoding="utf-8", newline="\n")


def run(cmd: list[str], cwd: Path, dry: bool, log: Path | None = None) -> int:
    shown = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"  $ {shown}")
    if dry:
        return 0
    t0 = time.time()
    if log is not None:
        # 流式写日志：训练动辄数小时，捕获到内存里会让整个过程不可观察，
        # 也无法在中断后从日志判断卡在哪一轮。
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8", newline="\n") as f:
            r = subprocess.run(cmd, cwd=str(cwd), stdout=f,
                               stderr=subprocess.STDOUT, text=True, errors="replace")
    else:
        r = subprocess.run(cmd, cwd=str(cwd), capture_output=True,
                           text=True, errors="replace")
    if r.returncode != 0:
        print(f"    FAILED rc={r.returncode}; see {log}")
    else:
        print(f"    ok in {time.time() - t0:.0f}s")
    return r.returncode


def run_m2(out: Path, tag: str, seed: int, args, dry: bool) -> dict:
    """在某个种子的 M1 输出上跑一遍 M2 纠错链（build → train → apply → eval）。

    阈值不做跨种子搬运：每个种子在自己的验证子集上重新标定（在 train 阶段完成），
    apply 用它自己 ``train_log.json`` 里的 thr。否则测到的是「固定阈值套到不同
    种子上」的方差，而不是整条流程的方差，那正是局限(ii)要回答的问题。
    """
    rec: dict[str, str] = {}
    data = OUT_ROOT / f"m2_data_{tag}"
    model_dir = OUT_ROOT / f"m2_model_{tag}"
    pred = out / "pred"
    m2pred = out / "pred_m2"

    if not (data / "build_stats.json").is_file():
        cmd = [PY, "-u", str(M2), "build", "--pred", str(pred), "--gt", str(GT_DIR),
               "--image-dir", str(IMAGE_DIR), "--out", str(data), "--limit", "600"]
        if run(cmd, ROOT, dry, out / "m2_build.log"):
            rec["m2_build"] = "failed"
            return rec
    rec["m2_build"] = "done"

    if not (model_dir / "train_log.json").is_file():
        cmd = [PY, "-u", str(M2), "train", "--data", str(data), "--out", str(model_dir),
               "--epochs", "40", "--seed", str(seed)]
        if run(cmd, ROOT, dry, out / "m2_train.log"):
            rec["m2_train"] = "failed"
            return rec
    rec["m2_train"] = "done"

    thr_link = thr_del = None
    log_json = model_dir / "train_log.json"
    if log_json.is_file():
        tasks = json.loads(log_json.read_text(encoding="utf-8")).get("tasks", {})
        thr_link = tasks.get("link", {}).get("val", {}).get("thr")
        thr_del = tasks.get("delete", {}).get("val", {}).get("thr")

    if not any(m2pred.glob("*.png")):
        cmd = [PY, "-u", str(M2), "apply", "--model", str(model_dir),
               "--pred", str(pred), "--image-dir", str(IMAGE_DIR),
               "--out", str(m2pred), "--out-dir-stats", str(model_dir / "apply_stats"),
               "--limit", str(args.limit_eval)]
        if thr_link is not None:
            cmd += ["--thr-link", f"{thr_link:.6f}"]
        if thr_del is not None:
            cmd += ["--thr-del", f"{thr_del:.6f}"]
        if run(cmd, ROOT, dry, out / "m2_apply.log"):
            rec["m2_apply"] = "failed"
            return rec
    rec["m2_apply"] = "done"

    if not (out / "eval_m2" / "summary.csv").is_file():
        cmd = [PY, "-u", str(ROOT / "eval" / "eval_dir.py"),
               "--gt", str(GT_DIR), "--pred", str(m2pred),
               "--gt-suffix", "_mask.png", "--out", str(out / "eval_m2"),
               "--gsd", "0.3", "--workers", str(args.workers),
               "--limit", str(args.limit_eval)]
        if run(cmd, ROOT, dry, out / "eval_m2.log"):
            rec["eval_m2"] = "failed"
            return rec
    rec["eval_m2"] = "done"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["unet", "deeplab", "m1"],
                    choices=sorted(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--limit-train", type=int, default=5435)
    ap.add_argument("--limit-eval", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6,
                    help="评测线程数；已发表的各臂用的是 6")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--m2", action="store_true",
                    help="在 m1 配置后串上 M2 纠错链（每个种子独立标定阈值）")
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch, 8 tiles, 64px crops, CPU: validates the chain only")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    global DRY
    DRY = args.dry_run

    if args.smoke:
        args.epochs, args.limit_train, args.limit_eval = 1, 8, 4
        args.device = "cpu"

    for p in (MANIFEST_TRAIN, MANIFEST_VAL, MANIFEST_TEST, GT_DIR):
        if not p.exists():
            raise SystemExit(f"missing input: {p}")

    st = load_status()
    failures = 0
    for cfg in args.configs:
        for seed in args.seeds:
            tag = f"{cfg}_s{seed}"
            out = OUT_ROOT / tag
            print(f"\n=== {tag} ===")
            rec = st.setdefault(tag, {})
            rec["seed"] = seed
            rec["config"] = cfg

            # 1. train
            best = out / "best.pt"
            if best.exists() and not args.smoke:
                print("  train: skipped (best.pt exists)")
            else:
                cmd = [PY, "-u", *CONFIGS[cfg],
                       "--manifest", str(MANIFEST_TRAIN),
                       "--val-manifest", str(MANIFEST_VAL),
                       "--epochs", str(args.epochs),
                       "--limit-train", str(args.limit_train),
                       "--batch", "4", "--crop", "64" if args.smoke else "256",
                       "--device", args.device, "--seed", str(seed),
                       "--out", str(out)]
                if args.smoke:
                    cmd += ["--max-iters", "2"]
                rc = run(cmd, TRAIN, args.dry_run, out / "train.log")
                if rc:
                    failures += 1
                    rec["train"] = "failed"
                    save_status(st)
                    continue
                rec["train"] = "done"

            # 2. predict on the target test split
            pred = out / "pred"
            if not any(pred.glob("*.png")):
                cmd = [PY, "-u", "predict.py",
                       "--ckpt", str(best), "--manifest", str(MANIFEST_TEST),
                       "--out", str(pred), "--limit", str(args.limit_eval),
                       "--batch", "4", "--device", args.device]
                rc = run(cmd, TRAIN, args.dry_run, out / "predict.log")
                if rc:
                    failures += 1
                    rec["predict"] = "failed"
                    save_status(st)
                    continue
            rec["predict"] = "done"

            # 3. evaluate
            if not (out / "eval" / "summary.csv").is_file():
                cmd = [PY, "-u", str(ROOT / "eval" / "eval_dir.py"),
                       "--gt", str(GT_DIR), "--pred", str(pred),
                       "--gt-suffix", "_mask.png", "--out", str(out / "eval"),
                       "--gsd", "0.3", "--workers", str(args.workers), "--limit", str(args.limit_eval)]
                rc = run(cmd, ROOT, args.dry_run, out / "eval.log")
                if rc:
                    failures += 1
                    rec["eval"] = "failed"
                    save_status(st)
                    continue
            rec["eval"] = "done"
            if args.m2:
                if cfg != "m1":
                    raise SystemExit("--m2 只能与 m1 配置搭配：纠错链是接在 M1 的图上的")
                rec.update(run_m2(out, tag, seed, args, args.dry_run))
                if any(v == "failed" for v in rec.values()):
                    failures += 1
                    if not args.dry_run:
                        save_status(st)
                    continue
            if not args.dry_run:
                save_status(st)
            print(f"  {tag}: complete")

    print(f"\nstatus -> {STATUS}")
    if failures:
        print(f"{failures} stage(s) failed; re-run the same command to resume")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
