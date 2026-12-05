# Mean 3x3 and Salt & Pepper 0.002 on the Random placement, reusing the 15 Monte Carlo runs.
#
# The Monte Carlo runs (mc_random.py) kept only the Grid positions of each run,
# not the watermarked images. This script rebuilds every run's watermarked
# images from those saved positions (same C optimisation, so the images are
# identical to the original run), applies only Mean 3x3 and Salt & Pepper 0.002,
# extracts WITH resynchronization (MVDW_RESYNC=1), and saves the results in
# mc_random\run_XX\extraction_extra\.
#
# Run from the Version_22 folder:
#   py replay_random_extra.py            (all 15 runs)
#   py replay_random_extra.py --runs 1   (only run 1, as a quick check)
#
# Safe to stop and restart: finished runs are skipped.

import os, re, sys, csv, glob, time, shutil, argparse, subprocess, statistics as st

os.environ["MVDW_WORKERS"] = "1"   # Blocks in order, so the saved positions are used in order

import importlib.util
import numpy as np

# Load rsipw.py the same way "py rsipw.py ..." does (as its own main module),
# so its circular import with optimizer.py resolves exactly as in a normal run.
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
_spec = importlib.util.spec_from_file_location("rsipw_main", os.path.join(ROOT, "rsipw.py"))
rsipw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rsipw)
from metrics import PSNR

GROUPS = ["1440p", "1080p", "1024p", "720p", "R"]
CONFIGS = [("mean_filter", "3"), ("salt_pepper", "0.002")]


def remove_tree(path):
    def onerror(func, p, _):
        os.chmod(p, 0o666)
        func(p)
    if os.path.exists(path):
        shutil.rmtree(path, onerror=onerror)


def read_positions(path):
    return [[int(v) for v in line.strip().split(",")] for line in open(path) if line.strip()]


def read_reference_psnr(run_dir):
    path = os.path.join(run_dir, "embed", "per_image_results.csv")
    ref = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
            name = os.path.splitext(os.path.basename((r.get("image") or r.get("image_name", "")).replace("\\", "/")))[0]
            if r.get("psnr") not in (None, "", "None"):
                ref[name] = float(r["psnr"])
    return ref


def dataset_images(dataset):
    images = []
    for g in GROUPS:
        folder = os.path.join(dataset, g)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if os.path.splitext(f)[1].lower() in {".png", ".jpg", ".jpeg"}:
                images.append((g, os.path.join(folder, f)))
    return images


def embed_with_positions(image_path, code, positions):
    queue = list(positions)

    def saved_position(blockParams, gridSize):
        if not queue:
            raise RuntimeError("More positions requested than saved (a saved position did not extract)")
        return queue.pop(0)

    rsipw.calculateRandomGridPosition = saved_position
    name, ext = os.path.splitext(os.path.basename(image_path))
    result = rsipw.embed(code, "FAST", image_path, name, ext)
    if queue:
        raise RuntimeError("Not all saved positions were used")
    original = np.array(rsipw.openImage(image_path))
    return PSNR(original, np.array(result.watermarkedImage))


def run(cmd, log_path):
    print("  >", " ".join(cmd), flush=True)
    with open(log_path, "w", encoding="utf-8", errors="ignore") as log:
        p = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed, see {log_path}")


def read_vsr(csv_path):
    per = {}
    for r in csv.DictReader(open(csv_path, newline="", encoding="utf-8")):
        k = (r["attack_type"], r["attack_level"])
        if k in CONFIGS:
            ok = r["extraction_rate_percent"] not in ("", "None") and float(r["extraction_rate_percent"]) > 0
            crr = float(r["crr_percent"]) if r.get("crr_percent") not in (None, "", "None") else 0.0
            per.setdefault(k, []).append((ok, crr))
    return {k: (100 * st.mean(o for o, _ in v), st.mean(c for _, c in v)) for k, v in per.items()}


def one_run(i, args):
    run_dir = os.path.join(ROOT, args.mc, f"run_{i:02d}")
    done = os.path.join(run_dir, "EXTRA_DONE.txt")
    if os.path.exists(done):
        print(f"Run {i}: already done, skipping", flush=True)
        return
    print(f"\n===== Run {i} =====", flush=True)
    wm, at = os.path.join(ROOT, "watermarked"), os.path.join(ROOT, "attacked_extra_random")
    remove_tree(wm), remove_tree(at)
    ref = read_reference_psnr(run_dir)
    worst = 0.0
    for g, path in dataset_images(args.dataset):
        stem = os.path.splitext(os.path.basename(path))[0]
        pos_file = os.path.join(run_dir, "grid_positions", g, "watermarked_" + stem, "GridPositions.txt")
        with open(os.devnull, "w") as devnull, rsipw.contextlib.redirect_stdout(devnull):
            psnr = embed_with_positions(path, args.code, read_positions(pos_file))
        diff = abs(psnr - ref[stem]) if stem in ref else float("nan")
        worst = max(worst, diff) if diff == diff else worst
        print(f"  {g:6s} {stem:16s} PSNR {psnr:.4f}  original run {ref.get(stem, float('nan')):.4f}", flush=True)
    print(f"  Largest PSNR difference to the original run: {worst:.5f} dB", flush=True)
    open(os.path.join(run_dir, "extra_psnr_check.txt"), "w").write(f"max PSNR difference to original run: {worst:.6f} dB\n")
    py = sys.executable
    run([py, "attacker.py", "--watermarked", "watermarked", "--attacked", "attacked_extra_random", "--only-extra"],
        os.path.join(run_dir, "attack_extra.log"))
    os.environ["MVDW_RESYNC"] = "1"   # same extraction as the Floating results (resync on)
    ext_dir = os.path.join(run_dir, "extraction_extra")
    remove_tree(ext_dir)
    run([py, "extract_attacked_mvdw.py", args.code, "--attacked", "attacked_extra_random", "--output", ext_dir],
        os.path.join(run_dir, "extract_extra.log"))
    remove_tree(wm), remove_tree(at)
    open(done, "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--code", default="4327")
    ap.add_argument("--dataset", default="medical_dataset")
    ap.add_argument("--mc", default="mc_random")
    args = ap.parse_args()
    if os.path.exists(os.path.join(ROOT, "watermarked")):
        sys.exit("A watermarked\\ folder already exists here. Rename it first, this script uses watermarked\\ as a temporary folder.")
    start = time.time()
    for i in range(1, args.runs + 1):
        one_run(i, args)
        print(f"Elapsed so far: {(time.time() - start) / 60:.1f} min", flush=True)

    rows = []
    for i in range(1, args.runs + 1):
        csvs = sorted(glob.glob(os.path.join(ROOT, args.mc, f"run_{i:02d}", "extraction_extra", "attacked_extraction_results_*.csv")))
        if csvs:
            rows.append((f"run_{i:02d}", read_vsr(csvs[-1])))
    out = os.path.join(ROOT, args.mc, "summary_extra.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run"] + [f"VSR {a} {l}" for a, l in CONFIGS] + [f"CRR {a} {l}" for a, l in CONFIGS])
        for name, r in rows:
            w.writerow([name] + [f"{r[k][0]:.1f}" for k in CONFIGS] + [f"{r[k][1]:.2f}" for k in CONFIGS])
        for label, fn in [("mean", st.mean), ("std", lambda v: st.stdev(v) if len(v) > 1 else 0.0)]:
            w.writerow([label] + [f"{fn([r[k][0] for _, r in rows]):.2f}" for k in CONFIGS]
                       + [f"{fn([r[k][1] for _, r in rows]):.2f}" for k in CONFIGS])
    print(f"\nRuns summarised: {len(rows)}")
    for k in CONFIGS:
        v = [r[k][0] for _, r in rows]
        print(f"  {k[0]:10s} {k[1]}  VSR {st.mean(v):6.2f} ± {(st.stdev(v) if len(v) > 1 else 0):.2f}")
    print(f"Saved: {out}")
    print(f"Total time: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
