# Monte Carlo evaluation of the Random placement (FAST mode).
#
# For each run: embed all images in FAST mode (new random Grid positions),
# attack them, keep only the 33 attack configurations of the paper,
# extract, and store the per-run results. At the end, average PSNR, SSIM and
# VSR over all runs (optionally including an existing run 0).
#
# Run from the Version_22 folder (where rsipw.py, attacker.py, ... live):
#   py mc_random.py --runs 10
#   py mc_random.py --runs 10 --run0-psnr results\per_image_random.csv --run0-attacks results\attacked_random_per_image.csv
#
# Safe to stop and restart: finished runs are skipped.
# Your current watermarked\ and attacked\ folders are moved to
# mc_random\_original_folders\ at the start and moved back at the end.

import os, re, sys, csv, time, glob, shutil, argparse, subprocess, statistics as st

GROUPS = ["1440p", "1080p", "1024p", "720p", "R"]
CROPS = [("crop", f"{d}_{p}") for d in ["BothHorizontal", "BothVertical", "Bottom", "Left", "Right", "Top"] for p in [25, 50, 75]]
OTHERS = [("gaussian_blur", "3"), ("gaussian_noise", "0.001"), ("gaussian_noise", "0.005"), ("gaussian_noise", "0.01"),
          ("histogram_equalization", ""), ("jpeg", "70"), ("jpeg", "80"), ("jpeg", "90"), ("median_filter", "3"),
          ("motion_blur", "3"), ("motion_blur", "5"), ("resize", "90"), ("resize", "110"), ("salt_pepper", "0.001"),
          ("sharpening", "")]
CONFIGS = CROPS + OTHERS
assert len(CONFIGS) == 33

# Same filename patterns as extract_attacked_mvdw.py
PATTERNS = [
    ("jpeg", r"Compressed_q([0-9]+)_"), ("gaussian_noise", r"GN_lvl([0-9.]+)_"), ("salt_pepper", r"SaP_p([0-9.]+)_"),
    ("gaussian_blur", r"GB_k([0-9]+)_"), ("median_filter", r"MF_k([0-9]+)_"), ("motion_blur", r"MB_k([0-9]+)_"),
    ("histogram_equalization", r"HEQ_"), ("gamma", r"Gamma_"), ("sharpening", r"SHARP_"), ("resize", r"RESIZE_([0-9]+)_"),
    ("rotation", r"ROT_(-?[0-9]+)_"), ("translation", r"TRANS_x([0-9]+)_y([0-9]+)_"), ("horizontal_flip", r"HFLIP_"),
    ("mean_filter", r"MEAN_k([0-9]+)_"), ("crop", r"Croped_([A-Za-z]+)_([0-9]+)_"),
]
IMAGE_EXT = {".png", ".jpg", ".jpeg"}


def attack_key(filename):
    for atype, pat in PATTERNS:
        m = re.search(pat, filename)
        if m:
            if atype == "translation":
                return atype, f"x{m.group(1)}_y{m.group(2)}"
            if atype == "crop":
                return atype, f"{m.group(1)}_{m.group(2)}"
            return atype, (m.group(1) if m.groups() else "")
    return None


def run(cmd, log_path, cwd):
    print("  >", " ".join(cmd), flush=True)
    t = time.time()
    with open(log_path, "w", encoding="utf-8", errors="ignore") as log:
        p = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, text=True)
    print(f"    done in {time.time() - t:.0f} s (exit {p.returncode})", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed, see {log_path}")


def remove_tree(path):
    def onerror(func, p, _):
        os.chmod(p, 0o666)
        func(p)
    if os.path.exists(path):
        shutil.rmtree(path, onerror=onerror)


def keep_only_paper_attacks(attacked_root):
    kept = removed = 0
    for root, _, files in os.walk(attacked_root):
        for f in files:
            if os.path.splitext(f)[1].lower() not in IMAGE_EXT:
                continue
            if attack_key(f) in CONFIGS:
                kept += 1
            else:
                os.remove(os.path.join(root, f))
                removed += 1
    print(f"    kept {kept} attacked images of the 33 configurations, removed {removed} others", flush=True)
    return kept


def read_psnr(per_image_csv):
    rows = list(csv.DictReader(open(per_image_csv, newline="", encoding="utf-8")))
    ok = [r for r in rows if r.get("status", "OK") == "OK" and r.get("psnr") not in (None, "", "None")]
    psnr = {r["group"]: [] for r in ok}
    ssim = {r["group"]: [] for r in ok}
    for r in ok:
        psnr[r["group"]].append(float(r["psnr"]))
        ssim[r["group"]].append(float(r["ssim"]))
    failed = len(rows) - len(ok)
    allp = [v for g in psnr for v in psnr[g]]
    alls = [v for g in ssim for v in ssim[g]]
    return {"psnr": st.mean(allp), "ssim": st.mean(alls), "psnr_group": {g: st.mean(v) for g, v in psnr.items()},
            "failed_embeddings": failed}


def read_vsr(attack_csv):
    rows = list(csv.DictReader(open(attack_csv, newline="", encoding="utf-8")))
    per = {}
    for r in rows:
        k = (r["attack_type"], r["attack_level"])
        if k in CONFIGS:
            ok = r["extraction_rate_percent"] not in ("", "None") and float(r["extraction_rate_percent"]) > 0
            per.setdefault(k, []).append(ok)
    missing = [k for k in CONFIGS if k not in per]
    if missing:
        print(f"    WARNING: {len(missing)} attack configurations missing in {attack_csv}", flush=True)
    vsr = {k: 100 * st.mean(per[k]) for k in CONFIGS if k in per}
    return vsr, st.mean(vsr.values())


def label(k):
    return f"{k[0]} {k[1]}".strip()


def one_run(i, args, root, out_root):
    run_dir = os.path.join(out_root, f"run_{i:02d}")
    done_flag = os.path.join(run_dir, "DONE.txt")
    if os.path.exists(done_flag):
        print(f"Run {i}: already done, skipping", flush=True)
        return run_dir
    print(f"\n===== Run {i} of {args.runs} =====", flush=True)
    remove_tree(run_dir)
    os.makedirs(run_dir)
    wm, at = os.path.join(root, "watermarked"), os.path.join(root, "attacked")
    remove_tree(wm), remove_tree(at)
    py = sys.executable

    # 1. Embed (FAST = Random placement, new random positions every run)
    run([py, "batch_rsipw_groups.py", args.dataset, args.code, "FAST", "--output", os.path.join(run_dir, "embed")],
        os.path.join(run_dir, "embed.log"), root)
    # Keep the Grid positions of this run (small text files) for reproducibility
    for f in glob.glob(os.path.join(wm, "**", "GridPositions.txt"), recursive=True):
        dst = os.path.join(run_dir, "grid_positions", os.path.relpath(f, wm))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(f, dst)

    # 2. Attack, then keep only the 33 configurations of the paper
    run([py, "attacker.py"], os.path.join(run_dir, "attack.log"), root)
    keep_only_paper_attacks(at)

    # 3. Extract
    ext_dir = os.path.join(run_dir, "extraction")
    run([py, "extract_attacked_mvdw.py", args.code, "--output", ext_dir], os.path.join(run_dir, "extract.log"), root)

    # 4. Clean up the large image folders (unless asked to keep them)
    if args.keep_images:
        shutil.move(wm, os.path.join(run_dir, "watermarked"))
    remove_tree(wm), remove_tree(at)
    open(done_flag, "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    return run_dir


def latest(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    return files[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--code", default="4327")
    ap.add_argument("--dataset", default="medical_dataset")
    ap.add_argument("--output", default="mc_random")
    ap.add_argument("--run0-psnr", help="per_image_results.csv of an existing Random run (attack-free)")
    ap.add_argument("--run0-attacks", help="attacked_extraction_results_*.csv of the same existing Random run")
    ap.add_argument("--keep-images", action="store_true", help="keep each run's watermarked images (about 150 MB per run)")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    out_root = os.path.join(root, args.output)
    os.makedirs(out_root, exist_ok=True)

    # Move the current watermarked\ and attacked\ folders aside, restore them at the end
    backup = os.path.join(out_root, "_original_folders")
    os.makedirs(backup, exist_ok=True)
    for name in ["watermarked", "attacked"]:
        src, dst = os.path.join(root, name), os.path.join(backup, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"Moved your {name}\\ folder to {dst}", flush=True)

    start = time.time()
    try:
        for i in range(1, args.runs + 1):
            one_run(i, args, root, out_root)
            print(f"Elapsed so far: {(time.time() - start) / 60:.1f} min", flush=True)
    finally:
        for name in ["watermarked", "attacked"]:
            src, dst = os.path.join(backup, name), os.path.join(root, name)
            if os.path.exists(src):
                remove_tree(dst)
                shutil.move(src, dst)
                print(f"Restored your {name}\\ folder", flush=True)

    # ---- Collect results ----
    runs = []
    if args.run0_psnr and args.run0_attacks:
        runs.append(("run_00 (existing)", args.run0_psnr, args.run0_attacks))
    for i in range(1, args.runs + 1):
        d = os.path.join(out_root, f"run_{i:02d}")
        runs.append((f"run_{i:02d}", os.path.join(d, "embed", "per_image_results.csv"),
                     latest(os.path.join(d, "extraction", "attacked_extraction_results_*.csv"))))

    per_run = []
    for name, pcsv, acsv in runs:
        q = read_psnr(pcsv)
        vsr, avg = read_vsr(acsv)
        per_run.append((name, q, vsr, avg))
        print(f"{name}: PSNR {q['psnr']:.2f}  SSIM {q['ssim']:.4f}  VSR(33) {avg:.2f}  failed embeddings {q['failed_embeddings']}")

    with open(os.path.join(out_root, "summary_per_run.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "psnr", "ssim", "failed_embeddings", "vsr33_avg"] + [f"psnr_{g}" for g in GROUPS] + [label(k) for k in CONFIGS])
        for name, q, vsr, avg in per_run:
            w.writerow([name, f"{q['psnr']:.4f}", f"{q['ssim']:.5f}", q["failed_embeddings"], f"{avg:.2f}"]
                       + [f"{q['psnr_group'].get(g, float('nan')):.4f}" for g in GROUPS]
                       + [f"{vsr.get(k, float('nan')):.1f}" for k in CONFIGS])

    def ms(vals):
        return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)

    with open(os.path.join(out_root, "summary_final.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std", "min", "max", "runs"])
        rows = [("PSNR", [r[1]["psnr"] for r in per_run]), ("SSIM", [r[1]["ssim"] for r in per_run])]
        rows += [(f"PSNR {g}", [r[1]["psnr_group"][g] for r in per_run if g in r[1]["psnr_group"]]) for g in GROUPS]
        rows += [("VSR average (33 attacks)", [r[3] for r in per_run])]
        rows += [(f"VSR {label(k)}", [r[2][k] for r in per_run if k in r[2]]) for k in CONFIGS]
        print("\n===== Final averages over", len(per_run), "runs =====")
        for metric, vals in rows:
            m, s = ms(vals)
            w.writerow([metric, f"{m:.4f}", f"{s:.4f}", f"{min(vals):.4f}", f"{max(vals):.4f}", len(vals)])
            print(f"{metric:32s} {m:8.2f} ± {s:.2f}   (min {min(vals):.2f}, max {max(vals):.2f})")
    print(f"\nSaved: {os.path.join(out_root, 'summary_final.csv')} and summary_per_run.csv")
    print(f"Total time: {(time.time() - start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
