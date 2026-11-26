import os
import re
import csv
import sys
import argparse
import subprocess
from statistics import mean, stdev

# Runs validator.py on every watermarked image (attack-free) and records the extraction time.
# Usage:
#   py extract_times.py 4327
#   py extract_times.py 4327 --watermarked watermarked --output extraction_times

GROUPS = ["1440p", "1080p", "1024p", "720p", "R"]


def find_watermarked_images(watermarked_root):
    images = []
    for group in GROUPS:
        group_dir = os.path.join(watermarked_root, group)
        if not os.path.isdir(group_dir):
            print(f"[SKIP] Missing group: {group_dir}")
            continue
        for folder in sorted(os.listdir(group_dir)):
            image_path = os.path.join(group_dir, folder, folder + ".png")
            if os.path.isfile(image_path):
                images.append((group, image_path))
    return images


def run_validator(validator_path, image_path, code):
    validator_abs = os.path.abspath(validator_path)
    completed = subprocess.run(
        [sys.executable, validator_abs, os.path.abspath(image_path), code],
        cwd=os.path.dirname(validator_abs),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    output = completed.stdout + "\n" + completed.stderr
    seconds = re.search(r"Elapsed time\s*=\s*([0-9.]+)\s*seconds", output)
    rate = re.findall(r"^\s*([0-9.]+)%\s*$", output, re.MULTILINE)
    return (float(seconds.group(1)) if seconds else None), (float(rate[-1]) if rate else None), output


def summary(values):
    if len(values) == 0:
        return None, None
    return mean(values), (stdev(values) if len(values) > 1 else 0.0)


def main():
    parser = argparse.ArgumentParser(description="Measure the extraction time of every watermarked image.")
    parser.add_argument("code", help="Embedded code, for example: 4327")
    parser.add_argument("--validator", default="validator.py")
    parser.add_argument("--watermarked", default="watermarked")
    parser.add_argument("--output", default="extraction_times")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    rows = []
    for group, image_path in find_watermarked_images(args.watermarked):
        seconds, rate, output = run_validator(args.validator, image_path, args.code)
        print(f"[{group}] {os.path.basename(image_path)} : {seconds} s, extraction {rate}%")
        rows.append({"group": group, "image": os.path.basename(image_path), "extraction_secs": seconds, "extraction_rate": rate})
        with open(os.path.join(args.output, os.path.splitext(os.path.basename(image_path))[0] + ".log"), "w", encoding="utf-8", errors="ignore") as f:
            f.write(output)

    with open(os.path.join(args.output, "per_image_extraction_times.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "image", "extraction_secs", "extraction_rate"])
        writer.writeheader()
        writer.writerows(rows)

    print("\nGroup        T_Ex mean (s)   std (s)   images")
    summary_rows = []
    for group in GROUPS + ["ALL"]:
        values = [r["extraction_secs"] for r in rows if r["extraction_secs"] is not None and (group == "ALL" or r["group"] == group)]
        m, s = summary(values)
        if m is None:
            continue
        print(f"{group:<12} {m:>13.2f}   {s:>7.2f}   {len(values)}")
        summary_rows.append({"group": group, "mean_secs": round(m, 2), "std_secs": round(s, 2), "images": len(values)})

    with open(os.path.join(args.output, "group_extraction_times.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "mean_secs", "std_secs", "images"])
        writer.writeheader()
        writer.writerows(summary_rows)


if __name__ == "__main__":
    main()
