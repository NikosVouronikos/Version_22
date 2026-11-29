# Difference maps between original and watermarked images.
#
# Each figure shows three panels: original | watermarked | difference map,
# with the PSNR under the watermarked image and the share of modified pixels
# under the difference map. Only numpy and Pillow are needed.
#
# Three modes (run from the Version_22 folder):
#
#   1) One image
#      py difference_map.py image medical_dataset\720p\image_720_4.png watermarked_4327\720p\watermarked_image_720_4\watermarked_image_720_4.png
#
#   2) All images of the dataset (one folder per image)
#      py difference_map.py all medical_dataset watermarked_4327
#
#   3) One figure with one image per resolution group (one row per group)
#      py difference_map.py groups medical_dataset watermarked_4327
#      py difference_map.py groups medical_dataset watermarked_4327 --pick 720p=4,1024p=3,1080p=1,1440p=2,R=1
#      Without --pick, each group uses the image whose modified pixels lie least on
#      the dark background (so the Grids sit on tissue); the choice is printed.
#
# Output (in --outdir, default difference_maps):
#   modes 1, 2: <watermarked image name>\figure_grey.png, figure_heat.png, diff_grey.png, diff_heat.png
#   mode 3:     groups_figure_grey.png, groups_figure_heat.png
#
# Grey = size of the change as brightness (black = unchanged, white = strongest change).
# Heat = the same values in colour (dark red = small, yellow/white = strongest change).
# --gain  amplification of |watermarked - original|; the default 0 scales the strongest
#         change of each image to full intensity (a large gain saturates everything to white)

import argparse
import os
from math import log10, sqrt

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------- basic computations ----------

def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def psnr(original, watermarked):
    # Same definition as metrics.PSNR (MSE over all pixels and colour channels).
    mse = np.mean((original.astype(np.float64) - watermarked.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0
    return 20 * log10(255.0 / sqrt(mse))


def heat_colormap(values):
    # values in [0, 1] -> RGB uint8, black -> red -> yellow -> white
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(3.0 * v, 0, 1)
    g = np.clip(3.0 * v - 1.0, 0, 1)
    b = np.clip(3.0 * v - 2.0, 0, 1)
    return (np.stack([r, g, b], axis = -1) * 255).astype(np.uint8)


def difference_image(original, watermarked, gain, heat):
    diff = np.abs(original.astype(np.int16) - watermarked.astype(np.int16)).max(axis = 2)   # strongest channel per pixel
    modified = np.count_nonzero(diff) / diff.size * 100
    if gain <= 0:
        gain = 255.0 / max(int(diff.max()), 1)
    scaled = np.clip(diff.astype(np.float64) * gain, 0, 255)
    if heat:
        img = heat_colormap(scaled / 255.0)
    else:
        img = np.repeat(scaled.astype(np.uint8)[:, :, None], 3, axis = 2)
    return img, modified, int(diff.max()), gain


def dark_share(original, watermarked, threshold = 30):
    # Share of the modified pixels that lie on dark background (all channels < threshold).
    diff = np.abs(original.astype(np.int16) - watermarked.astype(np.int16)).max(axis = 2) > 0
    dark = original.max(axis = 2) < threshold
    return (diff & dark).sum() / max(diff.sum(), 1)


# ---------- drawing ----------

def get_font(size):
    for name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def resize_width(array, width, keepPeaks = False):
    if keepPeaks and array.shape[1] > width:
        # max-pooling before shrinking, so the small modified Cells stay visible
        f = int(np.ceil(array.shape[1] / width))
        h, w = (array.shape[0] // f) * f, (array.shape[1] // f) * f
        array = array[:h, :w].reshape(h // f, f, w // f, f, 3).max(axis = (1, 3))
        im = Image.fromarray(array)
        return im.resize((width, int(im.height * width / im.width)), Image.NEAREST)
    im = Image.fromarray(array)
    return im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)


def compose_rows(rows, panelWidth = 700, rowLabels = None):
    # rows: list of (panels, labels); every row has 3 panels with a caption under each.
    gap, labelHeight = 20, 50
    font = get_font(26)
    leftWidth = 200 if rowLabels else 0
    rendered = []
    for panels, labels in rows:
        ims = [resize_width(p, panelWidth, keepPeaks = (i == len(panels) - 1)) for i, p in enumerate(panels)]
        rendered.append((ims, labels, max(im.height for im in ims)))
    width = leftWidth + len(rows[0][0]) * panelWidth + (len(rows[0][0]) + 1) * gap
    height = gap + sum(h + labelHeight + gap for _, _, h in rendered)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    y = gap
    for r, (ims, labels, h) in enumerate(rendered):
        if rowLabels:
            draw.text((gap, y + h / 2 - 15), rowLabels[r], fill = "black", font = get_font(30))
        for i, (im, label) in enumerate(zip(ims, labels)):
            x = leftWidth + gap + i * (panelWidth + gap)
            canvas.paste(im, (x, y + (h - im.height) // 2))
            tw = draw.textlength(label, font = font)
            draw.text((x + (panelWidth - tw) / 2, y + h + 10), label, fill = "black", font = font)
        y += h + labelHeight + gap
    return canvas


def panels_for(original, watermarked, gain, heat):
    value = psnr(original, watermarked)
    diff, modified, maxDiff, used = difference_image(original, watermarked, gain, heat)
    diffLabel = ("Difference x%.1f" % used) if gain > 0 else "Difference, scaled to max"
    labels = ["Original", "Watermarked (PSNR = %.2f dB)" % value, diffLabel + " (%.2f%% modified)" % modified]
    return [original, watermarked, diff], labels, diff, value, modified, maxDiff


# ---------- modes ----------

def watermarked_path_for(watermarkedRoot, group, originalFile):
    name = "watermarked_" + os.path.splitext(originalFile)[0]
    return os.path.join(watermarkedRoot, group, name, name + ".png")


def dataset_pairs(datasetRoot, watermarkedRoot):
    # {group: [(original path, watermarked path), ...]}
    pairs = {}
    order = {"1440p": 0, "1080p": 1, "1024p": 2, "720p": 3, "R": 4}   # same order as the paper tables
    for group in sorted(os.listdir(datasetRoot), key = lambda g: (order.get(g, 99), g)):
        groupDir = os.path.join(datasetRoot, group)
        if not os.path.isdir(groupDir):
            continue
        for fileName in sorted(os.listdir(groupDir)):
            if not fileName.lower().endswith(".png"):
                continue
            wPath = watermarked_path_for(watermarkedRoot, group, fileName)
            if os.path.exists(wPath):
                pairs.setdefault(group, []).append((os.path.join(groupDir, fileName), wPath))
            else:
                print("Missing watermarked image: " + wPath)
    return pairs


def make_single(originalPath, watermarkedPath, gain, outRoot):
    original = load_rgb(originalPath)
    watermarked = load_rgb(watermarkedPath)
    if original.shape != watermarked.shape:
        print("Skipped (different sizes): " + watermarkedPath)
        return
    name = os.path.splitext(os.path.basename(watermarkedPath))[0]
    outDir = os.path.join(outRoot, name)
    os.makedirs(outDir, exist_ok = True)
    for heat, tag in [(False, "grey"), (True, "heat")]:
        panels, labels, diff, value, modified, maxDiff = panels_for(original, watermarked, gain, heat)
        compose_rows([(panels, labels)]).save(os.path.join(outDir, "figure_" + tag + ".png"))
        Image.fromarray(diff).save(os.path.join(outDir, "diff_" + tag + ".png"))
    print("%-32s PSNR = %.2f dB, modified pixels = %.2f %%, max difference = %d -> %s" % (name, value, modified, maxDiff, outDir))


def parse_pick(text):
    pick = {}
    if text:
        for item in text.split(","):
            group, number = item.split("=")
            pick[group.strip()] = number.strip()
    return pick


def make_groups(datasetRoot, watermarkedRoot, gain, outRoot, pickText):
    pick = parse_pick(pickText)
    pairs = dataset_pairs(datasetRoot, watermarkedRoot)
    chosen = []
    for group, items in pairs.items():
        if group in pick:
            match = [p for p in items if os.path.splitext(os.path.basename(p[0]))[0].endswith("_" + pick[group])]
            if not match:
                raise SystemExit("No image number " + pick[group] + " in group " + group)
            choice = match[0]
        else:
            choice = min(items, key = lambda p: dark_share(load_rgb(p[0]), load_rgb(p[1])))
        chosen.append((group, choice))
        print("%-6s -> %s" % (group, os.path.basename(choice[1])))

    os.makedirs(outRoot, exist_ok = True)
    for heat, tag in [(False, "grey"), (True, "heat")]:
        rows, rowLabels = [], []
        for group, (oPath, wPath) in chosen:
            panels, labels, _, _, _, _ = panels_for(load_rgb(oPath), load_rgb(wPath), gain, heat)
            rows.append((panels, labels))
            rowLabels.append("Randomized" if group == "R" else group)
        outPath = os.path.join(outRoot, "groups_figure_" + tag + ".png")
        compose_rows(rows, rowLabels = rowLabels).save(outPath)
        print("Saved " + outPath)


def main():
    parser = argparse.ArgumentParser(description = "Difference maps: original | watermarked | difference.")
    parser.add_argument("--gain", type = float, default = 0.0, help = "amplification; 0 (default) scales the strongest change to full intensity")
    parser.add_argument("--outdir", default = "difference_maps")
    sub = parser.add_subparsers(dest = "mode", required = True)

    p1 = sub.add_parser("image", help = "one original/watermarked pair")
    p1.add_argument("original")
    p1.add_argument("watermarked")

    p2 = sub.add_parser("all", help = "every image of the dataset")
    p2.add_argument("dataset")
    p2.add_argument("watermarked_root")

    p3 = sub.add_parser("groups", help = "one figure with one image per resolution group")
    p3.add_argument("dataset")
    p3.add_argument("watermarked_root")
    p3.add_argument("--pick", default = "", help = "image number per group, e.g. 720p=4,1024p=3,R=1")

    args = parser.parse_args()
    if args.mode == "image":
        make_single(args.original, args.watermarked, args.gain, args.outdir)
    elif args.mode == "all":
        for items in dataset_pairs(args.dataset, args.watermarked_root).values():
            for oPath, wPath in items:
                make_single(oPath, wPath, args.gain, args.outdir)
    else:
        make_groups(args.dataset, args.watermarked_root, args.gain, args.outdir, args.pick)


if __name__ == "__main__":
    main()
