# Security tests for the Security Aspects subsection (false acceptance and reading without the key).
#
# No attack is applied in any test. Every test only READS the SiP of a Grid, exactly as the extraction does:
# in each colour channel, the Cell with the highest Red average of every row (fast reader of resync.py,
# which gives the same SiPs as extract_sip.py). A reading is "accepted" for a code if it passes the same
# check as validator.py: it equals the SiP of the code, directly or after recsip.
#
# Candidate positions = the floating points of the FULL embedding, i.e. a lattice with step g/2 inside each
# Block (same rule as optimizer.enumerate_grid_positions). Example: 720p Block 426 x 360, g = 135, step 67 -> 20.
#
# Tests (all 6 Blocks, all 3 colour channels):
#   T1 Correct key, correct code : watermarked images, stored GridPositions (K_p), code W        -> expected: accepted
#   T2 Wrong key                 : watermarked images, every OTHER candidate position, code W    -> expected: 0
#   T3 Wrong code                : watermarked images, stored positions, every other code with
#                                  the same bit length as W (4096-8191 for W = 4327)              -> expected: 0
#   T4 Unwatermarked images      : original images, every candidate position, W and every code
#                                  with the same bit length                                       -> expected: 0
#   T5 Image with another code   : images watermarked with another code (e.g. 501896), every
#                                  candidate position, code W                                     -> expected: 0
#   T6 No key, no code           : watermarked images, every candidate position, WITHOUT K_p and W:
#                                  which readings form a valid SiP (each of 1..P once, and if
#                                  position i holds j then position j holds i), and what they decode to
#
# Output (folder security_results\):
#   security_results.xlsx with sheets Summary, PerImage, KeyFree (if openpyxl is installed)
#   security_summary.csv, security_per_image.csv, security_keyfree.csv (always)
#
# Run from the Version_22 folder (takes several minutes, T4 is the slowest):
#   py security_tests.py 4327 --watermarked watermarked_4327 --original medical_dataset --other watermarked_501896

import os, io, sys, csv, glob, time, argparse, contextlib
import numpy as np
from PIL import Image
from encodeinteger import encodeInteger
from decodesip import decodeSip
from recossip import recsip
from codeMapping import getBlockDimensions
from utilities import GROUP_GEOMETRY
from validator import getBasicValues, getGridPositions
from resync import fastChannelSip, getAnnulusCoordinates, getBlocksFromArray

SIPS = {}

def sipOf(code):
	if code not in SIPS:
		SIPS[code] = encodeInteger(code)
	return SIPS[code]

# Same check as validator.extractSiP: direct match, or match after the recsip correction
def isAccepted(sip, code):
	target = sipOf(code)
	if sip == target:
		return True
	with contextlib.redirect_stdout(io.StringIO()):		# recsip prints while it works
		return recsip(list(sip), target, code) == target

def isValidSiP(sip):
	P = len(sip)
	return sorted(sip) == list(range(1, P + 1)) and all(sip[sip[i] - 1] == i + 1 for i in range(P))

def candidatePositions(blockHeight, blockWidth, g):
	jump = g // 2
	return [[y, x] for y in range(0, blockHeight - g + 1, jump) for x in range(0, blockWidth - g + 1, jump)]

# Geometry from the stored BasicValues.txt (watermarked images) or from the group rule (other images)
def geometryFromRule(imageArray):
	N, M = imageArray.shape[:2]
	blockWidth, blockHeight = getBlockDimensions(M, 3, N, 2)
	cellSize, redRadius = GROUP_GEOMETRY[min(GROUP_GEOMETRY, key = lambda h: abs(h - blockHeight))]
	return [cellSize, cellSize], [2, 2], [redRadius, redRadius]

def readAll(block, P, gridSize, xs, ys, position):
	return [fastChannelSip(block[:, :, ch], P, gridSize[0], xs, ys, position) for ch in range(3)]

def groupOf(path):
	return os.path.basename(os.path.dirname(os.path.dirname(path)))

def watermarkedImages(folder):
	return sorted(glob.glob(os.path.join(folder, "*", "watermarked_*", "watermarked_*.png")))

def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("code", type = int)
	ap.add_argument("--watermarked", default = "watermarked_4327")
	ap.add_argument("--original", default = "medical_dataset")
	ap.add_argument("--other", default = "watermarked_501896")
	ap.add_argument("--output", default = "security_results")
	args = ap.parse_args()

	W = args.code
	inner = sipOf(W)
	P = len(inner)
	bits = W.bit_length()
	otherCodes = [c for c in range(2 ** (bits - 1), 2 ** bits) if c != W]
	allCodes = otherCodes + [W]
	print(f"Code {W}: {bits} bits, SiP length P = {P}, other codes with the same bit length = {len(otherCodes)}", flush = True)

	perImage, keyFree = [], []
	totals = {t: [0, 0] for t in ["T1", "T2", "T3", "T4", "T5"]}	# [readings, accepted]
	rowMatches, rowsRead, bestRows = 0, 0, 0
	start = time.time()

	def add(test, image, group, readings, accepted):
		perImage.append([test, group, image, readings, accepted])
		totals[test][0] += readings
		totals[test][1] += accepted

	# ---- T1, T2, T3, T6 on the watermarked images ----
	wm = watermarkedImages(args.watermarked)
	print(f"\nWatermarked images: {len(wm)}", flush = True)
	for path in wm:
		image, group = os.path.splitext(os.path.basename(path))[0], groupOf(path)
		arr = np.array(Image.open(path).convert("RGB"))
		gridSize, RBWidth, Rxy, Bxy = getBasicValues(path)
		stored = getGridPositions(path, 6)
		xs, ys = getAnnulusCoordinates(gridSize, RBWidth, Rxy)
		g = gridSize[0] * P
		r1 = a1 = r2 = a2 = r3 = a3 = 0
		for b, block in enumerate(getBlocksFromArray(arr)):
			trueReads = readAll(block, P, gridSize, xs, ys, stored[b])
			r1 += 1
			a1 += int(any(isAccepted(s, W) for s in trueReads))		# a copy counts if one channel gives W
			for s in trueReads:
				r3 += 1
				a3 += int(any(isAccepted(s, c) for c in otherCodes))
			validAt, decoded = [], []
			for pos in candidatePositions(block.shape[0], block.shape[1], g):
				reads = readAll(block, P, gridSize, xs, ys, pos)
				if pos != stored[b]:
					for s in reads:
						r2 += 1
						a2 += int(isAccepted(s, W))
				for ch, s in enumerate(reads):
					if isValidSiP(s):
						validAt.append(f"({pos[0]},{pos[1]}) ch{ch + 1}")
						decoded.append(decodeSip(s))
			onlyStored = len(validAt) > 0 and all(v.startswith(f"({stored[b][0]},{stored[b][1]})") for v in validAt)
			keyFree.append([group, image, b + 1, f"({stored[b][0]},{stored[b][1]})", len(validAt), "; ".join(validAt),
							"; ".join(str(d) for d in sorted(set(decoded))), "yes" if onlyStored else "no"])
		add("T1", image, group, r1, a1)
		add("T2", image, group, r2, a2)
		add("T3", image, group, r3, a3)
		print(f"  {image}: T1 {a1}/{r1} Blocks, T2 {a2}/{r2}, T3 {a3}/{r3}", flush = True)

	# ---- T4 on the original (unwatermarked) images ----
	originals = sorted(glob.glob(os.path.join(args.original, "*", "*.png")))
	print(f"\nOriginal images: {len(originals)}", flush = True)
	cache = {}
	for path in originals:
		image, group = os.path.splitext(os.path.basename(path))[0], os.path.basename(os.path.dirname(path))
		arr = np.array(Image.open(path).convert("RGB"))
		gridSize, RBWidth, Rxy = geometryFromRule(arr)
		xs, ys = getAnnulusCoordinates(gridSize, RBWidth, Rxy)
		g = gridSize[0] * P
		r4 = a4 = 0
		for block in getBlocksFromArray(arr):
			for pos in candidatePositions(block.shape[0], block.shape[1], g):
				for s in readAll(block, P, gridSize, xs, ys, pos):
					r4 += 1
					m = sum(int(x == y) for x, y in zip(s, inner))
					rowMatches, rowsRead, bestRows = rowMatches + m, rowsRead + P, max(bestRows, m)
					key = tuple(s)
					if key not in cache:
						cache[key] = any(isAccepted(s, c) for c in allCodes)
					a4 += int(cache[key])
		add("T4", image, group, r4, a4)
		print(f"  {image}: T4 {a4}/{r4}", flush = True)

	# ---- T5 on the images watermarked with another code ----
	other = watermarkedImages(args.other) if os.path.isdir(args.other) else []
	print(f"\nImages with another code ({args.other}): {len(other)}", flush = True)
	for path in other:
		image, group = os.path.splitext(os.path.basename(path))[0], groupOf(path)
		arr = np.array(Image.open(path).convert("RGB"))
		gridSize, RBWidth, Rxy = geometryFromRule(arr)
		xs, ys = getAnnulusCoordinates(gridSize, RBWidth, Rxy)
		g = gridSize[0] * P
		r5 = a5 = 0
		for block in getBlocksFromArray(arr):
			for pos in candidatePositions(block.shape[0], block.shape[1], g):
				for s in readAll(block, P, gridSize, xs, ys, pos):
					r5 += 1
					a5 += int(isAccepted(s, W))
		add("T5", image, group, r5, a5)
		print(f"  {image}: T5 {a5}/{r5}", flush = True)

	# ---- Summary ----
	names = {"T1": "Correct key, correct code (Blocks)", "T2": "Wrong key (other candidate positions)",
			 "T3": "Wrong code (stored positions, other codes)", "T4": "Unwatermarked images (all positions, all codes)",
			 "T5": "Image with another code (all positions)"}
	summary = [["test", "description", "readings", "accepted", "accepted_percent"]]
	for t in ["T1", "T2", "T3", "T4", "T5"]:
		n, a = totals[t]
		summary.append([t, names[t], n, a, f"{100 * a / n:.2f}" if n else ""])
	onlyStored = sum(1 for k in keyFree if k[7] == "yes")
	summary.append(["T6", "No key, no code: Blocks whose only valid SiP is at the stored position", len(keyFree), onlyStored,
					f"{100 * onlyStored / len(keyFree):.2f}" if keyFree else ""])
	summary.append([])
	p = (1 / P) ** (bits - 1)
	summary.append(["measured", "row match rate on unwatermarked images (%)", "", "", f"{100 * rowMatches / rowsRead:.2f}" if rowsRead else ""])
	summary.append(["measured", "expected by chance 1/P (%)", "", "", f"{100 / P:.2f}"])
	summary.append(["measured", "best matching rows in one reading", "", "", f"{bestRows} of {P}"])
	summary.append(["calculated", f"false acceptance per copy (1/P)^{bits - 1}", "", "", f"{p:.2e}"])
	summary.append(["calculated", "per image, 18 channel copies", "", "", f"{18 * p:.2e}"])
	summary.append(["calculated", "per image with resynchronization (441 candidates)", "", "", f"{18 * 441 * p:.2e}"])

	os.makedirs(args.output, exist_ok = True)
	sheets = {"Summary": summary,
			  "PerImage": [["test", "group", "image", "readings", "accepted"]] + perImage,
			  "KeyFree": [["group", "image", "block", "stored_position", "valid_sip_readings", "where", "decoded_code", "only_at_stored_position"]] + keyFree}
	files = {"Summary": "security_summary.csv", "PerImage": "security_per_image.csv", "KeyFree": "security_keyfree.csv"}
	for name, rows in sheets.items():
		with open(os.path.join(args.output, files[name]), "w", newline = "", encoding = "utf-8") as f:
			csv.writer(f).writerows(rows)
	try:
		from openpyxl import Workbook
		wb = Workbook()
		wb.remove(wb.active)
		for name, rows in sheets.items():
			ws = wb.create_sheet(name)
			for row in rows:
				ws.append(row)
		wb.save(os.path.join(args.output, "security_results.xlsx"))
		print(f"\nSaved {os.path.join(args.output, 'security_results.xlsx')}")
	except ImportError:
		print("\nopenpyxl not installed, saved CSV files only (py -m pip install openpyxl for the Excel file)")

	print("\n===== Summary =====")
	for row in summary[1:]:
		if row:
			print(f"{row[0]:10s} {row[1]:72s} {row[2]!s:>8} {row[3]!s:>8} {row[4]}")
	print(f"\nTotal time: {(time.time() - start) / 60:.1f} min")

if __name__ == '__main__':
	main()
