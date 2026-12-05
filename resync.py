import os, numpy as np
import cv2
from PIL import Image
from codeMapping import getBlockDimensions
from ellipticdisk import createEllipticDisk
from recossip import recsip

# Description: Resynchronisation search for the extractor.
# It runs only when the normal extraction recovers no copy, and it tries
#   1) the horizontally flipped image, and
#   2) the image shifted back by (dx, dy) pixels, for every |dx|, |dy| <= s, and
#   3) the image rotated back by every angle up to +-a degrees in steps of t.
# Every candidate is checked with a fast (vectorised) version of the SiP reading, which gives exactly the same
# SiPs as extract_sip.py, and the candidate that recovers the most copies is kept (closest first on ties).
# That candidate is then confirmed with the normal extraction, so the reported results come from the normal code.
#
# Settings (environment variables):
#   MVDW_RESYNC=1   turn the search on (default 0 = off, extraction behaves exactly as before)
#   MVDW_SHIFT=10   largest shift s in pixels (default 10)
#   MVDW_FLIP=1     also try the horizontally flipped image (default 1)
#   MVDW_ROTATE=5   largest rotation angle a in degrees (default 5, 0 = no rotation search)
#   MVDW_ROTSTEP=0.25  angle step t in degrees (default 0.25)

def isResyncEnabled():
	return os.environ.get("MVDW_RESYNC", "0") == "1"

def getMaxShift():
	try:
		return max(0, int(os.environ.get("MVDW_SHIFT", "10")))
	except ValueError:
		return 10

def isFlipEnabled():
	return os.environ.get("MVDW_FLIP", "1") == "1"

def getMaxAngle():
	try:
		return max(0.0, float(os.environ.get("MVDW_ROTATE", "5")))
	except ValueError:
		return 5.0

def getAngleStep():
	try:
		step = float(os.environ.get("MVDW_ROTSTEP", "0.25"))
		return step if step > 0 else 0.25
	except ValueError:
		return 0.25

# Description: Split an image array into its Blocks, exactly as getWatermarkedBlocksInList does.
def getBlocksFromArray(imageArray, dM = 3, dN = 2):
	N, M = imageArray.shape[:2]
	blockWidth, blockHeight = getBlockDimensions(M, dM, N, dN)
	blocks = []
	for offsetY in range(0, (N - blockHeight + 1), blockHeight):
		for offsetX in range(0, (M - blockWidth + 1), blockWidth):
			blocks.append(imageArray[offsetY:(offsetY + blockHeight), offsetX:(offsetX + blockWidth)])
	return blocks

def getBlockImagesFromArray(imageArray):
	return [Image.fromarray(np.ascontiguousarray(block)) for block in getBlocksFromArray(imageArray)]

# Description: Move the image content back by (dx, dy) pixels; the uncovered border repeats the edge pixels.
# A candidate (dx, dy) assumes that the attack moved the content dx pixels right and dy pixels down.
def shiftImageBack(imageArray, dx, dy):
	if(dx == 0 and dy == 0):
		return imageArray
	N, M = imageArray.shape[:2]
	pad = max(abs(dx), abs(dy))
	padWidth = ((pad, pad), (pad, pad)) + ((0, 0),) * (imageArray.ndim - 2)
	padded = np.pad(imageArray, padWidth, mode = "edge")
	return padded[(pad + dy):(pad + dy + N), (pad + dx):(pad + dx + M)]

# Description: Rotate the image content back by the given angle (degrees, counter-clockwise as in OpenCV),
# around the same centre and with the same interpolation and border as the rotation attack in attacker.py.
# A candidate angle assumes that the attack rotated the content by that angle.
def rotateImageBack(imageArray, angle):
	if(angle == 0):
		return imageArray
	N, M = imageArray.shape[:2]
	rotationMatrix = cv2.getRotationMatrix2D((M // 2, N // 2), -angle, 1.0)
	return cv2.warpAffine(np.ascontiguousarray(imageArray), rotationMatrix, (M, N), flags = cv2.INTER_LANCZOS4, borderMode = cv2.BORDER_REFLECT)

# Description: Candidate angles, smallest first (+a before -a): t, -t, 2t, -2t, ..., up to the largest angle.
def getAngles(maxAngle, step):
	angles = []
	k = 1
	while(k * step <= maxAngle + 1e-9):
		angles += [round(k * step, 4), round(-k * step, 4)]
		k = k + 1
	return angles

# Description: Candidate (flip, dx, dy) list, closest shifts first. (False, 0, 0) is the normal extraction and is skipped.
def getCandidates(maxShift, flip):
	shifts = [(dx, dy) for dx in range(-maxShift, maxShift + 1) for dy in range(-maxShift, maxShift + 1) if (dx, dy) != (0, 0)]
	shifts.sort(key = lambda d: (max(abs(d[0]), abs(d[1])), abs(d[0]) + abs(d[1]), d[0], d[1]))
	candidates = []
	if(flip):
		candidates.append((True, 0, 0))
	candidates += [(False, dx, dy) for dx, dy in shifts]
	return candidates

# Description: Red annulus coordinates of one Cell (the same ones extract_sip.py uses).
def getAnnulusCoordinates(gridSize, RBWidth, Rxy):
	cx = int(gridSize[0] / 2)
	cy = int(gridSize[1] / 2)
	_, coords = createEllipticDisk(np.zeros((gridSize[0], gridSize[1])), Rxy[0], Rxy[1], RBWidth[0], cx, cy, gridSize[0], gridSize[1])
	xs = np.array([c[0] for c in coords], dtype = int)
	ys = np.array([c[1] for c in coords], dtype = int)
	return xs, ys

# Description: Fast version of ExtractPermutation.extractPermutationFromChannel for square Cells:
# all Cells of the Grid are transformed at once, and the average red value of a Cell is taken over the
# distinct magnitude values of its annulus, as in createEllipticDisk. Returns None if the Grid leaves the Block.
def fastChannelSip(channelArray, sipSize, cellSize, xs, ys, gridPosition):
	r0, c0 = gridPosition
	side = sipSize * cellSize
	if(r0 < 0 or c0 < 0 or r0 + side > channelArray.shape[0] or c0 + side > channelArray.shape[1]):
		return None
	region = channelArray[r0:(r0 + side), c0:(c0 + side)].astype(np.float64)
	cells = region.reshape(sipSize, cellSize, sipSize, cellSize).transpose(0, 2, 1, 3)
	mag = np.abs(np.fft.fftshift(np.fft.fft2(cells, norm = 'ortho'), axes = (-2, -1)))
	values = np.sort(mag[:, :, xs, ys], axis = -1)
	distinct = np.ones(values.shape, dtype = bool)
	distinct[..., 1:] = values[..., 1:] != values[..., :-1]
	avgRed = (values * distinct).sum(axis = -1) / distinct.sum(axis = -1)
	return [int(j) + 1 for j in np.argmax(avgRed, axis = 1)]

# Description: Number of copies (Block x colour channel) of the candidate image that give the SiP, directly or after recsip.
def countRecoveredCopies(imageArray, innerSip, code, gridSize, xs, ys, allGridPositions):
	recovered = 0
	blocks = getBlocksFromArray(imageArray)
	for i in range(len(blocks)):
		for channel in range(3):
			sip = fastChannelSip(blocks[i][:, :, channel], len(innerSip), gridSize[0], xs, ys, allGridPositions[i])
			if(sip is None):
				continue
			if(sip == innerSip or recsip(sip, innerSip, code) == innerSip):
				recovered = recovered + 1
	return recovered

# Description: Check every candidate with the fast reading and yield the ones that recover at least one copy,
# best first: most recovered copies, and among equal counts the closest candidate.
# A small rotation can look like a shift locally and give a few copies, so the rotations are always checked too,
# and the candidate with the most copies is kept (on equal counts the flip and shifts come before the rotations).
# Yields (flip, dx, dy, angle, recoveredCopies, imageArray).
def resyncCandidates(imageArray, innerSip, code, gridSize, RBWidth, Rxy, allGridPositions):
	xs, ys = getAnnulusCoordinates(gridSize, RBWidth, Rxy)
	hits = []
	for order, (flip, dx, dy) in enumerate(getCandidates(getMaxShift(), isFlipEnabled())):
		candidate = shiftImageBack(imageArray[:, ::-1] if flip else imageArray, dx, dy)
		recovered = countRecoveredCopies(candidate, innerSip, code, gridSize, xs, ys, allGridPositions)
		if(recovered > 0):
			hits.append((-recovered, order, flip, dx, dy, 0))
	if(getMaxAngle() > 0):
		print("Resync: searching rotations up to " + str(getMaxAngle()) + " degrees in steps of " + str(getAngleStep()))
		firstOrder = len(getCandidates(getMaxShift(), isFlipEnabled()))
		for order, angle in enumerate(getAngles(getMaxAngle(), getAngleStep())):
			candidate = rotateImageBack(imageArray, angle)
			recovered = countRecoveredCopies(candidate, innerSip, code, gridSize, xs, ys, allGridPositions)
			if(recovered > 0):
				hits.append((-recovered, firstOrder + order, False, 0, 0, angle))
	hits.sort()
	for negRecovered, order, flip, dx, dy, angle in hits:
		if(angle != 0):
			candidate = rotateImageBack(imageArray, angle)
		else:
			candidate = shiftImageBack(imageArray[:, ::-1] if flip else imageArray, dx, dy)
		yield flip, dx, dy, angle, -negRecovered, np.ascontiguousarray(candidate)
