import os,random,cv2,numpy as np
from metrics import *
from initializer import *
from codeMapping import *
from rsipw import extractSiP

# Author: Nikolaos Vouronikos
# Description: C Optimization Algorithm
def optimizeCValueFast(blockParams, embedObject, code, originalBlock, extractionIsPrioritized, gridSize, 
						RBWidth, Rxy, Bxy, imagePath, gridPositionForEachBlock):

	# enforce minimum C value
	low,high = 40,120
	originalHigh,optimalCValue,isExtractedPrevious,stop,psnr,ssim,isExtracted,completeExtractions = high,high,0,0,0,0,0,[]

	print("Running with c = " + str(low))
	watermarkedBlock = embedObject.getWatermarkedImage(originalBlock, blockParams.sip, blockParams.sipSize, low, 2, 2, 
														gridSize, RBWidth, Rxy, Bxy, gridPositionForEachBlock)
	psnr,ssim = getPSNRAndSSIM(originalBlock, watermarkedBlock)
	isExtracted = getExtractionResult(watermarkedBlock, imagePath, blockParams.key, blockParams.sip, code, 
										gridSize, RBWidth, Rxy, Bxy, gridPositionForEachBlock)
	if(isExtracted == 1):
		return low,watermarkedBlock,isExtracted,psnr,ssim

	while(low <= high):
		print("Running with c = " + str(optimalCValue))
		watermarkedBlock = embedObject.getWatermarkedImage(originalBlock, blockParams.sip, blockParams.sipSize, optimalCValue, 2, 2, 
															gridSize, RBWidth, Rxy, Bxy, gridPositionForEachBlock)
		psnr,ssim = getPSNRAndSSIM(originalBlock, watermarkedBlock)
		isExtracted = getExtractionResult(watermarkedBlock, imagePath, blockParams.key, blockParams.sip, code, 
											gridSize, RBWidth, Rxy, Bxy, gridPositionForEachBlock)
		if(stop == 1):
			break
		if(isExtractedPrevious == 1 and isExtracted == 0 and optimalCValue < 7):	# Avoiding dead-end
			optimalCValue = optimalCValuePrevious
			stop = 1
			continue

		isExtractedPrevious = isExtracted 
		optimalCValuePrevious = optimalCValue

		if(hasCValueLowestLimit(optimalCValue)) :	# Avoiding negative values
			break

		if(isSuccessfullExtraction(isExtracted)):
			step = (high - low) // 2
			optimalCValue = high - step
			high = step
			completeExtractions.append(optimalCValuePrevious)
		elif((not isSuccessfullExtraction(isExtracted)) and (optimalCValue >= 25)):
			step = (high - low) // 2
			optimalCValue = high - step
			high = step
		elif((not isSuccessfullExtraction(isExtracted)) and (optimalCValue < 25)) :
			step = (high - low) // 2
			optimalCValue = high + step
			low = high
			high = optimalCValue

		if(optimalCValuePrevious == optimalCValue) :	# Avoiding dead-end
			break

	printResults(2, optimalCValue, 0, 0, [])
	return optimalCValue,watermarkedBlock,isExtracted,psnr,ssim

# Author: Nikolaos Vouronikos
# Description: Running C Optimization Algorithm for each possible grid displacement
def optimizeCValueFull(blockParams, embedObject, code, originalBlock, extractionIsPrioritized, gridSize, 
						RBWidth, Rxy, Bxy, imagePath, step):

    optimalCValuesForGrid, optimalGridPositions, optimalPSNR, optimalSSIM, extractionResults = [], [], [], [], []
    candidatePositions = enumerate_grid_positions(blockParams, gridSize, step)
    countPositions = 0
    for gridPositionForEachBlock in candidatePositions:
        optimalCValue, watermarkedBlock, isExtracted, psnr, ssim = optimizeCValueFast(blockParams, embedObject, code, originalBlock, extractionIsPrioritized,
            																			gridSize, RBWidth, Rxy, Bxy, imagePath, gridPositionForEachBlock)
        optimalCValuesForGrid.append(optimalCValue)
        extractionResults.append(isExtracted)
        optimalPSNR.append(psnr)
        optimalSSIM.append(ssim)
        optimalGridPositions.append(gridPositionForEachBlock)
        printResults(2, optimalCValue, 0, 0, [])
        countPositions = countPositions + 1

    optimalC, maxPSNR, maxSSIM, optimalGridPosition = selectRobustPosition(blockParams, embedObject, code, originalBlock, gridSize, RBWidth, Rxy, Bxy,
                                                                           optimalPSNR, optimalSSIM, extractionResults, optimalGridPositions, optimalCValuesForGrid)
    printResults(1, optimalC, maxPSNR, maxSSIM, optimalGridPosition)
    watermarkedBlock = embedObject.getWatermarkedImage(originalBlock, blockParams.sip, blockParams.sipSize, optimalC, 2, 2,
        												gridSize, RBWidth, Rxy, Bxy, optimalGridPosition)
    return optimalC, watermarkedBlock, optimalGridPosition, countPositions

# Author: Nikolaos Vouronikos
def enumerate_grid_positions(blockParams, gridSize, step):
    positions = []

    maxY = blockParams.blockHeight - (gridSize[0] * blockParams.sipSize)
    maxX = blockParams.blockWidth  - (gridSize[1] * blockParams.sipSize)
    jump = step // 2

    for offsetY in range(0, maxY + 1, jump):
        for offsetX in range(0, maxX + 1, jump):
            positions.append([offsetY, offsetX])

    return positions

# Author: Nikolaos Vouronikos
# Description: Calculate grid position randomly (used for fast version of C Optimization)
def calculateRandomGridPosition(blockParams, gridSize):
	rowSum,columnSum,moveRow,moveColumn = 0,0,[0],[0]
	rowLimit = math.floor(((blockParams.blockHeight) - (gridSize[0] * blockParams.sipSize)) / (gridSize[0]))
	columnLimit = math.floor(((blockParams.blockWidth) - (gridSize[1] * blockParams.sipSize)) / (gridSize[1]))

	for i in range(rowLimit):
		rowSum = rowSum + gridSize[0]
		moveRow.append(rowSum)
	for j in range(columnLimit):
		columnSum = columnSum + gridSize[1]
		moveColumn.append(columnSum)

	rowIndex = random.randint(0, (len(moveRow)) - 1)
	columnIndex = random.randint(0, (len(moveColumn)) - 1)
	offsetY = moveRow[rowIndex]
	offsetX = moveColumn[columnIndex]
	gridPositionForEachBlock = [offsetY,offsetX]
	return gridPositionForEachBlock

# Author: Nikolaos Vouronikos
def getPSNRAndSSIM(originalBlock, watermarkedBlock):
	psnr = PSNR(np.array(originalBlock), np.array(watermarkedBlock))
	ssim = SSIM(np.array(originalBlock), np.array(watermarkedBlock))
	print("PSNR taken " + "{:.5f}".format(psnr))
	print("SSIM taken " + "{:.5f}".format(ssim))
	print("")
	return psnr,ssim

# Author: Nikolaos Vouronikos
def getExtractionResult(watermarkedBlock, compressedImageName, innerKey, sip, code, gridSize, RBWidth, Rxy, Bxy, gridPositionForEachBlock):
	isExtracted,key1,key2,key3 = extractSiP(watermarkedBlock, innerKey, sip, gridSize, RBWidth, Rxy, Bxy, gridPositionForEachBlock)
	print("Result of extraction =",isExtracted)
	print("")
	return isExtracted

# Author: Nikolaos Vouronikos
def findOptimalPropertiesForBlock(optimalPSNR, optimalSSIM, extractionResults, optimalGridPositions, optimalCValuesForGrid):
	maxPSNR,maxSSIM,optimalC,optimalGridPosition,bestIndex = 0,0,30,[0,0],0
	while(True):
		maxPSNRIndex = optimalPSNR.index(max(optimalPSNR))	# Index of maximum psnr found
		maxSSIMIndex = optimalSSIM.index(max(optimalSSIM))	# Index of maximum ssim found
		if(maxPSNRIndex == maxSSIMIndex):
			bestIndex = maxPSNRIndex
			if(isSuccessfullExtraction(extractionResults[bestIndex])):	# Check if with max psnr and ssim we have also successful extraction
				optimalC = optimalCValuesForGrid[bestIndex]
				maxPSNR = optimalPSNR[bestIndex]
				maxSSIM = optimalSSIM[bestIndex]
				optimalGridPosition = optimalGridPositions[bestIndex]
				break
			else:
				# If no extraction remove the associated values from the appropriate lists
				optimalPSNR.pop(bestIndex)
				optimalSSIM.pop(bestIndex)
				optimalCValuesForGrid.pop(bestIndex)
				extractionResults.pop(bestIndex)
				optimalGridPositions.pop(bestIndex)
				continue
		else:
			if(isSuccessfullExtraction(extractionResults[maxPSNRIndex])):	# prioritize psnr over ssim max value
				bestIndex = maxPSNRIndex
			elif(isSuccessfullExtraction(extractionResults[maxSSIMIndex])):
				bestIndex = maxSSIMIndex
			else:
				optimalPSNR.pop(bestIndex)
				optimalSSIM.pop(bestIndex)
				optimalCValuesForGrid.pop(bestIndex)
				extractionResults.pop(bestIndex)
				optimalGridPositions.pop(bestIndex)
				continue
			optimalC = optimalCValuesForGrid[bestIndex]
			maxPSNR = optimalPSNR[bestIndex]
			maxSSIM = optimalSSIM[bestIndex]
			optimalGridPosition = optimalGridPositions[bestIndex]
			break
	return optimalC,maxPSNR,maxSSIM,optimalGridPosition

# Robustness-aware selection of the floating point
# Among the successful positions whose PSNR is within PSNR_WINDOW dB of the best one,
# keep the position that survives the most test attacks (ties: higher PSNR).
# C is not changed: each position keeps the C found by optimizeCValueFast.
# Set the environment variable MVDW_SELECTION=psnr to use the previous rule (highest PSNR only).
PSNR_WINDOW = 0.5
TEST_SEED = 12345

def getTestAttacks(blockArray, rng):
	attacked = []
	saltPepper = blockArray.copy()									# Salt & Pepper 0.001
	r1 = rng.uniform(size = blockArray.shape[:2])
	r2 = rng.uniform(size = blockArray.shape[:2])
	saltPepper[r1 < 0.001] = 255
	saltPepper[(r1 >= 0.001) & (r2 < 0.001)] = 0
	attacked.append(saltPepper)
	attacked.append(cv2.medianBlur(blockArray, 3))					# Median Filter 3x3
	attacked.append(cv2.GaussianBlur(blockArray, (3, 3), 0))		# Gaussian Blur 3x3
	image = blockArray.astype(np.float64) / 255.0					# Gaussian Noise, variance 0.01
	noisy = np.clip(image + rng.normal(0.0, np.sqrt(0.01), image.shape), 0.0, 1.0)
	attacked.append(np.round(noisy * 255.0).astype(np.uint8))
	return attacked

def countSurvivedAttacks(watermarkedBlock, blockParams, code, gridSize, RBWidth, Rxy, Bxy, gridPosition, rng):
	survived = 0
	for attackedArray in getTestAttacks(np.array(watermarkedBlock), rng):
		isExtracted = getExtractionResult(Image.fromarray(attackedArray), "", blockParams.key, blockParams.sip, code,
											gridSize, RBWidth, Rxy, Bxy, gridPosition)
		survived = survived + isExtracted
	return survived

def selectRobustPosition(blockParams, embedObject, code, originalBlock, gridSize, RBWidth, Rxy, Bxy,
							optimalPSNR, optimalSSIM, extractionResults, optimalGridPositions, optimalCValuesForGrid):
	successful = [i for i in range(len(optimalPSNR)) if isSuccessfullExtraction(extractionResults[i])]
	if(os.environ.get("MVDW_SELECTION", "robust").lower() == "psnr" or len(successful) == 0):	# previous rule (highest PSNR), or no successful position
		return findOptimalPropertiesForBlock(optimalPSNR, optimalSSIM, extractionResults, optimalGridPositions, optimalCValuesForGrid)

	bestPSNR = max(optimalPSNR[i] for i in successful)
	window = [i for i in successful if optimalPSNR[i] >= bestPSNR - PSNR_WINDOW]
	rng = np.random.default_rng(TEST_SEED)
	bestIndex, bestScore = None, None
	for i in window:
		watermarkedBlock = embedObject.getWatermarkedImage(originalBlock, blockParams.sip, blockParams.sipSize, optimalCValuesForGrid[i], 2, 2,
															gridSize, RBWidth, Rxy, Bxy, optimalGridPositions[i])
		survived = countSurvivedAttacks(watermarkedBlock, blockParams, code, gridSize, RBWidth, Rxy, Bxy, optimalGridPositions[i], rng)
		print("Position " + str(optimalGridPositions[i]) + " survived " + str(survived) + " of 4 test attacks")
		score = (survived, optimalPSNR[i])
		if(bestScore is None or score > bestScore):
			bestIndex, bestScore = i, score
	return optimalCValuesForGrid[bestIndex], optimalPSNR[bestIndex], optimalSSIM[bestIndex], optimalGridPositions[bestIndex]

# Author: Nikolaos Vouronikos
def printResults(mode, c, psnr, ssim, bm):
	if(mode == 1):
		print("Running with c = " + str(c))
		print("PSNR = " + str(psnr))
		print("SSIM = " + str(ssim))
		print(bm)
		print("Finished grid movement")
		print("")
	elif(mode == 2):
		print("Optimal c value for grid = " + str(c))
		print("-----------------------------------")
		print("")
	elif(mode == 3):
		if(psnr != 0):
			print("Complete Extraction in block " + str(c + 1) + "\n")
		else:
			print("Could not extract in block " + str(c + 1) + "\n")
	else:
		print("Extraction percentage = " + str(c) + "%\n")

# Helper functions		
# Author: Nikolaos Vouronikos
def hasCValueLowestLimit(optimalCValue):
	# consider 40 as the minimum allowed C value
	if(optimalCValue <= 40):
		return True
	return False

def isSuccessfullExtraction(isExtracted):
	if(isExtracted == 1):
		return True
	return False

def isCBetterThanCurrent(optimalCValue, currentC):
	if(optimalCValue <= currentC):
		return True
	return False

def isPSNRAndSSIMBetterThanCurrent(optimalPSNR, optimalSSIM, currentPSNR, currentSSIM):
	if(optimalPSNR >= currentPSNR and optimalSSIM >= currentSSIM):
		return True
	return False