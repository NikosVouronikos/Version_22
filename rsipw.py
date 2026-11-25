import cv2,sys,os,io,time,numpy as np,traceback,contextlib,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from skimage.metrics import structural_similarity as ssim
from decodesip import decodeSip
from encodeinteger import encodeInteger
from PIL import Image
from initializer import *
from codeMapping import *
from utilities import *
from optimizer import *
from attacker import *
from metrics import *

def pixel_bit_change_stats(original_img, watermarked_img):
    original = np.array(original_img).astype(np.uint8)
    watermarked = np.array(watermarked_img).astype(np.uint8)

    if original.shape != watermarked.shape:
        raise ValueError(f"Shape mismatch: {original.shape} vs {watermarked.shape}")

    pixel_values_changed = np.count_nonzero(original != watermarked)
    total_values = original.size

    changed_pixels = np.count_nonzero(np.any(original != watermarked, axis=2))
    total_pixels = original.shape[0] * original.shape[1]

    xor = np.bitwise_xor(original, watermarked)
    changed_bits = np.unpackbits(xor).sum()
    total_bits = original.size * 8

    print("Changed channel values:", pixel_values_changed)
    print("Changed channel values %:", 100 * pixel_values_changed / total_values)

    print("Changed pixels:", changed_pixels)
    print("Changed pixels %:", 100 * changed_pixels / total_pixels)

    print("Changed bits:", changed_bits)
    print("Changed bits %:", 100 * changed_bits / total_bits)

# Description: Number of worker processes for the Blocks (default: one per Block, limited by the CPU cores).
# Set the environment variable MVDW_WORKERS=1 to run the Blocks one after the other, as before.
def getNumberOfWorkers(numberOfBlocks):
	try:
		workers = int(os.environ.get("MVDW_WORKERS", "0"))
	except ValueError:
		workers = 0
	if(workers <= 0):
		workers = os.cpu_count() or 1
	return max(1, min(workers, numberOfBlocks))

# Description: Run worker(task) for every task, in parallel when possible, and return the results in Block order.
# Each worker's printed output is captured and printed here in Block order, so the log reads as before.
def runBlocksInParallel(worker, tasks):
	workers = getNumberOfWorkers(len(tasks))
	if(workers == 1):
		results = [worker(task) for task in tasks]
	else:
		with ProcessPoolExecutor(max_workers = workers, mp_context = multiprocessing.get_context("spawn")) as executor:
			results = list(executor.map(worker, tasks))
	outputs = []
	for result in results:
		print(result[-1], end = "")
		outputs.append(result[:-1])
	return outputs

# Description: Embed one Block (runs in its own process)
def embedBlockWorker(task):
	index, blockImage, blockProperties, code, mode, extractionIsPrioritized, gridSize, RBWidth, Rxy, Bxy, imagePath, imageName, step = task
	log = io.StringIO()
	with contextlib.redirect_stdout(log):
		em,ex = init()
		print("Embed key : " + str(blockProperties.key) + " in Block " + str(index + 1))
		optimalCValue, watermarkedBlock, optimalGridPosition, counterPositions = findOptimalCValueForBlock(blockProperties, em, code, blockImage, mode, extractionIsPrioritized, gridSize, RBWidth, Rxy, Bxy, imagePath, imageName, step)	# Begin C Optimization for Block
	return optimalCValue, watermarkedBlock, optimalGridPosition, counterPositions, log.getvalue()

# Description: Extract the SiPs of one Block (runs in its own process)
def extractBlockWorker(task):
	watermarkedBlock, sip, innerSip, gridSize, RBWidth, Rxy, Bxy, optimalGridPosition = task
	log = io.StringIO()
	with contextlib.redirect_stdout(log):
		isExtracted,key1,key2,key3 = extractSiP(watermarkedBlock, sip, innerSip, gridSize, RBWidth, Rxy, Bxy, optimalGridPosition)
	return isExtracted, key1, key2, key3, log.getvalue()

# Author: Nikolaos Vouronikos
# Description: Extract user's code-sequence from watermarked image
# Output: Extraction Object
def extract(embedResult, code):
	extractionSuccess = 0
	codeTaken = None
	tasks = []
	for i in range(len(embedResult.watermarkedBlocks)):
		tasks.append((embedResult.watermarkedBlocks[i], int(code), embedResult.innerSips[i], embedResult.gridSize, embedResult.RBWidth, embedResult.Rxy, embedResult.Bxy, embedResult.optimalGridPositionForEachBlock[i]))
	blockResults = runBlocksInParallel(extractBlockWorker, tasks)	# All Blocks are extracted in parallel
	for i in range(len(embedResult.watermarkedBlocks)):
		sip = int(code)
		isExtracted,key1,key2,key3 = blockResults[i]
		decodedKey = decodeKey(key1, key2, key3, sip)
		if(decodedKey == "X"):
			print("Extraction on attempt " + str(i + 1) + " failed. No key was extracted.")
		else:
			extractionSuccess = 1
			codeTaken = decodedKey
			print("Extraction on attempt " + str(i + 1) + " was successful. Extracted key is : " + str(decodedKey))
	extractionRate = extractionSuccess*100 if len(embedResult.watermarkedBlocks) > 0 else 0
	extractionResult = ExtractionResult(codeTaken, extractionRate, 0)
	return extractionResult

# Author: Nikolaos Vouronikos
# Description: Embed user's code-sequence and produce watermarked image
# Output: Embed Object
def embed(code, mode, imagePath, imageName, extension):
	try:
		# Initialize variables
		watermarkedBlocks, innerSips, index, extractionIsPrioritized, step = [], [], 0, 1, None
		optimalCValues, gridSize, RBWidth, Rxy, Bxy, optimalGridPositionForEachBlock = [], [], [], [], [], []
		em,ex = init()
		#code, size, mapping, codeSips, blockWidth, blockHeight, imageArray, M, N = prepareEmbedding(imagePath, code, 'FIXED')
  
		img = openImage(imagePath)
		M,N = img.size
		imageArray = np.array(img)
		blockWidth,blockHeight = getBlockDimensions(M, 3, N, 2) #4x4 = 16 blocks

		blockTasks = []
		for offsetY in range(0, (N - blockHeight + 1), blockHeight):
			for offsetX in range(0, (M - blockWidth + 1), blockWidth):
				innerKey = int(code)																		# innerKey is the integer w (the Watermark)
				innerSip = encodeInteger(innerKey)																# innerSip is the 1D permutation of innerKey
				innerSips.append(innerSip)																		# innerSips contains all the SiPs we embedded
				blockProperties = BlockProperties(innerSip, len(innerSip), innerKey, blockWidth, blockHeight)	# Initialize each time BlockProperties object
				blockArray = imageArray[offsetY:(offsetY + blockHeight), offsetX:(offsetX + blockWidth)]		# Initialize and take the block
				blockImage = Image.fromarray(blockArray)														# Construct the block's image
				if(index == 0):
					gridSize, RBWidth, Rxy, Bxy = calculateBasicValues(blockProperties, 2, 2)	# Calculate basic values for the first block (same for all blocks)
					countMarkedCoefficients(gridSize, Rxy, RBWidth, len(innerSip))
					step = int(gridSize[0] * len(innerSip))

				blockTasks.append((index, blockImage, blockProperties, code, mode, extractionIsPrioritized, gridSize, RBWidth, Rxy, Bxy, imagePath, imageName, step))
				index = index + 1

		print("Embedding " + str(len(blockTasks)) + " Blocks in parallel with " + str(getNumberOfWorkers(len(blockTasks))) + " processes")
		for optimalCValue, watermarkedBlock, optimalGridPosition, counterPositions in runBlocksInParallel(embedBlockWorker, blockTasks):	# Begin C Optimization for all Blocks in parallel
			optimalGridPositionForEachBlock.append(optimalGridPosition), optimalCValues.append(optimalCValue), watermarkedBlocks.append(watermarkedBlock)

		watermarkedImageName = "watermarked_" + imageName
		watermarkedImage = reconstructWatermarkedImage(imageArray,watermarkedBlocks,blockWidth,blockHeight,M,N)
		#pixel_bit_change_stats(imageArray, watermarkedImage)
		subpath = saveWatermarkedImage(watermarkedImageName, watermarkedImage)
		writeBasicValuesInFile(gridSize, RBWidth, Rxy, Bxy, subpath)
		writeGridPositionsInFile(optimalGridPositionForEachBlock, subpath)
		getPSNRAndSSIM(np.array(watermarkedImage), imageArray)
		print("Total positions checked for each block : " + str(counterPositions))
		embedResult = EmbedResult(watermarkedImage,watermarkedBlocks,innerSips,subpath,optimalCValues,gridSize,RBWidth,Rxy,Bxy,optimalGridPositionForEachBlock)
		return embedResult
	except Exception as e:
		print(f"An error occurred: {e}")
		traceback.print_exc()
		exit(1)

# Author: Vasileios Vouronikos
# Output: Extraction result (0 or 1) and decoded Keys
def extractSiP(watermarkedBlock, originalKey, innerSip, gridSize, RBWidth, Rxy, Bxy, gridPositionForEachBlock):
	em,ex = init()
	sip1,sip2,sip3 = ex.getSip(watermarkedBlock, len(innerSip), gridSize, RBWidth, Rxy, Bxy, gridPositionForEachBlock)
	print("Key which was embeded :", originalKey)
	key1 = decodeSip(sip1)
	key2 = decodeSip(sip2)
	key3 = decodeSip(sip3)
	if(key1 == originalKey or key2 == originalKey or key3 == originalKey) :
		return 1,key1,key2,key3
	return 0,key1,key2,key3

# Author: Nikolaos Vouronikos
# Description: Run C Optimization Algorithm for block (Fast or Full)
# Output: Optimal C Value (Integer), Watermarked Block (PIL.Image.Image), Grid Position ([x,y])
def findOptimalCValueForBlock(blockParams, embedObject, code, g_cell, 
								mode, extractionIsPrioritized, gridSize, RBWidth, Rxy, Bxy, imagePath, imageName, step):
	if(mode == 'FAST'):
		isExtracted,badPositions,counter = False,[],0
		while(isNotExtracted(isExtracted, counter)): # Find random position but if no extraction there try again with different position (max 5 times)
			counter = counter + 1
			randomGridPosition = calculateRandomGridPosition(blockParams, gridSize)
			if(randomGridPosition in badPositions): # Caution not checking the same position (rare but better be sure)
				continue

			optimalCValue,watermarkedBlock,isExtracted,psnr,ssim = optimizeCValueFast(blockParams, embedObject, code, g_cell, extractionIsPrioritized, gridSize, RBWidth, Rxy, Bxy, imagePath, randomGridPosition)
			if(isExtracted == False):
				badPositions.append(randomGridPosition)
		return optimalCValue,watermarkedBlock,randomGridPosition,0
	else:
		optimalCValue,watermarkedBlock,optimalGridPosition,counterPositions = optimizeCValueFull(blockParams, embedObject, code, g_cell, extractionIsPrioritized, gridSize, RBWidth, Rxy, Bxy, imagePath, step)
		return optimalCValue,watermarkedBlock,optimalGridPosition,counterPositions

# Author: Nikolaos Vouronikos
# Description: Run function starts embed procedure
# Output: None
def run(imagePath, code, mode):
	extension = os.path.splitext(imagePath)[1]
	imageName = os.path.splitext(os.path.basename(imagePath))[0]
	startingPoint = time.time()

	# Run Main Algorithm
	embedResult = embed(code, mode, imagePath, imageName, extension) 	# Embed
	extractionResult = extract(embedResult, code) 						# Extract (optional)
	calculateElapseTimeAndPrintResults(startingPoint, extractionResult.extractionRate)

if __name__ == '__main__':
	# Initialization from command line
	# Example: py rsipw.py testImages/image1.jpg 56728192afd67fca FAST through cmd 
	imagePath, code, mode = sys.argv[1:4]
	run(imagePath, code, mode)