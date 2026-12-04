import cv2
import numpy as np
from skimage.feature import blob_dog
from sklearn.cluster import MiniBatchKMeans
from src.config import SEED
from src.features.colours import cell_mask

# DoG settings
sig_min = 1.5
sig_max = 8
dog_threshold = 0.05
dog_length = 4
FEATURE_LENGTH = dog_length

# SIFT settings
sift_step = 8
sift_size = 8
sift_img_size = 128

# BOVW settings
bovw_sizes = [100, 200, 500]
bovw_sample = 100000

# DoG features using blobs

def DoG_blob(image, mask=None):
    # This function finds dark spots in the cells
    # It takes an image and optional mask and returns the blob and the inverted grey image that the blobs were found on

    if mask is None:
        mask = cell_mask(image)

    # turn image into greyscale
    grey_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0

    # since this function will be looking for bright spoits we need to flip the image
    inverted_image = 1.0 - grey_image

    # deal with the image borders
    if mask.any():
        inverted_image[~mask] = np.median(inverted_image[mask])
    else:
        return np.zeros((0,3)), inverted_image

    blobs = blob_dog(inverted_image, min_sigma = sig_min, max_sigma = sig_max, threshold = dog_threshold)

    # Keep the blobs that are within the cell 
    if len(blobs) > 0:
        rows = blobs[:, 0].astype(int)
        cols = blobs[:, 1].astype(int)
        blobs = blobs[mask[rows, cols]]

    return blobs, inverted_image

def extract(image, mask=None):
    # This function extracts blob feature vectors for one image
    # Takes an image and a mask and returns the number of blobs, mean radius, max radius, and max darkness

    if mask is None:
        mask = cell_mask(image)

    blobs, inverted_image = DoG_blob(image, mask)

    if len(blobs) == 0:
        return np.zeros(dog_length)

    radius = blobs[:, 2] * np.sqrt(2)

    rows = blobs[:, 0].astype(int)
    cols = blobs[:, 1].astype(int)
    darkness = inverted_image[rows, cols] - np.median(inverted_image[mask])

    features = np.array([len(blobs), radius.mean(), radius.max(), darkness.max()], dtype = np.float64)
    return features

# Using SIFT 

def keypoints(size=sift_img_size, step=sift_step, kp_size=sift_size):
    # This functions makes a grid of keypoints
    # It treturns a list of keypoints and their centres

    # Ensure first patch inside the image
    positions = np.arange(step // 2, size, step)

    keypoints = []
    centres = []

    for i in positions:
        for j in positions:
            keypoints.append(cv2.KeyPoint(float(j), float(i), float(kp_size)))
            centres.append((i, j))

    return keypoints, np.array(centres, dtype=int)

# need to build the grid initially 
grid_keypoints, centres = keypoints()
keypoint_num = len(grid_keypoints)
sift_d = 128

sift = None

# Using deense SIFT to first put keypoints on a fixed grid and then describe each grid
def dense_sift(image, mask=None):

    # Ths function runs sift descriptors on a fixed grid of keypoints
    # Returns the descriptors and an array of booleans saying whether a keypoint centre is within a cell

    global sift

    if sift is None:
        sift = cv2.SIFT_create()

    if image.shape[:2] != (sift_img_size, sift_img_size):
        # input image has incorrect size
        raise ValueError("Incorrect input size, expecting 128x128")

    if mask is None:
        mask = cell_mask(image)

    grey_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    keypoints_output, descriptors = sift.compute(grey_image, grid_keypoints)

    if descriptors is None or len(keypoints_output) != keypoint_num:
        raise RuntimeError("SIFT left out some grid keypoints")

    descriptors = np.clip(np.round(descriptors), 0, 255).astype(np.uint8)
    valid = mask[centres[:, 0], centres[:, 1]]
    return descriptors, valid

# Need to turn the output of sift into one row using bag of visual words

def learn_vocab(descriptors, valid, train_idx, k, sample_n = bovw_sample, seed = SEED):
    # This function uses k-means to learn k visual words
    # returns a fitted 'MiniBatchKmeans' model

    rng = np.random.default_rng(seed)

    train_valid = valid[train_idx]
    position, keypoint_position = np.nonzero(train_valid)
    rows = np.asarray(train_idx)[position]

    # Need to choose a random sample or it would be too large
    n = min(sample_n, len(rows))
    chosen_samples = rng.choice(len(rows), size = n, replace = False)
    sample = descriptors[rows[chosen_samples], keypoint_position[chosen_samples]].astype(np.float64)

    kmeans = MiniBatchKMeans(n_clusters = k, batch_size = max(1024, 3 * k), n_init = 3, random_state = seed)

    kmeans.fit(sample)

    return kmeans

def bovw_hist(descriptors, valid, kmeans, rows = None, batch = 2000):
    # Now need to turn the image descriptors from the previous function into a normalised histogranm

    if rows is None:
        rows = np.arange(len(descriptors))

    rows = np.asarray(rows)

    k =kmeans.n_clusters

    # Figuring out which quadrant the keypoints are in

    h = sift_img_size // 2
    quad = (centres[:, 0] >= h) * 2 + (centres[:, 1] >= h)


    output = np.zeros((len(rows), k))

    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]

        f = descriptors[chunk].reshape(-1, sift_d).astype(np.float64)
        words = kmeans.predict(f).reshape(len(chunk), keypoint_num)
        valid_chunk = valid[chunk]

        for j in range(len(chunk)):
            v = valid_chunk[j]
            w = words[j]

            parts = [normalised_count(w[v], k)]

            output[i + j] = np.concatenate(parts)

    return output

def normalised_count(words, k):
    counts = np.bincount(words, minlength=k).astype(np.float64)
    total = counts.sum()
    if total > 0:
        counts = counts / total
    return counts



    

