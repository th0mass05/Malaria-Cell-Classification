import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import label
import cv2
from src.features.colours import cell_mask

#Settings

# This means a pixel must be at least this much darkeer than the cell median
CONTRAST_MIN = 0.12
REGION_MIN = 6

#need to shrink cells because of the dark rims
EDGE_SHRINK = 3
FEATURE_LENGTH = 7

# As of coding this segment.py hasn't been written, so until person 1 writes it im adding a simpler fallback 
P1_DONE = False

def fallback(image, mask):
    # This is a simpler parasite segmentor not intended for final use
    # returns  a boolean array of the shape where True means a parasitised pixel

    grey_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    darkness = 1.0 -grey_image

    # shrink cell mask so cell outlines aren't mistaken for parasite
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_SHRINK + 1, 2 * EDGE_SHRINK + 1))
    inner_part = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)

    values = darkness[inner_part]

    if values.size < 10 or values.max() == values.min():
        return np.zeros(mask.shape, dtype = bool)

    otsu = threshold_otsu(values)
    threshold = max(otsu, np.median(values) + CONTRAST_MIN)
    stained = (darkness > threshold) & inner_part

    # remove noisy pixels, if im honest i don't know how this part works just seen it used in other models
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    stained = cv2.morphologyEx(stained.astype(np.uint8), cv2.MORPH_OPEN, small).astype(bool)

    return remove_regions(stained, REGION_MIN)

def remove_regions(mask, min_area):
    # This function removes connected components with fewer than min_area pixels

    labels = label(mask, connectivity=2)
    if labels.max() == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    to_keep = sizes >= min_area
    # First label is just the background
    to_keep[0] = False 
    return to_keep[labels]

def parasite_mask(image, mask=None):
    # This function makes a parasite mask for one image

    if mask is None:
        mask = cell_mask(image)

    if P1_DONE:
        try:
            from src.segment import segment
            segment_mask, regions = segment(image, mask)
            return np.asarray(segment_mask).astype(bool)
        except NotImplementedError:
            pass

    return fallback(image, mask)

def features(image, mask, stained):
    # This function computes 7 region values from the paratised mask and cell mask

    # returns an array of floats 

    stained = stained & mask
    cell_region = mask.sum()

    labels = label(stained, connectivity=2)

    region_size = labels.max()

    if region_size == 0 or cell_region == 0:
        return np.zeros(FEATURE_LENGTH)

    # skip background
    areas = np.bincount(labels.ravel())[1:]

    largest = areas.max()

    grey_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    darkness = (1.0 - grey_image)[stained]

    saturation = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1].astype(np.float64)[stained] / 255.0

    features = np.array([region_size, stained.sum() / cell_region, largest / cell_region, largest, darkness.mean(), darkness.std(), saturation.mean()], dtype = np.float64)

    return features

def extract(image, mask=None, stained = None):
    if mask is None:
        mask = cell_mask(image)
    if stained is None:
        stained = parasite_mask(image, mask)

    return features(image, mask, stained)