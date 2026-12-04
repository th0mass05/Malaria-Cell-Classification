import cv2
import numpy as np
from skimage.measure import label, regionprops

from src.features.colours import cell_mask
from src.features.region import parasite_mask

#settings
FOURIERS = 10

# setting how many points the cell outline is resampled to (coz theres different sized cells)
RESAMPLE_POINTS = 64

BLOB_LENGTH = 10
CELL_LENGTH = FOURIERS + 3
FEATURE_LENGTH = BLOB_LENGTH + CELL_LENGTH

def biggest_region(region):
    labels = label(region, connectivity=2)
    if labels.max() == 0:
        return None

    sizes = np.bincount(labels.ravel())
    # ignore background
    sizes[0] = 0
    return labels == sizes.argmax()

def hu_moments(region):

    moments = cv2.moments(region.astype(np.uint8), binaryImage=True)
    hu = cv2.HuMoments(moments).flatten()

    output = np.zeros(7)

    nonzero = hu != 0
    output[nonzero] = -np.sign(hu[nonzero]) * np.log10(np.abs(hu[nonzero]))
    return output

def shape_features(region):
    # this funcion returns circularity, eccentricity, and solidity

    props = regionprops(region.astype(np.uint8))[0]

    perimeter = props.perimeter


    if perimeter > 0:
        circularity = 4 * np.pi * props.area / perimeter ** 2
    # account for a 1 pixel region as it has no perimeter
    else:
        circularity = 0

    # can't let it be above 1
    circularity = min(circularity, 1.0)

    return np.array([circularity, props.eccentricity, props.solidity], dtype=np.float64)

def outline(region):

    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if len(contours) == 0:
        return None

    longest = max(contours, key = len)
    return longest[:, 0, :].astype(np.float64)

def resample(points, n = RESAMPLE_POINTS):
    # Without this fourier descriptors would not be comparable between varying cell sizes
    # I used some code i found online to help, based on: https://stackoverflow.com/questions/75416188

    # since the outline is a closed loop we need to add the first point again at the end so the gap between the last and first point isnt missed
    x, y = points[:, 0], points[:, 1]
    x = np.append(x, x[0])
    y = np.append(y, y[0])

    # compute the distances, ds, between points
    dx, dy = x[1:] - x[:-1], y[1:] - y[:-1]
    ds = np.array((0, *np.sqrt(dx * dx + dy * dy)))

    # compute the total distance from the 1st point, measured on the curve
    s = np.cumsum(ds)

    # n evenly spaced distances along the outline.
    # endpoint=False because the end of the loop is the same place as the start.
    targets = np.linspace(0, s[-1], n, endpoint=False)

    # interpolate the x and y coordinates at those distances
    xinter = np.interp(targets, s, x)
    yinter = np.interp(targets, s, y)

    return np.stack([xinter, yinter], axis=1)

def fourier_descriptors(points, to_keep = FOURIERS):
    # This function returns the scale, rotation, translation, and start point fourier descriptors

    z = points[:, 0] + 1j * points[:, 1]
    magnitudes = np.abs(np.fft.fft(z))

    # normalise tracing direction
    if magnitudes[-1] > magnitudes[1]:
        magnitudes = np.abs(np.fft.fft(z[::-1]))

    if magnitudes[1] == 0:
        return np.zeros(to_keep)

    coefficients = []
    k = 1
    while len(coefficients) < to_keep:
        if k > 1:
            coefficients.append(k)
        if len(coefficients) < to_keep:
            coefficients.append(-k)
        k += 1

    output = magnitudes[coefficients] / magnitudes[1]

    return output

def blob_features(stained):
    # This function returns the shape vales of the largest stained region

    region = biggest_region(stained)

    if region is None:
        return np.zeros(BLOB_LENGTH)
    return np.concatenate([hu_moments(region), shape_features(region)])

def cell_shape_features(mask):
    cell = biggest_region(mask)
    if cell is None:
        return np.zeros(CELL_LENGTH)

    points = outline(cell)
    if points is None:
        fourier = np.zeros(FOURIERS)
    elif len(points) < 3:
        fourier = np.zeros(FOURIERS)
    else:
        resampled = resample(points)
        fourier = fourier_descriptors(resampled)
    return np.concatenate([fourier, shape_features(cell)])

def extract(image, mask=None, stained = None):
    # returns 23 values (10 blob and 13 cell outline)

    if mask is None:
        mask = cell_mask(image)
    if stained is None:
        stained = parasite_mask(image, mask)

    stained = stained & mask

    output = np.concatenate([blob_features(stained), cell_shape_features(mask)])

    return output