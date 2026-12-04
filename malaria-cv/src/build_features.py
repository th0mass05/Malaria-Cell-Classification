# Compute features for every image
# For each feature group it goes through every image in splits.csv and runs that groups extract()
# Saves all the vectors as one array

import numpy as np
from tqdm import tqdm
from src.data import load_image, load_splits
from src.config import CACHE_DIR, IMG_SIZE
from src.features import colours, interest_points, region, shape

FEATURE_TYPES = {"colour": (colours.extract, colours.FEATURE_LENGTH),
                "dog": (interest_points.extract, interest_points.FEATURE_LENGTH),
                "region": (region.extract, region.FEATURE_LENGTH),
                "shape": (shape.extract, shape.FEATURE_LENGTH),
                "colour_moments": (colours.extract_moments, colours.MOMENTS_LENGTH),}
FEATURES_DIRECTORY = CACHE_DIR / "features"

# Smaller for tests
TEST_LIMIT = None

# For re-running durinv development. groups that already have an npy file are skipped
OVERWRITE = False

# Can set to false to skip dense sift cache
BUILD_SIFT = False

def output_path(name):
    if TEST_LIMIT is None:
        return FEATURES_DIRECTORY / f"{name}.npy"
    return FEATURES_DIRECTORY / f"{name}_test.npy"

def build_sift(file_paths):
    # Dense SIFT descriptors for each image, for bovw

    n = len(file_paths)

    all_descriptors = np.zeros((n, interest_points.keypoint_num, interest_points.sift_d), dtype=np.uint8)
    all_valid = np.zeros((n, interest_points.keypoint_num), dtype=bool)
    fails = 0

    for i, path in enumerate(tqdm(file_paths, desc="sift")):
        try:
            image = load_image(path, size=IMG_SIZE)
            all_descriptors[i], all_valid[i] = interest_points.dense_sift(image)
        except Exception as error:
            print("Could not process", path, error)
            fails += 1

    np.save(output_path("sift_descriptors"), all_descriptors)
    np.save(output_path("sift_valid"), all_valid)
    print("Saved SIFT cache with shape", all_descriptors.shape, "Failed:", fails)


def build_group(name, extract, vector_length, file_paths):
    vectors = []
    fails = 0

    for file_path in file_paths:
        try:
            image = load_image(file_path, size = IMG_SIZE)
            vector = extract(image)
        except Exception as error:
            # Store zeros so row order does not break
            print("Could not process", file_path, error)
            vector = np.zeros(vector_length)
            fails += 1
        vectors.append(vector)

    features = np.stack(vectors)
    output = output_path(name)
    np.save(output, features)

    print("Saved", output, "with shape", features.shape, "Failed:", fails)

    return features

def main():

    df = load_splits()
    file_paths = list(df["filename"])

    if TEST_LIMIT is not None:
        half = TEST_LIMIT // 2
        df = df.groupby("label").head(half)
        file_paths = list(df["filename"])
        print("Limiting to ", len(file_paths), "images for testing")

    
    # In case it isnt made
    FEATURES_DIRECTORY.mkdir(parents=True, exist_ok=True)

    for name, (extract, vector_length) in FEATURE_TYPES.items():
        output = output_path(name)
        if output.exists() and not OVERWRITE:
            print("Skipping: ", name, "this output already exists, if you want to rebuild change OVERWRITE")
            continue

        print("Building ", name, "features for ", len(file_paths), "images")

        build_group(name, extract, vector_length, file_paths)

    if BUILD_SIFT:
        if output_path("sift_descriptors").exists() and not OVERWRITE:
            print("Skipping SIFT: change OVERWRITE to rebuild")
        else:
            print("Building dense SIFT for", len(file_paths), "images")
            build_sift(file_paths)

if __name__ == "__main__":
    main()
