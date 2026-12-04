# Need a different SVM for bag of visual words because bovw features can't be cached as onefixed table
# the kmeans vocab has to be learned from just the training folds

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.build_features import output_path
from src.classical import combine_features
from src.features import interest_points
from src.run_cv import run_cv

# try different vocab sizes
VOCAB_SIZES = [500]

# for other cached groups
GROUPS = ["dog", "region", "shape", "colour_moments"]

# the results file
EXPERIMENT = "ablation"

def get_sift():
    descriptors = np.load(output_path("sift_descriptors"), mmap_mode="r")
    valid = np.load(output_path("sift_valid"))
    print(f"Loaded SIFT cache: descriptors {descriptors.shape}, valid {valid.shape}")
    return descriptors, valid

def train_and_predict(X, train_idx, test_idx, y_train, patient_ids):
    # unpack X as the parameters for this svms train_and_predict function are different to other ones
    descriptors, valid, extra, k = X

    # get the vocab from training set
    kmeans = interest_points.learn_vocab(descriptors, valid, train_idx, k)

    # histograms
    X_train = interest_points.bovw_hist(descriptors, valid, kmeans, rows = train_idx)
    X_test = interest_points.bovw_hist(descriptors, valid, kmeans, rows = test_idx)

    if extra is not None:
        X_train = np.hstack([X_train, extra[train_idx]])
        X_test = np.hstack([X_test, extra[test_idx]])

    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale"))
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_score = model.decision_function(X_test)
    return y_pred, y_score

def main():
    descriptors, valid = get_sift()

    extra = None
    if GROUPS:
        extra = combine_features(GROUPS)

    for k in VOCAB_SIZES:
        features = f"bovw{k}"
        if GROUPS:
            features = features + "+" + "+".join(GROUPS)

        print(f"\n=== {features} ===")
        X = (descriptors, valid, extra, k)
        run_cv(train_and_predict, X, name=f"A_{features}_svm", experiment=EXPERIMENT, features=features)


if __name__ == "__main__":
    main()