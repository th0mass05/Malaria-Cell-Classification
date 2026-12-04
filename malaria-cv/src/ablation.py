# Feature ablation: each group alone, and all groups minus one at a time.
# Results go to results/ablation.csv with a "features" column.

import src.classical
from src.run_cv import run_cv
from src.evaluate import summarise
from src.svm import train_and_predict

ALL_GROUPS = ["colour", "dog", "region", "shape"]

# Build the list of experiments
experiments = [
    ["colour_moments"],
    ["dog", "region", "shape", "colour_moments"],
]
for group in ALL_GROUPS:
    experiments.append([group])                               # this group on its own
for group in ALL_GROUPS:
    experiments.append([g for g in ALL_GROUPS if g != group]) # everything except this group

for groups in experiments:
    features = "+".join(groups)
    print("\n=== ", features, " ===")
    X = src.classical.combine_features(groups)
    run_cv(train_and_predict, X, name="A_" + features + "_svm", experiment="ablation", features=features)

print(summarise("ablation"))