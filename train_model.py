"""Shortcut:  python train_model.py [optional_path_to_csv]   (same as  python -m ml.train)"""
import sys

from ml import paths
from ml.train import print_summary, train_from_csv

if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else paths.DEFAULT_DATASET
    print(f"Training on {csv_file} ...")
    print_summary(train_from_csv(csv_file))
