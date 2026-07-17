"""Small data-loading helpers used by the released experiment code."""

import os
import pickle


def load_split_indices(closed_set_dir):
    """Load the train/test split generated during dataset preprocessing."""
    path = os.path.join(closed_set_dir, "split_indices.pkl")
    with open(path, "rb") as handle:
        return pickle.load(handle)
