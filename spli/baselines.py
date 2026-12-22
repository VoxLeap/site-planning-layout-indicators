"""Majority-class comparisons with explicit control of the voting population."""

import numpy as np
import pandas as pd


def majority_predictions(labels, fit_indices=None):
    """Predict for every row; negative class IDs are unlabelled and never vote."""
    labels = np.asarray(labels)
    votes = labels if fit_indices is None else labels[fit_indices]
    known = votes[votes >= 0]
    if not len(known):
        raise ValueError("The majority baseline requires at least one known label.")
    # Preserve the archived value_counts tie-breaking and source row order.
    majority = int(pd.Series(known).value_counts().idxmax())
    return np.full(len(labels), majority, dtype=np.int64)
