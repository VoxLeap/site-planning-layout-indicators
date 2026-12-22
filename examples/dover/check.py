"""Verify the Dover extract. Run from the root: python -m examples.dover.check"""

import json
from collections import Counter
from pathlib import Path

from spli.layout import classify, shifted_classification


def check():
    data = json.loads(Path(__file__).with_name("parcels.json").read_text(encoding="utf-8"))
    rows = data["records"]
    if data["subzone"] != "Dover" or len(rows) != 17 or len({r["sample_id"] for r in rows}) != 17:
        raise ValueError("Expected 17 distinct Dover records.")
    shifts = (-0.10, -0.05, 0, 0.05, 0.10)
    agreement = Counter()
    counts = Counter()
    for row in rows:
        # All selected parcels passed the positive-area gate. No area is released.
        features = dict(row["features"], total_area=1.0)
        result = classify(features)
        for key in ("primary_label", "evidence_sufficient"):
            if result[key] != row[key]:
                raise ValueError(f"Mismatch at {row['sample_id']}: {key}")
        counts[result["primary_label"]] += 1
        for shift in shifts:
            agreement[shift] += int(shifted_classification(features, shift) == row["primary_label"])
    if agreement[0] != len(rows):
        raise ValueError("Zero-shift labels differ from the archived labels.")
    return counts, agreement


if __name__ == "__main__":
    counts, agreement = check()
    print("Dover: 17 archived labels reproduced from rounded features.")
    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")
    for shift, matches in sorted(agreement.items()):
        print(f"Threshold shift {shift:+.0%}: {matches}/17 unchanged")
