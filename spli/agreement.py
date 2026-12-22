"""Paired professional-code reliability and algorithm comparison."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .layout import DESCRIPTORS


def normalize_label(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = " ".join(str(value).strip().split())
    if not text:
        return None
    key = text.casefold()
    aliases = {
        "absolute symmetry": "Absolute Symmetry",
        "approximate symmetry": "Approximate Symmetry",
        "axis-guided layout": "Axis-Guided Layout",
        "centripetal layout": "Centripetal Layout",
        "uniform form": "Uniform Form",
        "mixed layout": "Mixed Layout",
        "mixed symmetry and a symmetry layout": "Mixed Layout",
        "mixed symmetrical and asymmetrical layout": "Mixed Layout",
        "composite/irregular": "Composite/Irregular Layout",
        "composite/irregular layout": "Composite/Irregular Layout",
        "insufficient/unclear": "Insufficient Evidence / Unclear",
        "insufficient evidence/unclear": "Insufficient Evidence / Unclear",
        "insufficient evidence / unclear": "Insufficient Evidence / Unclear",
    }
    return aliases.get(key, text)


def bootstrap_ci(
    left: pd.Series,
    right: pd.Series,
    statistic: str,
    iterations: int = 10000,
    seed: int = 20260727,
) -> tuple[float, float]:
    pairs = pd.DataFrame({"left": left, "right": right}).dropna().reset_index(drop=True)
    if pairs.empty:
        return float("nan"), float("nan")
    labels = sorted(set(pairs["left"]) | set(pairs["right"]))
    codes = {label: index for index, label in enumerate(labels)}
    left_codes = pairs["left"].map(codes).to_numpy(dtype=np.int16)
    right_codes = pairs["right"].map(codes).to_numpy(dtype=np.int16)
    rng = np.random.default_rng(seed)
    n = len(pairs)
    sample_indices = rng.integers(0, n, size=(iterations, n))
    left_samples = left_codes[sample_indices]
    right_samples = right_codes[sample_indices]
    observed = (left_samples == right_samples).mean(axis=1)
    if statistic == "agreement":
        values = observed
    else:
        expected = np.zeros(iterations, dtype=float)
        for code in range(len(labels)):
            expected += (left_samples == code).mean(axis=1) * (
                right_samples == code
            ).mean(axis=1)
        denominator = 1.0 - expected
        values = np.divide(
            observed - expected,
            denominator,
            out=np.full(iterations, np.nan, dtype=float),
            where=~np.isclose(denominator, 0.0),
        )
        values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def kappa_score(left: pd.Series, right: pd.Series) -> float:
    pairs = pd.DataFrame({"left": left, "right": right}).dropna()
    if pairs.empty:
        return float("nan")
    labels = sorted(set(pairs["left"]) | set(pairs["right"]))
    observed = float((pairs["left"] == pairs["right"]).mean())
    p_left = pairs["left"].value_counts(normalize=True)
    p_right = pairs["right"].value_counts(normalize=True)
    expected = sum(p_left.get(label, 0.0) * p_right.get(label, 0.0) for label in labels)
    if math.isclose(1.0 - expected, 0.0):
        return float("nan")
    return (observed - expected) / (1.0 - expected)


def metric_record(name: str, left: pd.Series, right: pd.Series) -> dict[str, object]:
    pairs = pd.DataFrame({"left": left, "right": right}).dropna()
    agreement = float((pairs["left"] == pairs["right"]).mean())
    kappa = kappa_score(pairs["left"], pairs["right"])
    agreement_ci = bootstrap_ci(pairs["left"], pairs["right"], "agreement")
    kappa_ci = bootstrap_ci(pairs["left"], pairs["right"], "kappa")
    return {
        "metric": name,
        "n": int(len(pairs)),
        "agreement": agreement,
        "agreement_ci_low": agreement_ci[0],
        "agreement_ci_high": agreement_ci[1],
        "kappa": kappa,
        "kappa_ci_low": kappa_ci[0],
        "kappa_ci_high": kappa_ci[1],
    }


def hierarchy(label: str | None) -> str | None:
    if pd.isna(label):
        return None
    if label == "Insufficient Evidence / Unclear":
        return "Insufficient/Unclear"
    if label == "Composite/Irregular Layout":
        return "Composite/Irregular"
    return "Canonical"


def consensus_rows(frame: pd.DataFrame, field: str) -> pd.DataFrame:
    """Consensus requires two observed, equal ratings, never two missing ones."""
    left, right = f"{field}_architect", f"{field}_planner"
    complete = frame.dropna(subset=[left, right])
    return complete.loc[complete[left].eq(complete[right])].copy()


def validate_pairs(paired: pd.DataFrame):
    """Compute the paper's metrics from a permitted, paired coding table."""
    if paired["case_id"].isna().any() or paired["case_id"].duplicated().any():
        raise ValueError("Expected one row for each unique case ID.")
    counts = pd.to_numeric(paired["visible_mass_count"], errors="coerce")
    if counts.isna().any() or not (counts.ge(0) & counts.mod(1).eq(0)).all():
        raise ValueError("Visible mass counts must be nonnegative integers.")
    paired = paired.copy()
    paired["algorithm_primary_label"] = paired["algorithm_primary_label"].map(normalize_label)
    eligible = paired.loc[counts.ge(2)].copy()
    for coder in ("architect", "planner"):
        field = f"evidence_sufficient_{coder}"
        blank = eligible[field].astype("string").str.strip().eq("").fillna(False)
        eligible[field] = eligible[field].mask(blank)
    eligible["primary_label_architect"] = eligible[
        "primary_label_architect"
    ].map(normalize_label)
    eligible["primary_label_planner"] = eligible["primary_label_planner"].map(
        normalize_label
    )
    eligible["hierarchy_architect"] = eligible["primary_label_architect"].map(hierarchy)
    eligible["hierarchy_planner"] = eligible["primary_label_planner"].map(hierarchy)
    eligible["hierarchy_algorithm"] = eligible["algorithm_primary_label"].map(hierarchy)

    metrics: list[dict[str, object]] = []
    metrics.append(
        metric_record(
            "Inter-rater: evidence sufficiency",
            eligible["evidence_sufficient_architect"],
            eligible["evidence_sufficient_planner"],
        )
    )
    metrics.append(
        metric_record(
            "Inter-rater: exact primary global order",
            eligible["primary_label_architect"],
            eligible["primary_label_planner"],
        )
    )
    metrics.append(
        metric_record(
            "Inter-rater: three-state hierarchy",
            eligible["hierarchy_architect"],
            eligible["hierarchy_planner"],
        )
    )

    for scope, scope_data in eligible.groupby("validation_scope"):
        metrics.append(
            metric_record(
                f"Inter-rater exact order: {scope}",
                scope_data["primary_label_architect"],
                scope_data["primary_label_planner"],
            )
        )
        metrics.append(
            metric_record(
                f"Inter-rater hierarchy: {scope}",
                scope_data["hierarchy_architect"],
                scope_data["hierarchy_planner"],
            )
        )

    metrics.append(
        metric_record(
            "Algorithm vs Expert A: exact order",
            eligible["algorithm_primary_label"],
            eligible["primary_label_architect"],
        )
    )
    metrics.append(
        metric_record(
            "Algorithm vs Expert B: exact order",
            eligible["algorithm_primary_label"],
            eligible["primary_label_planner"],
        )
    )
    metrics.append(
        metric_record(
            "Algorithm vs Expert A: hierarchy",
            eligible["hierarchy_algorithm"],
            eligible["hierarchy_architect"],
        )
    )
    metrics.append(
        metric_record(
            "Algorithm vs Expert B: hierarchy",
            eligible["hierarchy_algorithm"],
            eligible["hierarchy_planner"],
        )
    )

    exact_consensus = consensus_rows(eligible, "primary_label")
    exact_consensus["expert_consensus_primary"] = exact_consensus[
        "primary_label_architect"
    ]
    metrics.append(
        metric_record(
            "Algorithm vs exact expert consensus: exact order",
            exact_consensus["algorithm_primary_label"],
            exact_consensus["expert_consensus_primary"],
        )
    )

    hierarchy_consensus = consensus_rows(eligible, "hierarchy")
    hierarchy_consensus["expert_consensus_hierarchy"] = hierarchy_consensus[
        "hierarchy_architect"
    ]
    metrics.append(
        metric_record(
            "Algorithm vs expert hierarchy consensus",
            hierarchy_consensus["hierarchy_algorithm"],
            hierarchy_consensus["expert_consensus_hierarchy"],
        )
    )

    both_composite = eligible[
        eligible["primary_label_architect"].eq("Composite/Irregular Layout")
        & eligible["primary_label_planner"].eq("Composite/Irregular Layout")
    ].copy()
    for descriptor in DESCRIPTORS:
        metrics.append(
            metric_record(
                f"Inter-rater descriptor: {descriptor}",
                pd.to_numeric(
                    both_composite[f"{descriptor}_architect"], errors="coerce"
                ),
                pd.to_numeric(
                    both_composite[f"{descriptor}_planner"], errors="coerce"
                ),
            )
        )
    confusion = pd.crosstab(
        exact_consensus["expert_consensus_primary"], exact_consensus["algorithm_primary_label"],
        rownames=["Expert consensus"], colnames=["Algorithm"],
    )
    return pd.DataFrame(metrics), confusion
