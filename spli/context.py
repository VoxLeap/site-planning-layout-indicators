"""Statistical comparisons on the archived parcel-level indicator table."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal


def clean_context(series: pd.Series, minimum: int = 5) -> pd.Series:
    values = series.fillna("Unknown").astype(str).str.strip()
    counts = values.value_counts()
    return values.where(values.map(counts) >= minimum, "Other (n<5)")


def bias_corrected_cramers_v(table: pd.DataFrame) -> float:
    observed = table.to_numpy()
    n = observed.sum()
    if n <= 1:
        return float("nan")
    chi2 = chi2_contingency(observed, correction=False)[0]
    phi2 = chi2 / n
    rows, cols = observed.shape
    phi2_corr = max(0.0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1))
    rows_corr = rows - ((rows - 1) ** 2) / (n - 1)
    cols_corr = cols - ((cols - 1) ** 2) / (n - 1)
    denominator = min(cols_corr - 1, rows_corr - 1)
    return math.sqrt(phi2_corr / denominator) if denominator > 0 else 0.0


def permutation_chi_square(
    context: pd.Series, outcome: pd.Series, seed: int = 20260727, n_perm: int = 9999
) -> dict[str, float | int]:
    frame = pd.DataFrame({"context": context, "outcome": outcome}).dropna()
    table = pd.crosstab(frame["context"], frame["outcome"])
    chi2 = float(chi2_contingency(table.to_numpy(), correction=False)[0])
    rng = np.random.default_rng(seed)
    permuted = frame["outcome"].to_numpy(copy=True)
    context_array = frame["context"].to_numpy()
    exceed = 0
    for _ in range(n_perm):
        rng.shuffle(permuted)
        perm_table = pd.crosstab(context_array, permuted).reindex(
            index=table.index, columns=table.columns, fill_value=0
        )
        perm_chi2 = chi2_contingency(
            perm_table.to_numpy(), correction=False
        )[0]
        exceed += int(perm_chi2 >= chi2 - 1e-12)
    return {
        "n": int(len(frame)),
        "context_levels": int(table.shape[0]),
        "outcome_levels": int(table.shape[1]),
        "statistic": chi2,
        "p_value": (exceed + 1) / (n_perm + 1),
        "effect_size": bias_corrected_cramers_v(table),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (total - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def continuous_tests(frame: pd.DataFrame) -> list[dict[str, object]]:
    metrics = {
        "source_simpson_index": "Simpson index",
        "far": "FAR",
        "bcr_source": "BCR",
        "connectivity_index": "Essential-service proximity index",
        "public_transit_accessibility": "Transit-network reachability ratio",
    }
    results: list[dict[str, object]] = []
    for context_column, context_label in [
        ("land_use", "Statutory land use"),
        ("subzone", "Subzone"),
    ]:
        context = clean_context(frame[context_column])
        for metric_column, metric_label in metrics.items():
            values = pd.to_numeric(frame[metric_column], errors="coerce")
            if metric_column == "bcr_source":
                values = values.where((values >= 0) & (values <= 1))
            working = pd.DataFrame({"context": context, "value": values}).dropna()
            groups = [
                group["value"].to_numpy()
                for _, group in working.groupby("context")
                if len(group) >= 5
            ]
            if len(groups) < 2:
                continue
            statistic, p_value = kruskal(*groups)
            n = int(sum(len(group) for group in groups))
            k = len(groups)
            epsilon_sq = max(0.0, (float(statistic) - k + 1) / max(n - k, 1))
            results.append(
                {
                    "analysis": "Kruskal-Wallis",
                    "context": context_label,
                    "outcome": metric_label,
                    "n": n,
                    "groups": k,
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                    "effect_size_name": "epsilon-squared",
                    "effect_size": epsilon_sq,
                    "small_group_rule": "Context levels with n<5 collapsed to Other; missing values excluded; BCR restricted to [0,1].",
                }
            )
    adjusted = holm_adjust([float(row["p_value"]) for row in results])
    for row, value in zip(results, adjusted):
        row["holm_p"] = value
    return results


def compare_context(indicators: pd.DataFrame, layouts: pd.DataFrame, permutations: int = 9999) -> pd.DataFrame:
    indicators = indicators.assign(parcel_key=indicators["parcel_id"].astype(str).str.lower())
    layouts = layouts.assign(parcel_key=layouts["source_parcel_id"].astype(str).str.lower())
    merged = indicators.merge(
        layouts[["parcel_key", "evidence_sufficient", "primary_label"]],
        on="parcel_key", how="left", validate="one_to_one",
    )
    if merged["primary_label"].isna().any() or len(merged) != len(layouts):
        raise ValueError("The indicator table and layout results must contain the same parcels.")
    sufficient = merged["evidence_sufficient"].eq("Yes")
    evidence_status = pd.Series(np.where(sufficient, "Sufficient", "Insufficient / unclear"), index=merged.index)
    categorical = []
    for column, label in [("land_use", "Statutory land use"), ("subzone", "Subzone")]:
        context = clean_context(merged[column])
        for outcome, groups, values, seed in [
            ("Evidence status", context, evidence_status, 20260727),
            ("Primary layout type among evidence-sufficient parcels", context[sufficient],
             merged.loc[sufficient, "primary_label"], 20260728),
        ]:
            categorical.append({
                "analysis": "Permutation chi-square", "context": label, "outcome": outcome,
                **permutation_chi_square(groups, values, seed=seed, n_perm=permutations),
                "effect_size_name": "bias-corrected Cramer's V",
            })
    for row, adjusted in zip(categorical, holm_adjust([row["p_value"] for row in categorical])):
        row["holm_p"] = adjusted
    return pd.DataFrame(categorical + continuous_tests(merged))
