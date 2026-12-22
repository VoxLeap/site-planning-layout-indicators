"""Command-line entry points for the paper's computational analyses."""

from argparse import ArgumentParser
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .agreement import validate_pairs
from .context import compare_context
from .layout import METRIC_CRS, classify, morphology_features_visual_masses, shifted_classification


def load_buildings(args):
    buildings = gpd.read_file(args.buildings)
    if buildings.crs is None:
        raise ValueError("Building footprints must have a declared coordinate reference system.")
    buildings = buildings.to_crs(METRIC_CRS)
    if buildings[args.id_column].isna().any():
        raise ValueError("The building table contains missing parcel IDs.")
    buildings["parcel_id"] = buildings[args.id_column].astype(str)
    if args.minimum_area is not None:
        area = buildings.geometry.area
        if args.area_column:
            area = pd.to_numeric(buildings[args.area_column], errors="coerce").fillna(area)
        buildings = buildings.loc[area.ge(args.minimum_area)]
    if args.sample_ledger:
        ledger = pd.read_csv(args.sample_ledger, dtype={"parcel_id": str})
        selected = ledger.loc[ledger["analysis_included"].astype(str).str.lower().eq("true"), "parcel_id"]
        buildings = buildings.loc[buildings["parcel_id"].isin(selected)]
        missing = len(set(selected) - set(buildings["parcel_id"]))
        if missing:
            raise ValueError(f"{missing} included parcels in the ledger have no building rows.")
    if buildings.empty:
        raise ValueError("No building rows remain after applying the input filters.")
    return buildings


def run_layout(args):
    features, assignments = [], []
    for parcel_id, group in load_buildings(args).groupby("parcel_id", sort=True):
        parcel = {"scope": args.scope, "source_parcel_id": parcel_id}
        values = morphology_features_visual_masses(group)
        features.append({**parcel, **values})
        assignments.append({**parcel, "building_count": values["n_components"], **classify(values)})
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(features).to_csv(args.output / "features.csv", index=False)
    pd.DataFrame(assignments).to_csv(args.output / "assignments.csv", index=False)


def run_robustness(args):
    id_fields = {"scope": str, "source_parcel_id": str}
    features = pd.read_csv(args.features, dtype=id_fields)
    assignments = pd.read_csv(args.assignments, dtype=id_fields)
    comparison = features.merge(
        assignments[["scope", "source_parcel_id", "primary_label"]],
        on=["scope", "source_parcel_id"], validate="one_to_one",
    )
    if comparison.empty or len(comparison) != len(features) or len(comparison) != len(assignments):
        raise ValueError("Features and assignments must cover the same non-empty set of parcels.")
    rows = []
    for scope, group in comparison.groupby("scope", sort=False):
        for shift in (-0.10, -0.05, 0.0, 0.05, 0.10):
            labels = group.apply(lambda row: shifted_classification(row.to_dict(), shift), axis=1)
            rows.append({
                "scope": scope, "strictness_shift": shift,
                "agreement_with_v21": labels.eq(group["primary_label"]).mean(), "n": len(group),
                "composite_or_irregular_n": labels.eq("Composite/Irregular Layout").sum(),
                "insufficient_or_unclear_n": labels.eq("Insufficient Evidence / Unclear").sum(),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


def run_context(args):
    indicators = pd.read_csv(args.indicators, dtype={"parcel_id": str})
    assignments = pd.read_csv(args.assignments, dtype={"source_parcel_id": str})
    results = compare_context(indicators, assignments, args.permutations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)


def run_agreement(args):
    metrics, confusion = validate_pairs(pd.read_csv(args.pairs, dtype={"case_id": str}))
    args.output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output / "agreement.csv", index=False)
    confusion.to_csv(args.output / "algorithm_consensus_confusion.csv")


def run_graph(args):
    from .graph_evaluation import run_evaluation

    run_evaluation(args.buildings, label_col=args.label_column, out_csv=args.output)


def run_transition(args):
    original = pd.read_csv(args.ledger, dtype={"parcel_id": str})
    original = original.loc[original["analysis_included"].astype(str).str.lower().eq("true")]
    assignments = pd.read_csv(args.assignments, dtype={"source_parcel_id": str})
    joined = original[["parcel_id", "layout_label_final"]].merge(
        assignments[["source_parcel_id", "primary_label"]],
        left_on="parcel_id", right_on="source_parcel_id", validate="one_to_one",
    )
    if joined.empty or len(joined) != len(original) or len(joined) != len(assignments):
        raise ValueError("The ledger and assignments must cover the same non-empty set of parcels.")
    args.output.mkdir(parents=True, exist_ok=True)
    pd.crosstab(joined["layout_label_final"], joined["primary_label"]).to_csv(
        args.output / "layout_transition.csv",
    )
    counts = joined["primary_label"].value_counts().rename_axis("primary_label").reset_index(name="n")
    counts.assign(share=counts["n"] / len(joined)).to_csv(args.output / "layout_distribution.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    layout = commands.add_parser("layout", help="Compute visible-mass features and classify parcel layouts")
    layout.add_argument("--buildings", type=Path, required=True)
    layout.add_argument("--id-column", default="parcel_id")
    layout.add_argument("--area-column")
    layout.add_argument("--minimum-area", type=float)
    layout.add_argument("--sample-ledger", type=Path)
    layout.add_argument("--scope", required=True)
    layout.set_defaults(run=run_layout)
    robustness = commands.add_parser("robustness", help="Repeat the archived threshold perturbation experiment")
    robustness.add_argument("--features", type=Path, required=True)
    robustness.add_argument("--assignments", type=Path, required=True)
    robustness.set_defaults(run=run_robustness)
    context = commands.add_parser("context", help="Compare indicator distributions by land use and subzone")
    context.add_argument("--indicators", type=Path, required=True)
    context.add_argument("--assignments", type=Path, required=True)
    context.add_argument("--permutations", type=int, default=9999)
    context.set_defaults(run=run_context)
    agreement = commands.add_parser("agreement", help="Analyse paired professional coding")
    agreement.add_argument("--pairs", type=Path, required=True)
    agreement.set_defaults(run=run_agreement)
    graph = commands.add_parser("graph", help="Repeat the archived building-function classification experiment")
    graph.add_argument("--buildings", type=Path, required=True)
    graph.add_argument("--label-column", default="category")
    graph.set_defaults(run=run_graph)
    transition = commands.add_parser("transition", help="Tabulate changes from the baseline layout labels")
    transition.add_argument("--ledger", type=Path, required=True)
    transition.add_argument("--assignments", type=Path, required=True)
    transition.set_defaults(run=run_transition)
    for command in (layout, robustness, context, agreement, graph, transition):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
