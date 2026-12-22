# Dover | Parcel-level research sample

[Download the JSON sample](parcels.json) · [Study DOI](https://doi.org/10.1016/j.compenvurbsys.2026.102530)

This extract covers all 17 eligible study parcels assigned to Dover, one
planning subzone in Queenstown, Singapore. It is not a census of Dover and
is not representative of Queenstown. Dover was selected to illustrate
several layout orders as well as an unresolved case in a small sample.

## Run the check

Install the package as described in the [repository README](../../README.md).
From the repository root, run:

```sh
python -m examples.dover.check
```

[The check](check.py) recomputes the primary labels from rounded features.
It compares them to the archived algorithm outputs, not to human judgements.
Expect five Axis-Guided, five Mixed, two Approximate Symmetry, two Centripetal
and two Composite/Irregular cases. One case is Insufficient Evidence / Unclear.
The numbers of unchanged labels at −10%, −5%, 0%, +5% and +10% are
**13, 13, 17, 13 and 12** respectively (denominator: 17).

All 17 parcels passed the positive-area test. The checker passes a positive
constant to that Boolean gate because the area itself is not distributed.
The constant is not a measurement. The five indicators below are archived
outputs for descriptive analysis, not predictors in the classification.

## Scope and preparation

The study's strict parcel indicator table was joined one-to-one to the
visible-mass features and algorithm assignments. Only the subzone DOVER
was retained. Records were sorted by visible mass count and symmetry, and
assigned new sample IDs. Original identifiers, coordinates, areas, polygons,
individual building attributes and professional ratings are omitted.
Rounded values and new IDs reduce detail but do not guarantee anonymity.

## Fields

The JSON object contains `subzone`, `study_doi` and a `records` array.
Each record represents one parcel. Zero is a numeric value, not a missing code.

| Record key | Meaning |
| --- | --- |
| `sample_id` | Local record key; not an official parcel identifier |
| `primary_label` | Archived classifier output for the parcel |
| `evidence_sufficient` | Yes if an order was assigned; No includes cases with no supported order. This field is not the initial geometry gate. |
| `features` | Inputs to the decision rules, rounded to four decimals except for the integer count |
| `indicators` | Derived study measures, rounded to three decimals |

| Feature | Definition |
| --- | --- |
| `n_components` | Number of visible polygon masses after footprint union |
| `symmetry` | Best weighted reflection match across the two principal axes |
| `axis_strength` | Normalized difference of the principal centroid variances |
| `orientation_consistency` | Weighted axial orientation concentration |
| `uniformity` | Combined area, orientation and spacing regularity |
| `enclosure` | Angular coverage adjusted for central space and radial variation |
| `cluster_strength` | Reduction in dispersion for two clusters, penalized for imbalance |
| `dispersion` | Centroid spread normalized by spread and footprint scale |
| `area_cv` | Coefficient of variation of mass areas |
| `spacing_cv` | Area-weighted coefficient of variation of nearest-neighbour spacing |
| `angular_coverage` | One minus the largest angular gap as a fraction of a circle |
| `central_void` | Minimum divided by maximum centroid radius |

Features other than the count are dimensionless. See [layout.py](../../spli/layout.py)
for the exact implementation, including defaults for small mass counts.

| Indicator | Interpretation |
| --- | --- |
| `simpson_index` | Functional diversity based on footprint shares (0–1) |
| `far` | Floor area ratio, not a percentage |
| `bcr` | Building coverage ratio, not a percentage |
| `espi` | Essential-service proximity index, weighted score |
| `tnrr` | Transit-network reachability ratio (0–1) |

## Data access and attribution

Source: Cao, Chen, Zhao & Stouffs, *Computers, Environment and Urban Systems*,
131, 102530. Cite the [article](https://doi.org/10.1016/j.compenvurbsys.2026.102530)
when discussing the sample. The [software license](../../LICENSE) does not
cover the empirical JSON file. No separate data license is granted here.
For permissions and additional study inputs, contact the corresponding author.
