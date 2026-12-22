# Reproduction inputs and checks

## Layout

The spatial input is a vector layer with a declared CRS, parcel IDs and valid building
polygons. The command reprojects to SVY21 (EPSG:3414). For Queenstown, use the
prepared building layer with `MasterPlan_Name` and `Foot_area` in m². Entries with
area below 50 m² are removed before dissolving touching or overlapping footprints.
The frozen ledger requires `parcel_id` and `analysis_included`. For Toa Payoh the
prepared input is already filtered and uses `parcel_id`. A visible mass may
represent several building records. Encode `analysis_included` as `true` or
`false`, not 1/0. For `transition`, the ledger must also contain the original
`layout_label_final`. Each included parcel must match exactly one assignment.

The frozen rules keep the published combined `Insufficient Evidence / Unclear`
output. It contains cases failing the geometric gate and cases for which the
rules cannot support a type. The CSV field `evidence_sufficient` records whether
the archived implementation returned a supported classification. Its value is
distinct from the numerical geometry gate. The ordinal confidence and
heuristic scores in the assignment output are uncalibrated.

The threshold experiment uses the archived perturbation schedule. Numerical
gates in the canonical tests are scaled by ±5% and ±10%. Minimum mass counts,
compound descriptors, the 0.035 tie margin and the 0.01 upper-limit factor floor
retain the original behavior. The zero shift should agree with all frozen labels.

## Context comparisons

The frozen parcel indicator CSV requires `parcel_id`, `land_use`, `subzone`,
`source_simpson_index`, `far`, `bcr_source`, `connectivity_index` (ESPI) and
`public_transit_accessibility` (TNRR). The latter two column names are historical.
Keep the archived row order to reproduce seeded permutation p-values. The
runner joins Queenstown assignments one-to-one, consolidates context groups
under five parcels and excludes BCR values outside [0, 1] from the BCR tests.
The categorical tests use 9,999 permutations by default. Holm correction is
applied separately to the categorical and continuous test families. The CSV
reports fractions and ratios without rounding.

## Professional coding

The runner takes one row per case. Required fields are `case_id`,
`visible_mass_count`, `validation_scope`, `algorithm_primary_label` and
`evidence_sufficient_*` and `primary_label_*`, each with the suffix
`architect` or `planner`. Supply the four conditional descriptor columns with
both suffixes: `descriptor_multi_axial`, `descriptor_polycentric_clustered`,
`descriptor_partial_enclosure` and `descriptor_dispersed`. Binary descriptors
use 0 or 1. Descriptor comparisons use cases both coders labelled
Composite/Irregular. Use a nonnegative integer for the visible mass count.
Cases with fewer than two visible masses are excluded. The runner also
accepts the already filtered paired table.

Blank and whitespace-only ratings are missing, not a category. Each metric
uses complete pairs for that field, so denominators can differ. An explicit
`Insufficient Evidence / Unclear` rating is a valid response. Expert consensus
requires two nonmissing, matching ratings. An absent algorithm label excludes
that row from comparisons with the algorithm, not from inter-rater metrics.
Keep the archived row order for reproduction of the seeded 10,000-draw paired
bootstrap. Exact consensus uses cases on which both experts gave the same
primary label. Agreement and κ describe different properties and are both
reported. Release of case-level coding requires separate permission.

## Building-function evaluation

The building layer requires a CRS, polygons, `height_ag`, `Foot_area`,
`Foot_Perim`, `angle_from_north` and `category`. Preserve the archived row order.
The evaluator uses EPSG:32648 for the proximity graph, fits a single
building–building relation from eight nearest neighbours, and retains three
constant-zero channels from the original experiment to preserve network shape
and initialization. These channels contain no POI observations. Singleton
labels are excluded from splits. The archived splits stratify labelled nodes
into 64% training, 16% validation and 20% test and use seeds derived from 42.
The majority baseline uses the archived pool of known labels. Reported
numbers should be interpreted under this historical protocol. The output
retains `rule_*` for that baseline. For comparison, `train_majority_*` selects
the majority using only the training labels in each split and evaluates it on
the same test rows. Accuracy is a percentage; F1 values are fractions. This
extra comparison does not change the graph, splits or training procedure.
GPU, numerical
library and package changes can affect retraining results.

## Reference totals

| Quantity | Archived value |
| --- | --- |
| Queenstown layouts | 279 parcels, including 220 with an assigned order and 59 Insufficient/Unclear |
| Toa Payoh layouts | 195 parcels, including 145 with an assigned order and 50 Insufficient/Unclear |
| Professional coding | 131 instrument cases, 118 eligible paired cases, 89 exact expert consensuses |
| Inter-rater exact primary order | 75.4% agreement, κ = 0.687 |
| Algorithm vs exact expert consensus | 27.0% agreement, κ = 0.153 |
| Building function | 980 labelled records, 975 retained for evaluation; mean accuracy 39.0% majority, 43.3% MLP and 56.5% graph model |

The geographic inputs and intermediate empirical tables are not included with
this code. The synthetic example supports installation and behaviour checks.
