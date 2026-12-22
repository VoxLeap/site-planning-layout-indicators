# Reproduction record

This package preserves the numerical behavior of the archived rule set used
for the reported 279-parcel Queenstown and 195-parcel Toa Payoh analyses.

| Component | Source in the research archive | Check |
| --- | --- | --- |
| Layout features, visible masses and scores | Frozen rule module and visible-mass wrapper | Compare parcel IDs, visible-mass counts, evidence flags and final labels |
| Threshold perturbations | Archived ±5% and ±10% runner | Compare all five rows per area, including zero shift |
| Transition audit | Frozen parcel ledger joined to published-run assignments | Check the destinations of the 132 former Flexible parcels |
| Contextual comparisons | Statistics routines in the hierarchy analysis | Compare 4 categorical and 10 continuous rows, including effect sizes and adjusted p-values |
| Professional coding | Normalized and vectorized validation routines | Compare 17 metrics, their denominators and interval endpoints using the eligible paired table |
| Building function | Graph evaluation script linked to the archived per-run results table | Check the five split sizes, class counts, mean accuracy, macro-F1 and weighted-F1 |

Contextual and agreement checks depend on archived row ordering where
resampling is seeded. The graph experiment depends on building order, seeded
data splits, a single adjacency relation and the original training budget.
Numerical results for the graph can vary with hardware and library versions.

## Local verification

The source package was built and tested in a fresh Python 3.12 virtual
environment on Windows. With the archived inputs, all 474 parcel assignments,
10 threshold-perturbation records, 14 contextual test rows, and 17 agreement
metrics matched the corresponding archived results. The transition audit
recovered all 132 former Flexible parcels.

The five-run CPU retraining check used PyTorch 2.6.0+cpu, PyTorch Geometric 2.7.0,
scikit-learn 1.5.1 and one OpenMP thread. It recovered 980 labelled buildings,
975 evaluation records in 25 eligible classes and 624/156/195 labelled samples
in each train/validation/test split. Mean graph accuracy was 56.5%, matching
the published rounded accuracy. Individual splits produced different scores.

| Metric | Published | CPU rerun |
| --- | ---: | ---: |
| Majority baseline accuracy | 39.0% | 39.0% |
| Morphology-only MLP accuracy | 43.3% | 43.9% |
| Graph accuracy | 56.5% | 56.5% |
| Graph macro-F1 | 0.22 | 0.227 |
| Graph weighted-F1 | 0.50 | 0.503 |
