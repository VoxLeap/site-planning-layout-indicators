# Site Planning Layout Indicators (SPLI)

Research code accompanying Qian Cao, Jielin Chen, Junchao Zhao and Rudi Stouffs,
“From heuristics to data: A parcel-level representation of site planning layouts
from multimodal urban evidence,” *Computers, Environment and Urban Systems*,
131, 102530. [Article and DOI](https://doi.org/10.1016/j.compenvurbsys.2026.102530).

**Noncommercial research only.** See the [SPLI Noncommercial Research
License](LICENSE) for the terms of use and redistribution.

SPLI organizes evidence on building form and function, spatial organization,
functional diversity, accessibility, and development intensity at the parcel scale.
The commands below reproduce specific computational steps in the paper. See
[the input contract](docs/inputs.md) for dependencies on prepared research data
and [the reproduction record](docs/reproduction.md) for the comparison targets.

## Install and run the public example

Clone or download this repository and run the following from its root with Python 3.12.
The example is synthetic and can run offline once dependencies are installed.

```sh
python -m venv .venv
# Activate .venv for your shell before continuing.
python -m pip install .
python -m spli --help
python -m spli layout --buildings examples/buildings.geojson --scope synthetic --output outputs/example
python -m spli robustness --features outputs/example/features.csv --assignments outputs/example/assignments.csv --output outputs/example/robustness.csv
python -m unittest discover -s tests -v
```

## Reproduce paper results with the corresponding inputs

| Command | Starts from | Produces |
| --- | --- | --- |
| `layout` | Parcel-linked building polygons and frozen analysis membership | Visible-mass features, primary labels, heuristic scores, and conditional descriptors |
| `robustness` | Features and assignments from `layout` | Agreement and category counts under the archived threshold shifts |
| `transition` | Original Queenstown sample ledger and new layout assignments | Label transition table and overall distribution |
| `context` | Frozen parcel indicator CSV and layout assignments | Permutation chi-square, Kruskal–Wallis, effect sizes and Holm-adjusted p-values |
| `agreement` | Permissioned table of paired professional codes | Agreement, Cohen’s κ, paired bootstrap intervals and algorithm–consensus confusion table |
| `graph` | Prepared building-morphology layer with observed function labels | Five repeated within-dataset evaluations of the graph model and baselines |

Examples with the file names and column conventions used in the study:

```sh
python -m spli layout --buildings inputs/queenstown-buildings.geojson --id-column MasterPlan_Name --area-column Foot_area --minimum-area 50 --sample-ledger inputs/parcel_sample_ledger.csv --scope internal_queenstown --output outputs/queenstown
python -m spli layout --buildings inputs/toa-payoh-eligible-buildings.geojson --scope external_toa_payoh --output outputs/toa-payoh
python -m spli robustness --features outputs/queenstown/features.csv --assignments outputs/queenstown/assignments.csv --output outputs/queenstown-robustness.csv
python -m spli transition --ledger inputs/parcel_sample_ledger.csv --assignments outputs/queenstown/assignments.csv --output outputs/transition
python -m spli context --indicators inputs/all_strict_parcel_metrics.csv --assignments outputs/queenstown/assignments.csv --output outputs/context.csv
python -m spli agreement --pairs inputs/paired-codes.csv --output outputs/agreement
python -m pip install ".[graph]"
python -m spli graph --buildings inputs/labelled-building-morphology.geojson --output outputs/graph-runs.csv
```

For a CPU-only graph environment, install the CPU build of PyTorch before the
graph extra: `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`.
The verification run used one OpenMP thread. Set `OMP_NUM_THREADS=1` in your shell
before running the graph command to use the same thread setting.

The layout and robustness commands operate on prejoined building records. The
context command begins with the archived parcel indicators, including diversity,
FAR, BCR and the two accessibility measures. Historical GIS joins, network/data
snapshots, hand-prepared inputs and all figure-generation pipelines are outside
the current reproduction package. The graph scores describe attribute completion
within one dataset under repeated random node splits. Spatially independent
transfer requires additional evaluation.

The `spli.indicators` module exposes the paper's formulas for function shares,
Simpson diversity, FAR, BCR, service proximity and transit reachability. It
accepts already prepared areas, facility distances and counts, with service
weights and radius supplied by the caller.

## Data access and citation

This code package includes synthetic geometry for the smoke test. Access to the
empirical inputs depends on their source licences and permissions. The article's
data availability statement governs access to the study data. Consult the
corresponding author for material that is absent from the public deposit and for
permission to share any restricted input.

Please cite the article when using the methods or study results. The included
`CITATION.cff` records the article and software metadata.

## License

Copyright (c) 2026 National University of Singapore (NUS) and Qian Cao.

You may run, modify and share this code for noncommercial research. Keep
the copyright notice and [license](LICENSE) with any copies, mark changes
and share modified versions under the same terms. Commercial use requires
separate prior written permission from the copyright holders.

These terms cover the original code, tests, documentation and synthetic
example. They do not grant rights to the paper, empirical data or third-party
dependencies.
