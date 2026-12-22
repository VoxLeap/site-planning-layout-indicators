# Site Planning Layout Indicators (SPLI)

Research code accompanying Qian Cao, Jielin Chen, Junchao Zhao and Rudi Stouffs (2027),
“From heuristics to data: A parcel-level representation of site planning layouts
from multimodal urban evidence,” *Computers, Environment and Urban Systems*,
131, 102530. [Article and DOI](https://doi.org/10.1016/j.compenvurbsys.2026.102530).

SPLI organizes evidence on building form and function, spatial organization,
functional diversity, accessibility, and development intensity at the parcel scale.

**Available here:** a synthetic geometry example and a [Dover research
sample](examples/dover/README.md) with 17 parcel records from one Queenstown
subzone. The sample contains rounded indicators and layout features, not
source maps. The full study datasets, expert ratings and trained models
are not distributed here.

[Input specifications](docs/inputs.md) · [Reproduction record](docs/reproduction.md) ·
[Release notes](CHANGELOG.md) · [Noncommercial research license](LICENSE)

## Install and run the public example

From the repository root, create a virtual environment with Python 3.12:

| Shell | Create | Activate |
| --- | --- | --- |
| Windows PowerShell | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| macOS / Linux | `python3.12 -m venv .venv` | `source .venv/bin/activate` |

Then run the commands below. The example works offline after installation.

```sh
python -m pip install .
python -m spli --help
python -m spli layout --buildings examples/buildings.geojson --scope synthetic --output outputs/example
python -m spli robustness --features outputs/example/features.csv --assignments outputs/example/assignments.csv --output outputs/example/robustness.csv
python -m unittest discover -s tests -v
```

Check `outputs/example/assignments.csv`: the two separate footprints in
`demo-a` yield **Approximate Symmetry**. The overlapping footprints in
`demo-b` merge into one visible mass and yield **Insufficient Evidence / Unclear**.
The robustness table has five rows; the zero-shift agreement should be 1.0.

## Reproduce the Dover classification

After installation, run this command from the repository root:

```sh
python -m examples.dover.check
```

The script checks all 17 labels and reports five threshold shifts.
It starts from derived features. It does not reconstruct building footprints
or replicate comparisons across planning areas. See the [data dictionary and
expected results](examples/dover/README.md).

## Analysis commands

| Command | Starts from | Produces |
| --- | --- | --- |
| `layout` | Parcel-linked building polygons and frozen analysis membership | Visible-mass features, primary labels, heuristic scores, and conditional descriptors |
| `robustness` | Features and assignments from `layout` | Agreement and category counts under the archived threshold shifts |
| `transition` | Original Queenstown sample ledger and new layout assignments | Label transition table and overall distribution |
| `context` | Frozen parcel indicator CSV and layout assignments | Permutation chi-square, Kruskal–Wallis, effect sizes and Holm-adjusted p-values |
| `agreement` | Permissioned table of paired professional codes | Agreement, Cohen’s κ, paired bootstrap intervals and algorithm–consensus confusion table |
| `graph` | Prepared building-morphology layer with observed function labels | Five within-dataset evaluations, including the archived and training-only majority baselines |

The following commands are templates for prepared inputs. The `inputs/`
directory is deliberately absent. See [input specifications](docs/inputs.md)
for the required fields before substituting your own files.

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

For study data enquiries, see the [article's data availability statement](https://doi.org/10.1016/j.compenvurbsys.2026.102530)
and contact the corresponding author. Third-party data remain subject to
their providers' licences and permissions. The software license does not
authorize redistribution of those data.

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
