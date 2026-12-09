# PQSecAgg: Post-Quantum Secure Aggregation for Federated IoT Attack Classification

Code and results for the article:

> R. Badreddine, A. Gülçiçek, R. Perente, M. A. A. Mahmoud, M. Tosun, Ş. Bahtiyar.
> **PQSecAgg: A Post-Quantum Secure Aggregation Scheme for Federated Attack Classification on Resource-Constrained IoT Devices.**
> *Journal of Cybersecurity and Privacy* **2026**, *6*(6), 215.
> [Read the paper](https://www.mdpi.com/2624-800X/6/6/215) · [doi:10.3390/jcp6060215](https://doi.org/10.3390/jcp6060215)

PQSecAgg combines ML-KEM-768, ML-DSA-65, Shamir secret sharing and pairwise masking so that a federated server only learns the aggregate of the client updates. It is evaluated on CICIoT2023 (8 classes, 10 clients, 50 rounds) against FedAvg, FedProx, SCAFFOLD, FedMedian and Flower SecAgg.

## Results

Round 50, mean ± SD over seeds 42, 52, 62, 72 and 82:

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| FedAvg | 0.8189 ± 0.0061 | 0.6168 ± 0.0136 | 0.6235 ± 0.0173 |
| FedProx | 0.8133 ± 0.0013 | 0.6091 ± 0.0100 | 0.6149 ± 0.0170 |
| SCAFFOLD | 0.8182 ± 0.0052 | 0.6142 ± 0.0111 | 0.6183 ± 0.0112 |
| FedMedian | 0.8156 ± 0.0023 | 0.6149 ± 0.0118 | 0.6178 ± 0.0131 |
| Flower SecAgg | 0.8147 ± 0.0018 | 0.6192 ± 0.0112 | 0.6230 ± 0.0127 |
| PQSecAgg | 0.8173 ± 0.0044 | 0.6178 ± 0.0117 | 0.6220 ± 0.0148 |

Serialized application payload relative to FedAvg: PQSecAgg 1.057×, Flower SecAgg 2.006×.

## Repository layout

| Path | Contents |
|---|---|
| `src/`, `models/`, `utils/` | Flower apps, aggregators, model, preprocessing |
| `SecAgg/` | Native post-quantum secure aggregation (C) and Python bindings |
| `configs/` | Experiment configurations |
| `run_app.py` | Runs one experiment |
| `tools/final_revision_experiments.py` | Runs the full set of paper experiments |
| `tools/verify_paper_results.py` | Recomputes the paper's numbers from the raw logs |
| `analysis/` | Secondary analyses and figure generation |
| `results/paper_final/` | Frozen run logs, configs, statistics and tables used in the paper |
| `results/resource_reanalysis_v2/` | Communication, compute, memory and convergence analyses |
| `Figures/results_final_publication/` | Data figures in their publication style |
| `tests/` | Test suite |

## Installation

Tested with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The published runs were CPU-only.

## Reproducing the paper

### 1. Check the reported numbers (no dataset, a few seconds)

```bash
python tools/verify_paper_results.py
```

Recomputes the classification table, dropout statistics and threshold sensitivity from the per-run logs and fails if they differ from the frozen summaries.

### 2. Regenerate the data figures (no dataset)

```bash
python analysis/final_paper_figures/generate_publication_figures.py
```

- Run it inside a git clone, not a ZIP download.
- The script refuses to run if any input file differs from the one used for the paper.
- Arial is used when installed; otherwise Liberation Sans or Arimo.
- It overwrites `Figures/results_final_publication/`.

`analysis/convergence_analysis/` and `analysis/resource_model_v2/` rebuild the secondary analyses from the same logs. They rewrite timestamps and hashes under `results/resource_reanalysis_v2/`; use `git restore results` to discard that.

### 3. Build the native library (needed for PQSecAgg)

Requires CMake 3.16+, a C compiler, libsodium, OpenSSL and [liboqs](https://github.com/open-quantum-safe/liboqs).

Linux (tested with liboqs 0.15.0):

```bash
sudo apt install build-essential cmake ninja-build libsodium-dev libssl-dev
git clone --depth 1 --branch 0.15.0 https://github.com/open-quantum-safe/liboqs.git ../liboqs
cmake -S ../liboqs -B ../liboqs/build -GNinja -DBUILD_SHARED_LIBS=ON -DOQS_BUILD_ONLY_LIB=ON
cmake --build ../liboqs/build
sudo cmake --install ../liboqs/build && sudo ldconfig

cmake -S SecAgg -B SecAgg/build -DCMAKE_BUILD_TYPE=Release
cmake --build SecAgg/build -j
```

Windows (Visual Studio 2022 and [vcpkg](https://github.com/microsoft/vcpkg)):

```powershell
vcpkg install libsodium liboqs openssl --triplet x64-windows
cmake -S SecAgg -B SecAgg/build -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake"
cmake --build SecAgg/build --config Release
```

The default reconstruction threshold is 7. Builds for 6 and 8 are produced too and are selected with `SECAGG_BRIDGE_VARIANT=t6` or `t8`.

### 4. Get the dataset

Download [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) and put the 63 merged CSV files (`Merged01.csv` to `Merged63.csv`) in `data/MERGED_CSV/`. To confirm you have the same files (Git Bash on Windows):

```bash
cd data/MERGED_CSV && sha256sum -c ../../docs/ciciot2023_sha256.txt
```

The dataset is not redistributed here. Please cite its authors: Neto et al., *Sensors* 2023, 23(13), 5941, [doi:10.3390/s23135941](https://doi.org/10.3390/s23135941).

### 5. Rerun the experiments

A single run:

```bash
python run_app.py --config configs/app_config_secagg.json
```

The full set (all six methods, five seeds, ten dropout seeds):

```bash
python tools/final_revision_experiments.py --priority 6
```

Output goes to `results/final_revision/`, leaving the frozen results untouched. Compare `statistics/main_summary_statistics.csv` there with the one in `results/paper_final/`. Each 50-round run took 16 to 20 minutes on a 32-thread desktop CPU, so allow many hours for the full set. Completed runs are skipped on restart.

## What to expect from a rerun

- Seeds fix the data sampling, partitioning, client profiles and dropout patterns. Metrics may still differ slightly across machines and library builds.
- Keys are generated fresh on every run.
- Timings depend on hardware. Device heterogeneity, energy and memory figures come from an analytical model, not from physical devices.
- The experiment environment is recorded in `results/paper_final/manifest/experiment_manifest.json`.
- `results/resource_reanalysis_v2/communication_accounting_audit/` is provided as frozen output; no script here regenerates it.

## Tests

```bash
python -m pytest -q
```

## Citation

```bibtex
@article{badreddine2026pqsecagg,
  author  = {Badreddine, Racha and G{\"u}l{\c{c}}i{\c{c}}ek, Asude and Perente, Rampia and Mahmoud, Mohamed Ahmed Abdelsattar and Tosun, Mustafa and Bahtiyar, {\c{S}}erif},
  title   = {{PQSecAgg}: A Post-Quantum Secure Aggregation Scheme for Federated Attack Classification on Resource-Constrained {IoT} Devices},
  journal = {Journal of Cybersecurity and Privacy},
  year    = {2026},
  volume  = {6},
  number  = {6},
  pages   = {215},
  doi     = {10.3390/jcp6060215}
}
```

## License

MIT. See `LICENSE`.
