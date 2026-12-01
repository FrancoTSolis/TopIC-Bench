# TopIC-Bench

**TopIC-Bench: A First-Principles Dataset and Benchmark for Topological-Semimetal Interconnect Materials**

Fang Sun*, Yifang Qin*, Wan-Hsuan Lin, Miranda Yang Li, Jason Cong, and Yizhou Sun  
Department of Computer Science, University of California, Los Angeles (UCLA)

---

## Overview

**TopIC-Bench** couples crystal structures of topological semimetal (TSM) candidates from curated symmetry-indicator classifications to two first-principles interconnect screening figures of merit computed under a single documented DFT + Boltzmann-transport protocol:

1. **Cohesive energy** $E_{\mathrm{coh}}$ (eV/atom; thermodynamic robustness / electromigration proxy — **6,760** labels across **7,263** HSPSM/HSLSM candidates).
2. **Resistivity–mean-free-path product** $\rho_0\lambda$ ($\Omega\,\mathrm{m}^2$; constant-mean-free-path Boltzmann transport figure of merit — **2,804** labels).

On top of this dataset, TopIC-Bench defines a **model-agnostic property-guided crystal generation benchmark** with frozen unique-structure splits (`splits/`), a frozen novelty reference (`5,093` unique `(reduced_formula, space_group)` pairs), standardized relaxation + DFT re-evaluation, and five reference methods (**M0–M4**) instantiated across three crystal diffusion backbones (**MatterGen**, **DiffCSP**, and **DiffCSP++**).

Full crystal structure archives, per-structure DFT outputs, and trained model checkpoints are deposited on Zenodo (DOI provided upon publication).

---

## Repository Structure

```text
TopIC-Bench/
├── data/                          # Complete TopIC-Bench v1 dataset (7,263 CIFs + labels) & M4 sweep
│   ├── topic_bench_v1.csv.gz
│   └── generated_m4_composable_sweep.json.gz
├── splits/                        # Frozen v1 unique-structure splits & 5,093-pair novelty reference
│   ├── train.txt / val.txt / test.txt
│   ├── modelled_train.txt / modelled_val.txt
│   └── novelty_reference_pairs.json
├── scripts/                       # Dataset curation, QuantumATK DFT protocol & unified benchmark scorer
│   ├── filter_candidates.py       # Select HSPSM / HSLSM candidates from He et al. (2025)
│   ├── batch_extract_candidates.py
│   ├── compute_properties.py      # LCAO GGA-PBE ground state, bands, DOS & E_coh (QuantumATK X-2025.06)
│   ├── compute_rho_lambda.py      # Boltzmann CMFP / CRTA rho_0 * lambda integral
│   ├── evaluate_benchmark.py      # Unified model-agnostic JSON evaluator (all benchmark metrics)
│   └── si_tables.py               # Regenerate SI sweep & sub-Cu summary tables
├── mattergen/                     # Primary MatterGen instantiation (M0-M4) & analysis scripts
│   ├── mattergen/                 # MatterGen + per-property adapters & composable CFG
│   ├── sampling_conf/composable.yaml
│   └── scripts/                   # Stage 2/3 training, M0-M4 sampling, relaxation, TSM & S.U.N. evaluation
├── baseline_models/               # Drop-in DiffCSP & DiffCSP++ instantiations of the 3-stage protocol
│   ├── DiffCSP/
│   ├── DiffCSP-PP/
│   └── scripts/                   # Dataset conversion, 3-stage training, 4x4 guidance sweeps & analysis
└── results_summary/               # Machine-readable benchmark summary JSONs from the paper
```

---

## Installation

1. **Generative model & evaluation environment** (Python 3.10, PyTorch 2.2 + CUDA 11.8):
   ```bash
   cd mattergen
   pip install -e .
   pip install scikit-learn pyxtal
   ```
   This installs `mattergen`, `mattersim` (v1.2.2), `pymatgen` (2024.10.29), `ase`, and `spglib`.

2. **Additional backbones (`DiffCSP` / `DiffCSP++`)**:
   See `baseline_models/DiffCSP/README.md` and `baseline_models/DiffCSP-PP/environment.yml`.

3. **First-principles evaluation**:
   DFT ground-state and Boltzmann transport calculations use **QuantumATK X-2025.06** (`atkpython`) with GGA-PBE and PseudoDojo Medium basis sets (SG15 Medium fallback). Set `QATK_HOME` to your QuantumATK installation root before invoking the batch DFT scripts.

---

## Reproducing the Benchmark Pipeline

### 1. First-Principles Dataset Protocol (`scripts/`)

```bash
# Phase 1: Ground-state LCAO-DFT, band structure, DOS, and cohesive energy E_coh
atkpython scripts/compute_properties.py candidates/MAT00001504.cif --output-dir results/MAT00001504

# Phase 2: Constant-mean-free-path Boltzmann transport (rho_0 * lambda)
atkpython scripts/compute_rho_lambda.py results/MAT00001504/results.hdf5
```

### 2. Three-Stage Generative Training (`mattergen/scripts/`)

```bash
cd mattergen

# Prepare Stage 2 mixture (Alex-MP-20 + 100x upsampled TSM modelled subset)
python scripts/prepare_tsm_data.py --tsm-upsample 100 --output-dir datasets/tsm_mixed_100x
csv-to-dataset --csv-folder datasets/tsm_mixed_100x --dataset-name tsm_mixed_100x --cache-folder datasets/cache

# Stage 2: Distribution-transfer pretraining -> M2 prior
bash scripts/run_2nd_pretrain.sh

# Inject DFT labels (E_coh and rho_0 * lambda) for the 2,301 dual-labelled entries
python scripts/prepare_finetune_data.py --results-dir ../results --cache-dir datasets/cache/tsm_mixed_100x

# Stage 3: Joint conditioning (M3) and independent per-field dropout / composable guidance (M4)
bash scripts/run_finetune_default.sh
bash scripts/run_finetune_pareto.sh
```

### 3. Candidate Generation: Methods M0–M4

```bash
cd mattergen

# M0: Random symmetry-constrained sampler (1,024 structures)
python scripts/method_random.py --n 1024 --seed 0

# M1: Chemically informed elemental substitution on TSM motifs (1,024 structures)
python scripts/method_substitution.py --n 1024 --seed 0

# M2 (unconditional TSM-adapted prior) & M3 (joint conditioning, gamma = 2.0)
bash scripts/generate_baselines_b2b3.sh

# M4: Composable guidance 4x4 sweep (gamma_E, gamma_rho in {0.5, 1.0, 2.0, 4.0}; 64 each = 1,024)
bash scripts/run_pareto_sweep.sh --model outputs/finetune_pareto --output outputs/pareto_sweep
```

For the **DiffCSP** and **DiffCSP++** instantiations of the identical three-stage protocol and $4 \times 4$ composable-guidance sweep:
```bash
python baseline_models/scripts/prepare_diffcsp_datasets.py --stage 2
python baseline_models/scripts/prepare_diffcsp_datasets.py --stage 3
bash baseline_models/scripts/run_diffcsp_stages.sh
bash baseline_models/scripts/run_diffcsp_pp_stages.sh
bash baseline_models/scripts/run_diffcsp_sweep.sh
bash baseline_models/scripts/run_diffcsp_pp_sweep.sh
```

### 4. Relaxation, DFT Re-evaluation, and Benchmark Scoring

Every generated crystal is relaxed with MatterSim v1.2.2 (`FIRE`, $f_{\max} = 0.05$ eV/Å) and evaluated with the identical QuantumATK DFT protocol:

```bash
# 1. MLFF relaxation + CIF export
python mattergen/scripts/evaluate_generated.py \
    --input mattergen/outputs/pareto_sweep/ecoh_2.0_rho_2.0/generated_crystals.extxyz \
    --output-dir mattergen/outputs/pareto_sweep/ecoh_2.0_rho_2.0/evaluation

# 2. First-principles evaluation & sweep aggregation
bash mattergen/scripts/run_dft_sweep.sh mattergen/outputs/pareto_sweep
python mattergen/scripts/collect_pareto_results.py \
    --sweep-dir mattergen/outputs/pareto_sweep \
    --output mattergen/outputs/pareto_sweep/pareto_front.json

# 3. Unified TopIC-Bench JSON evaluation (validity, uniqueness, novelty, conditioning fidelity,
#    Pareto hypervolume, <Cu / <Ru fractions, plus optional TSM fraction and MP+Alexandria S.U.N.)
python scripts/evaluate_benchmark.py \
    --name M4 \
    --generated "mattergen/outputs/pareto_sweep/ecoh_*_rho_*/generated_crystals.extxyz" \
    --dft-json mattergen/outputs/pareto_sweep/pareto_front.json \
    --out metrics_M4.json
```

Topological-semimetal fraction estimation (`tsm_classifier.py`, `tsm_generation_ratio.py`) and MatterSim-v1-5M convex-hull stability / novelty / S.U.N. evaluation against the 845,997-structure Materials Project + Alexandria reference (`prepare_sun_archive.py`, `evaluate_sun_archive.sh`, `benchmark_quality_table.py`) are provided in `mattergen/scripts/`.

---

## License

Code in this repository is released under the [MIT License](LICENSE). Third-party components adapted in `mattergen/` and `baseline_models/` retain their respective MIT licenses.
