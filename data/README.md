# TopIC-Bench Data Release (v1)

- `topic_bench_v1.csv.gz` — Complete TopIC-Bench v1 dataset (`7,263` topological-semimetal candidate crystals, `6,760` with `e_coh`, `2,804` with `rho0_lambda`; `5,211` in the modelled subset with `5,118` `e_coh` and `2,301` dual labels), matching the exact record schema of Supplementary Information Table S3:
  - `material_id`: stable candidate identifier (`MAT...`)
  - `mp_id`, `icsd_id`: Materials Project / ICSD provenance identifiers
  - `formula`: reduced chemical formula
  - `structure`: crystal structure in CIF format
  - `topo_class`: symmetry-indicator class (`HSPSM` or `HSLSM`)
  - `space_group`, `sg_number`: Hermann–Mauguin symbol and space-group number (`1`–`230`)
  - `n_atoms`: atoms per unit cell
  - `e_hull`: tabulated energy above hull in eV/atom (where available)
  - `e_coh`: DFT cohesive energy in eV/atom (this work)
  - `e_coh_flag`: `1` if affected by the open-$4f$ lanthanide isolated-atom reference artefact (SI Section S2.5), else `0`
  - `rho0_lambda`: Boltzmann constant-mean-free-path transport figure of merit in $\Omega\,\mathrm{m}^2$ (this work)
  - `rho0_status`: `ok`, `insulating`, or `pending`
  - `split`: frozen unique-structure split (`train`, `val`, or `test`)
- `generated_m4_composable_sweep.json.gz` — All `1,024` generated candidates from the $4 \times 4$ composable-guidance sweep (`M4`), including guidance scales $(\gamma_E, \gamma_\rho)$, MatterSim-relaxed CIF structures, and QuantumATK DFT `dft_cohesive_energy` and `dft_rho0_lambda` evaluations.
