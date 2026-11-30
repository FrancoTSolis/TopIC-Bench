# Frozen TopIC-Bench Splits (v1)

All splits are defined at the level of **unique structures** before any pretraining upsampling, keyed by stable candidate identifiers (`MAT...`).

- `train.txt`, `val.txt`, `test.txt` — Frozen 80 / 10 / 10 unique-structure splits over the full 7,263-candidate TopIC-Bench pool (`5,811` / `726` / `726` structures; pairwise disjoint).
- `modelled_train.txt`, `modelled_val.txt` — Exact 90 / 10 split (`4,690` / `521` structures) over the 5,211-structure *modelled subset* ($Z \le 83$, excluding Tc, Pm, noble gases, and actinides; $\le 20$ atoms per cell) used for generative pretraining and conditioning. Every identifier in `modelled_val.txt` is contained in `val.txt` so no validation or test structure enters training.
- `novelty_reference_pairs.json` — Frozen reference set of all `5,093` unique `(reduced_formula, sg_number)` pairs spanned by the modelled subset (`spglib`, symmetry tolerance `0.1` Å), together with the allowed element list and empirical atom-count distribution used by the non-generative baselines (`M0`, `M1`) and by novelty evaluation (`scripts/evaluate_benchmark.py`, `mattergen/scripts/baseline_metrics.py`).
