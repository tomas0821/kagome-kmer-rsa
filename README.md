# Straight k-mer random sequential adsorption on the kagome and Lieb lattices: code and data

Code and per-sample data for the manuscript *Jammed states of straight rods that do not percolate: random sequential
adsorption on the kagome and Lieb lattices* (T. Rojas, in preparation for J. Stat. Mech.: Theory Exp.).

Archived on Zenodo: [10.5281/zenodo.25126732](https://doi.org/10.5281/zenodo.25126732) always resolves to the latest
version. Versions: v1.3.1, [10.5281/zenodo.25438670](https://doi.org/10.5281/zenodo.25438670) (cited in the paper), the same data with the figure code of the revised paper: figure 3
now includes the cluster statistics as panels (c) and (d) (`figs/clust_panels.py`, replacing `figs/fig_sm.py` and figure
S1), figure 1 has a panel (g) on what wrapping means, and `verify_constructions.py` checks every length that
`theory/constructions.py` builds (kagome k = 2 to 10, Lieb k = 2 to 9); v1.3.0,
[10.5281/zenodo.25434754](https://doi.org/10.5281/zenodo.25434754), which adds stage S9 (`code/prod_S9.sh`): kagome k = 6 at
L = 16384, cluster statistics of the k = 6 jammed state that do not use wrapping (`kclust.py`, `analysis/clust_fit.py`,
table S4, then figure S1) and the contact degree of bond needles (`kp_contacts.py`, figure 5(a), (b)); v1.2.0,
[10.5281/zenodo.25260566](https://doi.org/10.5281/zenodo.25260566), which adds the coverage ratios with the parent lattice at k/2
(`analysis/ratio_fit.py`, figure 6(c), table S3) and the sensitivity of the decay-length fits
(`analysis/efold_sens.py`); v1.1.0, [10.5281/zenodo.25133059](https://doi.org/10.5281/zenodo.25133059), which adds the
Lieb runs for k = 9 to 19 (stage S2b, `code/prod_S2b.sh`);
v1.0.0, [10.5281/zenodo.25126733](https://doi.org/10.5281/zenodo.25126733).

Straight rigid k-mers are deposited by random sequential adsorption (isotropic over the lattice's line directions,
non-overlap the only rule) until the lattice is exactly jammed, and the jammed state is tested for a wrapping cluster on
periodic tori. On the kagome lattice the jammed state percolates for k ≤ 5, while for every k ≥ 6 tested the
probability that it wraps falls towards zero as the system grows (finite-size scaling up to 8192 × 8192 grid sites,
and 16384 × 16384 for k = 6);
on the Lieb lattice only k = 3 percolates among the lengths simulated (k = 2 to 19 and seven lengths from 20 to 128). Controls cover the square, triangular, checkerboard
and honeycomb (zigzag) lattices and bond needles on the square lattice with and without crossings.

## Contents

| path | what |
|---|---|
| `code/kmer_rsa.py` | RSA to exact jamming (random attempts, then exponential clocks over all available placements); Newman–Ziff union-find with displacement vectors for wrapping; cluster statistics |
| `code/run.py` | resumable parallel driver, one CSV row per sample |
| `code/cf2.py`, `honey.py`, `dil.py`, `kp.py`, `ctrl.py`, `contacts.py`, `s5.py`, `site_pc.py` | control models and observables: cross-wrapping classes, honeycomb zigzag rods, random dilution, bond needles, control lattices, contact statistics, anisotropic deposition, site thresholds |
| `code/kclust.py`, `kp_contacts.py` | stage S9: cluster statistics of the jammed state (mean size of the finite clusters, second-moment correlation length, cluster-size histogram; same seeds as `run.py`, so the same samples), and contact statistics of jammed bond needles |
| `code/theory/` | exact periodic constructions (section 4 of the paper): `constructions.py` builds them and checks them with its own lattice, jamming and cluster routines (`lat.py`); `code/verify_constructions.py` repeats the checks with the production routines |
| `code/xcheck.py`, `validate.py`, `t_honey.py`, `t_cf2.py`, `indep_dimer.py` | tests: union-find against breadth-first search, literature values, an independent dimer code |
| `code/prod_S*.sh` | the production stages exactly as run |
| `code/analysis/` | summaries, fits and tables |
| `code/figs/` | figures: `fig_data.py` (data plots, Figs. 3, 5, 6), `clust_panels.py` (Fig. 3(c), (d)), `fig_schematic.py` (vector versions of Figs. 1, 2, 4; Fig. 1(g) exists only as a render), `fig_ovito.sh` (OVITO renders of Figs. 1, 2, 4 used in the paper) |
| `data/prod/` | per-sample production data, stage by stage, with the derived JSON files and `code_hashes.txt` per stage |
| `figures/`, `tables/` | the paper's figures and LaTeX tables as generated |

## Data

Each `data/prod/<stage>/<lattice>_k<k>_M<M>.csv` holds one row per independent sample (lattice of M × M grid sites,
periodic). Main columns: `seed`; `theta_J`, the jamming coverage; `wrap_e`, 1 if the jammed state has a cluster that
wraps the torus in either direction (averaged over samples this is R_e); `theta_wrap_e`, the coverage at which a
wrapping cluster first appears during deposition; `Pmax`, the fraction of all sites in the largest cluster;
`n_kmers`; `f_d0`–`f_d2`, the fraction of k-mers in each direction. A value of −1 means not computed in that run;
the remaining columns are diagnostics described in `code/kmer_rsa.py`.

**Use `wrap_e` only.** The direction-resolved flags `wrap_b`, `wrap_u`, `wrap_v` and `theta_wrap_b` are not valid on
the 60° kagome torus. Cross-wrapping is computed separately by `code/cf2.py`.

Derived files: `summary.json` (from `analysis/collect.py`), `pc_fit.json`, `s5_fit.json`, `ratio_fit.json`,
`efold_fit.json`, `efold_sens.json`, `firstwrap_check.json`, `clust_fit.json`.

Stage S9 files (`kclust.py`) carry the same columns plus `chi` (sum of s² over the clusters other than the largest,
per site), `m2`, `r2` (sums of s² and s²R_s² over the clusters that do not wrap; R_s is the radius of gyration in
lattice spacings), `m2x`, `r2x` (the same without the largest cluster), `nwrapc`, `smax`, `nclus` and `hist` (cluster
counts in bins 2^b ≤ s < 2^(b+1) sites, largest excluded, separated by `;`). The second-moment correlation length is
ξ₂² = Σ r2 / (2 Σ m2). `S9/clust/` recomputes S2 samples (same seeds); `S9/kagome_k6_M16384.csv` is new. Planning-phase exploration runs are not included and were never pooled with
these data.

## Reproducing

Python 3.12 with numpy 2.5, numba 0.68, scipy 1.18 and matplotlib 3.11 (the versions used). Figures 1, 2 and 4 also
need OVITO 3.17 (`pip install ovito`); headless rendering needs `libOpenGL.so.0` on `LD_LIBRARY_PATH`.

```bash
cd code
export NUMBA_NUM_THREADS=1
python xcheck.py && python validate.py && python t_honey.py && python t_cf2.py   # tests
(cd theory && python constructions.py) && python verify_constructions.py        # exact constructions, two codes
# one production run: LAT K1 K2 X M NSAMP WORKERS OUT [--nocf] [--n1 3.0] [--a A]
python run.py kagome 6 6 0 2048 400 6 ../data/prod/S2/kagome_k6_M2048.csv --nocf
bash prod_S2.sh                                                                  # a full stage (see each script)
python analysis/collect.py ../data/prod ../data/prod/summary.json
python analysis/pc_fit.py ../data/prod ../data/prod/pc_fit.json
python analysis/ratio_fit.py ../data/prod/summary.json ../data/prod/ratio_fit.json
python analysis/efold_fit.py ../data/prod/summary.json ../data/prod/efold_fit.json
python analysis/efold_sens.py ../data/prod/summary.json ../data/prod/efold_sens.json
python analysis/clust_fit.py ../data/prod ../data/prod/clust_fit.json
python analysis/s5_fit.py ../data/prod ../data/prod/s5_fit.json ../figures
python analysis/tables.py ../data/prod/summary.json ../tables
python analysis/sm_tables.py ../data/prod ../tables
python figs/fig_data.py ../data/prod/summary.json ../figures          # also reads clust_fit.json next to summary.json
bash figs/fig_ovito.sh            # Figs. 1, 2, 4 (set PY_SIM, PY_OVITO, OVITO_LIBGL for your machine)
```

`run.py` appends to its CSV and skips sample indices already present, so an interrupted run resumes. Seeds are derived
from the run parameters, so a rerun reproduces the same samples. The sampler used for the production data is
`code/kmer_rsa.py` with sha256 `007adfa1511394ca35d9671b228db007f5d1012a99f311260093f60461a9a75b`.

## Licence

Code: MIT (`LICENSE`). Data, figures and tables: CC BY 4.0 (`data/LICENSE.md`).
