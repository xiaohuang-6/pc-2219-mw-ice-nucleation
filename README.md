# PC-2219 — Analytical Theory, Stochastic Cross-Checks, and Primary-Source Audit of the Forward-Flux vs Umbrella-Sampling Ice Nucleation Rate Discrepancy in mW Water

**Partial result** toward OpenRSI Physics Commons problem **PC-2219 (`PC-002219`)** (*"Why do two methods give ice formation rates in one water model that differ by roughly four to six orders of magnitude?"*, card source [`arXiv:1611.06456`](https://arxiv.org/abs/1611.06456), Sosso et al., *Chem. Rev.* **116**, 7078–7116, 2016).

## Quick Verification

```bash
export PYTHONDONTWRITEBYTECODE=1
./verify.sh
```

`./verify.sh` refuses `PYTHONOPTIMIZE` / `python3 -O`, compiles and executes the zero-dependency ISO C++17 cross-check (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) against committed `data/crosscheck_results.json`, validates all physics/audit/Arb-interval invariants across `data/*.json`, executes **35 adversarial tamper tests** (including math, Markov row sums, MC empty-move injection, hardcoded audit booleans, inverted Arb intervals, revision-1/2 withdrawal & anti-fusion invariants, and SHA-256 manifest tampering), checks `PYC_COUNT=0`, and verifies every digest in `manifest.json`.

To recompute all theorems, the dynamic literature audit, and the C++17 cross-check from scratch:

```bash
python3 -B scripts/check_all.py --recompute --skip-manifest
```

## Key Findings (Summary)

| Component | Script / Data | Core Quantitative Result |
|---|---|---|
| **Theorem 1** (jFFS vs cFFS Markov chain) | `scripts/prove_theorem_1.py`, `data/results_t1.json` | Exact 3-slab factorization, Eq. (A12) history dependence; 4-slab exact `1209/40000 = 0.030225` (C++17 400k MC: `0.030413 ± 0.000382`, `z=0.49`); 8-slab boundary-only cFFS underestimates by **`5.9140`** decades. On Haji-Akbari (2018) mW Tab. II: `jFFS - cFFS` = **`+2.4707 ± 0.2680`** (`9.22σ`) at `230 K`, **`+0.9440 ± 0.1822`** (`5.18σ`) at `215 K`, but only **`+0.2929 ± 0.2790`** (`1.05σ`) at `220 K` (`7.17%` of `RD12_FG - Li11`). |
| **Theorem 2** (CNT/aCNT, curvature, shell, `P(n_max)`) | `scripts/prove_theorem_2.py`, `data/results_t2.json` | Exact elasticities `(3, -2, -2)`; `240 K` `ζ=0.2` curvature shift = **`2.8887`** dec; monotone relabelling (`85→150`, `114→200`) leaves barrier/rate invariant (`0` dec; `220 K` cluster-def budget entry **withdrawn**); credits R&D12 Sec. III.A (III.1) p. 7 Li-OP fit (`34.9 mJ/m²` fixed-$\Delta\mu$ caveat vs joint unconstrained `(20.8 mJ/m², 81.52 K)`: `ΔG* = 36.366 kBT`, `log10 J = 24.064`, separated from fixed-`118 K` sweep); extreme-value `log10(1400) = 3.1461` dec (**unverified hypothesis** without raw R&D12 code); Gispen (2024) PNG-verified Table II (`|Δμ|=0.62,0.50,0.38`) reproduces Table I to `< 0.4 kBT` and interpolates `220 K` to `ΔG* = 29.972 kBT`, `log10 J = 26.682`. |
| **Theorem 3** (1D Ising stacking disorder) | `scripts/prove_theorem_3.py`, `data/results_t3.json` | Exact DP vs `2^k` brute-force err `8.17e-80` (C++17: `5.60e-19`); `240 K`, `N=550`, `γ_sf = 0.11 mJ/m²`: `ΔG_sf = -9.616 kJ/mol` (`+2.093` dec, `⟨c⟩ = 0.4523`; C++17 2M-step MH: `0.451968 ± 0.000371`, `acc=0.905`, `z=0.83`); `220 K`, `N=114` max entropy boost **`≤ 1.505`** dec (`γ_sf = 0`). |
| **Theorem 4** (2-channel flux & non-FFS `J0` audit) | `scripts/prove_theorem_4.py`, `data/results_t4.json` | Exact `J_exact = J_1 + J_2 ≥ max(J_1, J_2)` at `k_r = 0`; finite-sample extinction at `δG_early = 5.5 kBT`: `P_ext(M=1000) = 0.01693` (C++17 200k MC: `0.01708 ± 0.00034`, `z=0.43`); across 10 **non-FFS** mW entries (`1` fixed input; **`0` FFS**), `log10 J_0 ∈ [39.480, 40.077]` (span `0.597` dec — **withdrawn** as an FFS-vs-US exclusion). |
| **Theorem 5** (28-row meta-analysis & budget) | `scripts/prove_theorem_5.py`, `data/results_t5.json` | `220 K`: `RD12_FG - Li11 = 4.083`, `RD12_Ih - Li11 = 6.481`, `HA18_jFFS = 24.867 ± 0.245`, `Russo14 CNT = 26.458 ± 0.713` (`χ²=0.14`); `240 K`: `HA18_jFFS CNT extrap = -6.532 ± 0.348` (`χ²/dof=23.3`, caveat noted) vs `Li11 = -6.777` vs `Cheng18 mixed = -0.5` (`6.254` dec gap). |
| **Primary-source audit** | `scripts/audit_literature.py`, `data/audit_report.json` | `12` calculated (`6` programmatically flagged, zero hardcoded `verified`/`confirmed` booleans) + `22` manual/DOI entries spanning 13 opened arXiv PDFs and Crossref-verified DOIs. |

## Repository Layout

- `proof.md` — full mathematical derivations, primary-source tables, certified numbers, and limitations.
- `log.md` — chronological research log including every caught bug and prevented false positive.
- `verify.sh` — self-contained reproducible verification entry point.
- `manifest.json` — SHA-256 digests (`pc-manifest/1`) of all tracked files.
- `scripts/` — `prove_theorem_1.py` .. `prove_theorem_5.py`, `audit_literature.py`, `crosscheck.cpp`, `check_all.py`, `build_manifest.py`.
- `data/` — deterministic JSON outputs (`results_t1..t5.json`, `audit_report.json`, `crosscheck_results.json`).
- `trace/events.jsonl` — redacted `pc-trace/1` provenance record.

## Honest Scope & Limitations

No large-scale LAMMPS MD simulation of mW water is executed here, and no raw trajectories or histogram-normalization scripts from Li et al. (2011) or Reinhardt & Doye (2012) are redistributed or inspected. Paywalled PDFs are not redistributed; secondary quotes are explicitly tagged in `data/results_t5.json` and `data/audit_report.json`.

## License

Text and data: CC BY 4.0. Code in `scripts/` and `verify.sh`: Apache-2.0. See `LICENSE`.
