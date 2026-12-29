# PC-2219 Chronological Research & Verification Log

Problem: **PC-2219 (`PC-002219`)** — *Discrepancy between forward-flux and umbrella-sampling ice nucleation rates in mW water*.

Card source: Sosso, Chen, Cox, Fitzner, Pedevilla, Zen, and Michaelides, *Crystal Nucleation in Liquids: Open Questions and Future Challenges in Molecular Dynamics Simulations*, *Chem. Rev.* **116**, 7078–7116 (2016), `arXiv:1611.06456` (Sec. IID1).

## 2026-12-28

1. **Duplicate / collision check (live GitHub API):**
   - Queried `OpenRSI-Foundation/physics-commons` (`search/issues`, `per_page=100`):
     - `"PC-2219"` -> `total_count: 2` (both unrelated `#2219`, a closed solution review of `#270` / Problem 6).
     - `"PC-002219"` -> `total_count: 0`.
     - `"mW" "nucleation"` and `"forward-flux" "ice"` -> `total_count: 1` (unrelated open `#7565` for `PC-2220`, Ice-0 labels).
   - Zero prior accepted or active solutions for `PC-2219`.
   - Caught temporary GitHub Search API rate limit (`HTTP 403`, 30 req/min shared quota); waited for reset timestamp instead of retrying in a loop.

2. **Primary-source PDF retrieval & visual inspection (stored privately, never redistributed):**
   - Downloaded 12 arXiv PDFs: `1611.06456` (Sosso et al. 2016, card source), `1109.6837` (Reinhardt & Doye 2012, JCP 136, 054501), `1306.5123` (Reinhardt & Doye 2013), `1409.0953` (Haji-Akbari et al. 2014, PCCP 16, 25916), `1411.6801` (Espinosa et al. 2014, JCP 141, 18C529), `1411.7162` (Espinosa et al. 2014, mold integration), `1505.01126` (Haji-Akbari & Debenedetti 2015, PNAS 112, 10582), `1711.11086` (Haji-Akbari 2018, JCP 149, 072303), `1807.05551` (Cheng, Dellago & Ceriotti 2018, PCCP 20, 28732), `2003.02755` (Espinosa et al. 2020), `2008.10179` (Hussain & Haji-Akbari 2020), `2203.01376` (Piaggi et al. 2022), and `2402.13892` (Gispen et al. 2024, Variational Umbrella Seeding).
   - Note: `1611.06456` plus 12 additional PDFs = **13** PDFs total.
   - Crossref-verified DOIs for `Li et al. (2011)` (`10.1039/c1cp22167a`), `Reinhardt & Doye (2012)` (`10.1063/1.3677192`), `Reinhardt & Doye (2013)` (`10.1063/1.4819898`), `Reinhardt et al. (2012)` (`10.1063/1.4766362`), `Haji-Akbari et al. (2014)` (`10.1039/c4cp03948c`), `Espinosa et al. (2014)` (`10.1063/1.4897524`), `Espinosa et al. (2016)` (`10.1063/1.4939641`, `10.1039/c6fd00141f`), `Haji-Akbari (2018)` (`10.1063/1.5018303`), `Cheng et al. (2018)` (`10.1039/c8cp04561e`), `Russo et al. (2014)` (`10.1038/nmat3977`), `Lupi et al. (2017)` (`10.1038/nature24279`), `Moore & Molinero (2011)` (`10.1038/nature10586`), `Molinero & Moore (2009)` (`10.1021/jp805227c`), `Sosso et al. (2016)` (`10.1021/acs.chemrev.5b00744`), and `Sanchez-Burgos et al. (2022)` (`10.1063/5.0101383`).
   - **Caught & discarded unrelated DOI guess** (`10.1063/1.5034469` = diamond films, rejected immediately after Crossref title check).
   - **Caught `gs txtwrite` superscript loss (false-positive bug prevented!):** `txtwrite` extracted `Z = 0.000344` in `arXiv:1109.6837` pp. 4 and 9, momentarily appearing to omit a square root relative to `R = 6.5e31`. Rendering `rd12_p4.png` and `rd12_p9.png` via Ghostscript `png16m` visually proved the PDF actually prints `Z^2 = |Delta G''(n_crit)| / (2 pi k_B T)` and `Z^2 = 0.000344`. Also visually verified `jffs18_p17/18` (Fig. 5B, Table II), `esp14_p11` (Table IV), and `vus24_p10` (Fig. 6-7).

3. **Implementation, caught bugs & Slurm compute runs:**
   - Authored `prove_theorem_1.py` .. `prove_theorem_5.py`, `audit_literature.py`, `crosscheck.cpp` (ISO C++17 `-Werror`, zero dependencies, batched MC w/ SE & zero empty moves), `check_all.py` (28 tamper tests), and `build_manifest.py`.
   - Slurm job `64087474` (packed onto `64088167`, `16s`) ran `T1`, `T2`, `T5`, and `crosscheck.cpp` cleanly on the first shot; caught: (a) `prove_theorem_3.py` SymPy simplification of `dp_dx` (`cosh(x/2)` vs `exp(x)`), (b) `prove_theorem_4.py` SymPy `Symbol` dict keys in `json.dump`, (c) `check_all.py` needed a `[mid +/- rad]` Arb ball parser and `diff_NPT_kBT < 2.0` (actual Gispen 2024 rounded-Table-II differences: `-1.063 kBT` at `225 K`, `-1.436 kBT` at `235 K`), (d) `audit_literature.py` `AUD-02` wording (`22.215` vs `22.9 mJ/m^2` = `-3.0%` at `982 kg/m^3`), and (e) `check_all.py` replaced `eval` with `fractions.Fraction`.
   - Slurm job `64088273` confirmed `T1`, `T2`, `T4`, `T5`, and `crosscheck.cpp` all passed; caught `prove_theorem_3.py` still needing `.rewrite(sp.exp)` + `sp.cancel`, and updated `prove_theorem_5.py` budget text from `<= 0.45` to exact `0.597` (`39.480..40.077`).
   - Slurm job `64088424` (`17s`) hit `INDIVIDUAL_FAIL=0` across all 6 Python scripts (`T1`–`T5`, `audit_literature.py`: `12` checked, `6` flagged, `22` manual), `crosscheck.cpp` (`-Werror`), and `build_manifest.py`; caught 1-line `check_all.py` key typo (`J_with_kr_over_J_norel` -> `J_with_kr_0p05`) and tightened `AUD-09` note (`-1.436 kBT`, `1.96%`, replacing draft `0.3 kBT`).
   - Finalized `proof.md`, `README.md`, `log.md`, and `trace/events.jsonl` with verbatim certified values and honest `chi2/dof=23.30` caveat for `HA2018_jFFS` `240 K` extrapolation.
   - Slurm job `64088618` (`COMPLETED 0:0`, `15s`) achieved `RUN_ALL=PASS`: `MANIFEST_VERIFIED=23 files`, `CPP17_RESIDUALS T1=0.00e+00 T2=0.00e+00 T3=5.55e-17 T4=3.47e-18 T5=3.55e-15`, `AUDIT checked=12 flagged=6 manual=22`, `TAMPER_TESTS_REJECTED=28/28`, `PYC_COUNT=0`, `CHECK_ALL=PASS`.

## 2026-12-29 (Revision 1 — Reviewer feedback on Issue #12258)

4. **Point 1 — Withdrew `J_0` FFS-vs-US exclusion claim:**
   - Tagged all 10 `J_0` entries in `scripts/prove_theorem_4.py` with explicit `method_family` (`umbrella_sampling`, `seeding`, `fixed_input_avg_Russo14`, `umbrella_sampling_GDS`): `ffs_entry_count = 0`, `fixed_input_count = 1`, `rules_out_J0_for_ffs_vs_us = false`.
   - Withdrew `"ruled out as a dominant cause"` in `proof.md` Section 4.2, `README.md`, `scripts/prove_theorem_5.py` budget row (`status: "withdrawn_not_established_for_ffs_vs_us_zero_ffs_J0"`), and `issue-2219.md`, clarifying that FFS computes `R = Phi_0 * prod P` without factoring out `J_0 = Z * rho_liq * f+` (and `Phi_0 ~ 1e36` at `lambda_0=9..11` is not `J_0`).

5. **Point 2 — Withdrew `220 K` cluster-definition `~1–4` dec budget entry; credited R&D12 Sec. III.A (III.1) p. 7:**
   - Visually verified `arXiv:1109.6837` p. 7 via Ghostscript PNG (`~60,000` US configurations weighted by Fig. 2; fixed-`dmu` fit `gamma = 34.9 mJ/m^2`, `t_3 = -8.9`, `t_4 = -0.04` with explicit caveat that it may not be the best fit; unconstrained 4-parameter fit `dmu/k_B ~ 81.52 K`, `gamma = 20.8 mJ/m^2`, `t_3 = 0.28`).
   - Added non-tautological SymPy relabelling-invariance proof (`N_app^(1/3) = n^(1/3) + alpha`, `dN_app/dN_c > 0`, `G_tilde(x'_c) - dG* = 0`), `20.8 mJ/m^2` row in `cnt_220K_gamma_sweep` (`n_c=64.72`, `dG*=17.356 kBT`, `log10 J=32.320`), `relabeling_invariance` (incl. WCA Table I rows I–III), and `rd12_li_op_comparison` in `scripts/prove_theorem_2.py`.
   - Reclassified `scripts/prove_theorem_5.py` budget row 2 to `status: "withdrawn_no_220K_two_definition_rate_calc"` (`0` dec from pure relabelling `85->150`, `114->200`), updated `scripts/audit_literature.py` scope note for `1109.6837`, and added 5 new tamper tests in `scripts/check_all.py` (`33/33` total).
   - Slurm recompute (`64130946` packed on `-q debug` mega-job `64131302`, `RC=0`, `15s`) passed `INDIVIDUAL_FAIL=0`, `CPP17_RESIDUALS T1=0.00e+00 T2=0.00e+00 T3=5.55e-17 T4=3.47e-18 T5=3.55e-15`, `AUDIT checked=12 flagged=6 manual=22`, `TAMPER_TESTS_REJECTED=33/33`, `PYC_COUNT=0`, `RUN_ALL=PASS`.

## 2026-12-29 (Revision 2 — Reviewer feedback on Issue #12258)

6. **Point 1 — Caught & fixed fused reference marker `[48]` in `arXiv:2402.13892` Tables I–II:**
   - Visually rendered `arXiv:2402.13892` Table I (p. 12) and Table II (p. 15) plus `arXiv:1807.05551` Table I (p. 7), `arXiv:1409.0953` Table II (p. 8), and `arXiv:1109.6837` p. 6 via Ghostscript PNG to audit all transcribed tables for fused superscripts. Confirmed `2402.13892` prints `|dmu| = 0.62, 0.50, 0.38` followed by superscript ref `[48]` (previously fused by `txtwrite` into `0.6248, 0.5048, 0.3848`); zero other fused superscripts found in any table.
   - Corrected `scripts/prove_theorem_2.py` and `scripts/crosscheck.cpp` to `0.62, 0.50, 0.38` (adding `n_c*|dmu|/2` checks vs Table I `22.3, 37.0, 63.8`). Updated Table I diffs (`215.1 K: +0.311/+0.280 kBT`, `225.0 K: -0.374/-0.339 kBT`, `235.0 K: +0.149/+0.176 kBT`, all `< 0.4 kBT`), `220.0 K` VUS interpolation (`n_c=102.16`, `dG*=29.972 kBT`, `log10 J=26.682`), and dynamic `AUD-09` (`73.549` vs `73.4 kBT`, `+0.149 kBT`, `0.20%`, unflagged).

7. **Point 2 — Separated R&D12 unconstrained `(20.8 mJ/m^2, 81.52 K)` pair from fixed-`118 K` sweep:**
   - Removed `RD12_LiOP_unconstrained` (`20.8 mJ/m^2`) from `cnt_220K_gamma_sweep` (which holds `dmu/kB = 118 K` fixed across its 6 rows) and evaluated the consistent joint pair `(gamma=20.8 mJ/m^2, dmu/kB=81.52 K)` inside `rd12_li_op_comparison["unconstrained_4param_fit"]`: `n_c=196.28`, `dG*=36.366 kBT`, `Z=0.010008`, `log10 J=24.064`.
   - Added 2 regression tamper tests in `scripts/check_all.py` (`T2_vus_fused_ref_digit`, `T2_gamma_sweep_mixed_dmu` -> `35/35` rejected).
   - Slurm recompute (`64138178` packed on `-q debug` mega-job `64138580`, `RC=0`) passed `INDIVIDUAL_FAIL=0`, `MANIFEST_VERIFIED=23 files`, `CPP17_RESIDUALS T1=0.00e+00 T2=3.55e-15 T3=5.55e-17 T4=3.47e-18 T5=3.55e-15`, `AUDIT checked=12 flagged=6 manual=22`, `TAMPER_TESTS_REJECTED=35/35`, `PYC_COUNT=0`, `RUN_ALL=PASS`.
