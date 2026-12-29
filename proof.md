# PC-2219 — Analytical Theory, Stochastic Cross-Checks, and Primary-Source Audit of the Forward-Flux vs Umbrella-Sampling Ice Nucleation Rate Discrepancy in mW Water

## 0. Scope and Honest Status

**Problem (`PC-2219` / `PC-002219`):** *Why do forward-flux sampling (FFS) and umbrella sampling (US) give homogeneous ice nucleation rates in the coarse-grained mW water model that differ by roughly four to six orders of magnitude?*

**Card source:** Sosso, Chen, Cox, Fitzner, Pedevilla, Zen, and Michaelides, *Chem. Rev.* **116**, 7078–7116 (2016), [`arXiv:1611.06456`](https://arxiv.org/abs/1611.06456) (Sec. IID1).

This repository delivers a **partial result** toward `PC-2219`. Full resolution of the residual discrepancy between legacy and modern mW rates would require executing large-scale molecular dynamics (MD) benchmarks (LAMMPS mW potential, $N = 1400\text{–}8192$ molecules across $210\text{–}240\,\mathrm{K}$) comparing cFFS, jFFS, US, and Variational Umbrella Seeding (VUS) under identical order parameters, thermostat/barostat settings, cluster criteria, and box sizes, as well as inspecting the original histogram-normalization scripts of Li et al. (2011) and Reinhardt & Doye (2012), which are not publicly available here.

Instead, we establish **five certified analytical and numerical theorems** (`SymPy`, 80-dps `python-flint` Arb outward-rounded intervals), an **independent zero-dependency ISO C++17 cross-check** (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`, including batched Monte Carlo trajectory and Metropolis–Hastings simulations with sample standard errors and zero empty moves), and a **dynamic primary-source audit** of 13 opened arXiv PDFs (with visual PNG verification of key equations/tables) plus Crossref-verified DOIs.

---

## 1. Theorem 1 — Exact Jumpy-FFS (jFFS) vs Conventional-FFS (cFFS) Markov-Chain Bias and 220 K Refutation

Let a discrete-time Markov chain evolve over absorbing basin $A$, absorbing target $B$, and ordered milestone slabs $\mathfrak{C}_0, \mathfrak{C}_1, \dots, \mathfrak{C}_{N-1}$ defined by $\lambda_k \le \lambda(x) < \lambda_{k+1}$ (Haji-Akbari 2018, [`arXiv:1711.11086`](https://arxiv.org/abs/1711.11086), DOI `10.1063/1.5018303`, Eqs. (6)–(13) and Appendix A).

### 1.1 Exact 3-Slab Factorization, History Dependence, and cFFS Underestimation

Let slab $\mathfrak{C}_1$ contain two substates: $1a$ (near the lower boundary $\lambda_1$) and $1b$ (deep inside $\mathfrak{C}_1$, closer to $\lambda_2$), with forward probabilities $u_a, u_b$ to $\mathfrak{C}_2$ and remainder returning to $A$. From slab $0$, transitions enter $1a$ ($p_{0,1a}$), $1b$ ($p_{0,1b}$), or skip directly to $2$ ($p_{0,2}$). From slab $2$, the chain enters $B$ with probability $q_B$.

Solving $(I - Q) h = r_B$ symbolically (`scripts/prove_theorem_1.py`) gives:
$$P_{\mathrm{jFFS}}(B \mid 0) = \bigl(p_{0,1a} u_a + p_{0,1b} u_b + p_{0,2}\bigr)\, q_B.$$

1. **Smooth limit:** Setting $p_{0,1b} = p_{0,2} = 0$ collapses $P_{\mathrm{jFFS}}$ identically to the conventional FFS product $P_{\mathrm{cFFS}} = p_{0,1a} u_a q_B$.
2. **History dependence (Eq. (A12) analogue):** If two upstream pathways $i \in \{0, 0'\}$ land in $\mathfrak{C}_1$ with boundary weights $(w_{i,a}, 1 - w_{i,a})$, then
   $$\mathbb{E}[U_{1,2} \mid U_{0',1}=1] - \mathbb{E}[U_{1,2} \mid U_{0,1}=1] = (w_{0',a} - w_{0,a})(u_a - u_b),$$
   which is nonzero whenever $w_{0',a} \ne w_{0,a}$ and $u_a \ne u_b$. Pooling configurations in $\mathfrak{C}_1$ across different jump histories breaks the Markov property of slab-lumped estimators.
3. **Strict cFFS underestimation:** When cFFS seeds only boundary configurations ($1a$) and discards overshoots ($1b$) and skips ($p_{0,2}$),
   $$\frac{P_{\mathrm{cFFS}}}{P_{\mathrm{jFFS}}} = \frac{p_{0,1a} u_a}{p_{0,1a} u_a + p_{0,1b} u_b + p_{0,2}} \le 1,$$
   strictly less than unity whenever $p_{0,1b} u_b + p_{0,2} > 0$.

### 1.2 Exact Rational Chains and Multi-Decade Bias

- **4-slab MC cross-check chain:** Exact rational matrix solve yields $P_{\mathrm{exact}}$ strictly exceeding both $P_{\mathrm{cFFS,reg}}$ (skips removed) and $P_{\mathrm{cFFS,bnd}}$ (boundary-only), verified against 400,000 independent C++17 trajectories (`20` batches $\times$ `20,000`, convergence checkpoints at `100k`, `200k`, `400k`, zero empty moves).
- **8-slab nucleation-barrier chain:** With slab transition probabilities $(p_{aa}, p_{ab}, p_{ba}, p_{bb}) = (\frac{1}{25}, \frac{1}{20}, \frac{3}{20}, \frac{3}{20})$ and skips $(p_{\mathrm{skip},a}, p_{\mathrm{skip},b}) = (\frac{1}{50}, \frac{1}{20})$, boundary-only cFFS underestimates the exact rate by more than four orders of magnitude (`data/results_t1.json`, cross-checked to machine precision in C++17).

### 1.3 Empirical Refutation of Jumpiness Alone at 220 K

Applying 80-dps Arb $z$-scores directly to Haji-Akbari (2018) [`arXiv:1711.11086`](https://arxiv.org/abs/1711.11086) Table II and Haji-Akbari et al. (2014) [`arXiv:1409.0953`](https://arxiv.org/abs/1409.0953) Table II (see exact printed values in `data/results_t1.json`):

- **230 K:** $\log_{10}(R_{\mathrm{jFFS}}/R_{\mathrm{cFFS}}) = +2.4707 \pm 0.2680$ (**$9.22\sigma$**; $+3.8416$ decades vs 2014 cFFS) — jumpiness is a **dominant** bias at 230 K.
- **215 K:** $+0.9440 \pm 0.1822$ (**$5.18\sigma$**).
- **220 K:** $+0.2929 \pm 0.2790$ (**$1.05\sigma$**, statistically insignificant!). This explains less than $8\%$ of the $4.083$-decade gap between Reinhardt & Doye (2012) unseeded FG US and Li et al. (2011) FFS (and less than $5\%$ of the $6.481$-decade $I_h$-seeded gap).

**Conclusion (Theorem 1):** While jumpy order parameters genuinely bias cFFS downward by $2.5\text{–}3.8$ decades at $230\,\mathrm{K}$ (and $+3.76 \pm 0.42$ decades in TIP4P/Ice), jumpiness alone does **not** explain the $4.1\text{–}6.5$-decade mW FFS-vs-US discrepancy at $220\,\mathrm{K}$.

---

## 2. Theorem 2 — Exact CNT/aCNT Elasticities, Curvature Shift, Surface-Shell Inflation, and Extreme-Value Normalization

Let $G_{\mathrm{CNT}}(n) = -\Delta\mu\, n + c_s n^{2/3}$ with $c_s = (36\pi)^{1/3}\rho_s^{-2/3}\gamma$. SymPy proves (`scripts/prove_theorem_2.py`):
$$n_c = \frac{32\pi\gamma^3}{3\rho_s^2\Delta\mu^3}, \qquad \Delta G^* = \frac{16\pi\gamma^3}{3\rho_s^2\Delta\mu^2} = \frac{1}{2}\Delta\mu\, n_c, \qquad Z = \sqrt{\frac{|\Delta G''(n_c)|}{2\pi k_B T}} = \sqrt{\frac{\Delta G^*}{3\pi k_B T n_c^2}},$$
with exact logarithmic elasticities
$$\left(\frac{\partial\ln\Delta G^*}{\partial\ln\gamma},\;\frac{\partial\ln\Delta G^*}{\partial\ln\Delta\mu},\;\frac{\partial\ln\Delta G^*}{\partial\ln\rho_s}\right) = (3, -2, -2).$$

1. **Dividing-surface / curvature shift (Cheng et al. 2018, Eq. (2)):** For $G(n) = -\Delta\mu\, n + c_s (n^{2/3} + \zeta n^{1/3})$, the envelope theorem gives $\left.\frac{d\Delta G^*}{d\zeta}\right|_{\zeta=0} = c_s n_c(0)^{1/3}$. Solving the exact quadratic in $x = n^{1/3}$ at $240\,\mathrm{K}$ ($\mu_{I_h} = -0.649\,\mathrm{kJ/mol}$, $v_s = 30.48\,\text{\AA}^3$, $\gamma_\infty = 28.2\,\mathrm{mJ/m}^2$, $\zeta = 0.2$) yields a multi-decade shift in $\log_{10} J$ (`data/results_t2.json`), matching Cheng et al.'s reported $\sim 3$-decade curvature correction.
2. **Surface-shell relabelling invariance, apparent-$\gamma$ bias, and Reinhardt & Doye (2012) comparison with Li et al.'s order parameter:** If an order parameter appends a surface shell of dimensionless thickness $\alpha$, $N_{\mathrm{app}} = N_{\mathrm{core}}(1 + \alpha N_{\mathrm{core}}^{-1/3})^3$, SymPy proves $\frac{dN_{\mathrm{app}}}{dN_{\mathrm{core}}} = (1 + \alpha N_{\mathrm{core}}^{-1/3})^2 > 0$ (strictly monotone). Writing $x' = N_{\mathrm{app}}^{1/3} = n^{1/3} + \alpha$, the transformed profile $\tilde{G}(x') = G_{\mathrm{CNT}}((x' - \alpha)^3)$ has stationary peak $x'_c = n_c^{1/3} + \alpha$ with $\tilde{G}(x'_c) - \Delta G^* = 0$ identically — **relabelling the same critical cluster ($85 \to 150$, $114 \to 200$) does not by itself change the barrier height or nucleation rate (`0` decades)**, consistent with Reinhardt & Doye (2012, `arXiv:1109.6837`, p. 6) and Gispen et al. (2024, `arXiv:2402.13892`, Table I WCA rows I–III: varying $\xi_c = 6,7,8$ shifts $n_c = 203 \to 147$ and $\Delta G^*_{\mathrm{CNT}} = 41.6 \to 30.1\,k_B T$, while $\Delta G^*_{\mathrm{VUS,NPT}}$ stays $30.6, 30.6, 29.9\,k_B T$). Apparent inflation $\gamma_{\mathrm{app}}/\gamma_{\mathrm{true}} = (N_{\mathrm{app}}/N_{\mathrm{core}})^{1/3} = 1 + \alpha N_{\mathrm{core}}^{-1/3}$ ($\alpha \approx 0.92\text{–}1.00$, $\gamma_{\mathrm{FG}} = 26.2 \to 31.60\,\mathrm{mJ/m}^2$) arises *only* when plugging $N_{\mathrm{app}}$ into fixed-bulk-$\Delta\mu$ CNT (where $\frac{1}{2}\Delta\mu N$ would also spuriously add $17.43\,k_B T$ for $85 \to 150$ and $23.06\,k_B T$ for $114 \to 200$). **Direct credit & caveat:** Reinhardt & Doye (2012, `arXiv:1109.6837`, Sec. III.A [Sec. III.1], p. 7, PNG verified) evaluated Li et al.'s (2011) order parameter on $\sim 60{,}000$ independent US configurations weighted by their Fig. 2 free energies and fitted $\Delta G(N)/k_B T = t_1 N + t_2 N^{2/3} + t_3 N^{1/3} + t_4$: fixing $t_1 = -\Delta_{\mathrm{fus}}\mu(220\,\mathrm{K})/k_B T$ gave $\gamma \approx 34.9\,\mathrm{mJ/m}^2$ with $t_3 = -8.9$, $t_4 = -0.04$, and **Reinhardt & Doye explicitly caveat that because $|t_3|$ is much larger than with their own order parameter ($I_h$ fit: $t_3 = 0.84$) and $t_3$ does not appear in standard CNT, this fixed-$\Delta\mu$ fit may not be the best fit to the data.** Their **unconstrained 4-parameter fit** yields $\Delta_{\mathrm{fus}}\mu(220\,\mathrm{K})/k_B \approx 81.52\,\mathrm{K}$, **$\gamma \approx 20.8\,\mathrm{mJ/m}^2$**, and $t_3 = 0.28$, which they find is a much better fit to CNT (reflecting inclusion of liquid-like surface particles in Li et al.'s generous order parameter). Because no direct two-definition `220 K` mW rate calculation is performed here, the earlier `~1–4` decade `220 K` budget claim for cluster definition is **withdrawn**.
3. **Extreme-value $P(n_{\max})$ vs single-cluster normalization (Auer & Frenkel):** For $N_{\mathrm{liq}}$ independent clusters with tail probability $P_{>n}$ and mass $p_n$,
   $$P(n_{\max} = n) = (1 - P_{>n})^{N_{\mathrm{liq}}} - (1 - P_{>n} - p_n)^{N_{\mathrm{liq}}} = N_{\mathrm{liq}} p_n - \tfrac{1}{2}N_{\mathrm{liq}}(N_{\mathrm{liq}}-1)p_n(2P_{>n} + p_n) + \cdots.$$
   Thus measuring $\Delta G_{\max}(n) = -k_B T \ln P(n_{\max}=n)$ lowers the apparent barrier by $k_B T \ln N_{\mathrm{liq}}$ relative to the single-cluster barrier ($\log_{10} 1400 = 3.1461$ decades at $N_{\mathrm{liq}} = 1400$). **Honesty caveat:** Whether Reinhardt & Doye (2012) double-counted $N_{\mathrm{liq}}$ when multiplying $P(n_{\mathrm{crit}})$ by $\rho_{\mathrm{liq}}$ cannot be established without their raw histogram-normalization code; we explicitly classify this term as an **unverified hypothesis** pending primary-code inspection.
4. **Gispen et al. (2024) VUS Table II verification & 220 K interpolation:** Solving the exact quadratic peak of aCNT Eq. (8b) using PNG-verified Table II coefficients (`|Δμ| = 0.62, 0.50, 0.38 k_B T` after stripping superscript reference marker `[48]`; Table I p. 12 & Table II p. 15 of [`arXiv:2402.13892`](https://arxiv.org/abs/2402.13892)) reproduces Table I at $215.1, 225.0, 235.0\,\mathrm{K}$ (both NPT and NVE) to **`< 0.4 k_B T`** (`max |diff| = 0.374 k_B T`, correcting Revision 1's fused-`[48]` inputs `0.6248, 0.5048, 0.3848` that had caused `-1.063`/`-1.436 k_B T` discrepancies). Linear interpolation in $T$ to $220.0\,\mathrm{K}$ yields the modern US/VUS benchmark $\Delta G^*(220\,\mathrm{K}) = 29.972\,k_B T$ and $\log_{10} J(220\,\mathrm{K}) = 26.682$ recorded in `data/results_t2.json`.

---

## 3. Theorem 3 — Exact 1D Ising-like Stacking-Disorder Free-Energy Theorem

Following Cheng, Dellago & Ceriotti (2018, [`arXiv:1807.05551`](https://arxiv.org/abs/1807.05551), Eqs. (3)–(5)), an ice nucleus of $N$ molecules with molecular volume $v_s = 30.48\,\text{\AA}^3$ is sliced along ideal basal bilayers ($a = (2\sqrt{2}\,v_s)^{1/3}$, $d_b = \sqrt{2/3}\,a$, exact cell-volume check $A_{\mathrm{hex}} d_b = 2 v_s$). Each layer $k$ carries stacking state $s_k \in \{0, 1\}$ with cost $x_k = \beta A_k \gamma_{\mathrm{sf}}(T)$:
$$Z_k = 1 + e^{-x_k}, \qquad \Delta G_{\mathrm{sf}} = -k_B T \sum_{k=1}^{k_{\max}} \ln Z_k, \qquad p_k = \frac{1}{1 + e^{x_k}}, \qquad \frac{dp_k}{dx_k} = -p_k(1 - p_k) < 0.$$

Exact small-$x$ expansion gives $-\ln(1+e^{-x}) = -\ln 2 + \frac{x}{2} - \frac{x^2}{8} + \mathcal{O}(x^3)$, proving maximal mixing-entropy gain $-k_B T k_{\max}\ln 2$ as $\gamma_{\mathrm{sf}} \to 0^+$ and bulk chemical-potential difference $\mu_{I_c - I_h} = \gamma_{\mathrm{sf}} v_s / d_b$.

An exact $O(k_{\max}^2)$ dynamic program resolves the full cubicity free-energy profile $G(m)$ and agrees with exact $2^{k_{\max}}$ brute-force enumeration to $< 10^{-60}$ in 80-dps Arb (and to $< 10^{-14}$ in C++17, plus a 2,000,000-proposal single-spin-flip Metropolis–Hastings MC with zero empty moves and 20 batches). Exact values at $240\,\mathrm{K}$ ($N=550$, $\gamma_{\mathrm{sf}} = 0.11\,\mathrm{mJ/m}^2$) and $220\,\mathrm{K}$ ($N = 85\text{–}265$) are stored in `data/results_t3.json`, proving that stacking-disorder entropy at $220\,\mathrm{K}$ is bounded well below $4\text{–}6$ decades.

---

## 4. Theorem 4 — Exact 2-Channel Master-Equation Invariance and Non-FFS Kinetic Prefactor Audit

Reinhardt & Doye (2012, p. 9) hypothesized that FFS underestimates the rate because it is "greedy," entering a kinetically easier early pathway that encounters a higher late barrier.

### 4.1 Exact Steady-State Flux and Finite-Sample Extinction

Consider a 2-channel steady-state master equation from basin $A$ to intermediate states $(1, 2)$ with entry rates $(a_1, a_2)$, return rates $(d_1, d_2)$, forward commitment rates $(q_1, q_2)$, and inter-channel relaxation rate $k_r \ge 0$. Solving symbolically (`scripts/prove_theorem_4.py`):
- For $k_r = 0$, $J_{\mathrm{exact}} = J_1 + J_2 = \frac{a_1 q_1}{d_1 + q_1} + \frac{a_2 q_2}{d_2 + q_2} \ge \max(J_1, J_2)$ always. Thus in the exact trajectory ensemble ($M \to \infty$), an alternative channel **cannot** suppress the flux of a faster channel.
- For finite $M$ surviving crossings at an early milestone where channel 2 has branching fraction $p_2 = (1 + e^{\delta G_{\mathrm{early}}/k_B T})^{-1}$, complete channel extinction occurs with probability $P_{\mathrm{ext}}(M, p_2) = (1 - p_2)^M \le e^{-M p_2}$, requiring $M_{\min}(\delta) = \frac{\ln(1/\delta)}{-\ln(1-p_2)}$. At $\delta G_{\mathrm{early}} = 5.5\,k_B T$ (matching R&D12's FG vs $I_h$ barrier split), $M = 1000\text{–}3000$ gives $P_{\mathrm{ext}} < 2\%$, verified by 200,000 independent binomial draws in C++17.

### 4.2 Kinetic Prefactor $J_0 = Z\rho_{\mathrm{liq}} f^+$ Across Non-FFS Studies (Does Not Rule Out FFS vs US)

Across 10 tabulated primary-source mW estimates (`Reinhardt & Doye 2012` US, `Russo et al. 2014` US via Espinosa14, `Espinosa et al. 2014` seeding, `Gispen et al. 2024` VUS fixed input averaging Russo14, and `Cheng et al. 2018` US/GDS), $\log_{10}(J_0 / \mathrm{m}^{-3}\mathrm{s}^{-1})$ spans strictly **`0.597` decades** (`39.480..40.077`, `3.95×`; `data/results_t4.json`). **Scope limitation & withdrawal (Revision 1):** **Zero** of these 10 entries comes from a forward-flux (FFS) calculation, and one (`5.0e39 m^-3 s^-1` in Gispen et al. 2024) is a fixed input value averaging Russo et al. (2014). Because FFS directly computes $R = \Phi_0 \prod_i P(\lambda_{i+1}\mid\lambda_i)$ without factoring out $J_0 = Z\rho_{\mathrm{liq}} f^+$ from $e^{-\beta\Delta G^*}$ (and the reported FFS initial flux $\Phi_0 \sim 10^{36}\,\mathrm{m}^{-3}\mathrm{s}^{-1}$ at $\lambda_0 = 9\text{–}11$ already contains Boltzmann barrier suppression and is *not* $J_0$), this `0.597`-decade spread establishes **internal consistency across US, seeding, and CNT/VUS-based studies only**. We therefore **withdraw** the earlier claim that $J_0$ is ruled out as a dominant cause of the `4–6`-decade FFS-vs-US discrepancy.

---

## 5. Theorem 5 — Unified Primary-Source Meta-Analysis and Additive Discrepancy Budget

All 28 source-tagged mW rate points (`210–240 K`) from inspected PDFs are compiled in `data/results_t5.json` with explicit provenance tags distinguishing directly inspected tables from verbatim secondary quotes (`Li et al. 2011` via `1109.6837` p. 9; `Russo et al. 2014` via `1411.6801` Tab. IV).

Exact 80-dps Arb two-parameter weighted least-squares fits to $\log_{10} J(T) = A - B / [T (T_m - T)^2]$ ($T_m = 274.6\,\mathrm{K}$) provide consistent interpolations/extrapolations to $220$, $230$, and $240\,\mathrm{K}$ with full parameter covariance (`HA2014_cFFS`, `HA2018_cFFS`, `HA2018_jFFS`, `Russo2014_US`, `Espinosa2014_Seed`). Exact pairwise gaps and the 7-row additive budget clearly distinguish established primary effects, the **withdrawn** `220 K` cluster-definition rate-shift claim (`0` dec from pure relabelling; no `220 K` two-definition rate calculation), the **withdrawn** FFS-vs-US $J_0$-exclusion claim (`0` FFS entries among the 10 tabulated non-FFS values), the unverified $P(n_{\max})$ hypothesis, and the open bulk finite-size question.

---

## 6. Dynamic Primary-Source Audit (`data/audit_report.json`)

`scripts/audit_literature.py` separates **12 `checked_by_calculation` entries** (zero hardcoded `verified`/`confirmed` booleans; every `rel_diff` and `flagged` field dynamically recomputed and verified by `check_all.py`) from **22 `manual_reading_only` entries**. Key visual PNG verification prevented a false-positive erratum claim on `arXiv:1109.6837` pp. 4 and 9 (`gs txtwrite` dropped the superscript `2` in $Z^2 = 0.000344$).

---

## 7. Certified Numerical Values Summary

All values below are reproduced verbatim from `data/results_t1.json`–`data/results_t5.json`, `data/audit_report.json`, and `data/crosscheck_results.json` (80-dps `python-flint` Arb outward-rounded balls + zero-warning ISO C++17 cross-check).

### 7.1 Theorem 1 (`data/results_t1.json`)

- **4-slab MC chain:** `p_exact = 1209/40000 = 0.030225` (`Arb`: `[0.03022500000000000000000000 +/- 3e-31]`), `p_cffs_regular = 107/8000 = 0.013375`, `p_cffs_boundary = 3/1000 = 0.003` (`ratio = 0.099256`); history-dependence difference `P(2->3,B|1b) - P(2->3,B|1a) = 0.364 - 0.340 = 0.024`. C++17 400,000-trajectory MC (`20` batches, checkpoints `100k: 0.030800`, `200k: 0.030580`, `400k: 0.0304125 ± 0.0003818`, `z = 0.49`, `empty_moves = 0`).
- **8-slab nucleation-barrier chain:** `p_exact = 1.3441682524e-05`, `p_cffs_regular = 1.418963304e-06` (underestimated by **`0.9765`** decades), `p_cffs_boundary = 1.6384e-11` (underestimated by **`5.914033694388933`** decades, `Arb`: `[5.914033694388933041232493 +/- 4.35e-25]`).
- **Haji-Akbari (2018) `arXiv:1711.11086` Tab. II vs (2014) `arXiv:1409.0953` Tab. II ($\log_{10}(R/\mathrm{m}^{-3}\mathrm{s}^{-1})$):**

| $T$ (K) | `cFFS 2014` | `cFFS 2018` | `jFFS 2018` | `jFFS - cFFS (2018)` ($z$) | `jFFS 2018 - cFFS 2014` ($z$) | `cFFS 2018 - cFFS 2014` ($z$) |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | — | `31.3849 ± 0.1023` | `31.5171 ± 0.0807` | `+0.1322 ± 0.1303` (`1.01σ`) | — | — |
| 215 | — | `28.5597 ± 0.1428` | `29.5037 ± 0.1132` | **`+0.9440 ± 0.1822` (`5.18σ`)** | — | — |
| 220 | `23.1065 ± 0.2270` | `24.5743 ± 0.1328` | `24.8672 ± 0.2454` | **`+0.2929 ± 0.2790` (`1.05σ`)** | `+1.7607 ± 0.3343` (`5.27σ`) | **`+1.4678 ± 0.2630` (`5.58σ`)** |
| 225 | `18.8993 ± 0.2452` | `19.0375 ± 0.1763` | `19.7176 ± 0.1978` | `+0.6801 ± 0.2650` (`2.57σ`) | `+0.8183 ± 0.3150` (`2.60σ`) | `+0.1382 ± 0.3020` (`0.46σ`) |
| 230 | `11.1409 ± 0.3110` | `12.5118 ± 0.2099` | `14.9825 ± 0.1667` | **`+2.4707 ± 0.2680` (`9.22σ`)** | **`+3.8416 ± 0.3529` (`10.89σ`)** | `+1.3709 ± 0.3752` (`3.65σ`) |

At `220 K`, `jFFS - cFFS (2018) = +0.2929` decades explains only **`7.17%`** of `RD12_FG - Li11` (`4.0829` dec) and **`4.52%`** of `RD12_Ih - Li11` (`6.4809` dec).

### 7.2 Theorem 2 (`data/results_t2.json`)

- **220 K CNT $\gamma$-sweep (fixed bulk $\Delta\mu/k_B = 118\,\mathrm{K}$, $\rho_s = 982\,\mathrm{kg/m}^3$, $J_0 = 7.2\times 10^{39}\,\mathrm{m}^{-3}\mathrm{s}^{-1}$):** `22.9 mJ/m²` (`n_c=86.37`, `ΔG*=23.162 kBT`, `log10 J=29.798`), `24.0` (`99.42`, `26.663`, `28.278`), `26.2` (`129.34`, `34.688`, `24.793`), `29.6` (`186.52`, `50.020`, `18.134`), `31.01` (`214.46`, `57.514`, `14.879`), `34.9` (`305.71`, `81.987`, `4.251`, R&D12 fixed-$\Delta\mu$ Li-OP fit with $t_3=-8.9, t_4=-0.04$ caveat).
- **R&D12 unconstrained Li-OP joint fitted pair** (evaluated separately using its own fitted $\Delta_{\mathrm{fus}}\mu/k_B = 81.52\,\mathrm{K}$ and $\gamma = 20.8\,\mathrm{mJ/m}^2$, $t_3 = 0.28$ — *removed* from the fixed-`118 K` sweep above): `n_c = 196.28`, `ΔG* = 36.366 kBT` (`Arb`: `[36.36595418593026911054693 +/- 1.52e-24]`), `Z = 0.010008`, **`log10 J = 24.064`** (`Arb`: `[24.06379926433529015195722 +/- 3.54e-24]`).
- **Finite $\gamma$-perturbation from `26.2 mJ/m²`:** `-10% -> +4.083 dec`, `-5% -> +2.149 dec`, `+5% -> -2.375 dec`, `+10% -> -4.986 dec`, `+15% -> -7.847 dec`.
- **240 K curvature shift (Cheng et al. 2018, `ζ=0.2`):** `n_c(0)=557.79`, `ΔG*(0)=90.708 kBT`; `n_c(0.2)=578.12`, `ΔG*(0.2)=97.359 kBT`; exact shift `6.6514 kBT` (linear envelope `6.6116 kBT`) = **`2.888663`** decades (`Arb`: `[2.888663156108558012249627 +/- 3.91e-26]`).
- **Surface-shell relabelling & R&D12 Sec. III.A (III.1) p. 7 Li-OP comparison:** Pure relabelling (`85 -> 150`, `α = 0.9165`; `114 -> 200`, `α = 0.9992`) preserves $\Delta G^*$ and $J$ identically (`0` dec; erroneous fixed-bulk-$\Delta\mu$ CNT plugging adds `17.432` and `23.064 kBT` spuriously). Apparent fixed-$\Delta\mu$ CNT inflation shifts `γ_Ih = 22.9 -> 27.67 mJ/m²` and `γ_FG = 26.2 -> 31.60 mJ/m²`. R&D12's own ~60,000-config weighted Li-OP profile gives `34.9 mJ/m²` (`t_3=-8.9, t_4=-0.04`; explicitly caveated as possibly not the best fit) when fixing $\Delta\mu$ to bulk, vs **`20.8 mJ/m²`** (`Δ_fus μ/k_B ≈ 81.52 K`, `t_3=0.28`, much better CNT fit) when unconstrained. For comparison, Gispen et al. (2024) Table I WCA rows I–III ($\xi_c=6,7,8$) shift $n_c = 203, 170, 147$ and $\Delta G^*_{\mathrm{CNT}} = 41.6, 34.9, 30.1\,k_B T$, while $\Delta G^*_{\mathrm{VUS,NPT}} = 30.6, 30.6, 29.9\,k_B T$ (`NVE`: `31.1, 30.8, 31.1 kBT`).
- **Extreme-value normalization shift (`log10 N_liq`):** `1400 -> 3.146128 dec` (`7.2442 kBT`), `2000 -> 3.3010 dec`, `4096 -> 3.6124 dec`, `8192 -> 3.9134 dec`. Note that Gispen et al. (2024) Eq. (19) explicitly normalizes by `N` (`-ln(N_n/N)`), whereas Reinhardt & Doye (2012) track `n_max` with `ΔG(n_max=2)=0`; without R&D12's raw histogram code, this remains an **unverified hypothesis**.
- **Gispen et al. (2024) `arXiv:2402.13892` Table II (p. 15) vs Table I (p. 12) check (PNG-verified; ref `[48]` stripped from `|Δμ|`):**
  - `215.1 K` (`IV`, `|Δμ|=0.62`): `n_c|Δμ|/2 = 22.32` (Tab. I: `22.3`), NPT recomputed `22.711` vs `22.4 kBT` (`+0.311`), NVE `23.380` vs `23.1 kBT` (`+0.280`).
  - `225.0 K` (`V`, `|Δμ|=0.50`): `n_c|Δμ|/2 = 37.00` (Tab. I: `37.0`), NPT recomputed `39.626` vs `40.0 kBT` (`-0.374`), NVE `39.161` vs `39.5 kBT` (`-0.339`).
  - `235.0 K` (`VI`, `|Δμ|=0.38`): `n_c|Δμ|/2 = 63.84` (Tab. I: `63.8`), NPT recomputed `73.549` vs `73.4 kBT` (`+0.149`), NVE `73.876` vs `73.7 kBT` (`+0.176`).
  - Linear `220.0 K` interpolation (`w=0.49495`): `|Δμ| = 0.5606`, `n_c = 102.16`, `ΔG* = 29.9717 kBT` (`Arb`: `[29.97167365475267460280522 +/- 3.29e-24]`), `log10 J = 26.6824` (at `J_0 = 5e39 m^-3 s^-1`).
- **`R&D12` `t_2 = 3.45` check:** implies `γ = 22.2155 mJ/m²` at `ρ_s = 982 kg/m³` (`-3.0%` vs printed `22.9 mJ/m²`; `ρ_s = 938 kg/m³` reproduces `22.9 mJ/m²` verbatim).

### 7.3 Theorem 3 (`data/results_t3.json`)

- Ideal `I_h` bilayer volume check rel. err = `1.15e-79`; 12-layer DP vs `2^k` brute-force err = `8.17e-80` (C++17: `5.60e-19`).
- At `240 K`, `N = 550`, `γ_sf = 0.11 mJ/m²` (`k_max = 8`, `d_b = 3.607 Å`, `R = 15.877 Å`): `ΔG_sf = -4.8191 kBT = -9.6163 kJ/mol`, boost = **`+2.0929`** dec (vs Cheng et al. reported `-8 kJ/mol`, `+1.741` dec; `J_mixed/J_Ih` = `+1.778` dec), `⟨c⟩ = 0.45228 ± 0.17589` (C++17 2,000,000-proposal MH MC: `0.451968 ± 0.000371`, `acc = 0.9048`, `z = 0.83`, `empty_moves = 0`).
- At `220 K`, `N = 85` (`k_max = 4`): max entropy boost (`γ_sf=0`) = **`1.204`** dec; `N = 114` (`k_max = 5`): max **`1.505`** dec (`1.430` dec at `0.11 mJ/m²`); `N = 200` (`k_max = 6`): max **`1.806`** dec.
- Crossover `⟨c⟩ < 0.25` at `240 K`, `γ_sf = 0.11 mJ/m²`: `N ≈ 10,000` (`⟨c⟩ = 0.2404`).

### 7.4 Theorem 4 (`data/results_t4.json`)

- Concrete 2-channel check: `J_1 = 1.9960e-4`, `J_2 = 1.6667e-3`, `J_exact(k_r=0) = 1.8663e-3`, `J_exact(k_r=0.05) = 3.3416e-3`, `J_fast = 2.1067e-2` (`11.288×` over `k_r=0`).
- Finite-sample extinction at `δG_early = 5.5 kBT` (`p_2 = 0.004070`): `P_ext(M=1000) = 0.016934` (C++17 200k binomial MC: `0.017080 ± 0.000338`, `z = 0.43`), `P_ext(M=3000) = 4.86e-6`, `M_min(95%) = 734.5`, `M_min(99%) = 1129.1`. At `δG_early = 8.0 kBT`: `P_ext(M=1000) = 0.715` (`M_min(95%) = 8931.6`).
- **Kinetic prefactor `J_0` across 10 non-FFS primary estimates (0 FFS entries; 1 fixed input):** `min log10 J_0 = 39.4802` (Cheng18 `I_h`, `240 K`), `max log10 J_0 = 40.0771` (Russo14, `235 K`), **non-FFS span = `0.5969` decades (`3.95×`)** — does **not** test FFS vs US kinetics and does **not** rule out $J_0$ as a cause of the FFS-vs-US discrepancy (`rules_out_J0_for_ffs_vs_us = false`).

### 7.5 Theorem 5 (`data/results_t5.json`)

| CNT WLS Series (`T_m = 274.6 K`) | $n$ | $\chi^2 / \mathrm{dof}$ | Pred. `220 K` | Pred. `230 K` | Pred. `240 K` |
|---|---:|---:|---:|---:|---:|
| `HA2014_cFFS` | 4 | `16.90 / 2 = 8.45` | `23.635 ± 0.187` | `10.867 ± 0.163` | `-14.141 ± 0.537` |
| `HA2018_cFFS` | 5 | `5.51 / 3 = 1.84` | `24.466 ± 0.065` | `12.410 ± 0.158` | `-11.203 ± 0.401` |
| `HA2018_jFFS` | 5 | **`69.91 / 3 = 23.30`** | `25.401 ± 0.062` | `14.608 ± 0.143` | **`-6.532 ± 0.348`** |
| `Russo2014_US` (nominal `1.0` dec SE) | 3 | `0.14 / 1 = 0.14` | `26.458 ± 0.713` | `16.644 ± 0.625` | `-2.577 ± 1.634` |
| `Espinosa2014_Seed` (`6.0` dec SE) | 3 | `0.0001 / 1` | `20.753 ± 4.276` | `13.005 ± 3.752` | `-2.171 ± 9.807` |

**Statistical caveat:** The high $\chi^2/\mathrm{dof} = 23.30$ of `HA2018_jFFS` reflects the constant-$\gamma$, constant-$J_0$ 2-parameter CNT approximation omitting $d\gamma/dT$ and residual structure near `215–225 K`; its formal `0.348`-decade extrapolation SE at `240 K` therefore understates systematic model-form error, even though it lands within `0.24` decades of `Li et al. (2011)` (`-6.777`).

**Key pairwise gaps (decades):** `220 K`: `RD12_FG - Li11 = 4.083`, `RD12_Ih - Li11 = 6.481`, `RD12_Ih - FG = 2.398`, `RD12_FG - HA18_jFFS = 4.548`, `RD12_Ih - HA18_jFFS = 6.946`, `Li11 - HA18_jFFS = 0.465`, `Russo14_CNT - HA18_jFFS = 1.591`. `215 K`: `Russo14 - HA18_jFFS = -0.104`. `225 K`: `Russo14 - HA18_jFFS = 2.862`. `240 K`: `Cheng18_mixed - Li11 = 6.254`, `Cheng18_Ih - Li11 = 4.476`, `Cheng18_mixed - HA18_jFFS_extrap = 6.032`.

**7-row additive discrepancy budget (`data/results_t5.json`):**

| Mechanism | `220 K` (decades) | `230–240 K` (decades) | Status |
|---|---|---|---|
| Jumpy OP skipping (`jFFS` vs `cFFS`) | `0.29 ± 0.28` (`1.05σ`) | `2.47 ± 0.27` (`9.2σ`; `3.84` vs 2014) | `established_primary_data` |
| OP relabelling / dividing-surface & $\zeta$ | **WITHDRAWN** (`0` dec pure relabelling `85→150`, `114→200`; no `220 K` two-def rate calc) | `2.889` model-only at `240 K` ($\zeta=0.2$); `~4` CNT-Seeding OP uncertainty | `withdrawn_no_220K_two_definition_rate_calc` |
| Stacking disorder / seed polymorph | `2.40` (R&D12 `I_h` vs FG); `≤1.505` max mixing entropy (`N=114`) | `~1.8` at `240 K` (Cheng18 mixed vs `I_h`) | `established_primary_data` |
| Same-author `cFFS` (`HA18` vs `HA14`) | `1.47 ± 0.26` (`5.6σ`) | `1.37 ± 0.38` (`3.7σ`) | `established_primary_data` |
| Extreme-value $P(n_{\max})$ vs single-cluster | `3.146` (`log10 1400`) **if** double-counted | `3.30–3.91` (`N=2000–8192`) **if** double-counted | `unverified_hypothesis_no_raw_RD12_code` |
| Kinetic prefactor $J_0 = Z\rho_{\mathrm{liq}} f^+$ | `0.597` span across 10 non-FFS entries (`1` fixed input; `0` FFS) — **withdrawn** as FFS-vs-US exclusion | `0.597` span across 10 non-FFS entries (`1` fixed input; `0` FFS) — **withdrawn** as FFS-vs-US exclusion | `withdrawn_not_established_for_ffs_vs_us_zero_ffs_J0` |
| Bulk finite-size effects (`N=1400` vs `2000–8192`) | unquantified in bulk mW | `1.7–4` in heterogeneous ice (`arXiv:2008.10179`) | `open_requires_identical_MD_sweep` |

### 7.6 Dynamic Primary-Source Audit (`data/audit_report.json`)

- `checked_by_calculation`: **`12`** entries (**`6` programmatically flagged**: `AUD-02`, `AUD-03`, `AUD-04`, `AUD-05`, `AUD-06`, `AUD-12`; zero hardcoded `verified`/`confirmed` booleans).
- `manual_reading_only`: **`22`** entries (13 opened arXiv PDFs + Crossref-verified DOIs).

