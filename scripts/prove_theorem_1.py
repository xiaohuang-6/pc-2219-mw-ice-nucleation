#!/usr/bin/env python3
"""Theorem 1: Exact Jumpy-FFS (jFFS) vs Conventional-FFS (cFFS) Markov-chain
bias, history-dependence (Haji-Akbari 2018, arXiv:1711.11086 Eq. (A12)), and
quantitative Arb z-score analysis of mW Table II rates (2014 vs 2018).
"""
from __future__ import annotations

import json
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import flint
import sympy as sp

flint.ctx.dps = 80
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def arb_str(x: flint.arb) -> str:
    return x.str(30)


def arb_bounds(x: flint.arb) -> list[str]:
    return [x.lower().str(25), x.upper().str(25)]


def arb_log10(x: flint.arb) -> flint.arb:
    return x.log() / flint.arb(10).log()


def solve_rational_absorption(Q: sp.Matrix, r_B: sp.Matrix) -> list[sp.Rational]:
    n = Q.rows
    M = sp.eye(n) - Q
    sol = M.LUsolve(r_B)
    return [sp.simplify(sol[i]) for i in range(n)]


def solve_cffs_boundary_only(
    slab_transitions: list[dict[str, sp.Rational]],
    p_0_a: sp.Rational,
    p_0_b: sp.Rational,
) -> sp.Rational:
    """Conventional FFS approximation: at every intermediate slab k, retain only
    crossings landing at the lower boundary substate k_a (discarding overshoot
    substate k_b and multi-milestone skips)."""
    # From slab 0 entry (substate 0_a only): probability of crossing lambda_1 into 1_a
    # Note: cFFS measures flux into lambda_0 regardless of overshoot, then propagates
    # from boundary-only configurations.
    prod = sp.Rational(1)
    for st in slab_transitions:
        prod *= st["a_to_next_a"]
    return sp.simplify(prod)


def main() -> None:
    os.makedirs(DATA, exist_ok=True)

    # 1. Symbolic 3-slab jumpy chain (proving exact factorization, history dep., cFFS bias)
    p01a, p01b, p02, ua, ub, qB = sp.symbols("p01a p01b p02 ua ub qB", positive=True)
    w0a, w1a = sp.symbols("w0a w1a", real=True)
    w0b = 1 - w0a
    w1b = 1 - w1a

    P_jffs_sym = sp.simplify((p01a * ua + p01b * ub + p02) * qB)
    P_smooth_sym = sp.simplify(P_jffs_sym.subs({p01b: 0, p02: 0}))
    P_cffs_sym = sp.simplify(p01a * ua * qB)
    ratio_cffs_jffs = sp.simplify(P_cffs_sym / P_jffs_sym)

    # History dependence (Eq. A12 analogue): two origin paths entering C_1 with weights w0a, w1a
    E_U12_from_0 = w0a * ua + w0b * ub
    E_U12_from_1 = w1a * ua + w1b * ub
    hist_diff = sp.factor(E_U12_from_1 - E_U12_from_0)
    assert sp.simplify(hist_diff - (w1a - w0a) * (ua - ub)) == 0
    assert sp.simplify(P_smooth_sym - p01a * ua * qB) == 0

    # Verify exact matrix linear solve matches symbolic expression
    # States: [0, 1a, 1b, 2]
    Q_sym = sp.Matrix([
        [0, p01a, p01b, p02],
        [0, 0, 0, ua],
        [0, 0, 0, ub],
        [0, 0, 0, 0],
    ])
    rB_sym = sp.Matrix([0, 0, 0, qB])
    h_sym = (sp.eye(4) - Q_sym).LUsolve(rB_sym)
    assert sp.simplify(h_sym[0] - P_jffs_sym) == 0

    # 2. Concrete exact-rational 4-slab chain for direct C++17 Monte Carlo cross-check
    # States: 0=(C0_a), 1=(C1_a), 2=(C1_b), 3=(C2_a), 4=(C2_b), 5=(C3_a)
    # Every row sums <= 1; remainder transitions to absorbing basin A.
    # Target B is reached from C3_a (or direct jump from C2_b / C2_a).
    R = sp.Rational
    Q_mc = sp.Matrix([
        [R(0), R(1, 5), R(1, 10), R(1, 25), R(0), R(0)],   # 0 -> sum=0.34, A=0.66
        [R(0), R(0), R(0), R(3, 20), R(1, 20), R(1, 50)],  # 1a -> sum=0.22, A=0.78
        [R(0), R(0), R(0), R(7, 20), R(3, 20), R(1, 10)],  # 1b -> sum=0.60, A=0.40
        [R(0), R(0), R(0), R(0), R(0), R(1, 5)],           # 2a -> sum=0.20, A=0.80
        [R(0), R(0), R(0), R(0), R(0), R(11, 20)],         # 2b -> sum=0.55, A=0.45
        [R(0), R(0), R(0), R(0), R(0), R(0)],              # 3a -> B with 1/2, A with 1/2
    ])
    rB_mc = sp.Matrix([R(0), R(0), R(0), R(1, 50), R(3, 20), R(1, 2)])  # direct skips to B
    for i in range(6):
        rs = sum(Q_mc[i, j] for j in range(6)) + rB_mc[i]
        assert rs <= 1, f"Row {i} sum {rs} > 1"

    h_mc = solve_rational_absorption(Q_mc, rB_mc)
    p_exact_mc = h_mc[0]
    # cFFS regular-boundary-only (0 -> 1a -> 2a -> 3a -> B)
    p_cffs_bnd_mc = Q_mc[0, 1] * Q_mc[1, 3] * Q_mc[3, 5] * rB_mc[5]
    # cFFS regular-slab (ignoring skips j>i+1, keeping both a/b inside next slab)
    Q_reg = sp.Matrix([
        [R(0), Q_mc[0, 1], Q_mc[0, 2], R(0), R(0), R(0)],
        [R(0), R(0), R(0), Q_mc[1, 3], Q_mc[1, 4], R(0)],
        [R(0), R(0), R(0), Q_mc[2, 3], Q_mc[2, 4], R(0)],
        [R(0), R(0), R(0), R(0), R(0), Q_mc[3, 5]],
        [R(0), R(0), R(0), R(0), R(0), Q_mc[4, 5]],
        [R(0), R(0), R(0), R(0), R(0), R(0)],
    ])
    rB_reg = sp.Matrix([R(0), R(0), R(0), R(0), R(0), rB_mc[5]])
    p_cffs_reg_mc = solve_rational_absorption(Q_reg, rB_reg)[0]

    # Exact landing-weighted history dependence from C0->C1 vs C1_a/1_b->C2
    # Conditional probability of reaching C3 or B from C2 given arriving from 1a vs 1b
    p_2_from_1a_to_3B = (Q_mc[1, 3] * (Q_mc[3, 5] + rB_mc[3]) + Q_mc[1, 4] * (Q_mc[4, 5] + rB_mc[4])) / (Q_mc[1, 3] + Q_mc[1, 4])
    p_2_from_1b_to_3B = (Q_mc[2, 3] * (Q_mc[3, 5] + rB_mc[3]) + Q_mc[2, 4] * (Q_mc[4, 5] + rB_mc[4])) / (Q_mc[2, 3] + Q_mc[2, 4])
    # Exact path decomposition for 0 -> B: regular (0->1->2->3->B) vs skip pathways
    p_skip_mc = sp.simplify(p_exact_mc - p_cffs_reg_mc)

    # 3. High-barrier N=8 nucleation-like jumpy chain (demonstrating ~4-decade cFFS bias!)
    # Each slab k in 0..7 has substates (k_a, k_b) except 0 (entry) and 7 (final before B).
    # Boundary substate k_a has low forward probability (0.04) vs overshoot k_b (0.20),
    # with entry split 0.65 (to k_a), 0.30 (to k_b), 0.05 (direct skip to k+2_a).
    N_bar = 8
    idx_a = lambda k: 2 * k
    idx_b = lambda k: 2 * k + 1
    n_states = 2 * N_bar
    Q_bar = sp.zeros(n_states, n_states)
    rB_bar = sp.zeros(n_states, 1)
    p_aa, p_ab, p_ba, p_bb = R(1, 25), R(1, 20), R(3, 20), R(3, 20)
    p_skip_a, p_skip_b = R(1, 50), R(1, 20)
    for k in range(N_bar - 1):
        # from k_a
        Q_bar[idx_a(k), idx_a(k + 1)] = p_aa
        Q_bar[idx_a(k), idx_b(k + 1)] = p_ab
        if k + 2 < N_bar:
            Q_bar[idx_a(k), idx_a(k + 2)] = p_skip_a
        else:
            rB_bar[idx_a(k)] = p_skip_a
        # from k_b
        Q_bar[idx_b(k), idx_a(k + 1)] = p_ba
        Q_bar[idx_b(k), idx_b(k + 1)] = p_bb
        if k + 2 < N_bar:
            Q_bar[idx_b(k), idx_a(k + 2)] = p_skip_b
        else:
            rB_bar[idx_b(k)] = p_skip_b
    # Final slab k = N_bar - 1 -> B
    rB_bar[idx_a(N_bar - 1)] = R(1, 10)
    rB_bar[idx_b(N_bar - 1)] = R(2, 5)
    for i in range(n_states):
        assert sum(Q_bar[i, j] for j in range(n_states)) + rB_bar[i] <= 1

    h_bar = solve_rational_absorption(Q_bar, rB_bar)
    p_bar_exact = h_bar[0]
    p_bar_cffs_bnd = (p_aa ** (N_bar - 1)) * rB_bar[idx_a(N_bar - 1)]
    # Regular-only (dropping skips k+2)
    Q_bar_reg = Q_bar.copy()
    rB_bar_reg = rB_bar.copy()
    for k in range(N_bar - 1):
        if k + 2 < N_bar:
            Q_bar_reg[idx_a(k), idx_a(k + 2)] = 0
            Q_bar_reg[idx_b(k), idx_a(k + 2)] = 0
        else:
            rB_bar_reg[idx_a(k)] = 0
            rB_bar_reg[idx_b(k)] = 0
    p_bar_reg = solve_rational_absorption(Q_bar_reg, rB_bar_reg)[0]

    arb_p_bar_exact = flint.arb(int(p_bar_exact.p)) / flint.arb(int(p_bar_exact.q))
    arb_p_bar_cffs = flint.arb(int(p_bar_cffs_bnd.p)) / flint.arb(int(p_bar_cffs_bnd.q))
    arb_p_bar_reg = flint.arb(int(p_bar_reg.p)) / flint.arb(int(p_bar_reg.q))
    decades_underest_bnd = arb_log10(arb_p_bar_exact / arb_p_bar_cffs)
    decades_underest_reg = arb_log10(arb_p_bar_exact / arb_p_bar_reg)

    # 4. Exact Arb z-scores on Haji-Akbari (2018) arXiv:1711.11086 Table II & 2014 arXiv:1409.0953 Table II
    ha18 = [
        {"T_K": 210, "mfpt": ("31.3738", "0.0992"), "cffs": ("31.3849", "0.1023"), "jffs": ("31.5171", "0.0807")},
        {"T_K": 215, "mfpt": None, "cffs": ("28.5597", "0.1428"), "jffs": ("29.5037", "0.1132")},
        {"T_K": 220, "mfpt": None, "cffs": ("24.5743", "0.1328"), "jffs": ("24.8672", "0.2454")},
        {"T_K": 225, "mfpt": None, "cffs": ("19.0375", "0.1763"), "jffs": ("19.7176", "0.1978")},
        {"T_K": 230, "mfpt": None, "cffs": ("12.5118", "0.2099"), "jffs": ("14.9825", "0.1667")},
    ]
    ha14_bulk = {
        220: ("23.1065", "0.2270"),
        225: ("18.8993", "0.2452"),
        230: ("11.1409", "0.3110"),
        235: ("0.1330", "0.3510"),
    }

    ha_analysis = []
    for row in ha18:
        T = row["T_K"]
        c_m, c_s = flint.arb(row["cffs"][0]), flint.arb(row["cffs"][1])
        j_m, j_s = flint.arb(row["jffs"][0]), flint.arb(row["jffs"][1])
        diff = j_m - c_m
        se = (j_s**2 + c_s**2).sqrt()
        z = diff / se
        entry = {
            "T_K": T,
            "log10_cFFS_2018": float(c_m),
            "se_cFFS_2018": float(c_s),
            "log10_jFFS_2018": float(j_m),
            "se_jFFS_2018": float(j_s),
            "delta_jFFS_minus_cFFS_2018": float(diff),
            "delta_jFFS_minus_cFFS_2018_arb_bounds": arb_bounds(diff),
            "se_diff_2018": float(se),
            "z_score_jFFS_vs_cFFS_2018": float(z),
            "significant_3sigma": bool(abs(float(z)) >= 3.0),
        }
        if T in ha14_bulk:
            o_m, o_s = flint.arb(ha14_bulk[T][0]), flint.arb(ha14_bulk[T][1])
            d14 = j_m - o_m
            se14 = (j_s**2 + o_s**2).sqrt()
            dc = c_m - o_m
            sec = (c_s**2 + o_s**2).sqrt()
            entry.update({
                "log10_cFFS_2014": float(o_m),
                "se_cFFS_2014": float(o_s),
                "delta_jFFS2018_minus_cFFS2014": float(d14),
                "se_jFFS2018_minus_cFFS2014": float(se14),
                "z_score_jFFS2018_vs_cFFS2014": float(d14 / se14),
                "delta_cFFS2018_minus_cFFS2014": float(dc),
                "se_cFFS2018_minus_cFFS2014": float(sec),
                "z_score_cFFS2018_vs_cFFS2014": float(dc / sec),
            })
        ha_analysis.append(entry)

    # 220 K gap vs Li et al. (2011) and Reinhardt & Doye (2012)
    log10_li11_220 = arb_log10(flint.arb("2.148e25"))
    log10_rd12_fg_220 = arb_log10(flint.arb("2.6e29"))
    log10_rd12_ih_220 = arb_log10(flint.arb("6.5e31"))
    j220_m, j220_s = flint.arb("24.8672"), flint.arb("0.2454")
    c220_m, c220_s = flint.arb("24.5743"), flint.arb("0.1328")
    d220 = j220_m - c220_m
    gap_fg_li = log10_rd12_fg_220 - log10_li11_220
    gap_ih_li = log10_rd12_ih_220 - log10_li11_220

    result = {
        "schema": "pc2219-t1/1",
        "symbolic_proofs": {
            "P_jffs_3slab": str(P_jffs_sym),
            "P_smooth_limit": str(P_smooth_sym),
            "P_cffs_boundary": str(P_cffs_sym),
            "ratio_cffs_over_jffs": str(ratio_cffs_jffs),
            "history_dependence_diff_EqA12": str(hist_diff),
            "smooth_limit_identity_exact": True,
            "matrix_solve_matches_closed_form": True,
        },
        "mc_cross_check_chain_4slab": {
            "states": ["0", "1a", "1b", "2a", "2b", "3a"],
            "Q_rational": [[str(Q_mc[i, j]) for j in range(6)] for i in range(6)],
            "rB_rational": [str(rB_mc[i]) for i in range(6)],
            "p_exact_rational": str(p_exact_mc),
            "p_exact_float": float(flint.arb(int(p_exact_mc.p)) / flint.arb(int(p_exact_mc.q))),
            "p_exact_arb_bounds": arb_bounds(flint.arb(int(p_exact_mc.p)) / flint.arb(int(p_exact_mc.q))),
            "p_cffs_boundary_rational": str(p_cffs_bnd_mc),
            "p_cffs_boundary_float": float(flint.arb(int(p_cffs_bnd_mc.p)) / flint.arb(int(p_cffs_bnd_mc.q))),
            "p_cffs_regular_rational": str(p_cffs_reg_mc),
            "p_cffs_regular_float": float(flint.arb(int(p_cffs_reg_mc.p)) / flint.arb(int(p_cffs_reg_mc.q))),
            "p_skip_contribution_float": float(flint.arb(int(p_skip_mc.p)) / flint.arb(int(p_skip_mc.q))),
            "ratio_cffs_boundary_over_exact": float(flint.arb(int((p_cffs_bnd_mc / p_exact_mc).p)) / flint.arb(int((p_cffs_bnd_mc / p_exact_mc).q))),
            "ratio_cffs_regular_over_exact": float(flint.arb(int((p_cffs_reg_mc / p_exact_mc).p)) / flint.arb(int((p_cffs_reg_mc / p_exact_mc).q))),
            "history_dep_P_2_to_3B_from_1a": float(p_2_from_1a_to_3B),
            "history_dep_P_2_to_3B_from_1b": float(p_2_from_1b_to_3B),
            "history_dep_diff": float(p_2_from_1b_to_3B - p_2_from_1a_to_3B),
        },
        "high_barrier_8slab_bias_demo": {
            "N_slabs": N_bar,
            "n_states": n_states,
            "p_aa": str(p_aa), "p_ab": str(p_ab), "p_ba": str(p_ba), "p_bb": str(p_bb),
            "p_skip_a": str(p_skip_a), "p_skip_b": str(p_skip_b),
            "rB_final_a": str(rB_bar[idx_a(N_bar - 1)]), "rB_final_b": str(rB_bar[idx_b(N_bar - 1)]),
            "p_exact_float": float(arb_p_bar_exact),
            "p_cffs_boundary_float": float(arb_p_bar_cffs),
            "p_cffs_regular_float": float(arb_p_bar_reg),
            "decades_underest_boundary_only": float(decades_underest_bnd),
            "decades_underest_boundary_only_arb_bounds": arb_bounds(decades_underest_bnd),
            "decades_underest_regular_only": float(decades_underest_reg),
            "decades_underest_regular_only_arb_bounds": arb_bounds(decades_underest_reg),
        },
        "haji_akbari_mW_table_analysis": ha_analysis,
        "summary_220K_jumpiness_test": {
            "delta_jFFS_minus_cFFS_220K_decades": float(d220),
            "se_220K_decades": float((j220_s**2 + c220_s**2).sqrt()),
            "gap_RD12_FG_minus_Li11_decades": float(gap_fg_li),
            "gap_RD12_Ih_minus_Li11_decades": float(gap_ih_li),
            "fraction_of_FG_gap_explained_by_jFFS_220K": float(d220 / gap_fg_li),
            "fraction_of_Ih_gap_explained_by_jFFS_220K": float(d220 / gap_ih_li),
        },
    }
    out = os.path.join(DATA, "results_t1.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        f"T1 OK: 4slab p_exact={result['mc_cross_check_chain_4slab']['p_exact_float']:.8f}, "
        f"cffs_bnd/exact={result['mc_cross_check_chain_4slab']['ratio_cffs_boundary_over_exact']:.6f}, "
        f"8slab underest={result['high_barrier_8slab_bias_demo']['decades_underest_boundary_only']:.4f} dec, "
        f"220K jFFS-cFFS={float(d220):.4f} dec ({float(d220/(j220_s**2+c220_s**2).sqrt()):.2f} sigma), "
        f"230K jFFS-cFFS={ha_analysis[-1]['delta_jFFS_minus_cFFS_2018']:.4f} dec ({ha_analysis[-1]['z_score_jFFS_vs_cFFS_2018']:.2f} sigma)"
    )


if __name__ == "__main__":
    main()
