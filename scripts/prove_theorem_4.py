#!/usr/bin/env python3
"""Theorem 4: Exact 2-channel master-equation invariance (testing Reinhardt &
Doye 2012's greedy path-selection hypothesis), finite-sample channel-extinction
probability, and mW kinetic prefactor J_0 = Z * rho_liq * f+ audit across
non-FFS (US, seeding, VUS/CNT) primary estimates.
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


def arb_bounds(x: flint.arb) -> list[str]:
    return [x.lower().str(25), x.upper().str(25)]


def arb_log10(x: flint.arb) -> flint.arb:
    return x.log() / flint.arb(10).log()


def main() -> None:
    os.makedirs(DATA, exist_ok=True)

    # 1. Exact symbolic 2-channel master equation with inter-channel relaxation k_r
    # States: 1 (channel 1: easy entry p1, hard exit q1), 2 (channel 2: hard entry p2, easy exit q2)
    # Transitions: A -> 1 (rate a1), A -> 2 (rate a2); 1 <-> 2 (rate kr); 1 -> B (q1), 1 -> A (d1); 2 -> B (q2), 2 -> A (d2)
    a1, a2, q1, q2, d1, d2, kr = sp.symbols("a1 a2 q1 q2 d1 d2 kr", positive=True)
    # Steady state with [A] = 1:
    # (d1 + q1 + kr) c1 - kr c2 = a1
    # -kr c1 + (d2 + q2 + kr) c2 = a2
    M = sp.Matrix([
        [d1 + q1 + kr, -kr],
        [-kr, d2 + q2 + kr],
    ])
    rhs = sp.Matrix([a1, a2])
    c_sol = M.LUsolve(rhs)
    J_exact = sp.simplify(q1 * c_sol[0] + q2 * c_sol[1])
    J_norel = sp.simplify(J_exact.subs(kr, 0))
    J_1_only = sp.simplify(a1 * q1 / (d1 + q1))
    J_2_only = sp.simplify(a2 * q2 / (d2 + q2))
    assert sp.simplify(J_norel - (J_1_only + J_2_only)) == 0

    # Derivative with respect to kr (does relaxation increase or decrease flux?)
    dJ_dkr = sp.factor(sp.diff(J_exact, kr))
    # Sign of numerator of J_fast - J_norel:
    J_fast = sp.simplify(sp.limit(J_exact, kr, sp.oo))
    # Exact fast-relaxation limit: (a1 + a2)*(q1+q2)/(d1+d2+q1+q2)
    assert sp.simplify(J_fast - (a1 + a2) * (q1 + q2) / (d1 + d2 + q1 + q2)) == 0

    # Exact case where channel 1 is fast early (a1 >> a2) and channel 2 is fast late (q2 >> q1)
    # Show J_exact(kr=0) = J_1 + J_2 >= max(J_1, J_2) ALWAYS, and check J_fast vs J_norel:
    # When d1=d2=d, q2 > q1, a1 > a2:
    d_sym = sp.symbols("d", positive=True)
    diff_fast_norel = sp.factor((J_fast - J_norel).subs({d1: d_sym, d2: d_sym}))

    # 2. Concrete numerical 2-channel test (for C++17 cross-check)
    R = sp.Rational
    sub_num = {a1: R(1, 10), a2: R(1, 200), d1: R(1), d2: R(1), q1: R(1, 500), q2: R(1, 2), kr: R(1, 20)}
    J_num_kr0 = sp.simplify(J_norel.subs(sub_num))
    J_num_krel = sp.simplify(J_exact.subs(sub_num))
    J_num_fast = sp.simplify(J_fast.subs(sub_num))
    J1_val = sp.simplify(J_1_only.subs(sub_num))
    J2_val = sp.simplify(J_2_only.subs(sub_num))

    # 3. Finite-sample channel-extinction probability: P_ext(M, p2) = (1 - p2)^M
    # Early barrier difference dG_early -> branching fraction p2 = 1 / (1 + exp(dG_early))
    extinction_table = []
    for dG_e in [0.0, 2.0, 4.0, 5.5, 7.0, 8.0, 10.0, 12.0]:
        dg = flint.arb(str(dG_e))
        p2 = flint.arb(1) / (flint.arb(1) + dg.exp())
        row = {"dG_early_kBT": dG_e, "p2_branching": float(p2)}
        for M in [500, 1000, 2000, 3000]:
            p_ext = (flint.arb(1) - p2) ** M
            row[f"P_ext_M{M}"] = float(p_ext)
        M_min_95 = (-flint.arb("0.05").log()) / (-(flint.arb(1) - p2).log()) if dG_e > 0 else flint.arb("0.05").log() / (flint.arb("0.5").log())
        M_min_99 = (-flint.arb("0.01").log()) / (-(flint.arb(1) - p2).log()) if dG_e > 0 else flint.arb("0.01").log() / (flint.arb("0.5").log())
        row["M_min_95pct"] = float(M_min_95)
        row["M_min_99pct"] = float(M_min_99)
        row["M_min_95pct_arb_bounds"] = arb_bounds(M_min_95)
        extinction_table.append(row)

    # 4. mW kinetic prefactor J_0 = Z * rho_liq * f+ audit across primary sources
    # IMPORTANT: None of these 10 entries comes from a forward-flux (FFS) calculation.
    # They are from umbrella-sampling, seeding, and CNT/VUS-based studies (with Gispen24
    # using a fixed input value averaging Russo14). Thus this spread does NOT test
    # whether FFS and US agree on kinetics and does NOT rule out J_0 for FFS vs US.
    # Note: Cheng 2018 Table I reports v_l = 29.79 A^3 -> rho_liq = 1/v_l = 3.3568e28 m^-3
    rho_rd = flint.arb("3.3e28")
    rho_ch = flint.arb(1) / flint.arb("29.79e-30")
    j0_rows = [
        {"source": "Reinhardt & Doye (2012) Ih-seed", "method_family": "umbrella_sampling", "T_K": 220.0, "rho_liq_m3": float(rho_rd),
         "Z": float(flint.arb("0.000344").sqrt()), "f_plus_s1": 1.175e13,
         "J0": float(flint.arb("0.000344").sqrt() * rho_rd * flint.arb("1.175e13"))},
        {"source": "Russo et al. (2014) [via Espinosa14 Tab IV]", "method_family": "umbrella_sampling", "T_K": 215.1, "rho_liq_m3": float(rho_rd),
         "Z": 0.018, "f_plus_s1": 0.8e13,
         "J0": float(flint.arb("0.018") * rho_rd * flint.arb("0.8e13"))},
        {"source": "Russo et al. (2014) [via Espinosa14 Tab IV]", "method_family": "umbrella_sampling", "T_K": 225.0, "rho_liq_m3": float(rho_rd),
         "Z": 0.0115, "f_plus_s1": 2.6e13,
         "J0": float(flint.arb("0.0115") * rho_rd * flint.arb("2.6e13"))},
        {"source": "Russo et al. (2014) [via Espinosa14 Tab IV]", "method_family": "umbrella_sampling", "T_K": 235.0, "rho_liq_m3": float(rho_rd),
         "Z": 0.0077, "f_plus_s1": 4.7e13,
         "J0": float(flint.arb("0.0077") * rho_rd * flint.arb("4.7e13"))},
        {"source": "Espinosa et al. (2014) Tab IV", "method_family": "seeding", "T_K": 215.1, "rho_liq_m3": float(rho_rd),
         "Z": 0.016, "f_plus_s1": 1.0e13,
         "J0": float(flint.arb("0.016") * rho_rd * flint.arb("1.0e13"))},
        {"source": "Espinosa et al. (2014) Tab IV", "method_family": "seeding", "T_K": 225.0, "rho_liq_m3": float(rho_rd),
         "Z": 0.0109, "f_plus_s1": 2.0e13,
         "J0": float(flint.arb("0.0109") * rho_rd * flint.arb("2.0e13"))},
        {"source": "Espinosa et al. (2014) Tab IV", "method_family": "seeding", "T_K": 235.0, "rho_liq_m3": float(rho_rd),
         "Z": 0.0070, "f_plus_s1": 4.1e13,
         "J0": float(flint.arb("0.0070") * rho_rd * flint.arb("4.1e13"))},
        {"source": "Gispen et al. (2024) VUS fixed J0", "method_family": "fixed_input_avg_Russo14", "T_K": 225.0, "rho_liq_m3": None,
         "Z": None, "f_plus_s1": None, "J0": 5.0e39},
        {"source": "Cheng et al. (2018) Tab I mixed", "method_family": "umbrella_sampling_GDS", "T_K": 240.0, "rho_liq_m3": float(rho_ch),
         "Z": 0.004, "f_plus_s1": 3.0e13,
         "J0": float(flint.arb("0.004") * rho_ch * flint.arb("3.0e13"))},
        {"source": "Cheng et al. (2018) Tab I Ih", "method_family": "umbrella_sampling_GDS", "T_K": 240.0, "rho_liq_m3": float(rho_ch),
         "Z": 0.003, "f_plus_s1": 3.0e13,
         "J0": float(flint.arb("0.003") * rho_ch * flint.arb("3.0e13"))},
    ]
    for r in j0_rows:
        l10 = arb_log10(flint.arb(str(r["J0"])))
        r["log10_J0"] = float(l10)
        r["log10_J0_arb_bounds"] = arb_bounds(l10)

    log10_j0_vals = [r["log10_J0"] for r in j0_rows]
    j0_span_decades = max(log10_j0_vals) - min(log10_j0_vals)

    # Also compare Haji-Akbari (2014) bulk initial flux Phi_0 (which includes barrier-crossing return factor)
    # Note Phi_0 (~1e36) is NOT J_0 (~5e39), because lambda_0=9..11 already has barrier suppression exp(-dG(lambda_0))!
    result = {
        "schema": "pc2219-t4/1",
        "symbolic_proofs": {
            "J_exact_2channel": str(J_exact),
            "J_norel_equals_J1_plus_J2": True,
            "J_fast_limit": str(J_fast),
            "dJ_dkr": str(dJ_dkr),
            "diff_fast_minus_norel_equal_d": str(diff_fast_norel),
        },
        "numerical_2channel_crosscheck": {
            "params": {str(k): str(v) for k, v in sub_num.items()},
            "J1_only": float(J1_val),
            "J2_only": float(J2_val),
            "J_norel_kr0": float(J_num_kr0),
            "J_with_kr_0p05": float(J_num_krel),
            "J_fast_limit": float(J_num_fast),
            "J_exact_geq_max_single_channel": bool(J_num_kr0 >= max(J1_val, J2_val)),
            "ratio_J_fast_over_J_norel": float(J_num_fast / J_num_kr0),
            "ratio_J_with_kr_over_J_norel": float(J_num_krel / J_num_kr0),
        },
        "finite_sample_channel_extinction": extinction_table,
        "kinetic_prefactor_J0_audit": j0_rows,
        "kinetic_prefactor_summary": {
            "total_entries": len(j0_rows),
            "ffs_entry_count": 0,
            "fixed_input_count": sum(1 for r in j0_rows if r["method_family"] == "fixed_input_avg_Russo14"),
            "non_ffs_computed_count": sum(1 for r in j0_rows if r["method_family"] != "fixed_input_avg_Russo14"),
            "min_log10_J0": min(log10_j0_vals),
            "max_log10_J0": max(log10_j0_vals),
            "full_span_decades": j0_span_decades,
            "max_J0_over_min_J0": float(flint.arb(10) ** flint.arb(str(j0_span_decades))),
            "rules_out_J0_for_ffs_vs_us": False,
            "scope_note": (
                "All 10 entries come from US, seeding, or US/GDS studies (plus 1 fixed input value "
                "5e39 m^-3 s^-1 in Gispen et al. 2024 averaging Russo et al. 2014); 0 come from FFS. "
                "FFS reports R = Phi_0 * prod P(lambda_{i+1}|lambda_i) without separating J_0 from "
                "exp(-dG*/kBT), and Phi_0 (~1e36 m^-3 s^-1 at lambda_0=9..11) is not J_0. Therefore "
                "this 0.597-decade spread shows internal consistency among non-FFS mW estimates only "
                "and does NOT rule out J_0/kinetic differences between FFS and US."
            ),
        },
    }
    out = os.path.join(DATA, "results_t4.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        f"T4 OK: J_fast/J_norel={result['numerical_2channel_crosscheck']['ratio_J_fast_over_J_norel']:.3f}, "
        f"dG_early=5.5 P_ext(M=1000)={extinction_table[3]['P_ext_M1000']:.4f}, "
        f"non-FFS J0 span={j0_span_decades:.3f} dec ({result['kinetic_prefactor_summary']['min_log10_J0']:.3f}..{result['kinetic_prefactor_summary']['max_log10_J0']:.3f}, 0 FFS entries)"
    )


if __name__ == "__main__":
    main()
