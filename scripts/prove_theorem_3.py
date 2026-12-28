#!/usr/bin/env python3
"""Theorem 3: Exact 1D Ising-like stacking-disorder free-energy theorem
(Cheng, Dellago & Ceriotti 2018, arXiv:1807.05551 Eqs. (3)-(5)), exact DP
cubicity distribution vs brute-force 2^k enumeration, and 80-dps Arb bounds
at 220 K and 240 K.
"""
from __future__ import annotations

import itertools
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


def bilayer_areas_arb(N: int, v_s: flint.arb) -> tuple[flint.arb, flint.arb, list[flint.arb]]:
    """Ideal ice Ih bilayer geometry: V_cell = 4 v_s, c/a = sqrt(8/3),
    a = (2*sqrt(2)*v_s)^(1/3), d_b = c/2 = sqrt(2/3)*a."""
    pi = flint.arb.pi()
    a = (flint.arb(2) * flint.arb(2).sqrt() * v_s) ** (flint.arb(1) / 3)
    d_b = (flint.arb(2) / flint.arb(3)).sqrt() * a
    R = (flint.arb(3) * flint.arb(N) * v_s / (flint.arb(4) * pi)) ** (flint.arb(1) / 3)
    k_max = max(1, int(float(flint.arb(2) * R / d_b)))
    mid = flint.arb(k_max + 1) / flint.arb(2)
    areas = []
    for k in range(1, k_max + 1):
        z = (flint.arb(k) - mid) * d_b
        r2 = R**2 - z**2
        if float(r2) > 0.0:
            areas.append(pi * r2)
    return R, d_b, areas


def exact_stacking_dp(areas: list[flint.arb], beta_gsf: flint.arb) -> dict:
    """Exact polynomial-time DP for Z(m) = sum_{|s|=m} exp(-beta*gsf*sum_k s_k A_k)."""
    k_max = len(areas)
    dp = [flint.arb(0)] * (k_max + 1)
    dp[0] = flint.arb(1)
    for A in areas:
        w = (-beta_gsf * A).exp()
        new_dp = [flint.arb(0)] * (k_max + 1)
        for m in range(k_max + 1):
            new_dp[m] += dp[m]
            if m + 1 <= k_max:
                new_dp[m + 1] += dp[m] * w
        dp = new_dp
    Z_tot = sum(dp, flint.arb(0))
    Z_prod = flint.arb(1)
    mean_c = flint.arb(0)
    var_c = flint.arb(0)
    for A in areas:
        w = (-beta_gsf * A).exp()
        Zk = flint.arb(1) + w
        pk = w / Zk
        Z_prod *= Zk
        mean_c += pk
        var_c += pk * (flint.arb(1) - pk)
    assert float(abs(Z_tot - Z_prod) / Z_prod) < 1e-60
    mean_c /= flint.arb(k_max)
    var_c /= flint.arb(k_max) ** 2
    dG_sf_kBT = -Z_prod.log()
    dG_Ic_minus_Ih_kBT = beta_gsf * sum(areas, flint.arb(0))
    cubicity_G_kBT = [float(-(zm / Z_prod).log()) if float(zm) > 0 else None for zm in dp]
    return {
        "k_max": k_max,
        "Z_prod": Z_prod,
        "dG_sf_kBT": dG_sf_kBT,
        "dG_Ic_minus_Ih_kBT": dG_Ic_minus_Ih_kBT,
        "mean_cubicity": mean_c,
        "std_cubicity": var_c.sqrt(),
        "Z_by_m": dp,
        "G_rel_by_m_kBT": cubicity_G_kBT,
    }


def main() -> None:
    os.makedirs(DATA, exist_ok=True)

    # 1. Symbolic proofs in SymPy
    x = sp.symbols("x", real=True)  # x = beta * A_k * gamma_sf
    Z_k = 1 + sp.exp(-x)
    f_k = -sp.log(Z_k)
    p_k = sp.diff(f_k, x)  # = exp(-x)/(1 + exp(-x)) = 1/(1 + exp(x))
    t = sp.symbols("t", positive=True)
    assert sp.cancel((p_k - 1 / (1 + sp.exp(x))).rewrite(sp.exp).subs(sp.exp(x), t).subs(sp.exp(-x), 1 / t)) == 0
    p_k = 1 / (1 + sp.exp(x))
    dp_dx = sp.diff(p_k, x)
    assert sp.cancel((dp_dx + p_k * (1 - p_k)).rewrite(sp.exp).subs(sp.exp(x), t).subs(sp.exp(-x), 1 / t)) == 0  # strictly decreasing in x!
    f_series = sp.series(f_k, x, 0, 4).removeO()
    assert sp.simplify(f_series - (-sp.log(2) + x / 2 - x**2 / 8)) == 0
    # Note: for bulk pure Ic minus Ih: Delta G / V = gamma_sf / d_b (exact identity)
    gsf, db, vs = sp.symbols("gsf db vs", positive=True)
    mu_diff_expr = gsf * vs / db

    # 2. Exact physical constants (SI 2019 exact)
    kB = flint.arb("1.380649e-23")
    NA = flint.arb("6.02214076e23")
    R_gas = kB * NA  # J/(mol K)
    ln10 = flint.arb(10).log()
    vs_m3 = flint.arb("30.48e-30")  # Cheng et al. 2018 Table I (mW at 240 K, 1 bar)

    # Verify bilayer identity: A_cell_hex * d_b == 2 * v_s
    a_test = (flint.arb(2) * flint.arb(2).sqrt() * vs_m3) ** (flint.arb(1) / 3)
    d_b_test = (flint.arb(2) / flint.arb(3)).sqrt() * a_test
    A_hex_cell = (flint.arb(3).sqrt() / flint.arb(2)) * a_test**2
    bilayer_vol_err = abs(A_hex_cell * d_b_test - flint.arb(2) * vs_m3) / (flint.arb(2) * vs_m3)
    assert float(bilayer_vol_err) < 1e-75

    # Exact brute-force 2^k check on k_max = 12 at T=240 K, gsf=0.11 mJ/m^2
    gsf_ref = flint.arb("0.11e-3")
    T240 = flint.arb("240")
    beta_gsf_240 = gsf_ref / (kB * T240)
    _, _, areas_bf = bilayer_areas_arb(550, vs_m3)
    areas_12 = areas_bf[:12] if len(areas_bf) >= 12 else areas_bf
    dp_bf = exact_stacking_dp(areas_12, beta_gsf_240)
    Z_bf = flint.arb(0)
    for bits in itertools.product((0, 1), repeat=len(areas_12)):
        e = sum((areas_12[i] for i, b in enumerate(bits) if b == 1), flint.arb(0))
        Z_bf += (-beta_gsf_240 * e).exp()
    bf_rel_err = float(abs(Z_bf - dp_bf["Z_prod"]) / Z_bf)
    assert bf_rel_err < 1e-75

    # Check Cheng et al. (2018) at T=240 K, N=550, and gamma_sf sweep
    gsf_240_table = []
    for g_mJ in ["0.0", "0.05", "0.10", "0.11", "0.15", "0.20"]:
        gsf_v = flint.arb(g_mJ) * flint.arb("1e-3")
        R_n, d_b, areas = bilayer_areas_arb(550, vs_m3)
        res = exact_stacking_dp(areas, gsf_v / (kB * T240))
        dG_sf_kJmol = res["dG_sf_kBT"] * R_gas * T240 / flint.arb(1000)
        mu_Ic_Ih_kJmol = (gsf_v * vs_m3 / d_b) * NA / flint.arb(1000)
        dlog10_J = -res["dG_sf_kBT"] / ln10
        gsf_240_table.append({
            "gamma_sf_mJ_m2": float(flint.arb(g_mJ)),
            "k_max": res["k_max"],
            "dG_sf_kBT": float(res["dG_sf_kBT"]),
            "dG_sf_kBT_arb_bounds": arb_bounds(res["dG_sf_kBT"]),
            "dG_sf_kJ_mol": float(dG_sf_kJmol),
            "mu_Ic_minus_Ih_kJ_mol": float(mu_Ic_Ih_kJmol),
            "mean_cubicity": float(res["mean_cubicity"]),
            "std_cubicity": float(res["std_cubicity"]),
            "delta_log10_J_acceleration": float(dlog10_J),
        })

    # Size sweep at T=220 K and T=240 K with gamma_sf = 0.11 mJ/m^2 (and 0.05 mJ/m^2)
    T220 = flint.arb("220")
    size_sweep = []
    for T_val, N_list in [(220, [85, 114, 150, 200, 265]), (240, [350, 550, 1000, 5000])]:
        Tv = flint.arb(str(T_val))
        for N in N_list:
            R_n, d_b, areas = bilayer_areas_arb(N, vs_m3)
            r0 = exact_stacking_dp(areas, flint.arb(0))
            r11 = exact_stacking_dp(areas, flint.arb("0.11e-3") / (kB * Tv))
            dG_kJ_11 = r11["dG_sf_kBT"] * R_gas * Tv / flint.arb(1000)
            size_sweep.append({
                "T_K": T_val,
                "N": N,
                "R_angstrom": float(R_n * flint.arb("1e10")),
                "d_b_angstrom": float(d_b * flint.arb("1e10")),
                "k_max": r11["k_max"],
                "max_entropy_gain_kBT_gsf0": float(-r0["dG_sf_kBT"]),
                "max_log10_J_boost_gsf0": float(-r0["dG_sf_kBT"] / ln10),
                "dG_sf_kBT_gsf_0p11": float(r11["dG_sf_kBT"]),
                "dG_sf_kBT_gsf_0p11_arb_bounds": arb_bounds(r11["dG_sf_kBT"]),
                "dG_sf_kJ_mol_gsf_0p11": float(dG_kJ_11),
                "log10_J_boost_gsf_0p11": float(-r11["dG_sf_kBT"] / ln10),
                "mean_cubicity_gsf_0p11": float(r11["mean_cubicity"]),
            })

    # Export concrete N=550, T=240 K, gamma_sf=0.11 mJ/m^2 areas for C++17 DP + MC cross-check
    R550, db550, areas550 = bilayer_areas_arb(550, vs_m3)
    res550 = exact_stacking_dp(areas550, flint.arb("0.11e-3") / (kB * T240))
    # Also exact N=114, T=220 K, gamma_sf=0.11 mJ/m^2
    _, _, areas114 = bilayer_areas_arb(114, vs_m3)
    res114 = exact_stacking_dp(areas114, flint.arb("0.11e-3") / (kB * T220))

    # Crossover size N_cross where mean_cubicity drops below 0.25 at gamma_sf = 0.11 mJ/m^2, T=240 K
    N_cross_025 = None
    for N in [1000, 2000, 5000, 10000, 20000, 50000, 100000]:
        _, _, ar = bilayer_areas_arb(N, vs_m3)
        rr = exact_stacking_dp(ar, flint.arb("0.11e-3") / (kB * T240))
        if float(rr["mean_cubicity"]) < 0.25:
            N_cross_025 = {"N_approx": N, "mean_cubicity": float(rr["mean_cubicity"])}
            break

    result = {
        "schema": "pc2219-t3/1",
        "symbolic_proofs": {
            "f_k_taylor_order3": str(f_series),
            "p_k_cubicity": str(p_k),
            "dp_dx_identity": "-p_k*(1 - p_k) < 0",
            "mu_Ic_minus_Ih_expr": str(mu_diff_expr),
            "bilayer_volume_identity_rel_err": float(bilayer_vol_err),
            "dp_vs_bruteforce_12layer_rel_err": bf_rel_err,
        },
        "cheng2018_240K_N550_sweep": gsf_240_table,
        "size_sweep_220K_240K": size_sweep,
        "crossover_cubicity_below_0p25_240K": N_cross_025,
        "crosscheck_inputs_240K_N550": {
            "T_K": 240.0,
            "N": 550,
            "gamma_sf_mJ_m2": 0.11,
            "k_max": res550["k_max"],
            "beta_gsf_areas": [float(A * flint.arb("0.11e-3") / (kB * T240)) for A in areas550],
            "dG_sf_kBT": float(res550["dG_sf_kBT"]),
            "dG_sf_kBT_arb_bounds": arb_bounds(res550["dG_sf_kBT"]),
            "mean_cubicity": float(res550["mean_cubicity"]),
            "std_cubicity": float(res550["std_cubicity"]),
        },
        "crosscheck_inputs_220K_N114": {
            "T_K": 220.0,
            "N": 114,
            "gamma_sf_mJ_m2": 0.11,
            "k_max": res114["k_max"],
            "beta_gsf_areas": [float(A * flint.arb("0.11e-3") / (kB * T220)) for A in areas114],
            "dG_sf_kBT": float(res114["dG_sf_kBT"]),
            "mean_cubicity": float(res114["mean_cubicity"]),
        },
        "comparison_cheng2018_240K": {
            "cheng_dG_sf_reported_kJ_mol": -8.0,
            "cheng_G_Ih_kJ_mol": 192.0,
            "cheng_G_mixed_kJ_mol": 184.0,
            "cheng_dG_sf_implied_decades": float(flint.arb("8000") / (R_gas * T240 * ln10)),
            "cheng_J_mixed_over_Ih_decades": float(arb_log10(flint.arb("0.3") / flint.arb("5e-3"))),
            "model_dG_sf_kJ_mol_gsf_0p11": float(res550["dG_sf_kBT"] * R_gas * T240 / flint.arb(1000)),
            "model_log10_J_boost_gsf_0p11": float(-res550["dG_sf_kBT"] / ln10),
        },
    }
    out = os.path.join(DATA, "results_t3.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        f"T3 OK: 12-layer DP vs BF err={bf_rel_err:.2e}, "
        f"240K N=550 (gsf=0.11) k={res550['k_max']}, dG_sf={result['comparison_cheng2018_240K']['model_dG_sf_kJ_mol_gsf_0p11']:.3f} kJ/mol "
        f"(+{result['comparison_cheng2018_240K']['model_log10_J_boost_gsf_0p11']:.3f} dec, <c>={float(res550['mean_cubicity']):.4f}), "
        f"220K N=114 max boost={size_sweep[1]['max_log10_J_boost_gsf0']:.3f} dec"
    )


if __name__ == "__main__":
    main()
