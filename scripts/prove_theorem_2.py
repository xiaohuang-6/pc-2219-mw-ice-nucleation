#!/usr/bin/env python3
"""Theorem 2: Exact CNT & aCNT barrier-sensitivity elasticities, curvature
correction (Cheng et al. 2018 Eq. (2)), surface-shell inflation bias (Li et al.
2011 vs Reinhardt & Doye 2012), extreme-value P(n_max) normalization shift, and
80-dps Arb verification of Gispen et al. (2024) Table II aCNT fits for mW.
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

    # 1. Exact SymPy CNT identities and elasticities
    n, gamma, dmu, rhos, kBT, zeta = sp.symbols("n gamma dmu rhos kBT zeta", positive=True)
    c_s = (36 * sp.pi) ** sp.Rational(1, 3) * rhos ** sp.Rational(-2, 3) * gamma
    G_cnt = -dmu * n + c_s * n ** sp.Rational(2, 3)
    dG_dn = sp.diff(G_cnt, n)
    nc_expr = sp.simplify(sp.solve(sp.Eq(dG_dn, 0), n)[0])
    dG_star = sp.simplify(G_cnt.subs(n, nc_expr))
    d2G_nc = sp.simplify(sp.diff(G_cnt, n, 2).subs(n, nc_expr))
    Z_sq = sp.simplify(-d2G_nc / (2 * sp.pi * kBT))
    Z_expr = sp.simplify(sp.sqrt(Z_sq))

    assert sp.simplify(nc_expr - 32 * sp.pi * gamma**3 / (3 * rhos**2 * dmu**3)) == 0
    assert sp.simplify(dG_star - 16 * sp.pi * gamma**3 / (3 * rhos**2 * dmu**2)) == 0
    assert sp.simplify(dG_star - sp.Rational(1, 2) * dmu * nc_expr) == 0
    assert sp.simplify(Z_sq - dG_star / (3 * sp.pi * kBT * nc_expr**2)) == 0

    el_gamma = sp.simplify(gamma * sp.diff(sp.log(dG_star), gamma))
    el_dmu = sp.simplify(dmu * sp.diff(sp.log(dG_star), dmu))
    el_rhos = sp.simplify(rhos * sp.diff(sp.log(dG_star), rhos))
    assert (el_gamma, el_dmu, el_rhos) == (3, -2, -2)

    # Curvature / dividing-surface correction (Cheng et al. 2018 Eq. (2)):
    # G(n) = -dmu*n + c_s*n^(2/3)*(1 + zeta*n^(-1/3))
    z_sym = sp.symbols("z_sym", real=True)
    G_curv = -dmu * n + c_s * (n ** sp.Rational(2, 3) + z_sym * n ** sp.Rational(1, 3))
    # First-order envelope theorem: dG*(z)/dz|_{z=0} = partial G/partial z |_{n=nc(0), z=0}
    dGstar_dz_0 = sp.simplify(sp.diff(G_curv, z_sym).subs({z_sym: 0, n: nc_expr}))
    assert sp.simplify(dGstar_dz_0 - c_s * nc_expr ** sp.Rational(1, 3)) == 0

    # Surface-shell relabelling invariance & apparent-gamma bias:
    # Relabelling the same physical critical cluster by a strictly monotone map
    # n' = phi(n) = n * (1 + alpha * n^(-1/3))^3 preserves G_tilde(n') = G(phi^-1(n')),
    # so the true barrier height max_{n'} G_tilde(n') = max_n G(n) and true rate J are
    # INVARIANT (delta dG* = 0, delta log10 J = 0). Apparent gamma_app / gamma_true
    # inflates by (N_app / N_core)^(1/3) ONLY when fitting N_app to fixed-bulk-dmu CNT
    # (Reinhardt & Doye 2012, arXiv:1109.6837, Sec. III.A [III.1], pp. 6-7).
    N_c, alpha = sp.symbols("N_c alpha", positive=True)
    N_app = N_c * (1 + alpha * N_c ** sp.Rational(-1, 3)) ** 3
    gamma_ratio_cnt = sp.simplify((N_app / N_c) ** sp.Rational(1, 3))
    dG_ratio_cnt = sp.simplify(N_app / N_c)
    assert sp.simplify(gamma_ratio_cnt - (1 + alpha * N_c ** sp.Rational(-1, 3))) == 0
    # Verify exact stationarity and barrier-height invariance under N_app^(1/3) = n^(1/3) + alpha:
    d_Napp_d_Nc = sp.simplify(sp.diff(N_app, N_c))
    assert sp.simplify(d_Napp_d_Nc - (1 + alpha * N_c ** sp.Rational(-1, 3)) ** 2) == 0
    xp = sp.symbols("xp", positive=True)
    # Inverse map: n(xp) = (xp - alpha)^3, so G_tilde(xp) = G_cnt((xp - alpha)^3)
    G_tilde_xp = -dmu * (xp - alpha) ** 3 + c_s * (xp - alpha) ** 2
    dG_tilde_dxp = sp.factor(sp.diff(G_tilde_xp, xp))
    # Critical root with xp > alpha is xp_c = nc^(1/3) + alpha
    xp_c = sp.simplify(nc_expr ** sp.Rational(1, 3) + alpha)
    assert sp.simplify(dG_tilde_dxp.subs(xp, xp_c)) == 0
    assert sp.simplify(G_tilde_xp.subs(xp, xp_c) - dG_star) == 0

    # Extreme-value P(n_max) vs single-cluster P_1(n) (Auer & Frenkel):
    # P(n_max = n) = (1 - P_gt)^N - (1 - P_gt - p_n)^N
    N_sys, p_n, P_gt = sp.symbols("N_sys p_n P_gt")
    # Expand to order 2 in (p_n, P_gt) using Taylor series in eps scaling (p_n -> eps*p_n, P_gt -> eps*P_gt)
    eps = sp.symbols("eps")
    f_ev = (1 - eps * P_gt) ** N_sys - (1 - eps * (P_gt + p_n)) ** N_sys
    ev_series = sp.series(f_ev, eps, 0, 3).removeO()
    coeff_1 = sp.simplify(sp.expand(ev_series).coeff(eps, 1))
    coeff_2 = sp.simplify(sp.expand(ev_series).coeff(eps, 2))
    assert sp.simplify(coeff_1 - N_sys * p_n) == 0
    assert sp.simplify(coeff_2 + N_sys * (N_sys - 1) * p_n * (2 * P_gt + p_n) / 2) == 0

    # 2. Exact 80-dps Arb physical constants (SI 2019 exact)
    kB = flint.arb("1.380649e-23")
    NA = flint.arb("6.02214076e23")
    M_H2O = flint.arb("0.01801528")
    pi = flint.arb.pi()
    ln10 = flint.arb(10).log()

    # 220 K mW CNT sensitivity table (R&D 2012 parameters: dmu/kBT = 118/220, rho_s = 0.982 g/cm^3)
    T220 = flint.arb("220")
    rho_s_220 = flint.arb("982") * NA / M_H2O
    dmu_220_kT = flint.arb("118") / flint.arb("220")
    dmu_220_SI = dmu_220_kT * kB * T220
    J0_ref = flint.arb("7.2e39")

    gamma_table = []
    for label, g_mJ in [
        ("RD12_Ih_fit", "22.9"),
        ("RD12_TIP4P_ref", "24.0"),
        ("RD12_FG_fit", "26.2"),
        ("Espinosa14_Tm_ref", "29.6"),
        ("Li11_CNT_fit", "31.01"),
        ("RD12_LiOP_fixed_dmu", "34.9"),
    ]:
        g = flint.arb(g_mJ) * flint.arb("1e-3")
        nc = flint.arb(32) * pi * g**3 / (flint.arb(3) * rho_s_220**2 * dmu_220_SI**3)
        dG = flint.arb(16) * pi * g**3 / (flint.arb(3) * rho_s_220**2 * dmu_220_SI**2 * kB * T220)
        Z = (dG / (flint.arb(3) * pi * nc**2)).sqrt()
        log10_J = arb_log10(J0_ref) - dG / ln10
        gamma_table.append({
            "label": label,
            "gamma_mJ_m2": float(flint.arb(g_mJ)),
            "n_c": float(nc),
            "dG_star_kBT": float(dG),
            "dG_star_kBT_arb_bounds": arb_bounds(dG),
            "Z": float(Z),
            "log10_J_m3_s": float(log10_J),
            "log10_J_arb_bounds": arb_bounds(log10_J),
        })

    # Finite perturbation sensitivity around baseline (gamma=26.2 mJ/m^2, dG*=34.69 kBT)
    dG_base_exact = (flint.arb(16) * pi * (flint.arb("26.2e-3"))**3
                     / (flint.arb(3) * rho_s_220**2 * dmu_220_SI**2 * kB * T220))
    sens_table = []
    for dg_pct in [-10, -5, 5, 10, 15]:
        dg = flint.arb(dg_pct) / flint.arb(100)
        shift_dec = -dG_base_exact * ((1 + dg)**3 - 1) / ln10
        sens_table.append({
            "delta_gamma_frac": float(dg),
            "delta_log10_J_decades": float(shift_dec),
            "delta_log10_J_arb_bounds": arb_bounds(shift_dec),
        })

    # Curvature shift at 240 K (Cheng et al. 2018: mu_Ih = -0.649 kJ/mol, v_s = 30.48 A^3,
    # gamma_inf = 28.2 mJ/m^2, zeta = 0.2)
    T240 = flint.arb("240")
    dmu_240_kT = (flint.arb("649") / NA) / (kB * T240)
    vs_240 = flint.arb("30.48e-30")
    gamma_240 = flint.arb("28.2e-3")
    cs_240 = (flint.arb(36) * pi) ** (flint.arb(1) / 3) * vs_240 ** (flint.arb(2) / 3) * gamma_240 / (kB * T240)
    zeta_240 = flint.arb("0.2")

    # Solve exact peak for G(n) = -dmu*n + cs*n^(2/3) + cs*zeta*n^(1/3)
    # Substitute x = n^(1/3): dG/dx = -3*dmu*x^2 + 2*cs*x + cs*zeta = 0
    def solve_acnt_peak(dmu_val: flint.arb, g2: flint.arb, g1: flint.arb, g0: flint.arb) -> tuple[flint.arb, flint.arb, flint.arb]:
        # -3*dmu*x^2 + 2*g2*x + g1 = 0 => 3*dmu*x^2 - 2*g2*x - g1 = 0
        disc = (flint.arb(2) * g2)**2 + flint.arb(12) * dmu_val * g1
        x_star = (flint.arb(2) * g2 + disc.sqrt()) / (flint.arb(6) * dmu_val)
        n_star = x_star**3
        dG_star_val = -dmu_val * n_star + g2 * x_star**2 + g1 * x_star + g0
        # d^2G/dn^2 = -(2/9)*g2*x^(-4) - (2/9)*g1*x^(-5)
        d2G = -(flint.arb(2) / 9) * g2 * x_star**(-4) - (flint.arb(2) / 9) * g1 * x_star**(-5)
        Z_val = (abs(d2G) / (flint.arb(2) * pi)).sqrt()
        return n_star, dG_star_val, Z_val

    nc_z0, dG_z0, _ = solve_acnt_peak(dmu_240_kT, cs_240, flint.arb(0), flint.arb(0))
    nc_z2, dG_z2, _ = solve_acnt_peak(dmu_240_kT, cs_240, cs_240 * zeta_240, flint.arb(0))
    dG_z_shift_dec = (dG_z2 - dG_z0) / ln10
    dG_z_linear_env = cs_240 * zeta_240 * nc_z0 ** (flint.arb(1) / 3)

    # Surface-shell inflation using R&D 2012 empirical pairs: (85 -> 150), (114 -> 200)
    alpha_85 = (flint.arb(150) / flint.arb(85)) ** (flint.arb(1) / 3) * flint.arb(85) ** (flint.arb(1) / 3) - flint.arb(85) ** (flint.arb(1) / 3)
    alpha_114 = (flint.arb(200) / flint.arb(114)) ** (flint.arb(1) / 3) * flint.arb(114) ** (flint.arb(1) / 3) - flint.arb(114) ** (flint.arb(1) / 3)
    gamma_infl_FG = flint.arb("26.2") * (flint.arb(200) / flint.arb(114)) ** (flint.arb(1) / 3)
    gamma_infl_Ih = flint.arb("22.9") * (flint.arb(150) / flint.arb(85)) ** (flint.arb(1) / 3)

    # Extreme-value shift ln(N_liq) and log10(N_liq)
    ev_shifts = []
    for N_liq in [1400, 2000, 4096, 8192]:
        lnN = flint.arb(N_liq).log()
        l10N = arb_log10(flint.arb(N_liq))
        ev_shifts.append({
            "N_liq": N_liq,
            "ln_N_kBT": float(lnN),
            "log10_N_decades": float(l10N),
            "log10_N_arb_bounds": arb_bounds(l10N),
        })

    # Consistent joint CNT evaluation for R&D12 unconstrained Li-OP fit: (gamma=20.8 mJ/m^2, dmu/kB=81.52 K)
    g_unc = flint.arb("20.8e-3")
    dmu_unc_SI = flint.arb("81.52") * kB
    nc_unc = flint.arb(32) * pi * g_unc**3 / (flint.arb(3) * rho_s_220**2 * dmu_unc_SI**3)
    dG_unc = flint.arb(16) * pi * g_unc**3 / (flint.arb(3) * rho_s_220**2 * dmu_unc_SI**2 * kB * T220)
    Z_unc = (dG_unc / (flint.arb(3) * pi * nc_unc**2)).sqrt()
    log10_J_unc = arb_log10(J0_ref) - dG_unc / ln10

    # Gispen et al. (2024) arXiv:2402.13892 Table I (p.12) & Table II (p.15, PNG verified)
    # NOTE: Table I & II print |dmu| = 0.62, 0.50, 0.38 followed by superscript ref [48]
    # (and Reference column followed by superscript ref [39]). Ref markers are stripped here.
    vus_fits = [
        {"label": "IV", "T_K": 215.1, "dmu": "0.62", "g2_NPT": "4.29", "g1_NPT": "-3.47", "g0_NPT": "7.54",
         "g2_NVE": "4.25", "g1_NVE": "-2.98", "g0_NVE": "6.86", "TabI_nc": 72, "TabI_cnt_half": 22.3, "TabI_NPT": 22.4, "TabI_NVE": 23.1, "Russo_Ref": 23.5},
        {"label": "V", "T_K": 225.0, "dmu": "0.50", "g2_NPT": "3.95", "g1_NPT": "-0.06", "g0_NPT": "3.42",
         "g2_NVE": "3.99", "g1_NVE": "-0.45", "g0_NVE": "3.90", "TabI_nc": 148, "TabI_cnt_half": 37.0, "TabI_NPT": 40.0, "TabI_NVE": 39.5, "Russo_Ref": 40.1},
        {"label": "VI", "T_K": 235.0, "dmu": "0.38", "g2_NPT": "3.77", "g1_NPT": "2.69", "g0_NPT": "0.32",
         "g2_NVE": "3.77", "g1_NVE": "2.75", "g0_NVE": "0.23", "TabI_nc": 336, "TabI_cnt_half": 63.8, "TabI_NPT": 73.4, "TabI_NVE": 73.7, "Russo_Ref": 72.0},
    ]
    vus_checked = []
    J0_vus = flint.arb("5e39")
    for row in vus_fits:
        dm = flint.arb(row["dmu"])
        cnt_half_check = flint.arb(row["TabI_nc"]) * dm / flint.arb(2)
        assert abs(float(cnt_half_check) - row["TabI_cnt_half"]) < 0.1
        nc_npt, dG_npt, Z_npt = solve_acnt_peak(dm, flint.arb(row["g2_NPT"]), flint.arb(row["g1_NPT"]), flint.arb(row["g0_NPT"]))
        nc_nve, dG_nve, Z_nve = solve_acnt_peak(dm, flint.arb(row["g2_NVE"]), flint.arb(row["g1_NVE"]), flint.arb(row["g0_NVE"]))
        logJ_npt = arb_log10(J0_vus) - dG_npt / ln10
        logJ_nve = arb_log10(J0_vus) - dG_nve / ln10
        vus_checked.append({
            "label": row["label"],
            "T_K": row["T_K"],
            "dmu_kBT": float(dm),
            "TabI_cnt_nc_dmu_half": row["TabI_cnt_half"],
            "cnt_nc_dmu_half_recomputed": float(cnt_half_check),
            "nc_recomputed_NPT": float(nc_npt),
            "dG_recomputed_NPT": float(dG_npt),
            "dG_recomputed_NPT_arb_bounds": arb_bounds(dG_npt),
            "TabI_NPT": row["TabI_NPT"],
            "diff_NPT_kBT": float(dG_npt - flint.arb(str(row["TabI_NPT"]))),
            "nc_recomputed_NVE": float(nc_nve),
            "dG_recomputed_NVE": float(dG_nve),
            "TabI_NVE": row["TabI_NVE"],
            "diff_NVE_kBT": float(dG_nve - flint.arb(str(row["TabI_NVE"]))),
            "Russo14_Ref_dG_kBT": row["Russo_Ref"],
            "TabI_nc": row["TabI_nc"],
            "Z_NPT": float(Z_npt),
            "log10_J_NPT_J0_5e39": float(logJ_npt),
            "log10_J_NVE_J0_5e39": float(logJ_nve),
        })

    # Also interpolate VUS (g2, g1, g0, |dmu|) linearly in T to 220.0 K (between 215.1 and 225.0)
    w = (flint.arb("220.0") - flint.arb("215.1")) / (flint.arb("225.0") - flint.arb("215.1"))
    dmu_220_vus = (1 - w) * flint.arb("0.62") + w * flint.arb("0.50")
    g2_220_vus = (1 - w) * flint.arb("4.29") + w * flint.arb("3.95")
    g1_220_vus = (1 - w) * flint.arb("-3.47") + w * flint.arb("-0.06")
    g0_220_vus = (1 - w) * flint.arb("7.54") + w * flint.arb("3.42")
    nc_220_vus, dG_220_vus, Z_220_vus = solve_acnt_peak(dmu_220_vus, g2_220_vus, g1_220_vus, g0_220_vus)
    logJ_220_vus = arb_log10(J0_vus) - dG_220_vus / ln10

    # Also compute RD12 t_2=3.45 implied gamma directly from (36*pi)^(1/3)*rho_s^(-2/3)*gamma/(kBT)
    c_geom_220 = (flint.arb(36) * pi) ** (flint.arb(1) / 3) * rho_s_220 ** (flint.arb(-2) / 3) / (kB * T220)
    gamma_from_t2_345 = flint.arb("3.45") / c_geom_220 * flint.arb("1e3")

    result = {
        "schema": "pc2219-t2/1",
        "symbolic_proofs": {
            "n_c": str(nc_expr),
            "dG_star": str(dG_star),
            "dG_star_half_dmu_nc_exact": True,
            "Z_squared_identity_exact": True,
            "elasticities_gamma_dmu_rhos": [int(el_gamma), int(el_dmu), int(el_rhos)],
            "curvature_envelope_deriv": str(dGstar_dz_0),
            "surface_shell_gamma_ratio": str(gamma_ratio_cnt),
            "surface_shell_dG_ratio": str(dG_ratio_cnt),
            "surface_shell_dNapp_dNcore": str(d_Napp_d_Nc),
            "relabeling_strictly_monotone_exact": True,
            "extreme_value_first_order": str(coeff_1),
            "extreme_value_second_order": str(coeff_2),
        },
        "cnt_220K_gamma_sweep": gamma_table,
        "gamma_perturbation_sensitivity_from_26p2": sens_table,
        "curvature_shift_240K_cheng2018": {
            "dmu_kBT": float(dmu_240_kT),
            "cs_kBT": float(cs_240),
            "zeta": float(zeta_240),
            "nc_zeta_0": float(nc_z0),
            "dG_zeta_0_kBT": float(dG_z0),
            "nc_zeta_0p2": float(nc_z2),
            "dG_zeta_0p2_kBT": float(dG_z2),
            "delta_dG_exact_kBT": float(dG_z2 - dG_z0),
            "delta_dG_linear_envelope_kBT": float(dG_z_linear_env),
            "delta_log10_J_omitting_zeta_decades": float(dG_z_shift_dec),
            "delta_log10_J_arb_bounds": arb_bounds(dG_z_shift_dec),
        },
        "surface_shell_inflation_RD12_vs_Li11": {
            "alpha_85_to_150": float(alpha_85),
            "alpha_114_to_200": float(alpha_114),
            "gamma_Ih_22p9_inflated_mJ_m2": float(gamma_infl_Ih),
            "gamma_FG_26p2_inflated_mJ_m2": float(gamma_infl_FG),
            "note": (
                "Relabelling the same critical cluster (85->150, 114->200) does NOT by itself "
                "change the barrier height or nucleation rate; it only inflates the apparent "
                "gamma_app if fitted to CNT at fixed bulk dmu (see rd12_li_op_comparison)."
            ),
        },
        "relabeling_invariance": {
            "barrier_invariant_exact": True,
            "true_rate_shift_decades": 0.0,
            "cnt_misapplication_85_to_150_kBT": float(flint.arb("0.5") * dmu_220_kT * (flint.arb(150) - flint.arb(85))),
            "cnt_misapplication_114_to_200_kBT": float(flint.arb("0.5") * dmu_220_kT * (flint.arb(200) - flint.arb(114))),
            "wca_vus_tableI_op_independence_kBT": {
                "xi_c_values": [6, 7, 8],
                "nc_values": [203, 170, 147],
                "dG_CNT_kBT": [41.6, 34.9, 30.1],
                "dG_VUS_NPT_kBT": [30.6, 30.6, 29.9],
                "dG_VUS_NVE_kBT": [31.1, 30.8, 31.1],
                "source": "Gispen et al. (2024) arXiv:2402.13892 Table I rows I-III (WCA benchmark)",
            },
            "note": (
                "Under any strictly monotone relabelling n' = phi(n) (proven dN_app/dN_c = (1+alpha*N_c^(-1/3))^2 > 0), "
                "G_tilde(n') = G(phi^-1(n')) preserves the barrier peak and true rate identically (0 dec). "
                "Multi-decade shifts arise only when plugging an inflated n_c into fixed-bulk-dmu CNT (dG* = n_c*|dmu|/2), "
                "not from relabelling alone. No 220 K mW two-definition direct rate calculation is performed here."
            ),
        },
        "rd12_li_op_comparison": {
            "source": "Reinhardt & Doye (2012), arXiv:1109.6837, Sec. III.A (Sec. III.1), p. 7 (PNG verified)",
            "configs_evaluated": "~60,000 independent US configurations weighted by Fig. 2 free energies",
            "fit_form": "dG(N)/kBT = t1*N + t2*N^(2/3) + t3*N^(1/3) + t4",
            "fixed_dmu_fit": {
                "t1_fixed_to_bulk_dmu_220K": True,
                "gamma_mJ_m2": 34.9,
                "t3": -8.9,
                "t4": -0.04,
                "caveat": (
                    "Reinhardt & Doye explicitly caveat that |t3| = 8.9 is much larger than with their own OP "
                    "(Ih fit: t3 = 0.84), and because t3 does not appear in standard CNT, this fixed-dmu fit "
                    "(34.9 mJ/m^2) may not be the best fit to the data."
                ),
            },
            "unconstrained_4param_fit": {
                "dmu_kB_K": 81.52,
                "gamma_mJ_m2": 20.8,
                "t3": 0.28,
                "joint_cnt_n_c": float(nc_unc),
                "joint_cnt_dG_star_kBT": float(dG_unc),
                "joint_cnt_dG_star_kBT_arb_bounds": arb_bounds(dG_unc),
                "joint_cnt_Z": float(Z_unc),
                "joint_cnt_log10_J_m3_s": float(log10_J_unc),
                "joint_cnt_log10_J_arb_bounds": arb_bounds(log10_J_unc),
                "note": (
                    "Fitting all four t_i parameters gives a much better fit to CNT, yielding lower apparent "
                    "dmu/kB ~ 81.52 K and gamma ~ 20.8 mJ/m^2 (t3 = 0.28) because Li et al.'s generous OP "
                    "includes liquid-like surface particles. Evaluated separately using the joint fitted pair "
                    "(gamma = 20.8 mJ/m^2, dmu/kB = 81.52 K) rather than mixing with bulk dmu/kB = 118 K; "
                    "removed from cnt_220K_gamma_sweep."
                ),
            },
        },
        "extreme_value_Pmax_shift": ev_shifts,
        "rd12_t2_345_check": {
            "t2_printed": 3.45,
            "gamma_implied_mJ_m2": float(gamma_from_t2_345),
            "gamma_printed_mJ_m2": 22.9,
            "rho_s_kg_m3_assumed": 982.0,
        },
        "gispen2024_vus_table_verification": vus_checked,
        "vus_interpolated_220K": {
            "weight_from_215p1_to_225p0": float(w),
            "dmu_kBT": float(dmu_220_vus),
            "g2": float(g2_220_vus),
            "g1": float(g1_220_vus),
            "g0": float(g0_220_vus),
            "nc": float(nc_220_vus),
            "dG_star_kBT": float(dG_220_vus),
            "dG_star_kBT_arb_bounds": arb_bounds(dG_220_vus),
            "Z": float(Z_220_vus),
            "log10_J_J0_5e39": float(logJ_220_vus),
            "log10_J_arb_bounds": arb_bounds(logJ_220_vus),
        },
    }
    out = os.path.join(DATA, "results_t2.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        f"T2 OK: RD12 t2=3.45->gamma={float(gamma_from_t2_345):.3f} mJ/m^2, "
        f"240K zeta=0.2 shift={float(dG_z_shift_dec):.3f} dec, "
        f"VUS 220K dG*={float(dG_220_vus):.3f} kBT (log10 J={float(logJ_220_vus):.3f}), "
        f"ln(1400)/ln(10)={ev_shifts[0]['log10_N_decades']:.4f} dec"
    )


if __name__ == "__main__":
    main()
