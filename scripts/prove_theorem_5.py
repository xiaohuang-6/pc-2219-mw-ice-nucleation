#!/usr/bin/env python3
"""Theorem 5: Unified source-tagged mW ice nucleation rate meta-analysis
(210-240 K), exact CNT weighted least-squares fits log10 J(T) = A - B/[T*(Tm-T)^2],
pairwise discrepancy decomposition, and honest additive budget table.
"""
from __future__ import annotations

import json
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import flint

flint.ctx.dps = 80
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def arb_bounds(x: flint.arb) -> list[str]:
    return [x.lower().str(25), x.upper().str(25)]


def arb_log10(x: flint.arb) -> flint.arb:
    return x.log() / flint.arb(10).log()


def cnt_wls_fit(points: list[dict], Tm_K: str = "274.6") -> dict:
    """Exact 2-parameter weighted least squares for y = A - B * x,
    where y = log10(J / m^-3 s^-1) and x = 1 / [T * (Tm - T)^2] (K^-3)."""
    Tm = flint.arb(Tm_K)
    S = flint.arb(0)
    Sx = flint.arb(0)
    Sy = flint.arb(0)
    Sxx = flint.arb(0)
    Sxy = flint.arb(0)
    for p in points:
        T = flint.arb(str(p["T_K"]))
        x = flint.arb(1) / (T * (Tm - T) ** 2)
        y = flint.arb(str(p["log10_J"]))
        sig = flint.arb(str(p["se"]))
        w = flint.arb(1) / sig**2
        S += w
        Sx += w * x
        Sy += w * y
        Sxx += w * x**2
        Sxy += w * x * y
    Delta = S * Sxx - Sx**2
    A = (Sxx * Sy - Sx * Sxy) / Delta
    slope = (S * Sxy - Sx * Sy) / Delta
    B = -slope
    cov_AA = Sxx / Delta
    cov_BB = S / Delta
    cov_AB = Sx / Delta  # cov(A, B) = -cov(A, slope) = +Sx/Delta

    chi2 = flint.arb(0)
    residuals = []
    for p in points:
        T = flint.arb(str(p["T_K"]))
        x = flint.arb(1) / (T * (Tm - T) ** 2)
        y = flint.arb(str(p["log10_J"]))
        sig = flint.arb(str(p["se"]))
        y_hat = A - B * x
        r = y - y_hat
        chi2 += (r / sig) ** 2
        residuals.append({"T_K": p["T_K"], "y_obs": float(y), "y_fit": float(y_hat), "residual": float(r)})

    def predict(T_val: float) -> tuple[flint.arb, flint.arb]:
        T = flint.arb(str(T_val))
        x = flint.arb(1) / (T * (Tm - T) ** 2)
        mu = A - B * x
        var = cov_AA + x**2 * cov_BB - flint.arb(2) * x * cov_AB
        return mu, var.sqrt()

    y220, s220 = predict(220.0)
    y230, s230 = predict(230.0)
    y240, s240 = predict(240.0)
    dof = len(points) - 2
    return {
        "n_points": len(points),
        "dof": dof,
        "A_log10_J0_fit": float(A),
        "se_A": float(cov_AA.sqrt()),
        "B_K3_fit": float(B),
        "se_B": float(cov_BB.sqrt()),
        "cov_AB": float(cov_AB),
        "chi2": float(chi2),
        "chi2_per_dof": float(chi2 / flint.arb(dof)) if dof > 0 else None,
        "pred_220K": float(y220),
        "pred_220K_se": float(s220),
        "pred_220K_arb_bounds": arb_bounds(y220),
        "pred_230K": float(y230),
        "pred_230K_se": float(s230),
        "pred_240K": float(y240),
        "pred_240K_se": float(s240),
        "residuals": residuals,
    }


def main() -> None:
    os.makedirs(DATA, exist_ok=True)

    # Master source-tagged mW dataset (all values transcribed from inspected PDFs;
    # secondary quotes explicitly tagged in "provenance")
    dataset = [
        # Li et al. (2011) PCCP 13, 19807 (220 K & 240 K quoted verbatim in R&D 2012 p. 9; 240 K also in Cheng 2018 p. 6)
        {"study": "Li2011_FFS", "method": "cFFS", "T_K": 220.0, "p_bar": 1.0, "log10_J": float(arb_log10(flint.arb("2.148e25"))),
         "se": None, "provenance": "quoted verbatim in arXiv:1109.6837 p.9 (2.148e25 m^-3 s^-1)"},
        {"study": "Li2011_FFS", "method": "cFFS", "T_K": 240.0, "p_bar": 1.0, "log10_J": float(arb_log10(flint.arb("1.672e-7"))),
         "se": None, "provenance": "quoted verbatim in arXiv:1109.6837 p.9 (1.672e-7 m^-3 s^-1)"},
        # Reinhardt & Doye (2012) arXiv:1109.6837 (JCP 136, 054501)
        {"study": "RD2012_US_FG", "method": "US_unseeded", "T_K": 220.0, "p_bar": 1.0, "log10_J": float(arb_log10(flint.arb("2.6e29"))),
         "se": None, "provenance": "arXiv:1109.6837 p.9 (2.6e29 m^-3 s^-1; N=1400, nc=114)"},
        {"study": "RD2012_US_Ih", "method": "US_Ih_seeded", "T_K": 220.0, "p_bar": 1.0, "log10_J": float(arb_log10(flint.arb("6.5e31"))),
         "se": None, "provenance": "arXiv:1109.6837 p.9 (6.5e31 m^-3 s^-1; N=1400, nc=85)"},
        # Haji-Akbari et al. (2014) arXiv:1409.0953 Table II (bulk, N=4096)
        {"study": "HA2014_cFFS", "method": "cFFS", "T_K": 220.0, "p_bar": 1.0, "log10_J": 23.1065, "se": 0.2270, "provenance": "arXiv:1409.0953 Tab. II"},
        {"study": "HA2014_cFFS", "method": "cFFS", "T_K": 225.0, "p_bar": 1.0, "log10_J": 18.8993, "se": 0.2452, "provenance": "arXiv:1409.0953 Tab. II"},
        {"study": "HA2014_cFFS", "method": "cFFS", "T_K": 230.0, "p_bar": 1.0, "log10_J": 11.1409, "se": 0.3110, "provenance": "arXiv:1409.0953 Tab. II"},
        {"study": "HA2014_cFFS", "method": "cFFS", "T_K": 235.0, "p_bar": 1.0, "log10_J": 0.1330, "se": 0.3510, "provenance": "arXiv:1409.0953 Tab. II"},
        # Haji-Akbari (2018) arXiv:1711.11086 Table II (N=4096, p=1 atm)
        {"study": "HA2018_MFPT", "method": "MFPT", "T_K": 210.0, "p_bar": 1.01325, "log10_J": 31.3738, "se": 0.0992, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_cFFS", "method": "cFFS", "T_K": 210.0, "p_bar": 1.01325, "log10_J": 31.3849, "se": 0.1023, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_cFFS", "method": "cFFS", "T_K": 215.0, "p_bar": 1.01325, "log10_J": 28.5597, "se": 0.1428, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_cFFS", "method": "cFFS", "T_K": 220.0, "p_bar": 1.01325, "log10_J": 24.5743, "se": 0.1328, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_cFFS", "method": "cFFS", "T_K": 225.0, "p_bar": 1.01325, "log10_J": 19.0375, "se": 0.1763, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_cFFS", "method": "cFFS", "T_K": 230.0, "p_bar": 1.01325, "log10_J": 12.5118, "se": 0.2099, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_jFFS", "method": "jFFS", "T_K": 210.0, "p_bar": 1.01325, "log10_J": 31.5171, "se": 0.0807, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_jFFS", "method": "jFFS", "T_K": 215.0, "p_bar": 1.01325, "log10_J": 29.5037, "se": 0.1132, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_jFFS", "method": "jFFS", "T_K": 220.0, "p_bar": 1.01325, "log10_J": 24.8672, "se": 0.2454, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_jFFS", "method": "jFFS", "T_K": 225.0, "p_bar": 1.01325, "log10_J": 19.7176, "se": 0.1978, "provenance": "arXiv:1711.11086 Tab. II"},
        {"study": "HA2018_jFFS", "method": "jFFS", "T_K": 230.0, "p_bar": 1.01325, "log10_J": 14.9825, "se": 0.1667, "provenance": "arXiv:1711.11086 Tab. II"},
        # Russo, Romano & Tanaka (2014) US (p=0, quoted verbatim in arXiv:1411.6801 Tab. IV)
        {"study": "Russo2014_US", "method": "US", "T_K": 215.1, "p_bar": 0.0, "log10_J": 29.4, "se": 1.0,
         "provenance": "quoted verbatim in arXiv:1411.6801 Tab. IV (nominal 1-decade weight)"},
        {"study": "Russo2014_US", "method": "US", "T_K": 225.0, "p_bar": 0.0, "log10_J": 22.58, "se": 1.0,
         "provenance": "quoted verbatim in arXiv:1411.6801 Tab. IV (nominal 1-decade weight)"},
        {"study": "Russo2014_US", "method": "US", "T_K": 235.0, "p_bar": 0.0, "log10_J": 8.7, "se": 1.0,
         "provenance": "quoted verbatim in arXiv:1411.6801 Tab. IV (nominal 1-decade weight)"},
        # Espinosa et al. (2014) arXiv:1411.6801 Tab. IV (Seeding, p=1 bar)
        {"study": "Espinosa2014_Seed", "method": "Seeding", "T_K": 215.1, "p_bar": 1.0, "log10_J": 23.2, "se": 6.0,
         "provenance": "arXiv:1411.6801 Tab. IV (paper states ~6-decade total uncertainty at high supercooling)"},
        {"study": "Espinosa2014_Seed", "method": "Seeding", "T_K": 225.0, "p_bar": 1.0, "log10_J": 17.5, "se": 6.0,
         "provenance": "arXiv:1411.6801 Tab. IV (paper states ~6-decade total uncertainty at high supercooling)"},
        {"study": "Espinosa2014_Seed", "method": "Seeding", "T_K": 235.0, "p_bar": 1.0, "log10_J": 6.8, "se": 6.0,
         "provenance": "arXiv:1411.6801 Tab. IV (paper states ~6-decade total uncertainty at high supercooling)"},
        # Cheng, Dellago & Ceriotti (2018) arXiv:1807.05551 Tab. I (N=8192, 240 K, 1 bar)
        {"study": "Cheng2018_US_Ih", "method": "US_GDS_Ih", "T_K": 240.0, "p_bar": 1.0, "log10_J": -2.3, "se": None, "provenance": "arXiv:1807.05551 Tab. I"},
        {"study": "Cheng2018_US_Ic", "method": "US_GDS_Ic", "T_K": 240.0, "p_bar": 1.0, "log10_J": -2.8, "se": None, "provenance": "arXiv:1807.05551 Tab. I"},
        {"study": "Cheng2018_US_mixed", "method": "US_GDS_mixed", "T_K": 240.0, "p_bar": 1.0, "log10_J": -0.5, "se": None, "provenance": "arXiv:1807.05551 Tab. I (0.3 m^-3 s^-1)"},
    ]

    # Exact CNT WLS fits by series
    fits = {}
    for sname in ["HA2014_cFFS", "HA2018_cFFS", "HA2018_jFFS", "Russo2014_US", "Espinosa2014_Seed"]:
        pts = [d for d in dataset if d["study"] == sname]
        fits[sname] = cnt_wls_fit(pts)

    # Exact pairwise discrepancies at key temperatures
    def diff_dec(a: str, b: str) -> float:
        return float(flint.arb(a) - flint.arb(b))

    pairwise = {
        "220K_RD12_FG_minus_Li11": float(arb_log10(flint.arb("2.6e29") / flint.arb("2.148e25"))),
        "220K_RD12_Ih_minus_Li11": float(arb_log10(flint.arb("6.5e31") / flint.arb("2.148e25"))),
        "220K_RD12_Ih_minus_FG": float(arb_log10(flint.arb("6.5e31") / flint.arb("2.6e29"))),
        "220K_RD12_FG_minus_HA2018_jFFS": float(arb_log10(flint.arb("2.6e29")) - flint.arb("24.8672")),
        "220K_RD12_Ih_minus_HA2018_jFFS": float(arb_log10(flint.arb("6.5e31")) - flint.arb("24.8672")),
        "220K_Li11_minus_HA2018_jFFS": float(arb_log10(flint.arb("2.148e25")) - flint.arb("24.8672")),
        "220K_HA2018_jFFS_minus_HA2018_cFFS": diff_dec("24.8672", "24.5743"),
        "220K_HA2018_cFFS_minus_HA2014_cFFS": diff_dec("24.5743", "23.1065"),
        "220K_Russo14_CNTfit_minus_HA2018_jFFS": fits["Russo2014_US"]["pred_220K"] - 24.8672,
        "215K_Russo14_minus_HA2018_jFFS": diff_dec("29.4", "29.5037"),
        "225K_Russo14_minus_HA2018_jFFS": diff_dec("22.58", "19.7176"),
        "230K_HA2018_jFFS_minus_HA2018_cFFS": diff_dec("14.9825", "12.5118"),
        "230K_HA2018_jFFS_minus_HA2014_cFFS": diff_dec("14.9825", "11.1409"),
        "240K_Cheng18_mixed_minus_Li11": float(arb_log10(flint.arb("0.3") / flint.arb("1.672e-7"))),
        "240K_Cheng18_Ih_minus_Li11": float(arb_log10(flint.arb("5e-3") / flint.arb("1.672e-7"))),
        "240K_Cheng18_mixed_minus_HA2018_jFFS_extrap": -0.5 - fits["HA2018_jFFS"]["pred_240K"],
    }

    # Explicit honest additive budget table (status clearly distinguishes established vs hypothesis)
    budget = [
        {"mechanism": "Jumpy order-parameter skipping (jFFS vs cFFS)",
         "range_decades_220K": "0.29 +/- 0.28 (1.05 sigma)",
         "range_decades_230K": "2.47 +/- 0.27 (9.2 sigma; 3.84 vs 2014 cFFS)",
         "status": "established_primary_data",
         "source": "arXiv:1711.11086 Tab. II; arXiv:1409.0953 Tab. II"},
        {"mechanism": "Order-parameter relabelling / dividing-surface & curvature zeta",
         "range_decades_220K": "WITHDRAWN (0 dec from pure cluster relabelling 85->150, 114->200; no 220 K two-definition rate calc)",
         "range_decades_230K": "2.889 dec model-only at 240 K (zeta=0.2, Cheng18); ~4 dec CNT-Seeding OP uncertainty (not direct US vs FFS)",
         "status": "withdrawn_no_220K_two_definition_rate_calc",
         "source": "arXiv:1109.6837 Sec. III.A (III.1) pp.5-7; arXiv:1807.05551 p.7; arXiv:2402.13892 p.10, Tab. I"},
        {"mechanism": "Stacking disorder / seed polymorph selection",
         "range_decades_220K": "2.40 (RD12 Ih-seed vs FG); <=1.6 max pure mixing entropy at N=114",
         "range_decades_230K": "~1.8 at 240 K (Cheng18 mixed vs Ih)",
         "status": "established_primary_data",
         "source": "arXiv:1109.6837 p.9; arXiv:1807.05551 Tab. I"},
        {"mechanism": "Same-author cFFS protocol sensitivity (HA18 vs HA14)",
         "range_decades_220K": "1.47 +/- 0.26 (5.6 sigma)",
         "range_decades_230K": "1.37 +/- 0.38 (3.7 sigma)",
         "status": "established_primary_data",
         "source": "arXiv:1711.11086 Tab. II vs arXiv:1409.0953 Tab. II"},
        {"mechanism": "Extreme-value P(n_max) vs single-cluster normalization",
         "range_decades_220K": "3.146 (= log10 1400) IF double-counted",
         "range_decades_230K": "3.30-3.91 for N=2000-8192 IF double-counted",
         "status": "unverified_hypothesis_no_raw_RD12_code",
         "source": "Auer & Frenkel scaling; arXiv:1109.6837 p.4,6,9"},
        {"mechanism": "Kinetic prefactor J0 = Z * rho_liq * f+",
         "range_decades_220K": "0.597 span (39.480..40.077) across 10 non-FFS entries (1 fixed input; 0 FFS) -- WITHDRAWN as FFS-vs-US exclusion",
         "range_decades_230K": "0.597 span (39.480..40.077) across 10 non-FFS entries (1 fixed input; 0 FFS) -- WITHDRAWN as FFS-vs-US exclusion",
         "status": "withdrawn_not_established_for_ffs_vs_us_zero_ffs_J0",
         "source": "Theorem 4 audit of RD12/Russo14/Espinosa14/Gispen24/Cheng18 (zero FFS entries)"},
        {"mechanism": "Bulk finite-size effects (N=1400 vs 2000-8192)",
         "range_decades_220K": "unquantified in mW bulk (qualitatively noted)",
         "range_decades_230K": "up to 1.7-4 dec in heterogeneous ice (arXiv:2008.10179)",
         "status": "open_requires_identical_MD_sweep",
         "source": "arXiv:2008.10179; arXiv:1611.06456 Sec. IID1"},
    ]

    result = {
        "schema": "pc2219-t5/1",
        "dataset_count": len(dataset),
        "dataset": dataset,
        "cnt_wls_fits": fits,
        "pairwise_discrepancies_decades": pairwise,
        "discrepancy_budget": budget,
    }
    out = os.path.join(DATA, "results_t5.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        f"T5 OK: {len(dataset)} rows, "
        f"RD12_FG-Li11={pairwise['220K_RD12_FG_minus_Li11']:.3f} dec, "
        f"RD12_Ih-Li11={pairwise['220K_RD12_Ih_minus_Li11']:.3f} dec, "
        f"Russo14_CNT(220K)={fits['Russo2014_US']['pred_220K']:.3f}+/-{fits['Russo2014_US']['pred_220K_se']:.3f} (chi2={fits['Russo2014_US']['chi2']:.2f}), "
        f"HA18_jFFS_CNT(240K)={fits['HA2018_jFFS']['pred_240K']:.3f}+/-{fits['HA2018_jFFS']['pred_240K_se']:.3f}, "
        f"Cheng18_mixed-Li11(240K)={pairwise['240K_Cheng18_mixed_minus_Li11']:.3f} dec"
    )


if __name__ == "__main__":
    main()
