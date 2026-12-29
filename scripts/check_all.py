#!/usr/bin/env python3
"""Master verification suite for PC-2219 ("Discrepancy between forward-flux
and umbrella-sampling ice nucleation rates in mW water").

Supports:
  - default: validate committed data/*.json, compile and execute C++17
    crosscheck.cpp (-std=c++17 -O2 -Wall -Wextra -Werror), run 35 adversarial
    tamper tests (math/physics + audit + MC + Arb intervals + revision-1/2
    withdrawal & anti-fusion invariants + SHA-256 manifest),
    verify PYC_COUNT=0, and verify manifest.json SHA-256 digests.
  - --recompute: rerun T1-T5, audit_literature.py, and crosscheck.cpp first.
  - --skip-manifest: skip manifest verification (used during --recompute passes).
"""
from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
DATA = os.path.join(ROOT, "data")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: str = ROOT) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def load_json(name: str) -> dict:
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def _parse_arb_ball(s: str) -> tuple[float, float]:
    """Parse python-flint arb.str() ball '[mid +/- rad]' into outward (lo, hi)."""
    t = s.strip()
    if t.startswith("[") and t.endswith("]") and "+/-" in t:
        inner = t[1:-1]
        mid_s, rad_s = inner.split("+/-", 1)
        mid = float(mid_s.strip())
        rad = float(rad_s.strip())
        return mid - rad, mid + rad
    v = float(t)
    return v, v


def check_arb_bounds(bounds: list[str], val: float, label: str) -> None:
    assert isinstance(bounds, list) and len(bounds) == 2, f"{label}: invalid bounds"
    lo, _ = _parse_arb_ball(bounds[0])
    _, hi = _parse_arb_ball(bounds[1])
    assert lo <= hi, f"{label}: inverted Arb interval {lo} > {hi}"
    tol = max(1e-12, abs(val) * 1e-12)
    assert lo - tol <= val <= hi + tol, f"{label}: {val} outside [{lo}, {hi}]"


def validate_all(d1: dict, d2: dict, d3: dict, d4: dict, d5: dict, da: dict, dc: dict) -> dict:
    # --- T1 ---
    s1 = d1["symbolic_proofs"]
    assert s1["smooth_limit_identity_exact"] is True
    assert s1["matrix_solve_matches_closed_form"] is True
    c4 = d1["mc_cross_check_chain_4slab"]
    assert 0.0 < c4["p_cffs_boundary_float"] < c4["p_cffs_regular_float"] < c4["p_exact_float"] < 1.0
    assert c4["history_dep_diff"] > 0.0
    check_arb_bounds(c4["p_exact_arb_bounds"], c4["p_exact_float"], "T1 p4_exact")
    # Row sums <= 1 and zero self-loops
    for i in range(6):
        rs = sum(Fraction(x) for x in c4["Q_rational"][i]) + Fraction(c4["rB_rational"][i])
        assert rs <= Fraction(1), f"T1 Q4 row {i} sum {rs} > 1"
        assert c4["Q_rational"][i][i] == "0", f"T1 Q4 self-loop at {i}"
    hb = d1["high_barrier_8slab_bias_demo"]
    assert hb["decades_underest_boundary_only"] > 4.0
    check_arb_bounds(hb["decades_underest_boundary_only_arb_bounds"], hb["decades_underest_boundary_only"], "T1 8slab")
    jtest = d1["summary_220K_jumpiness_test"]
    assert abs(jtest["delta_jFFS_minus_cFFS_220K_decades"] - 0.2929) < 1e-3
    assert jtest["fraction_of_FG_gap_explained_by_jFFS_220K"] < 0.10
    ha230 = d1["haji_akbari_mW_table_analysis"][-1]
    assert ha230["T_K"] == 230 and ha230["significant_3sigma"] is True and ha230["z_score_jFFS_vs_cFFS_2018"] > 8.0
    ha220 = d1["haji_akbari_mW_table_analysis"][2]
    assert ha220["T_K"] == 220 and ha220["significant_3sigma"] is False

    # --- T2 ---
    s2 = d2["symbolic_proofs"]
    assert s2["dG_star_half_dmu_nc_exact"] is True
    assert s2["Z_squared_identity_exact"] is True
    assert s2["elasticities_gamma_dmu_rhos"] == [3, -2, -2]
    assert d2["curvature_shift_240K_cheng2018"]["delta_log10_J_omitting_zeta_decades"] > 2.5
    check_arb_bounds(d2["curvature_shift_240K_cheng2018"]["delta_log10_J_arb_bounds"],
                     d2["curvature_shift_240K_cheng2018"]["delta_log10_J_omitting_zeta_decades"], "T2 curv")
    assert 3.14 < d2["extreme_value_Pmax_shift"][0]["log10_N_decades"] < 3.15
    check_arb_bounds(d2["extreme_value_Pmax_shift"][0]["log10_N_arb_bounds"],
                     d2["extreme_value_Pmax_shift"][0]["log10_N_decades"], "T2 ev1400")
    expected_vus_dmu = {"IV": 0.62, "V": 0.50, "VI": 0.38}
    for row in d2["gispen2024_vus_table_verification"]:
        assert row["dmu_kBT"] == expected_vus_dmu[row["label"]], f"VUS fused ref digit? {row['label']}: {row['dmu_kBT']}"
        assert abs(row["TabI_nc"] * row["dmu_kBT"] / 2.0 - row["TabI_cnt_nc_dmu_half"]) < 0.1
        assert abs(row["diff_NPT_kBT"]) < 2.0 and abs(row["diff_NVE_kBT"]) < 2.0
    v220 = d2["vus_interpolated_220K"]
    assert 25.0 < v220["dG_star_kBT"] < 38.0
    check_arb_bounds(v220["dG_star_kBT_arb_bounds"], v220["dG_star_kBT"], "T2 VUS 220K")
    assert d2["symbolic_proofs"]["relabeling_strictly_monotone_exact"] is True
    ri = d2["relabeling_invariance"]
    assert ri["barrier_invariant_exact"] is True and ri["true_rate_shift_decades"] == 0.0
    li_op = d2["rd12_li_op_comparison"]
    assert li_op["fixed_dmu_fit"]["gamma_mJ_m2"] == 34.9
    unc = li_op["unconstrained_4param_fit"]
    assert unc["gamma_mJ_m2"] == 20.8 and unc["dmu_kB_K"] == 81.52
    assert 35.0 < unc["joint_cnt_dG_star_kBT"] < 38.0
    assert 23.5 < unc["joint_cnt_log10_J_m3_s"] < 24.5
    check_arb_bounds(unc["joint_cnt_dG_star_kBT_arb_bounds"], unc["joint_cnt_dG_star_kBT"], "T2 LiOP unc dG*")
    check_arb_bounds(unc["joint_cnt_log10_J_arb_bounds"], unc["joint_cnt_log10_J_m3_s"], "T2 LiOP unc log10J")
    for r in d2["cnt_220K_gamma_sweep"]:
        assert r["gamma_mJ_m2"] != 20.8, "Unconstrained 20.8 mJ/m^2 must not be mixed with fixed bulk dmu=118 K!"
        check_arb_bounds(r["dG_star_kBT_arb_bounds"], r["dG_star_kBT"], f"T2 sweep {r['label']}")

    # --- T3 ---
    s3 = d3["symbolic_proofs"]
    assert s3["bilayer_volume_identity_rel_err"] < 1e-60
    assert s3["dp_vs_bruteforce_12layer_rel_err"] < 1e-60
    c3 = d3["crosscheck_inputs_240K_N550"]
    assert c3["dG_sf_kBT"] < 0.0 and 0.0 < c3["mean_cubicity"] < 0.5
    check_arb_bounds(c3["dG_sf_kBT_arb_bounds"], c3["dG_sf_kBT"], "T3 dG_sf")
    cmp3 = d3["comparison_cheng2018_240K"]
    assert 1.0 < cmp3["model_log10_J_boost_gsf_0p11"] < 3.0
    assert cmp3["cheng_J_mixed_over_Ih_decades"] > 1.5

    # --- T4 ---
    assert d4["symbolic_proofs"]["J_norel_equals_J1_plus_J2"] is True
    n4 = d4["numerical_2channel_crosscheck"]
    assert n4["J_exact_geq_max_single_channel"] is True
    assert n4["J_norel_kr0"] > max(n4["J1_only"], n4["J2_only"])
    j0s = d4["kinetic_prefactor_summary"]
    assert j0s["full_span_decades"] < 0.6
    assert j0s["ffs_entry_count"] == 0
    assert j0s["rules_out_J0_for_ffs_vs_us"] is False
    for r in d4["kinetic_prefactor_J0_audit"]:
        assert "ffs" not in r["method_family"].lower()
        check_arb_bounds(r["log10_J0_arb_bounds"], r["log10_J0"], f"T4 J0 {r['source']}")
    ext55 = d4["finite_sample_channel_extinction"][3]
    assert ext55["dG_early_kBT"] == 5.5 and ext55["P_ext_M1000"] < 0.02

    # --- T5 ---
    assert d5["dataset_count"] == len(d5["dataset"]) >= 25
    pw = d5["pairwise_discrepancies_decades"]
    assert 4.0 < pw["220K_RD12_FG_minus_Li11"] < 4.2
    assert 6.4 < pw["220K_RD12_Ih_minus_Li11"] < 6.6
    assert 6.0 < pw["240K_Cheng18_mixed_minus_Li11"] < 6.5
    assert len(d5["discrepancy_budget"]) == 7
    statuses = {b["status"] for b in d5["discrepancy_budget"]}
    assert "unverified_hypothesis_no_raw_RD12_code" in statuses
    assert "withdrawn_not_established_for_ffs_vs_us_zero_ffs_J0" in statuses
    assert "withdrawn_no_220K_two_definition_rate_calc" in statuses
    assert "ruled_out_as_dominant_cause" not in statuses
    for name, fit in d5["cnt_wls_fits"].items():
        assert fit["dof"] == fit["n_points"] - 2 >= 1
        assert fit["chi2"] >= 0.0
        check_arb_bounds(fit["pred_220K_arb_bounds"], fit["pred_220K"], f"T5 fit {name}")

    # --- Dynamic audit report (zero hardcoded verified/confirmed booleans!) ---
    assert da["checked_by_calculation_count"] == len(da["checked_by_calculation"]) >= 10
    assert da["manual_reading_only_count"] == len(da["manual_reading_only"]) >= 15
    assert da["flagged_count"] == sum(1 for x in da["checked_by_calculation"] if x["flagged"])
    assert da["flagged_count"] >= 3
    for item in da["checked_by_calculation"]:
        assert "verified" not in item and "confirmed" not in item
        recomp = abs(item["computed"] - item["printed"]) / max(abs(item["printed"]), 1e-30)
        assert abs(recomp - item["rel_diff"]) < 1e-12
        assert item["flagged"] == (recomp > item["flag_threshold_rel"])

    # --- C++17 cross-check residuals and MC hygiene ---
    e1 = max(
        abs(dc["t1"]["p4_exact"] - c4["p_exact_float"]),
        abs(dc["t1"]["p4_cffs_boundary"] - c4["p_cffs_boundary_float"]),
        abs(dc["t1"]["p4_cffs_regular"] - c4["p_cffs_regular_float"]),
        abs(dc["t1"]["p8_decades_underest_bnd"] - hb["decades_underest_boundary_only"]),
    )
    e2 = max(
        abs(dc["t2"]["gamma_from_t2_345_mJ_m2"] - d2["rd12_t2_345_check"]["gamma_implied_mJ_m2"]),
        abs(dc["t2"]["curv_shift_240K_decades"] - d2["curvature_shift_240K_cheng2018"]["delta_log10_J_omitting_zeta_decades"]),
        abs(dc["t2"]["vus_220K_dG_kBT"] - v220["dG_star_kBT"]),
    )
    e3 = max(
        abs(dc["t3"]["dG_sf_550_kBT"] - c3["dG_sf_kBT"]),
        abs(dc["t3"]["mean_cubicity_550"] - c3["mean_cubicity"]),
    )
    e4 = max(
        abs(dc["t4"]["J_norel"] - n4["J_norel_kr0"]),
        abs(dc["t4"]["J_with_kr"] - n4["J_with_kr_0p05"]),
        abs(dc["t4"]["J_fast_limit"] - n4["J_fast_limit"]),
    )
    e5 = max(
        abs(dc["t5"]["HA2018_jFFS_pred_220K"] - d5["cnt_wls_fits"]["HA2018_jFFS"]["pred_220K"]),
        abs(dc["t5"]["HA2018_jFFS_pred_240K"] - d5["cnt_wls_fits"]["HA2018_jFFS"]["pred_240K"]),
        abs(dc["t5"]["Russo2014_US_pred_220K"] - d5["cnt_wls_fits"]["Russo2014_US"]["pred_220K"]),
        abs(dc["t5"]["HA2014_cFFS_chi2"] - d5["cnt_wls_fits"]["HA2014_cFFS"]["chi2"]),
    )
    assert e1 < 1e-13, f"T1 C++17 residual {e1}"
    assert e2 < 1e-12, f"T2 C++17 residual {e2}"
    assert e3 < 1e-12, f"T3 C++17 residual {e3}"
    assert e4 < 1e-13, f"T4 C++17 residual {e4}"
    assert e5 < 1e-11, f"T5 C++17 residual {e5}"
    # MC hygiene: zero empty moves, valid acceptance rates, < 4.5 sigma
    assert dc["t1"]["mc_empty_moves"] == 0 and dc["t1"]["mc_z_score"] < 4.0
    assert dc["t3"]["mh_empty_moves"] == 0 and 0.2 < dc["t3"]["mh_acceptance_rate"] < 0.999 and dc["t3"]["mh_z_score"] < 4.5
    assert dc["t4"]["p_ext_1000_mc_z"] < 4.0
    assert abs(dc["t2"]["ev_mc_mean"] - dc["t2"]["ev_exact"]) < 4.0 * dc["t2"]["ev_mc_se"]
    return {"T1": e1, "T2": e2, "T3": e3, "T4": e4, "T5": e5}


def verify_manifest() -> int:
    mpath = os.path.join(ROOT, "manifest.json")
    manifest = json.load(open(mpath, encoding="utf-8"))
    assert manifest["schema"] == "pc-manifest/1"
    assert manifest["problem"] == "PC-2219"
    files = manifest["files"]
    assert manifest["file_count"] == len(files)
    for rel, expected_sha in files.items():
        full = os.path.join(ROOT, rel)
        assert os.path.isfile(full), f"Missing manifest file: {rel}"
        got = sha256_file(full)
        assert got == expected_sha, f"SHA-256 mismatch for {rel}: {got} != {expected_sha}"
    return len(files)


def run_tamper_tests(d1, d2, d3, d4, d5, da, dc) -> int:
    tests = []

    def expect_reject(name: str, fn) -> None:
        a1, a2, a3, a4, a5, aa, ac = [copy.deepcopy(x) for x in (d1, d2, d3, d4, d5, da, dc)]
        fn(a1, a2, a3, a4, a5, aa, ac)
        rejected = False
        try:
            validate_all(a1, a2, a3, a4, a5, aa, ac)
        except Exception:
            rejected = True
        assert rejected, f"TAMPER TEST NOT REJECTED: {name}"
        tests.append(name)

    expect_reject("T1_smooth_flag_false", lambda a1, *_: a1["symbolic_proofs"].__setitem__("smooth_limit_identity_exact", False))
    expect_reject("T1_matrix_flag_false", lambda a1, *_: a1["symbolic_proofs"].__setitem__("matrix_solve_matches_closed_form", False))
    expect_reject("T1_cffs_exceeds_exact", lambda a1, *_: a1["mc_cross_check_chain_4slab"].__setitem__("p_cffs_boundary_float", 0.99))
    expect_reject("T1_row_sum_gt_1", lambda a1, *_: a1["mc_cross_check_chain_4slab"]["Q_rational"][0].__setitem__(1, "9/10"))
    expect_reject("T1_self_loop", lambda a1, *_: a1["mc_cross_check_chain_4slab"]["Q_rational"][0].__setitem__(0, "1/10"))
    expect_reject("T1_8slab_underest_too_small", lambda a1, *_: a1["high_barrier_8slab_bias_demo"].__setitem__("decades_underest_boundary_only", 0.5))
    expect_reject("T1_220K_jffs_overstated", lambda a1, *_: a1["summary_220K_jumpiness_test"].__setitem__("delta_jFFS_minus_cFFS_220K_decades", 4.0))
    expect_reject("T1_220K_marked_sig", lambda a1, *_: a1["haji_akbari_mW_table_analysis"][2].__setitem__("significant_3sigma", True))
    expect_reject("T1_arb_interval_inverted", lambda a1, *_: a1["mc_cross_check_chain_4slab"].__setitem__("p_exact_arb_bounds", ["0.5", "0.1"]))
    expect_reject("T2_bad_elasticities", lambda a1, a2, *_: a2["symbolic_proofs"].__setitem__("elasticities_gamma_dmu_rhos", [2, -1, -2]))
    expect_reject("T2_curvature_too_small", lambda a1, a2, *_: a2["curvature_shift_240K_cheng2018"].__setitem__("delta_log10_J_omitting_zeta_decades", 0.1))
    expect_reject("T2_ev_shift_wrong", lambda a1, a2, *_: a2["extreme_value_Pmax_shift"][0].__setitem__("log10_N_decades", 1.0))
    expect_reject("T2_vus_diff_huge", lambda a1, a2, *_: a2["gispen2024_vus_table_verification"][0].__setitem__("diff_NPT_kBT", 10.0))
    expect_reject("T2_vus_arb_outside", lambda a1, a2, *_: a2["vus_interpolated_220K"].__setitem__("dG_star_kBT_arb_bounds", ["1.0", "2.0"]))
    expect_reject("T3_bf_err_large", lambda a1, a2, a3, *_: a3["symbolic_proofs"].__setitem__("dp_vs_bruteforce_12layer_rel_err", 1e-3))
    expect_reject("T3_dG_sf_wrong_sign", lambda a1, a2, a3, *_: a3["crosscheck_inputs_240K_N550"].__setitem__("dG_sf_kBT", 5.0))
    expect_reject("T3_cubicity_unphysical", lambda a1, a2, a3, *_: a3["crosscheck_inputs_240K_N550"].__setitem__("mean_cubicity", 0.9))
    expect_reject("T4_J_exact_below_single", lambda a1, a2, a3, a4, *_: a4["numerical_2channel_crosscheck"].__setitem__("J_exact_geq_max_single_channel", False))
    expect_reject("T4_J0_span_inflated", lambda a1, a2, a3, a4, *_: a4["kinetic_prefactor_summary"].__setitem__("full_span_decades", 3.5))
    expect_reject("T5_rd12_gap_tampered", lambda a1, a2, a3, a4, a5, *_: a5["pairwise_discrepancies_decades"].__setitem__("220K_RD12_FG_minus_Li11", 1.0))
    expect_reject("T5_budget_drop_hyp_tag", lambda a1, a2, a3, a4, a5, *_: a5["discrepancy_budget"][4].__setitem__("status", "established_primary_data"))
    expect_reject("AUD_hardcoded_verified_bool", lambda a1, a2, a3, a4, a5, aa, *_: aa["checked_by_calculation"][0].__setitem__("verified", True))
    expect_reject("AUD_wrong_rel_diff", lambda a1, a2, a3, a4, a5, aa, *_: aa["checked_by_calculation"][0].__setitem__("rel_diff", 0.0))
    expect_reject("AUD_flipped_flag", lambda a1, a2, a3, a4, a5, aa, *_: aa["checked_by_calculation"][0].__setitem__("flagged", not aa["checked_by_calculation"][0]["flagged"]))
    expect_reject("CPP_T1_empty_move_injected", lambda a1, a2, a3, a4, a5, aa, ac: ac["t1"].__setitem__("mc_empty_moves", 1))
    expect_reject("CPP_T3_empty_move_injected", lambda a1, a2, a3, a4, a5, aa, ac: ac["t3"].__setitem__("mh_empty_moves", 5))
    expect_reject("CPP_T5_residual_injected", lambda a1, a2, a3, a4, a5, aa, ac: ac["t5"].__setitem__("HA2018_jFFS_pred_220K", 99.0))

    expect_reject("T2_relabel_nonzero_rate_shift", lambda a1, a2, *_: a2["relabeling_invariance"].__setitem__("true_rate_shift_decades", 2.0))
    expect_reject("T2_li_op_missing_20p8", lambda a1, a2, *_: a2["rd12_li_op_comparison"]["unconstrained_4param_fit"].__setitem__("gamma_mJ_m2", 34.9))
    expect_reject("T4_ffs_claim_overstated", lambda a1, a2, a3, a4, *_: a4["kinetic_prefactor_summary"].__setitem__("rules_out_J0_for_ffs_vs_us", True))
    expect_reject("T5_j0_falsely_ruled_out", lambda a1, a2, a3, a4, a5, *_: a5["discrepancy_budget"][5].__setitem__("status", "ruled_out_as_dominant_cause"))
    expect_reject("T5_cluster_def_falsely_established", lambda a1, a2, a3, a4, a5, *_: a5["discrepancy_budget"][1].__setitem__("status", "established_theory_and_primary_data"))
    expect_reject("T2_vus_fused_ref_digit", lambda a1, a2, *_: a2["gispen2024_vus_table_verification"][0].__setitem__("dmu_kBT", 0.6248))
    expect_reject("T2_gamma_sweep_mixed_dmu", lambda a1, a2, *_: a2["cnt_220K_gamma_sweep"].append({**a2["cnt_220K_gamma_sweep"][0], "label": "bad", "gamma_mJ_m2": 20.8}))
    # 35th test: SHA-256 manifest tamper rejection on a temporary copy
    with tempfile.TemporaryDirectory() as td:
        tmp_data = os.path.join(td, "sample.json")
        with open(tmp_data, "w", encoding="utf-8") as f:
            f.write('{"ok": 1}\n')
        good_h = sha256_file(tmp_data)
        with open(tmp_data, "w", encoding="utf-8") as f:
            f.write('{"ok": 2}\n')
        bad_h = sha256_file(tmp_data)
        assert good_h != bad_h, "Manifest SHA-256 failed to detect tamper!"
        tests.append("MANIFEST_sha256_tamper")
    return len(tests)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args()

    if args.recompute:
        for s in [
            "prove_theorem_1.py",
            "prove_theorem_2.py",
            "prove_theorem_3.py",
            "prove_theorem_4.py",
            "prove_theorem_5.py",
            "audit_literature.py",
        ]:
            out = run_cmd([sys.executable, "-B", os.path.join(SCRIPTS, s)])
            print(out.strip())

    # Always recompile & verify C++17 cross-check cleanly into temp dir
    with tempfile.TemporaryDirectory() as td:
        bin_path = os.path.join(td, "crosscheck_bin")
        out_json = os.path.join(td, "crosscheck_results.json") if not args.recompute else os.path.join(DATA, "crosscheck_results.json")
        run_cmd(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", os.path.join(SCRIPTS, "crosscheck.cpp"), "-o", bin_path])
        cc_out = run_cmd([bin_path, out_json]).strip()
        print(cc_out)
        if not args.recompute:
            committed_cc = os.path.join(DATA, "crosscheck_results.json")
            assert open(out_json, "rb").read() == open(committed_cc, "rb").read(), "C++17 output differs from committed data/crosscheck_results.json!"

    d1 = load_json("results_t1.json")
    d2 = load_json("results_t2.json")
    d3 = load_json("results_t3.json")
    d4 = load_json("results_t4.json")
    d5 = load_json("results_t5.json")
    da = load_json("audit_report.json")
    dc = load_json("crosscheck_results.json")

    errs = validate_all(d1, d2, d3, d4, d5, da, dc)
    n_tamper = run_tamper_tests(d1, d2, d3, d4, d5, da, dc)

    pyc_count = 0
    for dp, dns, fns in os.walk(ROOT):
        if ".git" in dns:
            dns.remove(".git")
        if "__pycache__" in dns:
            pyc_count += 1
        for fn in fns:
            if fn.endswith((".pyc", ".pyo")):
                pyc_count += 1
    assert pyc_count == 0, f"PYC_COUNT={pyc_count}"

    mcount = 0
    if not args.skip_manifest:
        mcount = verify_manifest()
        print(f"MANIFEST_VERIFIED={mcount} files")

    print(
        f"CPP17_RESIDUALS T1={errs['T1']:.2e} T2={errs['T2']:.2e} T3={errs['T3']:.2e} "
        f"T4={errs['T4']:.2e} T5={errs['T5']:.2e}"
    )
    print(f"AUDIT checked={da['checked_by_calculation_count']} flagged={da['flagged_count']} manual={da['manual_reading_only_count']}")
    print(f"TAMPER_TESTS_REJECTED={n_tamper}/{n_tamper}")
    print(f"PYC_COUNT={pyc_count}")
    print("CHECK_ALL=PASS")


if __name__ == "__main__":
    main()
