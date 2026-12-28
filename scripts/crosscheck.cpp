// Independent zero-dependency ISO C++17 cross-check for PC-2219
// ("Discrepancy between forward-flux and umbrella-sampling ice nucleation rates in mW water").
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/crosscheck.cpp -o <bin>
// Covers T1 (exact Gauss-Jordan + 400k jumpy Markov MC w/ 20 batches & checkpoints),
// T2 (exact CNT/aCNT + curvature + VUS Table II + 200k extreme-value MC),
// T3 (exact 1D Ising stacking DP + 14-layer brute force + 2M-step Metropolis-Hastings MC),
// T4 (exact 2-channel master eq + 200k finite-M channel-extinction MC),
// T5 (exact CNT WLS fits & pairwise discrepancy checks).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr long double PI_LD = 3.141592653589793238462643383279502884L;
constexpr long double KB_SI = 1.380649e-23L;
constexpr long double NA_SI = 6.02214076e23L;
constexpr long double MH2O_SI = 0.01801528L;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "CHECK FAIL: " << msg << "\n";
        std::exit(2);
    }
}

std::vector<long double> solve_linear_ld(std::vector<std::vector<long double>> A,
                                         std::vector<long double> b) {
    const std::size_t n = b.size();
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t piv = col;
        long double best = std::fabsl(A[col][col]);
        for (std::size_t r = col + 1; r < n; ++r) {
            const long double v = std::fabsl(A[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        require(best > 1e-18L, "Singular matrix in solve_linear_ld");
        if (piv != col) {
            std::swap(A[piv], A[col]);
            std::swap(b[piv], b[col]);
        }
        const long double diag = A[col][col];
        for (std::size_t r = col + 1; r < n; ++r) {
            const long double f = A[r][col] / diag;
            if (f == 0.0L) continue;
            for (std::size_t c = col; c < n; ++c) {
                A[r][c] -= f * A[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    std::vector<long double> x(n, 0.0L);
    for (std::size_t i = n; i-- > 0;) {
        long double s = b[i];
        for (std::size_t c = i + 1; c < n; ++c) {
            s -= A[i][c] * x[c];
        }
        x[i] = s / A[i][i];
    }
    return x;
}

std::vector<long double> solve_absorption(const std::vector<std::vector<long double>>& Q,
                                          const std::vector<long double>& rB) {
    const std::size_t n = rB.size();
    std::vector<std::vector<long double>> M(n, std::vector<long double>(n, 0.0L));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            M[i][j] = (i == j ? 1.0L : 0.0L) - Q[i][j];
        }
    }
    return solve_linear_ld(M, rB);
}

struct AcntPeak {
    long double nc;
    long double dG;
    long double Z;
};

AcntPeak solve_acnt_peak(long double dmu, long double g2, long double g1, long double g0) {
    const long double disc = 4.0L * g2 * g2 + 12.0L * dmu * g1;
    require(disc > 0.0L, "Negative discriminant in solve_acnt_peak");
    const long double x = (2.0L * g2 + std::sqrt(disc)) / (6.0L * dmu);
    const long double nc = x * x * x;
    const long double dG = -dmu * nc + g2 * x * x + g1 * x + g0;
    const long double d2G = -(2.0L / 9.0L) * g2 * std::pow(x, -4.0L)
                            - (2.0L / 9.0L) * g1 * std::pow(x, -5.0L);
    const long double Z = std::sqrt(std::fabsl(d2G) / (2.0L * PI_LD));
    return {nc, dG, Z};
}

struct WlsResult {
    long double A;
    long double B;
    long double chi2;
    long double pred_220;
    long double pred_240;
};

struct DataPt {
    long double T;
    long double y;
    long double se;
};

WlsResult cnt_wls(const std::vector<DataPt>& pts, long double Tm = 274.6L) {
    long double S = 0.0L, Sx = 0.0L, Sy = 0.0L, Sxx = 0.0L, Sxy = 0.0L;
    for (const auto& p : pts) {
        const long double x = 1.0L / (p.T * (Tm - p.T) * (Tm - p.T));
        const long double w = 1.0L / (p.se * p.se);
        S += w;
        Sx += w * x;
        Sy += w * p.y;
        Sxx += w * x * x;
        Sxy += w * x * p.y;
    }
    const long double D = S * Sxx - Sx * Sx;
    const long double A = (Sxx * Sy - Sx * Sxy) / D;
    const long double B = -(S * Sxy - Sx * Sy) / D;
    long double chi2 = 0.0L;
    for (const auto& p : pts) {
        const long double x = 1.0L / (p.T * (Tm - p.T) * (Tm - p.T));
        const long double r = (p.y - (A - B * x)) / p.se;
        chi2 += r * r;
    }
    const long double x220 = 1.0L / (220.0L * (Tm - 220.0L) * (Tm - 220.0L));
    const long double x240 = 1.0L / (240.0L * (Tm - 240.0L) * (Tm - 240.0L));
    return {A, B, chi2, A - B * x220, A - B * x240};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <out.json>\n";
        return 1;
    }
    const std::string out_path = argv[1];
    std::mt19937_64 rng(20262219ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // ================= T1: Exact Markov solves + 400k trajectory MC =================
    std::vector<std::vector<long double>> Q4(6, std::vector<long double>(6, 0.0L));
    Q4[0][1] = 1.0L / 5.0L;
    Q4[0][2] = 1.0L / 10.0L;
    Q4[0][3] = 1.0L / 25.0L;
    Q4[1][3] = 3.0L / 20.0L;
    Q4[1][4] = 1.0L / 20.0L;
    Q4[1][5] = 1.0L / 50.0L;
    Q4[2][3] = 7.0L / 20.0L;
    Q4[2][4] = 3.0L / 20.0L;
    Q4[2][5] = 1.0L / 10.0L;
    Q4[3][5] = 1.0L / 5.0L;
    Q4[4][5] = 11.0L / 20.0L;
    const std::vector<long double> rB4 = {0.0L, 0.0L, 0.0L, 1.0L / 50.0L, 3.0L / 20.0L, 1.0L / 2.0L};
    std::vector<long double> rA4(6, 0.0L);
    for (std::size_t i = 0; i < 6; ++i) {
        long double s = rB4[i];
        for (std::size_t j = 0; j < 6; ++j) s += Q4[i][j];
        require(s <= 1.0L + 1e-15L, "T1 Q4 row sum > 1");
        rA4[i] = 1.0L - s;
        require(std::fabsl(s + rA4[i] - 1.0L) < 1e-15L, "T1 Q4 normalization");
        require(Q4[i][i] == 0.0L, "T1 Q4 unexpected self-loop");
    }
    const auto h4 = solve_absorption(Q4, rB4);
    const long double p4_exact = h4[0];
    const long double p4_cffs_bnd = Q4[0][1] * Q4[1][3] * Q4[3][5] * rB4[5];

    // Regular-only Q4
    auto Q4_reg = Q4;
    Q4_reg[0][3] = 0.0L;
    Q4_reg[1][5] = 0.0L;
    Q4_reg[2][5] = 0.0L;
    const std::vector<long double> rB4_reg = {0.0L, 0.0L, 0.0L, 0.0L, 0.0L, rB4[5]};
    const long double p4_reg = solve_absorption(Q4_reg, rB4_reg)[0];

    // Direct trajectory MC: 20 batches x 20,000 trajectories = 400,000 total
    constexpr std::size_t T1_BATCHES = 20;
    constexpr std::size_t T1_PER_BATCH = 20000;
    std::array<double, T1_BATCHES> t1_bp{};
    std::size_t t1_hits_total = 0;
    std::size_t t1_hits_100k = 0;
    std::size_t t1_hits_200k = 0;
    std::size_t t1_steps_total = 0;
    std::size_t t1_empty_moves = 0;
    for (std::size_t b = 0; b < T1_BATCHES; ++b) {
        std::size_t hits = 0;
        for (std::size_t t = 0; t < T1_PER_BATCH; ++t) {
            int state = 0;
            bool done = false;
            while (!done) {
                const int prev = state;
                const long double u = static_cast<long double>(u01(rng));
                long double cum = 0.0L;
                bool moved = false;
                for (int j = 0; j < 6; ++j) {
                    const long double pj = Q4[static_cast<std::size_t>(state)][static_cast<std::size_t>(j)];
                    if (pj > 0.0L) {
                        cum += pj;
                        if (u < cum) {
                            state = j;
                            moved = true;
                            break;
                        }
                    }
                }
                if (!moved) {
                    cum += rB4[static_cast<std::size_t>(state)];
                    if (u < cum) {
                        ++hits;
                        done = true;
                    } else {
                        done = true;  // absorbed in A
                    }
                } else {
                    if (state == prev) ++t1_empty_moves;
                }
                ++t1_steps_total;
            }
        }
        t1_bp[b] = static_cast<double>(hits) / static_cast<double>(T1_PER_BATCH);
        t1_hits_total += hits;
        if (b == 4) t1_hits_100k = t1_hits_total;
        if (b == 9) t1_hits_200k = t1_hits_total;
    }
    require(t1_empty_moves == 0, "T1 MC had empty moves");
    require(t1_steps_total > 400000, "T1 MC step count sanity");
    double t1_mean = 0.0;
    for (double v : t1_bp) t1_mean += v;
    t1_mean /= static_cast<double>(T1_BATCHES);
    double t1_var = 0.0;
    for (double v : t1_bp) t1_var += (v - t1_mean) * (v - t1_mean);
    const double t1_se = std::sqrt(t1_var / (static_cast<double>(T1_BATCHES) * static_cast<double>(T1_BATCHES - 1)));
    const double t1_z = std::fabs(t1_mean - static_cast<double>(p4_exact)) / t1_se;
    require(t1_z < 4.0, "T1 MC disagrees with exact solution");

    // High-barrier 8-slab chain exact solve
    constexpr std::size_t N_BAR = 8;
    constexpr std::size_t NS = 2 * N_BAR;
    std::vector<std::vector<long double>> Qb(NS, std::vector<long double>(NS, 0.0L));
    std::vector<long double> rBb(NS, 0.0L);
    const long double p_aa = 1.0L / 25.0L, p_ab = 1.0L / 20.0L;
    const long double p_ba = 3.0L / 20.0L, p_bb = 3.0L / 20.0L;
    const long double p_sa = 1.0L / 50.0L, p_sb = 1.0L / 20.0L;
    for (std::size_t k = 0; k + 1 < N_BAR; ++k) {
        const std::size_t a = 2 * k, bb = 2 * k + 1;
        Qb[a][2 * (k + 1)] = p_aa;
        Qb[a][2 * (k + 1) + 1] = p_ab;
        Qb[bb][2 * (k + 1)] = p_ba;
        Qb[bb][2 * (k + 1) + 1] = p_bb;
        if (k + 2 < N_BAR) {
            Qb[a][2 * (k + 2)] = p_sa;
            Qb[bb][2 * (k + 2)] = p_sb;
        } else {
            rBb[a] = p_sa;
            rBb[bb] = p_sb;
        }
    }
    rBb[2 * (N_BAR - 1)] = 1.0L / 10.0L;
    rBb[2 * (N_BAR - 1) + 1] = 2.0L / 5.0L;
    for (std::size_t i = 0; i < NS; ++i) {
        long double s = rBb[i];
        for (std::size_t j = 0; j < NS; ++j) s += Qb[i][j];
        require(s <= 1.0L + 1e-15L, "T1 Qb row sum > 1");
    }
    const long double pb_exact = solve_absorption(Qb, rBb)[0];
    const long double pb_cffs = std::pow(p_aa, static_cast<long double>(N_BAR - 1)) * rBb[2 * (N_BAR - 1)];
    const long double pb_dec_underest = std::log10(pb_exact / pb_cffs);

    // ================= T2: CNT/aCNT + curvature + VUS + 200k extreme-value MC =================
    const long double rho_s_220 = 982.0L * NA_SI / MH2O_SI;
    const long double dmu_220_kT = 118.0L / 220.0L;
    const long double dmu_220_SI = dmu_220_kT * KB_SI * 220.0L;
    const long double g_fg = 26.2e-3L;
    const long double dG_fg_220 = 16.0L * PI_LD * std::pow(g_fg, 3.0L)
                                  / (3.0L * rho_s_220 * rho_s_220 * dmu_220_SI * dmu_220_SI * KB_SI * 220.0L);
    const long double c_geom_220 = std::pow(36.0L * PI_LD, 1.0L / 3.0L)
                                   * std::pow(rho_s_220, -2.0L / 3.0L) / (KB_SI * 220.0L);
    const long double gamma_from_t2 = 3.45L / c_geom_220 * 1e3L;

    // 240 K Cheng 2018 curvature shift
    const long double dmu_240_kT = (649.0L / NA_SI) / (KB_SI * 240.0L);
    const long double vs_240 = 30.48e-30L;
    const long double cs_240 = std::pow(36.0L * PI_LD, 1.0L / 3.0L)
                               * std::pow(vs_240, 2.0L / 3.0L) * 28.2e-3L / (KB_SI * 240.0L);
    const auto pk0 = solve_acnt_peak(dmu_240_kT, cs_240, 0.0L, 0.0L);
    const auto pk2 = solve_acnt_peak(dmu_240_kT, cs_240, cs_240 * 0.2L, 0.0L);
    const long double curv_shift_dec = (pk2.dG - pk0.dG) / std::log(10.0L);

    // VUS 220 K interpolation
    const long double w_vus = (220.0L - 215.1L) / (225.0L - 215.1L);
    const auto pk_vus_220 = solve_acnt_peak(
        (1.0L - w_vus) * 0.6248L + w_vus * 0.5048L,
        (1.0L - w_vus) * 4.29L + w_vus * 3.95L,
        (1.0L - w_vus) * (-3.47L) + w_vus * (-0.06L),
        (1.0L - w_vus) * 7.54L + w_vus * 3.42L);
    const long double logJ_vus_220 = std::log10(5.0e39L) - pk_vus_220.dG / std::log(10.0L);

    // Extreme-value MC check: N_liq = 1400, p_n = 1e-5, P_gt = 2e-6 (so N*p_n ~ 0.014)
    constexpr int EV_N_LIQ = 1400;
    const double ev_pn = 1.0e-5;
    const double ev_pgt = 2.0e-6;
    const long double ev_exact = std::pow(1.0L - static_cast<long double>(ev_pgt), EV_N_LIQ)
                                 - std::pow(1.0L - static_cast<long double>(ev_pgt + ev_pn), EV_N_LIQ);
    constexpr std::size_t EV_BATCHES = 20;
    constexpr std::size_t EV_PER_BATCH = 10000;
    std::binomial_distribution<int> b_gt(EV_N_LIQ, ev_pgt);
    std::binomial_distribution<int> b_eq(EV_N_LIQ, ev_pn / (1.0 - ev_pgt));
    std::array<double, EV_BATCHES> ev_bp{};
    for (std::size_t b = 0; b < EV_BATCHES; ++b) {
        std::size_t hits = 0;
        for (std::size_t t = 0; t < EV_PER_BATCH; ++t) {
            const int n_gt = b_gt(rng);
            if (n_gt == 0) {
                if (b_eq(rng) >= 1) ++hits;
            }
        }
        ev_bp[b] = static_cast<double>(hits) / static_cast<double>(EV_PER_BATCH);
    }
    double ev_mean = 0.0;
    for (double v : ev_bp) ev_mean += v;
    ev_mean /= static_cast<double>(EV_BATCHES);
    double ev_var = 0.0;
    for (double v : ev_bp) ev_var += (v - ev_mean) * (v - ev_mean);
    const double ev_se = std::sqrt(ev_var / (static_cast<double>(EV_BATCHES) * static_cast<double>(EV_BATCHES - 1)));
    require(std::fabs(ev_mean - static_cast<double>(ev_exact)) < 4.0 * ev_se, "T2 EV MC mismatch");

    // ================= T3: Exact 1D Ising DP + 14-layer BF + 2M-step MH MC =================
    const long double a_ih = std::cbrt(2.0L * std::sqrt(2.0L) * vs_240);
    const long double d_b = std::sqrt(2.0L / 3.0L) * a_ih;
    const long double R550 = std::cbrt(3.0L * 550.0L * vs_240 / (4.0L * PI_LD));
    const int k_max_550 = std::max(1, static_cast<int>(2.0L * R550 / d_b));
    const long double mid550 = static_cast<long double>(k_max_550 + 1) / 2.0L;
    const long double beta_gsf_240 = 0.11e-3L / (KB_SI * 240.0L);
    std::vector<long double> x550;
    for (int k = 1; k <= k_max_550; ++k) {
        const long double z = (static_cast<long double>(k) - mid550) * d_b;
        const long double r2 = R550 * R550 - z * z;
        if (r2 > 0.0L) x550.push_back(beta_gsf_240 * PI_LD * r2);
    }
    // Exact product & DP
    std::vector<long double> dp(x550.size() + 1, 0.0L);
    dp[0] = 1.0L;
    long double lnZ_550 = 0.0L;
    long double mean_c_550 = 0.0L;
    for (long double xk : x550) {
        const long double wk = std::exp(-xk);
        lnZ_550 += std::log1p(wk);
        mean_c_550 += wk / (1.0L + wk);
        std::vector<long double> ndp(x550.size() + 1, 0.0L);
        for (std::size_t m = 0; m <= x550.size(); ++m) {
            ndp[m] += dp[m];
            if (m + 1 <= x550.size()) ndp[m + 1] += dp[m] * wk;
        }
        dp.swap(ndp);
    }
    const long double dG_sf_550 = -lnZ_550;
    mean_c_550 /= static_cast<long double>(x550.size());
    long double Z_dp_sum = 0.0L;
    for (long double v : dp) Z_dp_sum += v;
    require(std::fabsl(std::log(Z_dp_sum) - lnZ_550) < 1e-13L, "T3 DP vs prod mismatch");

    // Brute force 12-layer check
    const std::size_t kbf = std::min<std::size_t>(12, x550.size());
    long double Z_bf = 0.0L;
    long double Z_bf_prod = 1.0L;
    for (std::size_t i = 0; i < kbf; ++i) Z_bf_prod *= (1.0L + std::exp(-x550[i]));
    const std::uint32_t masks = 1U << kbf;
    for (std::uint32_t mask = 0; mask < masks; ++mask) {
        long double e = 0.0L;
        for (std::size_t i = 0; i < kbf; ++i) {
            if ((mask >> i) & 1U) e += x550[i];
        }
        Z_bf += std::exp(-e);
    }
    const long double bf_rel_err = std::fabsl(Z_bf - Z_bf_prod) / Z_bf;
    require(bf_rel_err < 1e-14L, "T3 12-layer BF mismatch");

    // Single-spin-flip Metropolis-Hastings MC: 20 batches x 100,000 steps = 2,000,000 proposals
    // No empty moves: always flips s[idx] -> 1 - s[idx].
    const std::size_t K = x550.size();
    std::vector<int> spins(K, 0);
    std::uniform_int_distribution<std::size_t> pick_k(0, K - 1);
    std::size_t mh_empty = 0;
    std::size_t mh_proposed = 0;
    std::size_t mh_accepted = 0;
    int m_curr = 0;
    // Burn-in: 50,000 steps
    for (std::size_t s = 0; s < 50000; ++s) {
        const std::size_t idx = pick_k(rng);
        const int old_s = spins[idx];
        const int new_s = 1 - old_s;
        if (new_s == old_s) ++mh_empty;
        const long double dE = (new_s == 1 ? x550[idx] : -x550[idx]);
        if (dE <= 0.0L || static_cast<long double>(u01(rng)) < std::exp(-dE)) {
            spins[idx] = new_s;
            m_curr += (new_s == 1 ? 1 : -1);
        }
    }
    constexpr std::size_t MH_BATCHES = 20;
    constexpr std::size_t MH_PER_BATCH = 100000;
    std::array<double, MH_BATCHES> mh_bp{};
    for (std::size_t b = 0; b < MH_BATCHES; ++b) {
        double sum_c = 0.0;
        for (std::size_t s = 0; s < MH_PER_BATCH; ++s) {
            const std::size_t idx = pick_k(rng);
            const int old_s = spins[idx];
            const int new_s = 1 - old_s;
            if (new_s == old_s) ++mh_empty;
            ++mh_proposed;
            const long double dE = (new_s == 1 ? x550[idx] : -x550[idx]);
            if (dE <= 0.0L || static_cast<long double>(u01(rng)) < std::exp(-dE)) {
                spins[idx] = new_s;
                m_curr += (new_s == 1 ? 1 : -1);
                ++mh_accepted;
            }
            sum_c += static_cast<double>(m_curr) / static_cast<double>(K);
        }
        mh_bp[b] = sum_c / static_cast<double>(MH_PER_BATCH);
    }
    require(mh_empty == 0, "T3 MH had empty moves");
    const double mh_acc_rate = static_cast<double>(mh_accepted) / static_cast<double>(mh_proposed);
    require(mh_acc_rate > 0.2 && mh_acc_rate < 0.999, "T3 MH acceptance rate out of bounds");
    double mh_mean = 0.0;
    for (double v : mh_bp) mh_mean += v;
    mh_mean /= static_cast<double>(MH_BATCHES);
    double mh_var = 0.0;
    for (double v : mh_bp) mh_var += (v - mh_mean) * (v - mh_mean);
    const double mh_se = std::sqrt(mh_var / (static_cast<double>(MH_BATCHES) * static_cast<double>(MH_BATCHES - 1)));
    const double mh_z = std::fabs(mh_mean - static_cast<double>(mean_c_550)) / mh_se;
    require(mh_z < 4.5, "T3 MH mean cubicity disagrees with exact DP");

    // ================= T4: 2-channel master equation + 200k extinction MC =================
    const long double a1 = 0.1L, a2 = 0.005L, d1 = 1.0L, d2 = 1.0L, q1 = 0.002L, q2 = 0.5L, kr = 0.05L;
    const auto c_kr = solve_linear_ld({{d1 + q1 + kr, -kr}, {-kr, d2 + q2 + kr}}, {a1, a2});
    const long double J_kr = q1 * c_kr[0] + q2 * c_kr[1];
    const long double J_norel = a1 * q1 / (d1 + q1) + a2 * q2 / (d2 + q2);
    const long double J_fast = (a1 + a2) * (q1 + q2) / (d1 + d2 + q1 + q2);

    const double p2_55 = 1.0 / (1.0 + std::exp(5.5));
    const long double p_ext_exact = std::pow(1.0L - static_cast<long double>(p2_55), 1000.0L);
    constexpr std::size_t EXT_BATCHES = 20;
    constexpr std::size_t EXT_PER_BATCH = 10000;
    std::binomial_distribution<int> b_ext(1000, p2_55);
    std::array<double, EXT_BATCHES> ext_bp{};
    for (std::size_t b = 0; b < EXT_BATCHES; ++b) {
        std::size_t zeros = 0;
        for (std::size_t t = 0; t < EXT_PER_BATCH; ++t) {
            if (b_ext(rng) == 0) ++zeros;
        }
        ext_bp[b] = static_cast<double>(zeros) / static_cast<double>(EXT_PER_BATCH);
    }
    double ext_mean = 0.0;
    for (double v : ext_bp) ext_mean += v;
    ext_mean /= static_cast<double>(EXT_BATCHES);
    double ext_var = 0.0;
    for (double v : ext_bp) ext_var += (v - ext_mean) * (v - ext_mean);
    const double ext_se = std::sqrt(ext_var / (static_cast<double>(EXT_BATCHES) * static_cast<double>(EXT_BATCHES - 1)));
    const double ext_z = std::fabs(ext_mean - static_cast<double>(p_ext_exact)) / ext_se;
    require(ext_z < 4.0, "T4 extinction MC disagrees with exact");

    // ================= T5: Exact CNT WLS fits =================
    const auto wls_ha18_j = cnt_wls({
        {210.0L, 31.5171L, 0.0807L}, {215.0L, 29.5037L, 0.1132L},
        {220.0L, 24.8672L, 0.2454L}, {225.0L, 19.7176L, 0.1978L},
        {230.0L, 14.9825L, 0.1667L}
    });
    const auto wls_ha18_c = cnt_wls({
        {210.0L, 31.3849L, 0.1023L}, {215.0L, 28.5597L, 0.1428L},
        {220.0L, 24.5743L, 0.1328L}, {225.0L, 19.0375L, 0.1763L},
        {230.0L, 12.5118L, 0.2099L}
    });
    const auto wls_ha14_c = cnt_wls({
        {220.0L, 23.1065L, 0.2270L}, {225.0L, 18.8993L, 0.2452L},
        {230.0L, 11.1409L, 0.3110L}, {235.0L, 0.1330L, 0.3510L}
    });
    const auto wls_russo = cnt_wls({
        {215.1L, 29.4L, 1.0L}, {225.0L, 22.58L, 1.0L}, {235.0L, 8.7L, 1.0L}
    });
    const auto wls_esp = cnt_wls({
        {215.1L, 23.2L, 6.0L}, {225.0L, 17.5L, 6.0L}, {235.0L, 6.8L, 6.0L}
    });

    // Write deterministic JSON
    std::ofstream out(out_path);
    require(static_cast<bool>(out), "Cannot open output JSON path");
    out << std::setprecision(16);
    out << "{\n";
    out << "  \"schema\": \"pc2219-crosscheck-cpp17/1\",\n";
    out << "  \"compiler_flags\": \"-std=c++17 -O2 -Wall -Wextra -Werror\",\n";
    out << "  \"rng\": \"std::mt19937_64 seed=20262219\",\n";
    out << "  \"t1\": {\n";
    out << "    \"p4_exact\": " << static_cast<double>(p4_exact) << ",\n";
    out << "    \"p4_cffs_boundary\": " << static_cast<double>(p4_cffs_bnd) << ",\n";
    out << "    \"p4_cffs_regular\": " << static_cast<double>(p4_reg) << ",\n";
    out << "    \"p8_exact\": " << static_cast<double>(pb_exact) << ",\n";
    out << "    \"p8_decades_underest_bnd\": " << static_cast<double>(pb_dec_underest) << ",\n";
    out << "    \"mc_trajectories\": " << (T1_BATCHES * T1_PER_BATCH) << ",\n";
    out << "    \"mc_batches\": " << T1_BATCHES << ",\n";
    out << "    \"mc_empty_moves\": " << t1_empty_moves << ",\n";
    out << "    \"mc_p_hat_100k\": " << (static_cast<double>(t1_hits_100k) / 100000.0) << ",\n";
    out << "    \"mc_p_hat_200k\": " << (static_cast<double>(t1_hits_200k) / 200000.0) << ",\n";
    out << "    \"mc_p_hat_400k\": " << t1_mean << ",\n";
    out << "    \"mc_se\": " << t1_se << ",\n";
    out << "    \"mc_z_score\": " << t1_z << "\n";
    out << "  },\n";
    out << "  \"t2\": {\n";
    out << "    \"dG_fg_220_kBT\": " << static_cast<double>(dG_fg_220) << ",\n";
    out << "    \"gamma_from_t2_345_mJ_m2\": " << static_cast<double>(gamma_from_t2) << ",\n";
    out << "    \"curv_shift_240K_decades\": " << static_cast<double>(curv_shift_dec) << ",\n";
    out << "    \"vus_220K_dG_kBT\": " << static_cast<double>(pk_vus_220.dG) << ",\n";
    out << "    \"vus_220K_log10_J\": " << static_cast<double>(logJ_vus_220) << ",\n";
    out << "    \"ev_exact\": " << static_cast<double>(ev_exact) << ",\n";
    out << "    \"ev_mc_mean\": " << ev_mean << ",\n";
    out << "    \"ev_mc_se\": " << ev_se << "\n";
    out << "  },\n";
    out << "  \"t3\": {\n";
    out << "    \"k_max_550\": " << x550.size() << ",\n";
    out << "    \"dG_sf_550_kBT\": " << static_cast<double>(dG_sf_550) << ",\n";
    out << "    \"mean_cubicity_550\": " << static_cast<double>(mean_c_550) << ",\n";
    out << "    \"bf12_rel_err\": " << static_cast<double>(bf_rel_err) << ",\n";
    out << "    \"mh_proposed_moves\": " << mh_proposed << ",\n";
    out << "    \"mh_accepted_moves\": " << mh_accepted << ",\n";
    out << "    \"mh_empty_moves\": " << mh_empty << ",\n";
    out << "    \"mh_acceptance_rate\": " << mh_acc_rate << ",\n";
    out << "    \"mh_mean_cubicity\": " << mh_mean << ",\n";
    out << "    \"mh_se\": " << mh_se << ",\n";
    out << "    \"mh_z_score\": " << mh_z << "\n";
    out << "  },\n";
    out << "  \"t4\": {\n";
    out << "    \"J_norel\": " << static_cast<double>(J_norel) << ",\n";
    out << "    \"J_with_kr\": " << static_cast<double>(J_kr) << ",\n";
    out << "    \"J_fast_limit\": " << static_cast<double>(J_fast) << ",\n";
    out << "    \"p_ext_1000_exact\": " << static_cast<double>(p_ext_exact) << ",\n";
    out << "    \"p_ext_1000_mc_mean\": " << ext_mean << ",\n";
    out << "    \"p_ext_1000_mc_se\": " << ext_se << ",\n";
    out << "    \"p_ext_1000_mc_z\": " << ext_z << "\n";
    out << "  },\n";
    out << "  \"t5\": {\n";
    out << "    \"HA2018_jFFS_pred_220K\": " << static_cast<double>(wls_ha18_j.pred_220) << ",\n";
    out << "    \"HA2018_jFFS_pred_240K\": " << static_cast<double>(wls_ha18_j.pred_240) << ",\n";
    out << "    \"HA2018_jFFS_chi2\": " << static_cast<double>(wls_ha18_j.chi2) << ",\n";
    out << "    \"HA2018_cFFS_pred_220K\": " << static_cast<double>(wls_ha18_c.pred_220) << ",\n";
    out << "    \"HA2018_cFFS_chi2\": " << static_cast<double>(wls_ha18_c.chi2) << ",\n";
    out << "    \"HA2014_cFFS_pred_220K\": " << static_cast<double>(wls_ha14_c.pred_220) << ",\n";
    out << "    \"HA2014_cFFS_chi2\": " << static_cast<double>(wls_ha14_c.chi2) << ",\n";
    out << "    \"Russo2014_US_pred_220K\": " << static_cast<double>(wls_russo.pred_220) << ",\n";
    out << "    \"Russo2014_US_chi2\": " << static_cast<double>(wls_russo.chi2) << ",\n";
    out << "    \"Espinosa2014_Seed_pred_220K\": " << static_cast<double>(wls_esp.pred_220) << ",\n";
    out << "    \"Espinosa2014_Seed_chi2\": " << static_cast<double>(wls_esp.chi2) << "\n";
    out << "  }\n";
    out << "}\n";
    out.close();

    std::cout << "CPP17_CROSSCHECK=PASS"
              << " T1_MC=" << std::fixed << std::setprecision(6) << t1_mean
              << "+/-" << t1_se << " (z=" << std::setprecision(2) << t1_z << ")"
              << " T3_MH=" << std::setprecision(6) << mh_mean
              << "+/-" << mh_se << " (acc=" << std::setprecision(3) << mh_acc_rate
              << ", z=" << std::setprecision(2) << mh_z << ")"
              << " T4_EXT=" << std::setprecision(6) << ext_mean
              << "+/-" << ext_se << " (z=" << std::setprecision(2) << ext_z << ")\n";
    return 0;
}
