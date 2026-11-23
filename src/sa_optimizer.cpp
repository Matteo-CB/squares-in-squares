// sa_optimizer.cpp
// High-performance C++ Metaheuristic + Smooth Potential Optimizer for Kaggle "Squares in Squares"
//
// Combines:
//   1. Exact C^1 smooth corner-wall + pairwise SAT penetration potential E(x, y, a; L)
//   2. Parallel Tempering / Adaptive Simulated Annealing (box moves + rotations + swaps)
//   3. Barzilai-Borwein / Nesterov gradient quench to drive E -> 0 (< 1e-22)
//   4. Shrinking-box bisection continuation to minimize L
//
// Usage:
//   ./sa_optimizer <n> <L_start> <output_file> [seed] [restarts] [time_budget_sec] [init_file]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double HALF_PI = PI * 0.5;

struct State {
    int n;
    std::vector<double> x, y, a;
};

static inline double fold_angle(double a) {
    a = std::fmod(a, HALF_PI);
    if (a < 0.0) a += HALF_PI;
    if (a >= HALF_PI - 1e-15 || a < 1e-15) a = 0.0;
    return a;
}

static double measure_L(const State& st) {
    double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
    for (int i = 0; i < st.n; ++i) {
        double h = 0.5 * (std::abs(std::cos(st.a[i])) + std::abs(std::sin(st.a[i])));
        x0 = std::min(x0, st.x[i] - h);
        x1 = std::max(x1, st.x[i] + h);
        y0 = std::min(y0, st.y[i] - h);
        y1 = std::max(y1, st.y[i] + h);
    }
    return std::max(x1 - x0, y1 - y0);
}

static double normalize_state(State& st) {
    double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
    for (int i = 0; i < st.n; ++i) {
        st.a[i] = fold_angle(st.a[i]);
        double h = 0.5 * (std::cos(st.a[i]) + std::sin(st.a[i]));
        x0 = std::min(x0, st.x[i] - h);
        x1 = std::max(x1, st.x[i] + h);
        y0 = std::min(y0, st.y[i] - h);
        y1 = std::max(y1, st.y[i] + h);
    }
    for (int i = 0; i < st.n; ++i) {
        st.x[i] -= x0;
        st.y[i] -= y0;
    }
    return std::max(x1 - x0, y1 - y0);
}

// Evaluate energy E and analytical gradient (gx, gy, ga) for box [0, L] x [0, L]
// Uses smooth squared corner violation + squared SAT penetration depth.
// Returns total energy E (and max violation via max_viol).
static double eval_energy_and_grad(
    const State& st, double L,
    std::vector<double>& gx, std::vector<double>& gy, std::vector<double>& ga,
    double& max_viol, bool compute_grad = true
) {
    const int n = st.n;
    if (compute_grad) {
        gx.assign(n, 0.0);
        gy.assign(n, 0.0);
        ga.assign(n, 0.0);
    }

    double E = 0.0;
    max_viol = 0.0;

    double cs[128], sn[128], hx[128];
    std::vector<double> cs_v, sn_v, hx_v;
    double* c = cs;
    double* s = sn;
    double* he = hx;
    if (n > 128) {
        cs_v.resize(n); sn_v.resize(n); hx_v.resize(n);
        c = cs_v.data(); s = sn_v.data(); he = hx_v.data();
    }

    // 1. Smooth 4-corner wall potential
    for (int i = 0; i < n; ++i) {
        double ci = std::cos(st.a[i]);
        double si = std::sin(st.a[i]);
        c[i] = ci;
        s[i] = si;
        he[i] = 0.5 * (std::abs(ci) + std::abs(si));

        double xi = st.x[i], yi = st.y[i];
        // 4 corners: (xi + u*0.5*ci - v*0.5*si, yi + u*0.5*si + v*0.5*ci) for u,v in {-1, +1}
        const double uv[4][2] = {{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}};
        for (int k = 0; k < 4; ++k) {
            double u = uv[k][0], v = uv[k][1];
            double rx = u * ci - v * si;
            double ry = u * si + v * ci;
            double drx_da = -u * si - v * ci; // = -ry
            double dry_da =  u * ci - v * si; // =  rx
            double cx = xi + rx;
            double cy = yi + ry;

            if (cx < 0.0) {
                double pen = -cx;
                if (pen > max_viol) max_viol = pen;
                E += pen * pen;
                if (compute_grad) {
                    gx[i] -= 2.0 * pen;
                    ga[i] -= 2.0 * pen * drx_da;
                }
            } else if (cx > L) {
                double pen = cx - L;
                if (pen > max_viol) max_viol = pen;
                E += pen * pen;
                if (compute_grad) {
                    gx[i] += 2.0 * pen;
                    ga[i] += 2.0 * pen * drx_da;
                }
            }
            if (cy < 0.0) {
                double pen = -cy;
                if (pen > max_viol) max_viol = pen;
                E += pen * pen;
                if (compute_grad) {
                    gy[i] -= 2.0 * pen;
                    ga[i] -= 2.0 * pen * dry_da;
                }
            } else if (cy > L) {
                double pen = cy - L;
                if (pen > max_viol) max_viol = pen;
                E += pen * pen;
                if (compute_grad) {
                    gy[i] += 2.0 * pen;
                    ga[i] += 2.0 * pen * dry_da;
                }
            }
        }
    }

    // 2. Pairwise SAT penetration potential (side = 1.0 + 1e-10 slight target margin)
    const double target_h = 0.5 * (1.0 + 1e-10);
    for (int i = 0; i < n; ++i) {
        double xi = st.x[i], yi = st.y[i], ci = c[i], si = s[i], hi = he[i];
        for (int j = i + 1; j < n; ++j) {
            double dx = st.x[j] - xi;
            double dy = st.y[j] - yi;
            double broad = hi + he[j] + 1e-8;
            if (std::abs(dx) >= broad || std::abs(dy) >= broad) continue;

            double cj = c[j], sj = s[j];
            double dot_c = ci * cj + si * sj;   // cos(aj - ai)
            double dot_s = -si * cj + ci * sj;  // sin(aj - ai)
            double abs_c = std::abs(dot_c);
            double abs_s = std::abs(dot_s);
            double sum_ext = target_h * (1.0 + abs_c + abs_s);

            double p1 = dx * ci + dy * si;
            double p2 = -dx * si + dy * ci;
            double p3 = dx * cj + dy * sj;
            double p4 = -dx * sj + dy * cj;

            double g1 = std::abs(p1) - sum_ext;
            double g2 = std::abs(p2) - sum_ext;
            double g3 = std::abs(p3) - sum_ext;
            double g4 = std::abs(p4) - sum_ext;

            int best_axis = 0;
            double max_g = g1;
            if (g2 > max_g) { max_g = g2; best_axis = 1; }
            if (g3 > max_g) { max_g = g3; best_axis = 2; }
            if (g4 > max_g) { max_g = g4; best_axis = 3; }

            if (max_g < 0.0) {
                double pen = -max_g;
                if (pen > max_viol) max_viol = pen;
                E += pen * pen;
                if (compute_grad) {
                    // d(pen)/dvar = -d(max_g)/dvar
                    // E_ij = pen^2 => dE/dvar = 2 * pen * (-d(max_g)/dvar)
                    double coeff = -2.0 * pen;
                    // Derivative of sum_ext w.r.t. dtheta = aj - ai:
                    // d(abs_c)/d(dtheta) = sign(dot_c) * (-dot_s)
                    // d(abs_s)/d(dtheta) = sign(dot_s) * (dot_c)
                    double sgn_c = (dot_c >= 0.0) ? 1.0 : -1.0;
                    double sgn_s = (dot_s >= 0.0) ? 1.0 : -1.0;
                    double dsum_ddt = target_h * (-sgn_c * dot_s + sgn_s * dot_c);
                    // d(-sum_ext)/dai = +dsum_ddt, d(-sum_ext)/daj = -dsum_ddt
                    double dga_i = dsum_ddt;
                    double dga_j = -dsum_ddt;
                    double dgx_j = 0.0, dgy_j = 0.0;

                    if (best_axis == 0) {
                        double sp = (p1 >= 0.0) ? 1.0 : -1.0;
                        dgx_j = sp * ci;
                        dgy_j = sp * si;
                        // dp1/dai = -dx*si + dy*ci = p2
                        dga_i += sp * p2;
                    } else if (best_axis == 1) {
                        double sp = (p2 >= 0.0) ? 1.0 : -1.0;
                        dgx_j = -sp * si;
                        dgy_j = sp * ci;
                        // dp2/dai = -dx*ci - dy*si = -p1
                        dga_i += -sp * p1;
                    } else if (best_axis == 2) {
                        double sp = (p3 >= 0.0) ? 1.0 : -1.0;
                        dgx_j = sp * cj;
                        dgy_j = sp * sj;
                        // dp3/daj = -dx*sj + dy*cj = p4
                        dga_j += sp * p4;
                    } else {
                        double sp = (p4 >= 0.0) ? 1.0 : -1.0;
                        dgx_j = -sp * sj;
                        dgy_j = sp * cj;
                        // dp4/daj = -dx*cj - dy*sj = -p3
                        dga_j += -sp * p3;
                    }

                    gx[j] += coeff * dgx_j;
                    gy[j] += coeff * dgy_j;
                    gx[i] -= coeff * dgx_j;
                    gy[i] -= coeff * dgy_j;
                    ga[i] += coeff * dga_i;
                    ga[j] += coeff * dga_j;
                }
            }
        }
    }
    return E;
}

// Fast Barzilai-Borwein + backtracking gradient descent quench
static double gradient_quench(State& st, double L, int max_iters, double& out_max_viol) {
    const int n = st.n;
    std::vector<double> gx(n), gy(n), ga(n);
    std::vector<double> pgx(n), pgy(n), pga(n);
    std::vector<double> px(n), py(n), pa(n);
    State trial = st;

    double E = eval_energy_and_grad(st, L, gx, gy, ga, out_max_viol, true);
    if (E <= 1e-24) return E;

    double alpha = 0.05;
    for (int it = 0; it < max_iters; ++it) {
        if (E <= 1e-24 || out_max_viol <= 1e-11) break;

        double gnorm2 = 0.0;
        for (int i = 0; i < n; ++i) gnorm2 += gx[i]*gx[i] + gy[i]*gy[i] + ga[i]*ga[i];
        if (gnorm2 < 1e-30) break;

        // Backtracking line search
        double step = alpha;
        bool accepted = false;
        double E_new = E, mv_new = out_max_viol;
        for (int ls = 0; ls < 12; ++ls) {
            for (int i = 0; i < n; ++i) {
                trial.x[i] = st.x[i] - step * gx[i];
                trial.y[i] = st.y[i] - step * gy[i];
                trial.a[i] = st.a[i] - step * ga[i];
            }
            E_new = eval_energy_and_grad(trial, L, pgx, pgy, pga, mv_new, false);
            if (E_new < E) {
                accepted = true;
                break;
            }
            step *= 0.4;
        }
        if (!accepted) break;

        px = st.x; py = st.y; pa = st.a;
        pgx = gx; pgy = gy; pga = ga;
        st = trial;
        E = eval_energy_and_grad(st, L, gx, gy, ga, out_max_viol, true);

        // Barzilai-Borwein step size estimate
        double s_dot_y = 0.0, s_dot_s = 0.0, y_dot_y = 0.0;
        for (int i = 0; i < n; ++i) {
            double sx = st.x[i] - px[i], sy = st.y[i] - py[i], sa = st.a[i] - pa[i];
            double yx = gx[i] - pgx[i], yy = gy[i] - pgy[i], ya = ga[i] - pga[i];
            s_dot_s += sx*sx + sy*sy + sa*sa;
            s_dot_y += sx*yx + sy*yy + sa*ya;
            y_dot_y += yx*yx + yy*yy + ya*ya;
        }
        if (s_dot_y > 1e-24) {
            alpha = (it % 2 == 0) ? (s_dot_s / s_dot_y) : (s_dot_y / std::max(y_dot_y, 1e-24));
            alpha = std::clamp(alpha, 1e-5, 0.5);
        } else {
            alpha = std::clamp(step * 1.2, 1e-5, 0.2);
        }
    }
    return E;
}

// Exact zero-overlap check (returns minimum SAT separation across all pairs)
static double min_sat_gap(const State& st) {
    int n = st.n;
    double mg = 1e30;
    for (int i = 0; i < n; ++i) {
        double ci = std::cos(st.a[i]), si = std::sin(st.a[i]);
        for (int j = i + 1; j < n; ++j) {
            double dx = st.x[j] - st.x[i];
            double dy = st.y[j] - st.y[i];
            double cj = std::cos(st.a[j]), sj = std::sin(st.a[j]);
            double c_rel = std::abs(ci * cj + si * sj);
            double s_rel = std::abs(-si * cj + ci * sj);
            double sum_ext = 0.5 * (1.0 + c_rel + s_rel);
            double g1 = std::abs(dx * ci + dy * si) - sum_ext;
            double g2 = std::abs(-dx * si + dy * ci) - sum_ext;
            double g3 = std::abs(dx * cj + dy * sj) - sum_ext;
            double g4 = std::abs(-dx * sj + dy * cj) - sum_ext;
            double gap = std::max(std::max(g1, g2), std::max(g3, g4));
            if (gap < mg) mg = gap;
        }
    }
    return mg;
}

// Try to pack n squares inside [0, L] x [0, L] using hybrid Basin-Hopping / SA + BB Quench
static bool solve_at_L(
    int n, double L, const State* warm_start,
    std::mt19937_64& rng, int num_restarts, double deadline_sec,
    std::chrono::steady_clock::time_point t0, State& out_best
) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);

    for (int r = 0; r < num_restarts; ++r) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > deadline_sec) return false;

        State st;
        st.n = n;
        st.x.resize(n); st.y.resize(n); st.a.resize(n);

        if (warm_start != nullptr && (r == 0 || r % 3 != 2)) {
            st = *warm_start;
            double cur_L = measure_L(st);
            double scale = (cur_L > 0) ? (L / cur_L) : 1.0;
            double noise = (r == 0) ? 0.0 : (0.015 * (1.0 + (r % 5)));
            for (int i = 0; i < n; ++i) {
                st.x[i] = std::clamp(st.x[i] * scale + noise * norm(rng), 0.5, std::max(0.5, L - 0.5));
                st.y[i] = std::clamp(st.y[i] * scale + noise * norm(rng), 0.5, std::max(0.5, L - 0.5));
                st.a[i] = st.a[i] + noise * 0.5 * norm(rng);
            }
        } else {
            // Random initialization (mix of random angles and structured 0/45 deg)
            int mode = r % 3;
            for (int i = 0; i < n; ++i) {
                st.x[i] = 0.5 + (L - 1.0) * u01(rng);
                st.y[i] = 0.5 + (L - 1.0) * u01(rng);
                if (mode == 0) st.a[i] = HALF_PI * u01(rng);
                else if (mode == 1) st.a[i] = (u01(rng) < 0.6) ? 0.0 : (PI * 0.25);
                else st.a[i] = (u01(rng) < 0.5) ? 0.0 : (HALF_PI * u01(rng));
            }
        }

        double mv = 1.0;
        double E = gradient_quench(st, L, 400, mv);
        if (mv <= 1e-10) {
            normalize_state(st);
            if (measure_L(st) <= L + 1e-8 && min_sat_gap(st) >= -1e-10) {
                out_best = st;
                return true;
            }
        }

        // Basin-hopping / Simulated Annealing kicks + quench
        State cur = st;
        double cur_E = E;
        int hops = (n <= 25) ? 25 : 12;
        for (int h = 0; h < hops; ++h) {
            State cand = cur;
            // Kick 1..3 overlapping squares (or random squares)
            int num_kicks = 1 + (rng() % std::min(4, n));
            double kick_pos = 0.35 * std::pow(0.88, h);
            double kick_ang = 0.45 * std::pow(0.90, h);
            for (int k = 0; k < num_kicks; ++k) {
                int idx = rng() % n;
                cand.x[idx] = std::clamp(cand.x[idx] + kick_pos * norm(rng), 0.35, std::max(0.35, L - 0.35));
                cand.y[idx] = std::clamp(cand.y[idx] + kick_pos * norm(rng), 0.35, std::max(0.35, L - 0.35));
                cand.a[idx] += kick_ang * norm(rng);
            }
            double mv_c = 1.0;
            double E_c = gradient_quench(cand, L, 350, mv_c);
            if (mv_c <= 1e-10) {
                normalize_state(cand);
                if (measure_L(cand) <= L + 1e-8 && min_sat_gap(cand) >= -1e-10) {
                    out_best = cand;
                    return true;
                }
            }
            double T = 1e-3 * std::pow(0.82, h);
            if (E_c < cur_E || u01(rng) < std::exp(-(E_c - cur_E) / std::max(T, 1e-12))) {
                cur = cand;
                cur_E = E_c;
            }
        }
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <n> <L_start> <output_file> [seed] [restarts] [time_sec] [init_file]\n";
        return 1;
    }
    int n = std::atoi(argv[1]);
    double L_best = std::atof(argv[2]);
    std::string out_file = argv[3];
    uint64_t seed = (argc > 4) ? std::stoull(argv[4]) : 42ULL;
    int restarts = (argc > 5) ? std::atoi(argv[5]) : 80;
    double time_budget = (argc > 6) ? std::atof(argv[6]) : 15.0;
    std::string init_file = (argc > 7) ? argv[7] : "";

    std::mt19937_64 rng(seed);
    auto t0 = std::chrono::steady_clock::now();

    State best_st;
    bool has_best = false;

    if (!init_file.empty()) {
        std::ifstream ifs(init_file);
        if (ifs.good()) {
            best_st.n = n;
            best_st.x.resize(n); best_st.y.resize(n); best_st.a.resize(n);
            bool ok = true;
            for (int i = 0; i < n; ++i) {
                if (!(ifs >> best_st.x[i] >> best_st.y[i] >> best_st.a[i])) { ok = false; break; }
            }
            if (ok) {
                L_best = std::min(L_best, normalize_state(best_st));
                has_best = true;
            }
        }
    }

    double L_lower = std::sqrt(static_cast<double>(n));
    double step = std::min(0.025, 0.012 * L_best);
    bool improved = false;
    int consec_wins = 0;

    // Phase 1: Adaptive shrinking box downward from L_best
    while (step > 1e-5) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > time_budget) break;

        double L_try = L_best - step;
        if (L_try <= L_lower + 1e-6) {
            step *= 0.5;
            consec_wins = 0;
            continue;
        }
        State cand;
        int r_here = (step >= 0.005) ? restarts : std::max(16, restarts / 2);
        if (solve_at_L(n, L_try, has_best ? &best_st : nullptr, rng, r_here, time_budget, t0, cand)) {
            double actual_L = normalize_state(cand);
            if (actual_L < L_best - 1e-9) {
                best_st = cand;
                L_best = actual_L;
                has_best = true;
                improved = true;
                ++consec_wins;
                std::cout << "[n=" << n << "] Found L=" << std::fixed << std::setprecision(8)
                          << L_best << " (step=" << step << ")\n" << std::flush;
                if (consec_wins >= 2 && step < 0.06) step *= 1.5;
                continue;
            }
        }
        consec_wins = 0;
        step *= 0.45;
    }

    if (improved && has_best) {
        std::ofstream ofs(out_file);
        ofs << std::setprecision(17);
        ofs << n << " " << L_best << "\n";
        for (int i = 0; i < n; ++i) {
            ofs << best_st.x[i] << " " << best_st.y[i] << " " << best_st.a[i] << "\n";
        }
        ofs.close();
        if (!ofs) {
            std::cerr << "Failed to write " << out_file << "\n";
            return 3;
        }
        std::cout << "[n=" << n << "] FINAL improved L=" << std::fixed << std::setprecision(8)
                  << L_best << "\n";
    } else {
        std::cout << "[n=" << n << "] No improvement over L=" << std::fixed << std::setprecision(8)
                  << L_best << "\n";
    }
    return 0;
}
