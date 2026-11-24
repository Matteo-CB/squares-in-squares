// super_optimizer.cpp (v2)
// O(n) Spatial-Hashed Simultaneous (x, y, a, L) Homotopy L-BFGS +
// Large Neighborhood Search (lns_zone) + Localized Seam/Corner Kick (lkick) +
// Pit-Flip + Cross-Puzzle Drop-Squeeze (n+1 -> n) & Void-Insert (n-1 -> n)
//
// Usage:
//   ./super_optimizer <mode> <n> <L_bar> <init_file> <out_file> [seed] [time_sec]
//     mode: shrink | quench | lkick | lns_zone | pit_flip | deep_flip | expand_jitter | repack |
//           homotopy | homotopy_kick | perturb_shrink | island | repair | drop_squeeze | insert_relax

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double HALF_PI = PI * 0.5;
constexpr double TARGET_SIDE = 1.0 + 2.5e-9;
constexpr double CERT_SIDE = 1.0 + 1.5e-9;
constexpr double CELL_SIZE = 1.45;

struct State {
    int n = 0;
    std::vector<double> x, y, a;
};

static inline double fold_angle(double a) {
    a = std::fmod(a, HALF_PI);
    if (a < 0.0) a += HALF_PI;
    if (a >= HALF_PI - 1e-15 || a < 1e-15) a = 0.0;
    return a;
}

static double normalize_and_measure(State& st) {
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

static bool load_state(const std::string& path, State& st) {
    std::ifstream ifs(path);
    if (!ifs.good()) return false;
    int n = 0;
    if (!(ifs >> n) || n <= 0) return false;
    st.n = n;
    st.x.resize(n);
    st.y.resize(n);
    st.a.resize(n);
    for (int i = 0; i < n; ++i) {
        if (!(ifs >> st.x[i] >> st.y[i] >> st.a[i])) return false;
    }
    return true;
}

static bool save_state(const std::string& path, const State& st, double L) {
    std::ofstream ofs(path);
    if (!ofs.good()) return false;
    ofs << std::setprecision(17);
    ofs << st.n << " " << L << "\n";
    for (int i = 0; i < st.n; ++i) {
        ofs << st.x[i] << " " << st.y[i] << " " << st.a[i] << "\n";
    }
    ofs.flush();
    return ofs.good();
}

struct SpatialEval {
    int nx = 0, ny = 0;
    std::vector<int> head, next;
    std::vector<double> c, s, he;

    // Evaluate F = w_L * L + E_wall(x,y,a;L) + E_overlap(x,y,a) and analytical gradient (gx, gy, ga, gL).
    double eval(
        const State& st, double L, double w_L,
        std::vector<double>& gx, std::vector<double>& gy, std::vector<double>& ga,
        double& gL, double& max_viol, bool compute_grad = true, double side = TARGET_SIDE
    ) {
        const int n = st.n;
        if (static_cast<int>(c.size()) < n) {
            c.resize(n); s.resize(n); he.resize(n); next.resize(n);
        }
        if (compute_grad) {
            gx.assign(n, 0.0);
            gy.assign(n, 0.0);
            ga.assign(n, 0.0);
            gL = w_L;
        }

        double E = w_L * L;
        max_viol = 0.0;

        double x_lo = 1e30, x_hi = -1e30, y_lo = 1e30, y_hi = -1e30;
        const double uv[4][2] = {{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}};

        for (int i = 0; i < n; ++i) {
            double ci = std::cos(st.a[i]);
            double si = std::sin(st.a[i]);
            c[i] = ci;
            s[i] = si;
            he[i] = 0.5 * side * (std::abs(ci) + std::abs(si));

            double xi = st.x[i], yi = st.y[i];
            if (xi < x_lo) x_lo = xi;
            if (xi > x_hi) x_hi = xi;
            if (yi < y_lo) y_lo = yi;
            if (yi > y_hi) y_hi = yi;

            for (int k = 0; k < 4; ++k) {
                double u = uv[k][0], v = uv[k][1];
                double rx = u * ci - v * si;
                double ry = u * si + v * ci;
                double cx = xi + rx;
                double cy = yi + ry;
                if (cx < 0.0) {
                    double pen = -cx;
                    if (pen > max_viol) max_viol = pen;
                    E += pen * pen;
                    if (compute_grad) {
                        gx[i] -= 2.0 * pen;
                        ga[i] += 2.0 * pen * ry;
                    }
                } else if (cx > L) {
                    double pen = cx - L;
                    if (pen > max_viol) max_viol = pen;
                    E += pen * pen;
                    if (compute_grad) {
                        gx[i] += 2.0 * pen;
                        ga[i] -= 2.0 * pen * ry;
                        gL -= 2.0 * pen;
                    }
                }
                if (cy < 0.0) {
                    double pen = -cy;
                    if (pen > max_viol) max_viol = pen;
                    E += pen * pen;
                    if (compute_grad) {
                        gy[i] -= 2.0 * pen;
                        ga[i] -= 2.0 * pen * rx;
                    }
                } else if (cy > L) {
                    double pen = cy - L;
                    if (pen > max_viol) max_viol = pen;
                    E += pen * pen;
                    if (compute_grad) {
                        gy[i] += 2.0 * pen;
                        ga[i] += 2.0 * pen * rx;
                        gL -= 2.0 * pen;
                    }
                }
            }
        }

        double ox = x_lo - 0.1;
        double oy = y_lo - 0.1;
        nx = std::max(1, static_cast<int>((x_hi - ox) / CELL_SIZE) + 1);
        ny = std::max(1, static_cast<int>((y_hi - oy) / CELL_SIZE) + 1);
        if (static_cast<int64_t>(nx) * ny > 250000) return 1e30;

        head.assign(nx * ny, -1);
        for (int i = 0; i < n; ++i) {
            int ix = std::clamp(static_cast<int>((st.x[i] - ox) / CELL_SIZE), 0, nx - 1);
            int iy = std::clamp(static_cast<int>((st.y[i] - oy) / CELL_SIZE), 0, ny - 1);
            int cid = iy * nx + ix;
            next[i] = head[cid];
            head[cid] = i;
        }

        const double h = 0.5 * side;
        auto pair_eval = [&](int i, int j) {
            double dx = st.x[j] - st.x[i];
            double dy = st.y[j] - st.y[i];
            double broad = he[i] + he[j] + 1e-9;
            if (std::abs(dx) >= broad || std::abs(dy) >= broad) return;

            double ci = c[i], si = s[i], cj = c[j], sj = s[j];
            double dot_c = ci * cj + si * sj;
            double dot_s = -si * cj + ci * sj;
            double sum_ext = h * (1.0 + std::abs(dot_c) + std::abs(dot_s));

            double p1 = dx * ci + dy * si;
            double p2 = -dx * si + dy * ci;
            double p3 = dx * cj + dy * sj;
            double p4 = -dx * sj + dy * cj;

            double g1 = std::abs(p1) - sum_ext;
            double g2 = std::abs(p2) - sum_ext;
            double g3 = std::abs(p3) - sum_ext;
            double g4 = std::abs(p4) - sum_ext;

            int best_ax = 0;
            double max_g = g1;
            if (g2 > max_g) { max_g = g2; best_ax = 1; }
            if (g3 > max_g) { max_g = g3; best_ax = 2; }
            if (g4 > max_g) { max_g = g4; best_ax = 3; }

            if (max_g < 0.0) {
                double pen = -max_g;
                if (pen > max_viol) max_viol = pen;
                E += pen * pen;
                if (compute_grad) {
                    double coeff = -2.0 * pen;
                    double sgn_c = (dot_c >= 0.0) ? 1.0 : -1.0;
                    double sgn_s = (dot_s >= 0.0) ? 1.0 : -1.0;
                    double dsum_ddt = h * (-sgn_c * dot_s + sgn_s * dot_c);
                    double dga_i = dsum_ddt;
                    double dga_j = -dsum_ddt;
                    double dgx_j = 0.0, dgy_j = 0.0;

                    if (best_ax == 0) {
                        double sp = (p1 >= 0.0) ? 1.0 : -1.0;
                        dgx_j = sp * ci; dgy_j = sp * si;
                        dga_i += sp * p2;
                    } else if (best_ax == 1) {
                        double sp = (p2 >= 0.0) ? 1.0 : -1.0;
                        dgx_j = -sp * si; dgy_j = sp * ci;
                        dga_i += -sp * p1;
                    } else if (best_ax == 2) {
                        double sp = (p3 >= 0.0) ? 1.0 : -1.0;
                        dgx_j = sp * cj; dgy_j = sp * sj;
                        dga_j += sp * p4;
                    } else {
                        double sp = (p4 >= 0.0) ? 1.0 : -1.0;
                        dgx_j = -sp * sj; dgy_j = sp * cj;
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
        };

        const int off[4][2] = {{1, 0}, {-1, 1}, {0, 1}, {1, 1}};
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                int cid = iy * nx + ix;
                for (int i = head[cid]; i != -1; i = next[i]) {
                    for (int j = next[i]; j != -1; j = next[j]) {
                        pair_eval(i, j);
                    }
                    for (int d = 0; d < 4; ++d) {
                        int jx = ix + off[d][0];
                        int jy = iy + off[d][1];
                        if (jx < 0 || jx >= nx || jy < 0 || jy >= ny) continue;
                        int nid = jy * nx + jx;
                        for (int j = head[nid]; j != -1; j = next[j]) {
                            pair_eval(i, j);
                        }
                    }
                }
            }
        }
        return E;
    }

    bool is_strictly_valid(const State& st, double L) {
        std::vector<double> d1, d2, d3;
        double gL = 0.0, mv = 0.0;
        eval(st, L + 1e-11, 0.0, d1, d2, d3, gL, mv, false, CERT_SIDE);
        return mv <= 1e-12;
    }
};

// Optional per-square freeze mask (mode "repack"): frozen squares get a zero gradient,
// so L-BFGS only moves the free ones while still feeling the frozen ones as obstacles.
static std::vector<char> g_frozen;

static void zero_frozen(std::vector<double>& gx, std::vector<double>& gy, std::vector<double>& ga) {
    if (g_frozen.empty()) return;
    for (size_t i = 0; i < g_frozen.size() && i < gx.size(); ++i) {
        if (g_frozen[i]) { gx[i] = 0.0; gy[i] = 0.0; ga[i] = 0.0; }
    }
}

// Simultaneous L-BFGS (m = 10) over (x, y, a, L) if optimize_L==true, else fixed L
static double lbfgs_run(
    SpatialEval& se, State& st, double& L, double w_L, bool optimize_L,
    int max_iters, double& out_mv
) {
    const int n = st.n;
    const int dim = 3 * n + (optimize_L ? 1 : 0);
    constexpr int M = 10;

    std::vector<double> gx(n), gy(n), ga(n);
    std::vector<double> g(dim), g_new(dim), d(dim);
    std::vector<double> s_hist[M], y_hist[M];
    double rho_hist[M], alpha_hist[M];
    for (int k = 0; k < M; ++k) {
        s_hist[k].assign(dim, 0.0);
        y_hist[k].assign(dim, 0.0);
    }

    double gL = 0.0;
    double E = se.eval(st, L, w_L, gx, gy, ga, gL, out_mv, true);
    zero_frozen(gx, gy, ga);
    if (!optimize_L && out_mv <= 1e-11) return E;
    for (int i = 0; i < n; ++i) {
        g[i] = gx[i]; g[n + i] = gy[i]; g[2 * n + i] = ga[i];
    }
    if (optimize_L) g[3 * n] = gL;

    int hist_len = 0, hist_pos = 0;
    State trial = st;
    std::vector<double> d1, d2, d3;
    double dummy_gL = 0.0;
    const double L_floor = std::sqrt(static_cast<double>(n));

    for (int it = 0; it < max_iters; ++it) {
        if (!optimize_L && (out_mv <= 1e-11 || E <= 1e-24)) break;

        std::vector<double> q = g;
        for (int k = hist_len - 1; k >= 0; --k) {
            int idx = (hist_pos - 1 - (hist_len - 1 - k) + M * 100) % M;
            double dot = 0.0;
            for (int j = 0; j < dim; ++j) dot += s_hist[idx][j] * q[j];
            alpha_hist[idx] = rho_hist[idx] * dot;
            for (int j = 0; j < dim; ++j) q[j] -= alpha_hist[idx] * y_hist[idx][j];
        }

        double gamma = 1.0;
        if (hist_len > 0) {
            int last = (hist_pos - 1 + M) % M;
            double sy = 0.0, yy = 0.0;
            for (int j = 0; j < dim; ++j) {
                sy += s_hist[last][j] * y_hist[last][j];
                yy += y_hist[last][j] * y_hist[last][j];
            }
            if (yy > 1e-30 && sy > 0.0) gamma = std::clamp(sy / yy, 1e-6, 10.0);
        } else {
            double gnorm = 0.0;
            for (int j = 0; j < dim; ++j) gnorm += g[j] * g[j];
            gnorm = std::sqrt(gnorm);
            if (gnorm > 1e-12) gamma = std::min(0.2, 0.04 / gnorm);
        }

        for (int j = 0; j < dim; ++j) d[j] = gamma * q[j];
        for (int k = 0; k < hist_len; ++k) {
            int idx = (hist_pos - hist_len + k + M * 100) % M;
            double dot = 0.0;
            for (int j = 0; j < dim; ++j) dot += y_hist[idx][j] * d[j];
            double beta = rho_hist[idx] * dot;
            for (int j = 0; j < dim; ++j) d[j] += s_hist[idx][j] * (alpha_hist[idx] - beta);
        }

        double dir_deriv = 0.0;
        for (int j = 0; j < dim; ++j) {
            d[j] = -d[j];
            dir_deriv += d[j] * g[j];
        }
        if (dir_deriv >= 0.0) {
            hist_len = 0;
            for (int j = 0; j < dim; ++j) d[j] = -g[j];
            dir_deriv = 0.0;
            for (int j = 0; j < dim; ++j) dir_deriv -= g[j] * g[j];
            if (dir_deriv >= -1e-30) break;
        }

        double max_d = 0.0;
        for (int j = 0; j < dim; ++j) max_d = std::max(max_d, std::abs(d[j]));
        double step = (max_d > 0.25) ? (0.25 / max_d) : 1.0;

        bool accepted = false;
        double E_new = E, mv_new = out_mv, L_trial = L;
        for (int ls = 0; ls < 14; ++ls) {
            for (int i = 0; i < n; ++i) {
                trial.x[i] = st.x[i] + step * d[i];
                trial.y[i] = st.y[i] + step * d[n + i];
                trial.a[i] = st.a[i] + step * d[2 * n + i];
            }
            L_trial = optimize_L ? std::max(L_floor, L + step * d[3 * n]) : L;
            E_new = se.eval(trial, L_trial, w_L, d1, d2, d3, dummy_gL, mv_new, false);
            if (E_new <= E + 1e-4 * step * dir_deriv) {
                accepted = true;
                break;
            }
            step *= 0.45;
        }
        if (!accepted) {
            if (hist_len > 0) { hist_len = 0; continue; }
            break;
        }

        int slot = hist_pos;
        double sy = 0.0;
        for (int i = 0; i < n; ++i) {
            s_hist[slot][i] = trial.x[i] - st.x[i];
            s_hist[slot][n + i] = trial.y[i] - st.y[i];
            s_hist[slot][2 * n + i] = trial.a[i] - st.a[i];
        }
        if (optimize_L) s_hist[slot][3 * n] = L_trial - L;

        const double E_prev = E;
        st = trial;
        L = L_trial;
        E = se.eval(st, L, w_L, gx, gy, ga, gL, out_mv, true);
        zero_frozen(gx, gy, ga);
        for (int i = 0; i < n; ++i) {
            g_new[i] = gx[i]; g_new[n + i] = gy[i]; g_new[2 * n + i] = ga[i];
        }
        if (optimize_L) g_new[3 * n] = gL;

        for (int j = 0; j < dim; ++j) {
            y_hist[slot][j] = g_new[j] - g[j];
            sy += s_hist[slot][j] * y_hist[slot][j];
        }
        g.swap(g_new);

        if (sy > 1e-26) {
            rho_hist[slot] = 1.0 / sy;
            hist_pos = (hist_pos + 1) % M;
            if (hist_len < M) ++hist_len;
        }
        // Stagnation stop: compare against the energy BEFORE this step (E_new is the
        // energy of the accepted point, i.e. the same point as E, so it cannot be used).
        if (optimize_L && it > 30 &&
            std::abs(E_prev - E) <= 1e-15 * std::max(1.0, std::abs(E))) break;
    }
    return E;
}

// Hard-box + scaled homotopy shrink:
//   1. First tries hard-box compression at L_try = L_best - delta (so L CANNOT lazily expand!)
//   2. If feasible, immediately bisects/squeezes L further downward!
//   3. Also supports scaled homotopy (w_L proportional to sqrt(n)) clamped to <= L_best + 0.005.
static bool hard_box_squeeze(
    SpatialEval& se, State& cand, double& L_best, State& best_st,
    double init_drop, int lbfgs_iters,
    std::chrono::steady_clock::time_point t0, double budget
) {
    bool any = false;
    const double L_floor = std::sqrt(static_cast<double>(cand.n));

    // Step 1: Hard-box L-BFGS at L_try = L_best - init_drop
    double L_try = std::max(L_floor + 1e-6, L_best - init_drop);
    double L_cur = normalize_and_measure(cand);
    if (L_cur > L_try) {
        double scale = L_try / L_cur;
        for (int i = 0; i < cand.n; ++i) {
            cand.x[i] *= scale;
            cand.y[i] *= scale;
        }
    }
    double mv = 1.0;
    lbfgs_run(se, cand, L_try, 0.0, false, lbfgs_iters, mv);

    // If nearly feasible (tiny residual mv), test if expanding just by mv still beats L_best!
    if (mv > 1e-11 && mv < init_drop * 0.65) {
        double L_now = normalize_and_measure(cand);
        double L_test = L_now * (1.0 + mv * 1.05 + 3e-9);
        if (L_test < L_best - 1e-8) {
            double sc = L_test / L_now;
            for (int i = 0; i < cand.n; ++i) {
                cand.x[i] *= sc;
                cand.y[i] *= sc;
            }
            lbfgs_run(se, cand, L_test, 0.0, false, lbfgs_iters, mv);
        }
    }

    if (mv <= 1e-11) {
        double real_L = normalize_and_measure(cand);
        if (real_L < L_best - 1e-9 && se.is_strictly_valid(cand, real_L)) {
            best_st = cand;
            L_best = real_L;
            any = true;

            // Step 2: Aggressive bisection squeeze downward from this newly improved basin!
            double step = std::max(init_drop, 0.001);
            while (step >= 1e-7) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (elapsed > budget) break;
                double L_next = L_best - step;
                if (L_next <= L_floor + 1e-6) { step *= 0.5; continue; }
                State sub = best_st;
                double sc = L_next / L_best;
                for (int i = 0; i < sub.n; ++i) { sub.x[i] *= sc; sub.y[i] *= sc; }
                double mv2 = 1.0;
                lbfgs_run(se, sub, L_next, 0.0, false, lbfgs_iters, mv2);
                if (mv2 <= 1e-11) {
                    double rL = normalize_and_measure(sub);
                    if (rL < L_best - 1e-9 && se.is_strictly_valid(sub, rL)) {
                        best_st = sub;
                        L_best = rL;
                        if (step < 0.02) step *= 1.4;
                        continue;
                    }
                }
                step *= 0.42;
            }
        }
    }
    return any;
}

// Gradual (homotopy) compression from a feasible start: shrink the box by small affine
// steps and re-equilibrate at fixed L after each one, so a structure can follow a
// continuous deformation path (e.g. arms re-tilting around a vacancy) instead of being
// crushed in a single jump. Returns the smallest feasible L reached; st holds it.
static double homotopy_compress(
    SpatialEval& se, State& st, int lbfgs_iters, double init_step,
    std::chrono::steady_clock::time_point t0, double budget
) {
    State cur = st;
    double L = normalize_and_measure(cur);
    const double L_floor = std::sqrt(static_cast<double>(cur.n)) + 1e-6;
    // Make the start feasible for TARGET_SIDE squares: inputs certified with a smaller
    // virtual side (or with exact contacts) are infeasible by ~1e-8..1e-7 along long
    // contact chains, which would make every compression step fail.
    {
        double mv0 = 1.0;
        State probe = cur;
        lbfgs_run(se, probe, L, 0.0, false, lbfgs_iters, mv0);
        double eps = 2e-7;
        while (mv0 > 1e-11 && eps < 2e-3) {
            probe = cur;
            for (int i = 0; i < probe.n; ++i) { probe.x[i] *= (1.0 + eps); probe.y[i] *= (1.0 + eps); }
            double L_eps = L * (1.0 + eps);
            lbfgs_run(se, probe, L_eps, 0.0, false, lbfgs_iters, mv0);
            if (mv0 <= 1e-11) { L = L_eps; break; }
            eps *= 4.0;
        }
        if (mv0 > 1e-11) { st = cur; return L; }
        cur = probe;
        double rL = normalize_and_measure(cur);
        L = std::min(L, rL);
    }
    double step = init_step;
    while (step >= 2e-7) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > budget) break;
        double Lt = L - step;
        if (Lt <= L_floor) { step *= 0.5; continue; }
        State trial = cur;
        double sc = Lt / L;
        for (int i = 0; i < trial.n; ++i) { trial.x[i] *= sc; trial.y[i] *= sc; }
        double mv = 1.0;
        lbfgs_run(se, trial, Lt, 0.0, false, lbfgs_iters, mv);
        if (mv <= 1e-11) {
            double rL = normalize_and_measure(trial);
            cur = trial;
            L = std::min(Lt, rL);
            step = std::min(step * 1.5, 0.004);
        } else {
            step *= 0.5;
        }
    }
    st = cur;
    return L;
}

static bool continuous_shrink(
    SpatialEval& se, State& cand, double& L_best, State& best_st,
    int iters_per_stage, double w0 = 0.02
) {
    // Properly scaled w_L proportional to sqrt(n) so wall force actually compresses L!
    double scale_w = std::sqrt(static_cast<double>(cand.n));
    double L_cur = normalize_and_measure(cand);
    double mv = 1.0;
    const double weights[4] = {w0 * scale_w, w0 * 0.1 * scale_w, w0 * 0.01 * scale_w, w0 * 0.001 * scale_w};
    for (int s = 0; s < 4; ++s) {
        lbfgs_run(se, cand, L_cur, weights[s], true, iters_per_stage, mv);
        if (L_cur > L_best + 0.01) L_cur = L_best; // prevent runaway expansion
    }
    double L_proj = std::min(L_best - 1e-8, std::max(L_cur, normalize_and_measure(cand)));
    if (L_proj <= std::sqrt(static_cast<double>(cand.n))) L_proj = L_cur;
    lbfgs_run(se, cand, L_proj, 0.0, false, iters_per_stage * 2, mv);
    if (mv > 1e-11 && mv < 0.005) {
        double L_now = normalize_and_measure(cand);
        double L_exp = L_now * (1.0 + mv * 1.05 + 3e-9);
        if (L_exp < L_best - 1e-9) {
            double sc = L_exp / L_now;
            for (int i = 0; i < cand.n; ++i) { cand.x[i] *= sc; cand.y[i] *= sc; }
            lbfgs_run(se, cand, L_exp, 0.0, false, iters_per_stage, mv);
        }
    }
    double real_L = normalize_and_measure(cand);
    if (mv <= 1e-11 && real_L < L_best - 1e-9 && se.is_strictly_valid(cand, real_L)) {
        best_st = cand;
        L_best = real_L;
        return true;
    }
    return false;
}

// Localized cluster kick (lkick)
static void apply_lkick(State& st, double L, std::mt19937_64& rng, double sigma_pos, double sigma_ang) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);

    std::vector<int> focus_pool;
    for (int i = 0; i < st.n; ++i) {
        bool tilted = (st.a[i] > 1e-3 && st.a[i] < HALF_PI - 1e-3);
        bool near_wall = (st.x[i] < 3.0 || st.x[i] > L - 3.0 || st.y[i] < 3.0 || st.y[i] > L - 3.0);
        if (tilted || near_wall) focus_pool.push_back(i);
    }
    double cx, cy;
    if (!focus_pool.empty() && u01(rng) < 0.85) {
        int anchor = focus_pool[rng() % focus_pool.size()];
        cx = st.x[anchor]; cy = st.y[anchor];
    } else {
        cx = L * u01(rng); cy = L * u01(rng);
    }

    double radius = 1.5 + 4.0 * u01(rng);
    double r2 = radius * radius;
    bool flip_some = (u01(rng) < 0.25);

    for (int i = 0; i < st.n; ++i) {
        double dx = st.x[i] - cx, dy = st.y[i] - cy;
        double d2 = dx * dx + dy * dy;
        if (d2 <= r2) {
            double w = 1.0 - std::sqrt(d2) / radius;
            st.x[i] = std::clamp(st.x[i] + w * sigma_pos * norm(rng), 0.35, std::max(0.35, L - 0.35));
            st.y[i] = std::clamp(st.y[i] + w * sigma_pos * norm(rng), 0.35, std::max(0.35, L - 0.35));
            if (flip_some && u01(rng) < 0.35) {
                st.a[i] = HALF_PI - st.a[i];
            } else {
                st.a[i] += w * sigma_ang * norm(rng);
            }
        }
    }
}

// Large Neighborhood Search (lns_zone): strongly destroy a corner or seam end-cap zone (10..28 squares)
static void apply_lns_zone(State& st, double L, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);

    // Pick one of the 4 corners (70%) or a tilted-to-upright seam point (30%)
    double cx, cy;
    if (u01(rng) < 0.70) {
        int corner = rng() % 4;
        cx = (corner & 1) ? (L - 1.5) : 1.5;
        cy = (corner & 2) ? (L - 1.5) : 1.5;
    } else {
        std::vector<int> tilted;
        for (int i = 0; i < st.n; ++i) {
            if (st.a[i] > 0.02 && st.a[i] < HALF_PI - 0.02) tilted.push_back(i);
        }
        if (!tilted.empty()) {
            int p = tilted[rng() % tilted.size()];
            cx = st.x[p]; cy = st.y[p];
        } else {
            cx = L * u01(rng); cy = L * u01(rng);
        }
    }

    double radius = 2.5 + 3.0 * u01(rng);
    double r2 = radius * radius;
    std::vector<int> zone;
    for (int i = 0; i < st.n; ++i) {
        double dx = st.x[i] - cx, dy = st.y[i] - cy;
        if (dx * dx + dy * dy <= r2) zone.push_back(i);
    }
    if (zone.size() > 28) {
        std::shuffle(zone.begin(), zone.end(), rng);
        zone.resize(28);
    }

    int strategy = rng() % 3;
    for (int i : zone) {
        if (strategy == 0) {
            // Moderate rattle + random angle re-seeding
            st.x[i] = std::clamp(st.x[i] + 0.25 * norm(rng), 0.4, L - 0.4);
            st.y[i] = std::clamp(st.y[i] + 0.25 * norm(rng), 0.4, L - 0.4);
            st.a[i] = (u01(rng) < 0.4) ? 0.0 : (HALF_PI * u01(rng));
        } else if (strategy == 1) {
            // Swap positions of pairs inside the zone + angle perturbation
            int j = zone[rng() % zone.size()];
            std::swap(st.x[i], st.x[j]);
            std::swap(st.y[i], st.y[j]);
            st.a[i] += 0.35 * norm(rng);
        } else {
            // Mirror tilt + small shift
            st.x[i] = std::clamp(st.x[i] + 0.15 * norm(rng), 0.4, L - 0.4);
            st.y[i] = std::clamp(st.y[i] + 0.15 * norm(rng), 0.4, L - 0.4);
            st.a[i] = HALF_PI - st.a[i] + 0.15 * norm(rng);
        }
    }
}

// Make a layout feasible for TARGET_SIDE squares by the smallest affine dilation that
// lets L-BFGS remove every overlap (inputs certified with a smaller virtual side, or
// generated with exact contacts, are infeasible by ~1e-8). On success st is normalised
// and L is its side; returns false when no dilation up to 5 % works.
static bool make_feasible(SpatialEval& se, State& st, double& L, int iters) {
    double mv = 1.0;
    State probe = st;
    lbfgs_run(se, probe, L, 0.0, false, iters, mv);
    double L_ok = L;
    for (double e = 2e-7; mv > 1e-11 && e < 0.05; e *= 4.0) {
        probe = st;
        for (int i = 0; i < probe.n; ++i) { probe.x[i] *= 1.0 + e; probe.y[i] *= 1.0 + e; }
        L_ok = L * (1.0 + e);
        lbfgs_run(se, probe, L_ok, 0.0, false, iters, mv);
    }
    if (mv > 1e-11) return false;
    st = probe;
    L = std::min(L_ok, normalize_and_measure(st));
    return true;
}

// SAT separation of two squares (side TARGET_SIDE): > 0 separated, < 0 = penetration
// depth along the best separating axis (same formula as SpatialEval::eval).
static inline double sat_gap(double xi, double yi, double ci, double si,
                             double xj, double yj, double cj, double sj) {
    const double h = 0.5 * TARGET_SIDE;
    double dx = xj - xi, dy = yj - yi;
    double dot_c = ci * cj + si * sj;
    double dot_s = -si * cj + ci * sj;
    double sum_ext = h * (1.0 + std::abs(dot_c) + std::abs(dot_s));
    double g = std::abs(dx * ci + dy * si) - sum_ext;
    g = std::max(g, std::abs(-dx * si + dy * ci) - sum_ext);
    g = std::max(g, std::abs(dx * cj + dy * sj) - sum_ext);
    g = std::max(g, std::abs(-dx * sj + dy * cj) - sum_ext);
    return g;
}

// Contact pressure of every square: squeeze the box by 4e-4, let the packing settle,
// and sum the residual overlaps each square takes part in (the net force vanishes at
// equilibrium, the sum of the contact loads does not). The squares that carry the
// largest load are the ones that block further compression.
static std::vector<double> square_pressure(SpatialEval& se, const State& st, double L, int iters) {
    const int n = st.n;
    State p = st;
    double Ls = L * (1.0 - 4e-4);
    for (int i = 0; i < n; ++i) { p.x[i] *= Ls / L; p.y[i] *= Ls / L; }
    double mv = 1.0;
    lbfgs_run(se, p, Ls, 0.0, false, iters, mv);
    std::vector<double> pres(n, 0.0), c(n), s(n);
    for (int i = 0; i < n; ++i) { c[i] = std::cos(p.a[i]); s[i] = std::sin(p.a[i]); }
    for (int i = 0; i < n; ++i) {
        double he = 0.5 * (std::abs(c[i]) + std::abs(s[i]));
        double w = std::max({0.0, he - p.x[i], p.x[i] + he - Ls, he - p.y[i], p.y[i] + he - Ls});
        pres[i] += w;
        for (int j = i + 1; j < n; ++j) {
            double dx = p.x[j] - p.x[i], dy = p.y[j] - p.y[i];
            if (std::abs(dx) > 1.5 || std::abs(dy) > 1.5) continue;
            double g = sat_gap(p.x[i], p.y[i], c[i], s[i], p.x[j], p.y[j], c[j], s[j]);
            if (g < 0.0) { pres[i] -= g; pres[j] -= g; }
        }
    }
    return pres;
}

// Deep pit flip scan (after the method described in the public forum): for square tgt,
// against its fixed neighbours (centre distance < 2.6) and the walls, scan the angle
// over a full quarter turn in 1-degree steps and, for each angle, a 9 x 9 grid of
// position offsets within +-0.18; the clearance profile c(theta) is the best
// separation over the offsets. Local maxima more than 8 degrees away from the current
// angle with c > -0.06 are the candidate pits on the far side of the 0-degree kink
// that gradient methods cannot cross.
struct FlipPeak { double clear, a, dx, dy; };

static std::vector<FlipPeak> flip_peaks(const State& st, double L, int tgt) {
    const int NA = 90, NG = 9;
    const double OFF = 0.18;
    std::vector<int> nb;
    for (int j = 0; j < st.n; ++j) {
        if (j == tgt) continue;
        double dx = st.x[j] - st.x[tgt], dy = st.y[j] - st.y[tgt];
        if (dx * dx + dy * dy < 2.6 * 2.6) nb.push_back(j);
    }
    std::vector<double> cj(nb.size()), sj(nb.size());
    for (size_t k = 0; k < nb.size(); ++k) { cj[k] = std::cos(st.a[nb[k]]); sj[k] = std::sin(st.a[nb[k]]); }
    std::vector<FlipPeak> prof(NA);
    for (int ka = 0; ka < NA; ++ka) {
        const double th = HALF_PI * ka / NA;
        const double ci = std::cos(th), si = std::sin(th), he = 0.5 * TARGET_SIDE * (ci + si);
        FlipPeak best{-1e30, th, 0.0, 0.0};
        for (int gx = 0; gx < NG; ++gx) {
            const double ox = -OFF + 2.0 * OFF * gx / (NG - 1);
            const double px = st.x[tgt] + ox;
            for (int gy = 0; gy < NG; ++gy) {
                const double oy = -OFF + 2.0 * OFF * gy / (NG - 1);
                const double py = st.y[tgt] + oy;
                double cl = std::min({px - he, L - px - he, py - he, L - py - he});
                if (cl <= best.clear) continue;
                for (size_t k = 0; k < nb.size() && cl > best.clear; ++k) {
                    cl = std::min(cl, sat_gap(px, py, ci, si, st.x[nb[k]], st.y[nb[k]], cj[k], sj[k]));
                }
                if (cl > best.clear) best = {cl, th, ox, oy};
            }
        }
        prof[ka] = best;
    }
    const double a0 = fold_angle(st.a[tgt]);
    std::vector<FlipPeak> peaks;
    for (int ka = 0; ka < NA; ++ka) {
        const FlipPeak& p = prof[ka];
        if (p.clear < -0.06) continue;
        if (p.clear < prof[(ka + NA - 1) % NA].clear || p.clear < prof[(ka + 1) % NA].clear) continue;
        double d = std::abs(p.a - a0);
        d = std::min(d, HALF_PI - d);
        if (d < 8.0 * PI / 180.0) continue;
        peaks.push_back(p);
    }
    std::sort(peaks.begin(), peaks.end(), [](const FlipPeak& u, const FlipPeak& v) { return u.clear > v.clear; });
    if (peaks.size() > 3) peaks.resize(3);
    return peaks;
}

// Perturb-and-shrink (after Gensane & Ryckelynck, Discrete Comput. Geom. 2005).
// shrink_phase: from a feasible state, repeatedly shrink the box a little and
// re-settle at fixed side; a jammed step is retried after random perturbations of
// every square (fixed amplitudes 0.015 / 0.04 / 0.09, so the moves stay large enough
// to change the contact graph even when the step is tiny), and the step is halved
// only when all retries fail.
static void shrink_phase(SpatialEval& se, State& cur, double& L, int iters, double step0, std::mt19937_64& rng,
                         std::chrono::steady_clock::time_point t0, double budget) {
    const double L_floor = std::sqrt(static_cast<double>(cur.n)) + 1e-6;
    const double sigs[3] = {0.015, 0.04, 0.09};
    std::normal_distribution<double> nrm(0.0, 1.0);
    double step = step0;
    const double step_max = std::max(step0, 0.004);
    State trial;
    while (step >= 1e-6) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > budget) break;
        double Lt = L - step;
        if (Lt <= L_floor) { step *= 0.5; continue; }
        bool ok = false;
        double mv = 1.0;
        for (int att = 0; att < 4 && !ok; ++att) {
            trial = cur;
            const double sc = Lt / L;
            const double sig = (att == 0) ? 0.0 : sigs[att - 1];
            for (int i = 0; i < trial.n; ++i) {
                trial.x[i] *= sc;
                trial.y[i] *= sc;
                if (sig > 0.0) {
                    trial.x[i] += sig * nrm(rng);
                    trial.y[i] += sig * nrm(rng);
                    trial.a[i] += 0.6 * sig * nrm(rng);
                }
            }
            lbfgs_run(se, trial, Lt, 0.0, false, iters, mv);
            ok = (mv <= 1e-11);
        }
        if (ok) {
            double rL = normalize_and_measure(trial);
            cur = trial;
            L = std::min(Lt, rL);
            step = std::min(step * 1.5, step_max);
        } else {
            step *= 0.5;
        }
    }
}

// Full relaxation of a constructed seed (e.g. a 45-degree corner-to-corner band):
// a first shrink phase on half of the budget, then basin hopping until the budget
// ends: blow the best state up by 0.3..2 %, shake every square (or a disc), resolve
// overlaps at the larger side and run a new shrink phase; keep the smallest side.
// Returns that side (1e30 when the seed cannot be made feasible); st holds the state.
static double perturb_shrink(SpatialEval& se, State& st, int iters, double L_goal, std::mt19937_64& rng,
                             std::chrono::steady_clock::time_point t0, double budget) {
    State cur = st;
    double L = normalize_and_measure(cur);
    if (!make_feasible(se, cur, L, iters)) { st = cur; return 1e30; }
    const double first_end = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                             + 0.5 * (budget - std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    shrink_phase(se, cur, L, iters, std::clamp((L - L_goal) / 25.0, 5e-4, 0.02), rng, t0, first_end);
    State best = cur;
    double L_best_ps = L;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> nrm(0.0, 1.0);
    const double eps_set[3] = {0.003, 0.008, 0.02};
    int hops = 0, better = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget) {
        ++hops;
        State w = best;
        const double eps = eps_set[rng() % 3];
        const double sig = 0.03 + 0.12 * u01(rng);
        double Lw = L_best_ps * (1.0 + eps);
        const bool local = (rng() % 2) == 0;
        const double cx = Lw * u01(rng), cy = Lw * u01(rng), r2 = std::pow(3.0 + 6.0 * u01(rng), 2);
        for (int i = 0; i < w.n; ++i) {
            w.x[i] *= 1.0 + eps;
            w.y[i] *= 1.0 + eps;
            if (local && (w.x[i] - cx) * (w.x[i] - cx) + (w.y[i] - cy) * (w.y[i] - cy) > r2) continue;
            w.x[i] += sig * nrm(rng);
            w.y[i] += sig * nrm(rng);
            w.a[i] += 0.6 * sig * nrm(rng);
        }
        double mv = 1.0;
        lbfgs_run(se, w, Lw, 0.0, false, iters * 2, mv);
        if (mv > 1e-11) continue;
        Lw = std::min(Lw, normalize_and_measure(w));
        shrink_phase(se, w, Lw, iters, eps * L_best_ps / 6.0, rng, t0, budget);
        if (Lw < L_best_ps - 1e-9) { best = w; L_best_ps = Lw; ++better; }
    }
    std::cout << "[perturb_shrink] hops=" << hops << " improving=" << better << "\n" << std::flush;
    st = best;
    return L_best_ps;
}

// Local relaxation: only the squares within `radius` of (cx, cy) move; the sub-problem
// holds them plus every square within radius + 1.6 (fixed obstacles), so the cost does
// not grow with n. Writes the moved squares back; returns the sub-problem residual
// (the caller re-checks the whole packing when it matters).
static double relax_local(SpatialEval& se, State& st, double L, double cx, double cy, double radius, int iters) {
    const double r_free = radius * radius, r_obs = (radius + 1.6) * (radius + 1.6);
    std::vector<int> ids;
    std::vector<char> fr;
    for (int i = 0; i < st.n; ++i) {
        double dx = st.x[i] - cx, dy = st.y[i] - cy, d2 = dx * dx + dy * dy;
        if (d2 <= r_obs) { ids.push_back(i); fr.push_back(d2 <= r_free ? 0 : 1); }
    }
    if (ids.empty()) return 0.0;
    State sub;
    sub.n = static_cast<int>(ids.size());
    sub.x.resize(sub.n); sub.y.resize(sub.n); sub.a.resize(sub.n);
    for (int k = 0; k < sub.n; ++k) { sub.x[k] = st.x[ids[k]]; sub.y[k] = st.y[ids[k]]; sub.a[k] = st.a[ids[k]]; }
    std::vector<char> saved;
    saved.swap(g_frozen);
    g_frozen = fr;
    double mv = 1.0;
    lbfgs_run(se, sub, L, 0.0, false, iters, mv);
    g_frozen.swap(saved);
    for (int k = 0; k < sub.n; ++k) {
        if (fr[k]) continue;
        st.x[ids[k]] = sub.x[k]; st.y[ids[k]] = sub.y[k]; st.a[ids[k]] = sub.a[k];
    }
    return mv;
}

// Overlap energy of the whole packing at side L (sum of squared penetrations).
static double overlap_energy(SpatialEval& se, const State& st, double L, double& mv) {
    std::vector<double> d1, d2, d3;
    double gL = 0.0;
    return se.eval(st, L, 0.0, d1, d2, d3, gL, mv, false);
}

// Soft-box island GA (after a competitor's CPU port of a public GA, research notes
// "methods"): a population of 12 states lives in a box slightly BELOW the record side,
// where no state is feasible yet; each step mutates a tournament winner with one of
// seven moves (row / ang / jig / twist / cluster / arm / blk, weighted as measured
// there), relaxes the moved region locally and replaces the worst member when the
// overlap energy drops. A member reaching zero overlap is a packing below the record;
// the box then shrinks again. Searching the infeasible side keeps near-misses alive
// instead of discarding them. Meant for fresh, not fully jammed structures.
static bool island_ga(SpatialEval& se, const State& start, double L_rec, State& best_out, double& L_out,
                      int iters, std::mt19937_64& rng, std::chrono::steady_clock::time_point t0, double budget) {
    const int P = 12, n = start.n;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> nrm(0.0, 1.0);
    double Lt = L_rec * (1.0 - 3e-5);                  // just below the record; tightened on success
    std::vector<State> pop(P);
    std::vector<double> E(P);
    State base = start;
    double L0 = normalize_and_measure(base);
    auto settle = [&](State& s, double L) {
        double mv = 1.0;
        lbfgs_run(se, s, L, 0.0, false, iters, mv);
        return overlap_energy(se, s, L, mv);
    };
    for (int p = 0; p < P; ++p) {
        pop[p] = base;
        const double sc = Lt / L0, sig = (p == 0) ? 0.0 : 0.004 * p;
        for (int i = 0; i < n; ++i) {
            pop[p].x[i] = pop[p].x[i] * sc + sig * nrm(rng);
            pop[p].y[i] = pop[p].y[i] * sc + sig * nrm(rng);
            pop[p].a[i] += 0.5 * sig * nrm(rng);
        }
        E[p] = settle(pop[p], Lt);
    }
    const double wts[7] = {4.56, 3.98, 5.15, 2.33, 1.65, 2.0, 1.0};   // row ang jig twist cluster arm blk
    const double wsum = 4.56 + 3.98 + 5.15 + 2.33 + 1.65 + 2.0 + 1.0;
    bool found = false;
    long steps = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget) {
        ++steps;
        int a = static_cast<int>(rng() % P), b = static_cast<int>(rng() % P);
        State c = pop[E[a] <= E[b] ? a : b];
        int sq = static_cast<int>(rng() % n);
        double cx = c.x[sq], cy = c.y[sq], rad = 2.5;
        double pick = u01(rng) * wsum;
        int mv_kind = 0;
        while (mv_kind < 6 && pick > wts[mv_kind]) { pick -= wts[mv_kind]; ++mv_kind; }
        switch (mv_kind) {
        case 0: {                                   // row: slide a line of squares along itself
            bool horiz = (rng() % 2) == 0;
            double d = 0.06 * nrm(rng);
            for (int i = 0; i < n; ++i) {
                if (horiz && std::abs(c.y[i] - cy) < 0.45 && std::abs(c.x[i] - cx) < 6.0) c.x[i] += d;
                if (!horiz && std::abs(c.x[i] - cx) < 0.45 && std::abs(c.y[i] - cy) < 6.0) c.y[i] += d;
            }
            rad = 6.5;
            break;
        }
        case 1:                                     // ang
            c.a[sq] += (5.0 * PI / 180.0) * (2.0 * u01(rng) - 1.0);
            break;
        case 2:                                     // jig
            c.x[sq] += 0.04 * nrm(rng);
            c.y[sq] += 0.04 * nrm(rng);
            break;
        case 3: {                                   // twist: rotation decaying with distance
            double R = 1.5 + 2.5 * u01(rng), ang = (3.0 * PI / 180.0) * (2.0 * u01(rng) - 1.0);
            for (int i = 0; i < n; ++i) {
                double dx = c.x[i] - cx, dy = c.y[i] - cy, d = std::sqrt(dx * dx + dy * dy);
                if (d >= R) continue;
                double t = (1.0 - d / R) * ang, ct = std::cos(t), st_ = std::sin(t);
                c.x[i] = cx + ct * dx - st_ * dy;
                c.y[i] = cy + st_ * dx + ct * dy;
                c.a[i] += t;
            }
            rad = R + 0.5;
            break;
        }
        case 4: {                                   // cluster jitter
            double R = 1.0 + 1.5 * u01(rng);
            for (int i = 0; i < n; ++i) {
                double dx = c.x[i] - cx, dy = c.y[i] - cy;
                if (dx * dx + dy * dy > R * R) continue;
                c.x[i] += 0.03 * nrm(rng); c.y[i] += 0.03 * nrm(rng); c.a[i] += 0.02 * nrm(rng);
            }
            rad = R + 0.5;
            break;
        }
        case 5: {                                   // arm: take the tilt of a neighbour (or go upright)
            int nb = -1;
            double best_d = 1e30;
            for (int i = 0; i < n; ++i) {
                if (i == sq) continue;
                double dx = c.x[i] - cx, dy = c.y[i] - cy, d2 = dx * dx + dy * dy;
                double da = std::abs(fold_angle(c.a[i]) - fold_angle(c.a[sq]));
                if (d2 < 2.6 && da > 0.02 && d2 < best_d) { best_d = d2; nb = i; }
            }
            c.a[sq] = (nb >= 0) ? c.a[nb] : 0.0;
            break;
        }
        default: {                                  // blk: rigid turn of a same-tilt block
            double a0 = fold_angle(c.a[sq]);
            std::vector<int> blk{sq};
            std::vector<char> in(n, 0);
            in[sq] = 1;
            int want = 4 + static_cast<int>(rng() % 37);
            for (size_t q = 0; q < blk.size() && static_cast<int>(blk.size()) < want; ++q) {
                for (int i = 0; i < n && static_cast<int>(blk.size()) < want; ++i) {
                    if (in[i]) continue;
                    double dx = c.x[i] - c.x[blk[q]], dy = c.y[i] - c.y[blk[q]];
                    if (dx * dx + dy * dy < 1.7 && std::abs(fold_angle(c.a[i]) - a0) < 0.01) { in[i] = 1; blk.push_back(i); }
                }
            }
            double mx = 0.0, my = 0.0;
            for (int i : blk) { mx += c.x[i]; my += c.y[i]; }
            mx /= blk.size(); my /= blk.size();
            double t = (0.5 + 2.5 * u01(rng)) * PI / 180.0 * ((rng() % 2) ? 1.0 : -1.0);
            double ct = std::cos(t), st_ = std::sin(t), rmax = 0.0;
            for (int i : blk) {
                double dx = c.x[i] - mx, dy = c.y[i] - my;
                c.x[i] = mx + ct * dx - st_ * dy;
                c.y[i] = my + st_ * dx + ct * dy;
                c.a[i] += t;
                rmax = std::max(rmax, std::sqrt(dx * dx + dy * dy));
            }
            cx = mx; cy = my; rad = rmax + 1.5;
            break;
        }
        }
        relax_local(se, c, Lt, cx, cy, rad, iters);
        double mvc = 1.0;
        double Ec = overlap_energy(se, c, Lt, mvc);
        if (mvc <= 1e-11) {
            double mv2 = 1.0;
            lbfgs_run(se, c, Lt, 0.0, false, iters, mv2);
            double rL = normalize_and_measure(c);
            if (mv2 <= 1e-11 && rL < L_out - 1e-9 && se.is_strictly_valid(c, rL)) {
                best_out = c; L_out = rL; found = true;
                std::cout << "[island n=" << n << " step=" << steps << "] feasible L=" << std::fixed
                          << std::setprecision(9) << rL << "\n" << std::flush;
                const double Ln = Lt * (1.0 - 5e-5);     // tighten the box and go on
                for (int p = 0; p < P; ++p) {
                    for (int i = 0; i < n; ++i) { pop[p].x[i] *= Ln / Lt; pop[p].y[i] *= Ln / Lt; }
                    E[p] = settle(pop[p], Ln);
                }
                Lt = Ln;
                continue;
            }
        }
        int worst = static_cast<int>(std::max_element(E.begin(), E.end()) - E.begin());
        if (Ec < E[worst] - 1e-16) { pop[worst] = c; E[worst] = Ec; }
    }
    std::cout << "[island n=" << n << "] steps=" << steps << " best_E=" << std::scientific << std::setprecision(3)
              << *std::min_element(E.begin(), E.end()) << " box=" << std::fixed << std::setprecision(9) << Lt
              << "\n" << std::flush;
    return found;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <mode> <n> <L_bar> <init_file> <out_file> [seed] [time_sec]\n";
        return 1;
    }
    std::string mode = argv[1];
    int n = std::atoi(argv[2]);
    double L_bar = std::atof(argv[3]);
    std::string init_file = argv[4];
    std::string out_file = argv[5];
    uint64_t seed = (argc > 6) ? std::stoull(argv[6]) : 12345ULL;
    double time_budget = (argc > 7) ? std::atof(argv[7]) : 15.0;

    std::mt19937_64 rng(seed);
    auto t0 = std::chrono::steady_clock::now();
    SpatialEval se;

    State best_st;
    double L_best = L_bar;
    bool improved = false;
    int base_iters = (n <= 150) ? 140 : ((n <= 500) ? 100 : 75);

    if (mode == "shrink" || mode == "quench" || mode == "lkick" || mode == "lns_zone" || mode == "pit_flip") {
        State st;
        if (!load_state(init_file, st) || st.n != n) {
            std::cerr << "Failed to load init_file " << init_file << "\n";
            return 1;
        }
        double L0 = normalize_and_measure(st);
        L_best = std::min(L_bar, L0);
        best_st = st;

        // First: direct hard-box squeeze + scaled homotopy!
        {
            State cand = best_st;
            if (hard_box_squeeze(se, cand, L_best, best_st, 0.0005, base_iters * 2, t0, time_budget * 0.4)) {
                improved = true;
                std::cout << "[shrink n=" << n << "] NEW L=" << std::fixed << std::setprecision(9)
                          << L_best << "\n" << std::flush;
            }
        }
        if (mode == "quench") {
            // Fast sweep: the hard-box squeeze above is the whole job.
        } else if (mode == "shrink") {
            State cand = best_st;
            if (continuous_shrink(se, cand, L_best, best_st, base_iters * 2, 0.02)) {
                improved = true;
                std::cout << "[shrink2 n=" << n << "] NEW L=" << std::fixed << std::setprecision(9)
                          << L_best << "\n" << std::flush;
            }
        } else {
            int trial = 0;
            const double drops[4] = {0.0004, 0.0015, 0.004, 0.012};
            while (true) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (elapsed > time_budget) break;
                ++trial;

                State cand = best_st;
                if (mode == "lns_zone") {
                    apply_lns_zone(cand, L_best, rng);
                } else if (mode == "pit_flip") {
                    std::uniform_real_distribution<double> u01(0.0, 1.0);
                    std::vector<int> tilted;
                    for (int i = 0; i < n; ++i) {
                        if (cand.a[i] > 0.02 && cand.a[i] < HALF_PI - 0.02) tilted.push_back(i);
                    }
                    if (!tilted.empty()) {
                        int pick = tilted[rng() % tilted.size()];
                        double cx = cand.x[pick], cy = cand.y[pick];
                        double rad = 2.0 + 3.5 * u01(rng);
                        double da = (u01(rng) - 0.5) * 0.30;
                        bool mirror = (u01(rng) < 0.45);
                        for (int idx : tilted) {
                            double d2 = (cand.x[idx] - cx)*(cand.x[idx] - cx) + (cand.y[idx] - cy)*(cand.y[idx] - cy);
                            if (d2 <= rad * rad) {
                                cand.a[idx] = mirror ? (HALF_PI - cand.a[idx]) : (cand.a[idx] + da);
                            }
                        }
                    } else {
                        apply_lkick(cand, L_best, rng, 0.06, 0.12);
                    }
                } else {
                    double sp = (trial % 3 == 0) ? 0.07 : ((trial % 3 == 1) ? 0.03 : 0.14);
                    double sa = (trial % 3 == 0) ? 0.10 : ((trial % 3 == 1) ? 0.04 : 0.25);
                    apply_lkick(cand, L_best, rng, sp, sa);
                }

                double drop = drops[trial % 4];
                if (hard_box_squeeze(se, cand, L_best, best_st, drop, base_iters * 2, t0, time_budget)) {
                    improved = true;
                    std::cout << "[" << mode << " n=" << n << " t=" << std::fixed << std::setprecision(1)
                              << elapsed << "s] NEW L=" << std::setprecision(9) << L_best << "\n" << std::flush;
                }
            }
        }
    } else if (mode == "repack") {
        // init_file: "n" then n lines "x y a m" (m = 1 movable, 0 frozen), box fixed at [0, L_bar].
        std::ifstream ifs(init_file);
        int nn = 0;
        if (!ifs.good() || !(ifs >> nn) || nn != n) { std::cerr << "Failed to load " << init_file << "\n"; return 1; }
        State base; base.n = n; base.x.resize(n); base.y.resize(n); base.a.resize(n);
        g_frozen.assign(n, 1);
        std::vector<int> mov;
        for (int i = 0; i < n; ++i) {
            int m = 0;
            if (!(ifs >> base.x[i] >> base.y[i] >> base.a[i] >> m)) { std::cerr << "bad line\n"; return 1; }
            if (m) { g_frozen[i] = 0; mov.push_back(i); }
        }
        double bx0 = 1e30, bx1 = -1e30, by0 = 1e30, by1 = -1e30, dom = 0.0;
        for (int i : mov) {
            bx0 = std::min(bx0, base.x[i]); bx1 = std::max(bx1, base.x[i]);
            by0 = std::min(by0, base.y[i]); by1 = std::max(by1, base.y[i]);
            double am = std::fmod(base.a[i], HALF_PI); if (am < 0) am += HALF_PI;
            if (am > 0.02 && am < HALF_PI - 0.02) dom = am;
        }
        bx0 = std::max(0.5, bx0 - 0.3); by0 = std::max(0.5, by0 - 0.3);
        bx1 = std::min(L_bar - 0.5, bx1 + 0.3); by1 = std::min(L_bar - 0.5, by1 + 0.3);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::normal_distribution<double> nrm(0.0, 1.0);
        int restarts = 0;
        double L_fix = L_bar;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > time_budget) break;
            State st = base;
            int strat = restarts % 4;
            double sig = (restarts / 4) % 3 == 0 ? 0.05 : ((restarts / 4) % 3 == 1 ? 0.15 : 0.35);
            for (int i : mov) {
                if (strat <= 1) {                       // jiggle around the given layout
                    st.x[i] = std::clamp(base.x[i] + sig * nrm(rng), bx0, bx1);
                    st.y[i] = std::clamp(base.y[i] + sig * nrm(rng), by0, by1);
                    st.a[i] = base.a[i] + (strat == 0 ? 0.0 : 0.3 * sig * nrm(rng));
                } else {                                // fresh random layout in the window
                    st.x[i] = bx0 + (bx1 - bx0) * u01(rng);
                    st.y[i] = by0 + (by1 - by0) * u01(rng);
                    double pick = u01(rng);
                    st.a[i] = (pick < 0.4) ? 0.0 : ((pick < 0.8 || strat == 2) ? dom : HALF_PI * u01(rng));
                }
            }
            double mv = 1.0;
            lbfgs_run(se, st, L_fix, 0.0, false, base_iters * 4, mv);
            ++restarts;
            if (mv <= 1e-11 && se.is_strictly_valid(st, L_fix)) {
                best_st = st;
                L_best = L_fix;
                improved = true;
                break;
            }
        }
        std::cout << "[repack n=" << n << "] restarts=" << restarts << (improved ? " SUCCESS" : " fail") << "\n" << std::flush;
    } else if (mode == "expand_jitter") {
        // Escape a jammed contact graph: blow the box up by (1 + eps), jitter every square,
        // then bring the box back in a few stages while removing overlaps, so squares can
        // slide past each other and settle into a different contact graph; finish with the
        // hard-box squeeze. A new basin found at the same side is kept as the current state
        // now and then (plateau walk) to diversify later trials.
        State cur;
        if (!load_state(init_file, cur) || cur.n != n) {
            std::cerr << "Failed to load init_file " << init_file << "\n";
            return 1;
        }
        double L_cur = normalize_and_measure(cur);
        {   // make the start feasible for TARGET_SIDE squares (certified with a smaller side)
            double mv0 = 1.0; State probe = cur;
            lbfgs_run(se, probe, L_cur, 0.0, false, base_iters * 3, mv0);
            for (double e = 2e-7; mv0 > 1e-11 && e < 2e-3; e *= 4.0) {
                probe = cur;
                for (int i = 0; i < n; ++i) { probe.x[i] *= 1.0 + e; probe.y[i] *= 1.0 + e; }
                double Le = L_cur * (1.0 + e);
                lbfgs_run(se, probe, Le, 0.0, false, base_iters * 3, mv0);
                if (mv0 <= 1e-11) L_cur = Le;
            }
            if (mv0 <= 1e-11) cur = probe;
        }
        L_best = std::min(L_bar, L_cur);
        best_st = cur;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::normal_distribution<double> nrm(0.0, 1.0);
        const double eps_set[5] = {0.002, 0.006, 0.012, 0.025, 0.05};
        const double drops[3] = {0.0003, 0.001, 0.003};
        int trials = 0, same_basins = 0;
        double min_resid = 1e30;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > time_budget) break;
            ++trials;
            State cand = cur;
            double eps = eps_set[rng() % 5];
            double sig = 0.03 + 0.25 * u01(rng) * (eps / 0.05 + 0.2);
            double sig_a = 0.02 + 0.3 * u01(rng);
            double Lbig = L_cur * (1.0 + eps);
            // local or global jitter: half of the trials jitter a disc only
            bool local = (rng() % 2) == 0;
            double cx = Lbig * u01(rng), cy = Lbig * u01(rng), r2 = std::pow(2.5 + 6.0 * u01(rng), 2);
            for (int i = 0; i < n; ++i) {
                cand.x[i] *= 1.0 + eps; cand.y[i] *= 1.0 + eps;
                if (local && (cand.x[i] - cx) * (cand.x[i] - cx) + (cand.y[i] - cy) * (cand.y[i] - cy) > r2) continue;
                cand.x[i] += sig * nrm(rng);
                cand.y[i] += sig * nrm(rng);
                cand.a[i] += sig_a * nrm(rng);
            }
            // recompress in stages back to the current side
            const int stages = 6;
            double mv = 1.0;
            double Lprev = Lbig;
            for (int s = 1; s <= stages; ++s) {
                double Ls = Lbig + (L_cur - Lbig) * static_cast<double>(s) / stages;
                double sc = Ls / Lprev;
                for (int i = 0; i < n; ++i) { cand.x[i] *= sc; cand.y[i] *= sc; }
                lbfgs_run(se, cand, Ls, 0.0, false, base_iters * (s == stages ? 6 : 2), mv);
                Lprev = Ls;
            }
            if (mv < min_resid) min_resid = mv;
            if (mv > 1e-11) {
                // Finish like an exact polish would: the residual overlap mv says how far the
                // new basin is from feasibility; grow the box by just that much and re-settle.
                if (mv > 0.02) continue;
                double L_try = L_cur * (1.0 + 1.05 * mv + 3e-9);
                double sc = L_try / L_cur;
                for (int i = 0; i < n; ++i) { cand.x[i] *= sc; cand.y[i] *= sc; }
                lbfgs_run(se, cand, L_try, 0.0, false, base_iters * 4, mv);
                if (mv > 1e-11) continue;
                double Lf = normalize_and_measure(cand);
                if (Lf >= L_best - 1e-9) {
                    // Metropolis basin hop: sometimes continue from a slightly worse basin
                    // (the best state is never degraded, only the walker moves).
                    double T = 3e-4 * L_cur / 30.0;
                    if (u01(rng) < std::exp(-(Lf - L_cur) / T)) {
                        cur = cand; L_cur = Lf; ++same_basins;
                    }
                    continue;
                }
            }
            double Lc = normalize_and_measure(cand);
            if (Lc < L_best - 1e-9 && se.is_strictly_valid(cand, Lc)) {
                best_st = cand; L_best = Lc; cur = cand; L_cur = Lc;
                std::cout << "[expand_jitter n=" << n << " t=" << std::fixed << std::setprecision(1) << elapsed
                          << "s eps=" << eps << "] NEW L=" << std::setprecision(9) << L_best << "\n" << std::flush;
            }
            State sq_from = cand;
            if (hard_box_squeeze(se, sq_from, L_best, best_st, drops[trials % 3], base_iters * 2, t0, time_budget)) {
                cur = best_st; L_cur = L_best;
                std::cout << "[expand_jitter n=" << n << " t=" << std::fixed << std::setprecision(1) << elapsed
                          << "s eps=" << eps << "] squeezed L=" << std::setprecision(9) << L_best << "\n" << std::flush;
            } else if (u01(rng) < 0.25) {
                cur = cand;                              // plateau walk: new basin, same side
                ++same_basins;
            }
        }
        std::cout << "[expand_jitter n=" << n << "] trials=" << trials << " plateau_moves=" << same_basins
                  << " min_resid=" << std::scientific << std::setprecision(2) << min_resid
                  << " best L=" << std::fixed << std::setprecision(9) << L_best << " target=" << L_bar << "\n" << std::flush;
        improved = (L_best < L_bar - 1e-9) && se.is_strictly_valid(best_st, L_best);
    } else if (mode == "homotopy_kick") {
        // New basin search: gradual compression of a loose start (generator layout, or a
        // n+1 solution minus one square), then kick/LNS + hard-box squeeze from the jammed
        // state reached. Output only if the final side beats L_bar.
        State st;
        if (!load_state(init_file, st) || st.n != n) {
            std::cerr << "Failed to load init_file " << init_file << "\n";
            return 1;
        }
        double L_h = homotopy_compress(se, st, base_iters * 3, 0.004, t0, time_budget * 0.45);
        State cur_best = st;
        double L_cur = normalize_and_measure(cur_best);
        L_cur = std::min(L_cur, L_h);
        int trial = 0;
        const double drops[4] = {0.0003, 0.001, 0.003, 0.008};
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > time_budget) break;
            ++trial;
            State cand = cur_best;
            int kind = trial % 3;
            if (kind == 0) apply_lns_zone(cand, L_cur, rng);
            else if (kind == 1) apply_lkick(cand, L_cur, rng, 0.05, 0.08);
            else apply_lkick(cand, L_cur, rng, 0.12, 0.20);
            hard_box_squeeze(se, cand, L_cur, cur_best, drops[trial % 4], base_iters * 2, t0, time_budget);
        }
        std::cout << "[homotopy_kick n=" << n << "] homotopy L=" << std::fixed << std::setprecision(9) << L_h
                  << " final L=" << L_cur << " target=" << L_bar << " trials=" << trial << "\n" << std::flush;
        double rL = normalize_and_measure(cur_best);
        if (rL < L_bar - 1e-9 && se.is_strictly_valid(cur_best, rL)) {
            best_st = cur_best;
            L_best = rL;
            improved = true;
        }
    } else if (mode == "homotopy") {
        // init_file holds n squares (typically a n+1 solution with one square removed).
        State st;
        if (!load_state(init_file, st) || st.n != n) {
            std::cerr << "Failed to load init_file " << init_file << "\n";
            return 1;
        }
        double L_reached = homotopy_compress(se, st, base_iters * 3, 0.002, t0, time_budget);
        std::cout << "[homotopy n=" << n << "] reached L=" << std::fixed << std::setprecision(9)
                  << L_reached << " (target " << L_bar << ")\n" << std::flush;
        double rL = normalize_and_measure(st);
        if (rL < L_bar - 1e-9 && se.is_strictly_valid(st, rL)) {
            best_st = st;
            L_best = rL;
            improved = true;
        }
    } else if (mode == "drop_squeeze") {
        State big;
        if (!load_state(init_file, big) || big.n != n + 1) return 1;
        double L_big = normalize_and_measure(big);
        std::vector<int> cands;
        for (int i = 0; i < big.n; ++i) {
            double h = 0.5 * (std::cos(big.a[i]) + std::sin(big.a[i]));
            bool wall = (big.x[i] - h < 0.08 || big.x[i] + h > L_big - 0.08 ||
                         big.y[i] - h < 0.08 || big.y[i] + h > L_big - 0.08);
            bool tilted = (big.a[i] > 1e-3 && big.a[i] < HALF_PI - 1e-3);
            if (wall || tilted) cands.push_back(i);
        }
        std::shuffle(cands.begin(), cands.end(), rng);
        if (cands.size() > 24) cands.resize(24);

        for (int drop_idx : cands) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > time_budget) break;

            State sub;
            sub.n = n;
            sub.x.reserve(n); sub.y.reserve(n); sub.a.reserve(n);
            for (int i = 0; i < big.n; ++i) {
                if (i == drop_idx) continue;
                sub.x.push_back(big.x[i]);
                sub.y.push_back(big.y[i]);
                sub.a.push_back(big.a[i]);
            }
            if (hard_box_squeeze(se, sub, L_best, best_st, 0.001, base_iters * 2, t0, time_budget)) {
                improved = true;
                std::cout << "[drop_squeeze n=" << n << " drop=" << drop_idx << "] NEW L="
                          << std::fixed << std::setprecision(9) << L_best << "\n" << std::flush;
            }
        }
    } else if (mode == "insert_relax") {
        State small;
        if (!load_state(init_file, small) || small.n != n - 1) return 1;
        double L_small = normalize_and_measure(small);
        if (L_small >= L_best - 1e-5) return 0;

        double dom_ang = PI * 0.25;
        for (int i = 0; i < small.n; ++i) {
            if (small.a[i] > 0.05 && small.a[i] < HALF_PI - 0.05) {
                dom_ang = small.a[i];
                break;
            }
        }
        struct VoidPt { double dist2, x, y; };
        std::vector<VoidPt> voids;
        int G = std::min(40, std::max(14, static_cast<int>(L_small * 2.0)));
        for (int gx_i = 0; gx_i < G; ++gx_i) {
            double px = 0.5 + (L_small - 1.0) * (gx_i + 0.5) / G;
            for (int gy_i = 0; gy_i < G; ++gy_i) {
                double py = 0.5 + (L_small - 1.0) * (gy_i + 0.5) / G;
                double md2 = 1e30;
                for (int i = 0; i < small.n; ++i) {
                    double dx = small.x[i] - px, dy = small.y[i] - py;
                    double d2 = dx * dx + dy * dy;
                    if (d2 < md2) md2 = d2;
                }
                voids.push_back({md2, px, py});
            }
        }
        std::sort(voids.begin(), voids.end(), [](const VoidPt& a, const VoidPt& b) { return a.dist2 > b.dist2; });
        if (voids.size() > 10) voids.resize(10);

        double angles[3] = {0.0, dom_ang, PI * 0.25};
        for (const auto& vp : voids) {
            for (double ang : angles) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (elapsed > time_budget) break;
                State cand = small;
                cand.n = n;
                cand.x.push_back(vp.x);
                cand.y.push_back(vp.y);
                cand.a.push_back(ang);
                if (hard_box_squeeze(se, cand, L_best, best_st, 0.001, base_iters * 2, t0, time_budget)) {
                    improved = true;
                    std::cout << "[insert_relax n=" << n << "] NEW L="
                              << std::fixed << std::setprecision(9) << L_best << "\n" << std::flush;
                }
            }
        }
    } else if (mode == "deep_flip") {
        // Deep pit flip: pick a square that carries a large contact load (or sits on a
        // seam between orientation domains), rotate it straight into a clearance peak
        // of its angle profile (flip_peaks), re-settle its 30 nearest squares with the
        // rest frozen, polish to feasibility, then hard-box squeeze. Basins reached at
        // (nearly) the same side are walked with a Metropolis rule.
        State cur;
        if (!load_state(init_file, cur) || cur.n != n) {
            std::cerr << "Failed to load init_file " << init_file << "\n";
            return 1;
        }
        double L_cur = normalize_and_measure(cur);
        if (!make_feasible(se, cur, L_cur, base_iters * 3)) {
            std::cerr << "deep_flip: start not feasible\n";
            return 1;
        }
        L_best = std::min(L_bar, L_cur);
        best_st = cur;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const double drops[3] = {0.0002, 0.0008, 0.0025};
        std::vector<double> pres;
        std::vector<int> by_load;
        int pres_age = 1 << 20, trials = 0, flips = 0, local_ok = 0, walks = 0, no_peak = 0;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > time_budget) break;
            ++trials;
            if (L_cur > L_best * (1.0 + 2e-3)) { cur = best_st; L_cur = L_best; pres_age = 1 << 20; }
            if (pres_age >= 12) {
                pres = square_pressure(se, cur, L_cur, base_iters);
                by_load.resize(n);
                std::iota(by_load.begin(), by_load.end(), 0);
                std::sort(by_load.begin(), by_load.end(), [&](int u, int v) { return pres[u] > pres[v]; });
                pres_age = 0;
            }
            ++pres_age;
            int tgt;
            const double r = u01(rng);
            if (r < 0.55) {                                       // heavily loaded square
                int top = std::min(n, 40);
                tgt = by_load[static_cast<int>(top * u01(rng) * u01(rng))];
            } else if (r < 0.85) {                                // seam between orientations
                std::vector<int> seam;
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        if (j == i) continue;
                        double dx = cur.x[j] - cur.x[i], dy = cur.y[j] - cur.y[i];
                        if (dx * dx + dy * dy > 1.7 * 1.7) continue;
                        double d = std::abs(cur.a[i] - cur.a[j]);
                        d = std::min(d, HALF_PI - d);
                        if (d > 0.08) { seam.push_back(i); break; }
                    }
                }
                tgt = seam.empty() ? static_cast<int>(rng() % n) : seam[rng() % seam.size()];
            } else {
                tgt = static_cast<int>(rng() % n);
            }
            // a rattler (no load at all) can take any angle: flipping it changes nothing
            if (pres[tgt] <= 1e-12) tgt = by_load[static_cast<int>(std::min(n, 40) * u01(rng))];
            std::vector<FlipPeak> peaks = flip_peaks(cur, L_cur, tgt);
            if (peaks.empty()) { ++no_peak; continue; }
            for (const FlipPeak& pk : peaks) {
                elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (elapsed > time_budget) break;
                ++flips;
                State cand = cur;
                cand.x[tgt] += pk.dx;
                cand.y[tgt] += pk.dy;
                cand.a[tgt] = pk.a;
                // re-settle the ~20-45 nearest squares (target included) in a local
                // sub-problem, then check the whole packing
                const double rad = std::sqrt((20.0 + static_cast<double>(rng() % 26)) / PI) + 0.4;
                relax_local(se, cand, L_cur, cand.x[tgt], cand.y[tgt], rad, base_iters * 4);
                double mv = 1.0;
                overlap_energy(se, cand, L_cur, mv);
                if (mv > 1e-11) lbfgs_run(se, cand, L_cur, 0.0, false, base_iters * 3, mv);
                if (mv > 1e-11) {
                    if (mv > 0.03) continue;
                    double L_try = L_cur * (1.0 + 1.05 * mv + 3e-9);
                    double sc = L_try / L_cur;
                    for (int i = 0; i < n; ++i) { cand.x[i] *= sc; cand.y[i] *= sc; }
                    lbfgs_run(se, cand, L_try, 0.0, false, base_iters * 4, mv);
                    if (mv > 1e-11) continue;
                } else {
                    ++local_ok;
                }
                double Lf = normalize_and_measure(cand);
                if (Lf < L_best - 1e-9 && se.is_strictly_valid(cand, Lf)) {
                    best_st = cand; L_best = Lf;
                    std::cout << "[deep_flip n=" << n << " t=" << std::fixed << std::setprecision(1) << elapsed
                              << "s] NEW L=" << std::setprecision(9) << L_best << "\n" << std::flush;
                }
                State sq = cand;
                if (hard_box_squeeze(se, sq, L_best, best_st, drops[flips % 3], base_iters * 2, t0, time_budget)) {
                    cur = best_st; L_cur = L_best; pres_age = 1 << 20;
                    std::cout << "[deep_flip n=" << n << " t=" << std::fixed << std::setprecision(1) << elapsed
                              << "s sq=" << tgt << "] squeezed L=" << std::setprecision(9) << L_best << "\n" << std::flush;
                    break;
                }
                const double T = 2e-4 * L_cur / 30.0;
                if (Lf <= L_cur + 1e-12 || u01(rng) < std::exp(-(Lf - L_cur) / T)) {
                    cur = cand; L_cur = Lf; ++walks; pres_age = 1 << 20;
                    break;
                }
            }
        }
        std::cout << "[deep_flip n=" << n << "] trials=" << trials << " flips=" << flips << " local_ok=" << local_ok
                  << " walks=" << walks << " no_peak=" << no_peak << " best L=" << std::fixed << std::setprecision(9)
                  << L_best << " target=" << L_bar << "\n" << std::flush;
        improved = (L_best < L_bar - 1e-9) && se.is_strictly_valid(best_st, L_best);
    } else if (mode == "island") {
        // Soft-box island GA from the given state (a fresh structure close to the record).
        State st;
        if (!load_state(init_file, st) || st.n != n) {
            std::cerr << "Failed to load init_file " << init_file << "\n";
            return 1;
        }
        L_best = L_bar;
        improved = island_ga(se, st, L_bar, best_st, L_best, base_iters * 2, rng, t0, time_budget);
    } else if (mode == "repair") {
        // init_file: a foreign layout whose raw side L0 beats L_bar but which overlaps a
        // little (rejected by strict validation). Re-settle it at fixed sides between L0
        // and L_bar (tightest first); the first strictly valid one is then squeezed.
        State st;
        if (!load_state(init_file, st) || st.n != n) {
            std::cerr << "Failed to load init_file " << init_file << "\n";
            return 1;
        }
        const double L0 = normalize_and_measure(st);
        if (L0 >= L_bar - 1e-9) return 0;
        const double fr[6] = {0.0, 0.03, 0.12, 0.35, 0.7, 0.97};
        for (double f : fr) {
            double Lt = L0 + f * (L_bar - L0);
            if (f == 0.0) Lt = L0 * (1.0 + 3e-9);
            State c = st;
            const double sc = Lt / L0;
            for (int i = 0; i < n; ++i) { c.x[i] *= sc; c.y[i] *= sc; }
            double mv = 1.0;
            lbfgs_run(se, c, Lt, 0.0, false, base_iters * 6, mv);
            if (mv > 1e-11) continue;
            double rL = normalize_and_measure(c);
            if (rL < L_best - 1e-9 && se.is_strictly_valid(c, rL)) {
                best_st = c; L_best = rL; improved = true;
                std::cout << "[repair n=" << n << "] feasible at f=" << f << " L=" << std::fixed
                          << std::setprecision(9) << L_best << "\n" << std::flush;
                break;
            }
        }
        const double drops[3] = {0.0001, 0.0004, 0.0015};
        int k = 0;
        while (improved) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > time_budget || k >= 9) break;
            State cand = best_st;
            hard_box_squeeze(se, cand, L_best, best_st, drops[k % 3], base_iters * 2, t0, time_budget);
            ++k;
        }
        std::cout << "[repair n=" << n << "] L0=" << std::fixed << std::setprecision(9) << L0 << " target=" << L_bar
                  << " result=" << (improved ? L_best : 0.0) << "\n" << std::flush;
    } else if (mode == "perturb_shrink") {
        // init_file: a loose constructed seed (e.g. band_generator.py). Perturb-and-shrink
        // most of the budget, then kicks + hard-box squeeze from the jammed state reached.
        State st;
        if (!load_state(init_file, st) || st.n != n) {
            std::cerr << "Failed to load init_file " << init_file << "\n";
            return 1;
        }
        double L_ps = perturb_shrink(se, st, base_iters * 3, L_bar, rng, t0, time_budget * 0.7);
        State cur_best = st;
        double L_cur = std::min(L_ps, normalize_and_measure(cur_best));
        int trial = 0;
        const double drops[4] = {0.0003, 0.001, 0.003, 0.008};
        while (L_ps < 1e29) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > time_budget) break;
            ++trial;
            State cand = cur_best;
            int kind = trial % 3;
            if (kind == 0) apply_lns_zone(cand, L_cur, rng);
            else if (kind == 1) apply_lkick(cand, L_cur, rng, 0.05, 0.08);
            else apply_lkick(cand, L_cur, rng, 0.12, 0.20);
            hard_box_squeeze(se, cand, L_cur, cur_best, drops[trial % 4], base_iters * 2, t0, time_budget);
        }
        std::cout << "[perturb_shrink n=" << n << "] shrink L=" << std::fixed << std::setprecision(9) << L_ps
                  << " final L=" << L_cur << " target=" << L_bar << " kicks=" << trial << "\n" << std::flush;
        double rL = normalize_and_measure(cur_best);
        if (L_ps < 1e29 && rL < L_bar - 1e-9 && se.is_strictly_valid(cur_best, rL)) {
            best_st = cur_best;
            L_best = rL;
            improved = true;
        }
        // Always hand back the final jammed state (out_file.final) so the caller can keep
        // promising structures in a pool and continue them later, even when they do not
        // beat L_bar yet.
        if (L_ps < 1e29 && se.is_strictly_valid(cur_best, rL)) save_state(out_file + ".final", cur_best, rL);
    } else {
        std::cerr << "Unknown mode: " << mode
                  << " (expected shrink|quench|homotopy|homotopy_kick|repack|expand_jitter|deep_flip|perturb_shrink|island|repair|"
                     "lkick|lns_zone|pit_flip|drop_squeeze|insert_relax)\n";
        return 2;
    }

    if (improved && !save_state(out_file, best_st, L_best)) {
        std::cerr << "Failed to write " << out_file << "\n";
        return 3;
    }
    return 0;
}
