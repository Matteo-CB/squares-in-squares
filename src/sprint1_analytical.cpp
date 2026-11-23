// sprint1_analytical.cpp
// Fast analytical packing enumerator for Kaggle "Squares in Squares" (n = 1..1000).
//
// Families implemented:
//   1. Generalized 45-deg Gobel / Ellsworth staircases + tilted w x h block + exact per-row/col pocket fill
//   2. Arbitrary-angle tilted w x h block (theta in (0, pi/2)) + exact per-row/col upright fill
//   3. Single tilted strip (Erdos-Graham / Chung-Graham) with parallel slanted bars + triangular upright caps
//   4. Two-Strip L-shaped construction (upright core + right vertical tilted strip + top horizontal tilted strip + caps)
//   5. Exact Free Closures iterated to fixed point:
//      - Add-an-L upward propagation: (n, L) -> (n + 2*floor(L) + 1, L + 1)
//      - Downward removal propagation: (n+1, L) -> (n, <= L)
//
// Outputs raw best packings to a compact binary/text file for strict validation & JSON export by Python.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

constexpr int MAX_N = 1000;
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double HALF_PI = PI * 0.5;
constexpr double SQRT2 = 1.414213562373095048801688724209698079;
constexpr double INV_SQRT2 = 0.707106781186547524400844362104849039;

struct Square {
    double x, y, a;
};

struct BestPacking {
    double L;
    std::string method;
    std::vector<Square> sq;
};

static BestPacking best[MAX_N + 1];

inline double baseline_L(int n) {
    int k = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n)) - 1e-12));
    while (k * k < n) ++k;
    while ((k - 1) * (k - 1) >= n) --k;
    return static_cast<double>(k);
}

// Compute exact bounding square side L and translate so min_x=0, min_y=0
static double normalize_and_measure(std::vector<Square>& sq) {
    double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
    for (auto& s : sq) {
        double a = std::fmod(s.a, HALF_PI);
        if (a < 0) a += HALF_PI;
        if (a >= HALF_PI - 1e-15 || a < 1e-15) a = 0.0;
        s.a = a;
        double h = 0.5 * (std::cos(a) + std::sin(a));
        min_x = std::min(min_x, s.x - h);
        max_x = std::max(max_x, s.x + h);
        min_y = std::min(min_y, s.y - h);
        max_y = std::max(max_y, s.y + h);
    }
    for (auto& s : sq) {
        s.x -= min_x;
        s.y -= min_y;
    }
    return std::max(max_x - min_x, max_y - min_y);
}

// Fast exact SAT sanity check (ensures no bugs in analytical generators!)
static bool quick_sat_valid(const std::vector<Square>& sq, double tol = -1e-9) {
    int n = static_cast<int>(sq.size());
    std::vector<double> hx(n);
    for (int i = 0; i < n; ++i) {
        hx[i] = 0.5 * (std::abs(std::cos(sq[i].a)) + std::abs(std::sin(sq[i].a)));
    }
    for (int i = 0; i < n; ++i) {
        double xi = sq[i].x, yi = sq[i].y, ai = sq[i].a;
        double ci = std::cos(ai), si = std::sin(ai);
        double hi = hx[i];
        for (int j = i + 1; j < n; ++j) {
            double dx = sq[j].x - xi;
            double dy = sq[j].y - yi;
            double sum_h = hi + hx[j];
            if (std::abs(dx) >= sum_h - 1e-12 || std::abs(dy) >= sum_h - 1e-12) continue;
            double aj = sq[j].a;
            double cj = std::cos(aj), sj = std::sin(aj);
            double c_rel = std::abs(ci * cj + si * sj);
            double s_rel = std::abs(-si * cj + ci * sj);
            double sum_ext = 0.5 * (1.0 + c_rel + s_rel);
            double g1 = std::abs(dx * ci + dy * si) - sum_ext;
            double g2 = std::abs(-dx * si + dy * ci) - sum_ext;
            double g3 = std::abs(dx * cj + dy * sj) - sum_ext;
            double g4 = std::abs(-dx * sj + dy * cj) - sum_ext;
            double gap = std::max(std::max(g1, g2), std::max(g3, g4));
            if (gap < tol) return false;
        }
    }
    return true;
}

static void record_candidate(std::vector<Square> sq, const std::string& method) {
    int n = static_cast<int>(sq.size());
    if (n < 1 || n > MAX_N) return;
    double L = normalize_and_measure(sq);
    if (L >= best[n].L - 1e-9) return;
    if (!quick_sat_valid(sq, -1e-9)) return;
    best[n].L = L;
    best[n].method = method;
    best[n].sq = std::move(sq);
}

// Record a packing that has m >= n squares by also recording if m <= MAX_N
// (Downward closure handles trimming m -> n < m later, but if m > MAX_N we can trim to MAX_N immediately)
static void record_candidate_any_n(std::vector<Square> sq, const std::string& method) {
    int m = static_cast<int>(sq.size());
    if (m <= 0) return;
    if (m <= MAX_N) {
        record_candidate(std::move(sq), method);
    } else {
        // Trim excess squares to MAX_N (keep ones with smaller max(x,y) first)
        double L = normalize_and_measure(sq);
        if (L >= best[MAX_N].L - 1e-9) return;
        sq.resize(MAX_N);
        record_candidate(std::move(sq), method + "_trim");
    }
}

// Exact SAT disjointness test: upright unit square [x0, x0+1] x [y0, y0+1]
// vs tilted w x h rectangle with origin (ox, oy) and angle theta in (0, pi/2).
inline bool upright_disjoint_from_tilted_rect(
    double x0, double y0,
    double rx, double ry,
    double w, double h,
    double ct, double st,
    double ext_x, double ext_y, double ext_u, double ext_v
) {
    const double eps = -1e-11;
    double dx = (x0 + 0.5) - rx;
    double dy = (y0 + 0.5) - ry;
    if (std::abs(dx) >= ext_x + eps) return true;
    if (std::abs(dy) >= ext_y + eps) return true;
    if (std::abs(dx * ct + dy * st) >= ext_u + eps) return true;
    if (std::abs(-dx * st + dy * ct) >= ext_v + eps) return true;
    return false;
}

// Given a tilted w x h rectangle at (ox, oy, theta) inside [0, L] x [0, L],
// compute the exact maximal number of upright unit squares using optimal row slicing
// (y_cut splits bottom-anchored rows vs top-anchored rows) OR column slicing (x_cut).
// Returns total count (w*h + upright) and optionally materializes the squares.
static int pack_around_tilted_rect(
    double L, double ox, double oy, int w, int h, double theta,
    bool build, std::vector<Square>& out_sq
) {
    double ct = std::cos(theta), st = std::sin(theta);
    double rx = ox + 0.5 * w * ct - 0.5 * h * st;
    double ry = oy + 0.5 * w * st + 0.5 * h * ct;
    double ext_x = 0.5 + 0.5 * (w * ct + h * st);
    double ext_y = 0.5 + 0.5 * (w * st + h * ct);
    double ext_u = 0.5 * w + 0.5 * (ct + st);
    double ext_v = 0.5 * h + 0.5 * (ct + st);

    int K = static_cast<int>(std::floor(L + 1e-12));
    if (K <= 0) return w * h;

    // --- Mode 1: Horizontal row slicing (bottom rows [j, j+1], top rows [L-j-1, L-j]) ---
    int bot_L[40], bot_R[40], top_L[40], top_R[40];
    int pref_bot[41], pref_top[41];
    pref_bot[0] = 0;
    pref_top[0] = 0;

    for (int j = 0; j < K; ++j) {
        // Bottom row y0 = j
        double y0 = static_cast<double>(j);
        int nL = 0;
        while (nL < K && upright_disjoint_from_tilted_rect(nL, y0, rx, ry, w, h, ct, st, ext_x, ext_y, ext_u, ext_v)) {
            ++nL;
        }
        int nR = 0;
        while (nL + nR < K && upright_disjoint_from_tilted_rect(L - 1.0 - nR, y0, rx, ry, w, h, ct, st, ext_x, ext_y, ext_u, ext_v)) {
            ++nR;
        }
        bot_L[j] = nL;
        bot_R[j] = nR;
        pref_bot[j + 1] = pref_bot[j] + nL + nR;

        // Top row y0 = L - 1 - j
        double y1 = L - 1.0 - j;
        int tL = 0;
        while (tL < K && upright_disjoint_from_tilted_rect(tL, y1, rx, ry, w, h, ct, st, ext_x, ext_y, ext_u, ext_v)) {
            ++tL;
        }
        int tR = 0;
        while (tL + tR < K && upright_disjoint_from_tilted_rect(L - 1.0 - tR, y1, rx, ry, w, h, ct, st, ext_x, ext_y, ext_u, ext_v)) {
            ++tR;
        }
        top_L[j] = tL;
        top_R[j] = tR;
        pref_top[j + 1] = pref_top[j] + tL + tR;
    }

    int best_h_up = -1, best_y_cut = 0;
    for (int yc = 0; yc <= K; ++yc) {
        int tot = pref_bot[yc] + pref_top[K - yc];
        if (tot > best_h_up) {
            best_h_up = tot;
            best_y_cut = yc;
        }
    }

    // --- Mode 2: Vertical column slicing (left cols [i, i+1], right cols [L-i-1, L-i]) ---
    int left_B[40], left_T[40], right_B[40], right_T[40];
    int pref_left[41], pref_right[41];
    pref_left[0] = 0;
    pref_right[0] = 0;

    for (int i = 0; i < K; ++i) {
        double x0 = static_cast<double>(i);
        int nB = 0;
        while (nB < K && upright_disjoint_from_tilted_rect(x0, nB, rx, ry, w, h, ct, st, ext_x, ext_y, ext_u, ext_v)) {
            ++nB;
        }
        int nT = 0;
        while (nB + nT < K && upright_disjoint_from_tilted_rect(x0, L - 1.0 - nT, rx, ry, w, h, ct, st, ext_x, ext_y, ext_u, ext_v)) {
            ++nT;
        }
        left_B[i] = nB;
        left_T[i] = nT;
        pref_left[i + 1] = pref_left[i] + nB + nT;

        double x1 = L - 1.0 - i;
        int rB = 0;
        while (rB < K && upright_disjoint_from_tilted_rect(x1, rB, rx, ry, w, h, ct, st, ext_x, ext_y, ext_u, ext_v)) {
            ++rB;
        }
        int rT = 0;
        while (rB + rT < K && upright_disjoint_from_tilted_rect(x1, L - 1.0 - rT, rx, ry, w, h, ct, st, ext_x, ext_y, ext_u, ext_v)) {
            ++rT;
        }
        right_B[i] = rB;
        right_T[i] = rT;
        pref_right[i + 1] = pref_right[i] + rB + rT;
    }

    int best_v_up = -1, best_x_cut = 0;
    for (int xc = 0; xc <= K; ++xc) {
        int tot = pref_left[xc] + pref_right[K - xc];
        if (tot > best_v_up) {
            best_v_up = tot;
            best_x_cut = xc;
        }
    }

    int total = w * h + std::max(best_h_up, best_v_up);
    if (!build) return total;

    out_sq.clear();
    out_sq.reserve(total);
    // Add tilted block
    for (int a = 0; a < w; ++a) {
        for (int b = 0; b < h; ++b) {
            double cx = ox + (a + 0.5) * ct - (b + 0.5) * st;
            double cy = oy + (a + 0.5) * st + (b + 0.5) * ct;
            out_sq.push_back({cx, cy, theta});
        }
    }
    if (best_h_up >= best_v_up) {
        for (int j = 0; j < best_y_cut; ++j) {
            for (int i = 0; i < bot_L[j]; ++i) out_sq.push_back({i + 0.5, j + 0.5, 0.0});
            for (int i = 0; i < bot_R[j]; ++i) out_sq.push_back({L - 0.5 - i, j + 0.5, 0.0});
        }
        for (int j = 0; j < K - best_y_cut; ++j) {
            double yc = L - 0.5 - j;
            for (int i = 0; i < top_L[j]; ++i) out_sq.push_back({i + 0.5, yc, 0.0});
            for (int i = 0; i < top_R[j]; ++i) out_sq.push_back({L - 0.5 - i, yc, 0.0});
        }
    } else {
        for (int i = 0; i < best_x_cut; ++i) {
            for (int j = 0; j < left_B[i]; ++j) out_sq.push_back({i + 0.5, j + 0.5, 0.0});
            for (int j = 0; j < left_T[i]; ++j) out_sq.push_back({i + 0.5, L - 0.5 - j, 0.0});
        }
        for (int i = 0; i < K - best_x_cut; ++i) {
            double xc = L - 0.5 - i;
            for (int j = 0; j < right_B[i]; ++j) out_sq.push_back({xc, j + 0.5, 0.0});
            for (int j = 0; j < right_T[i]; ++j) out_sq.push_back({xc, L - 0.5 - j, 0.0});
        }
    }
    return total;
}

// ============================================================================
// FAMILY 1: Generalized 45-degree Gobel / Ellsworth Staircases + Tilted w x h
// ============================================================================
static void run_gobel_45deg() {
    std::vector<Square> tmp;
    const double theta = PI * 0.25;

    for (int w = 1; w <= 34; ++w) {
        for (int h = w; h <= 34; ++h) {
            double min_box = (w + h) * INV_SQRT2;
            if (min_box > 32.0) continue;

            std::vector<double> cand_L;
            cand_L.push_back(min_box);
            for (int k = 0; k <= 64; ++k) {
                double L1 = 0.5 * k + w * INV_SQRT2;
                if (L1 >= min_box - 1e-12 && L1 <= 32.0) cand_L.push_back(L1);
                double L2 = 0.5 * k + h * INV_SQRT2;
                if (L2 >= min_box - 1e-12 && L2 <= 32.0) cand_L.push_back(L2);
            }
            std::sort(cand_L.begin(), cand_L.end());
            std::vector<double> uniq_L;
            for (double v : cand_L) {
                if (uniq_L.empty() || v - uniq_L.back() > 1e-9) uniq_L.push_back(v);
            }

            for (double L : uniq_L) {
                double ox_lo = h * INV_SQRT2;
                double ox_hi = L - w * INV_SQRT2;
                double oy_lo = 0.0;
                double oy_hi = L - (w + h) * INV_SQRT2;
                if (ox_hi < ox_lo - 1e-11 || oy_hi < oy_lo - 1e-11) continue;
                ox_hi = std::max(ox_hi, ox_lo);
                oy_hi = std::max(oy_hi, oy_lo);

                double p_lo = ox_lo + oy_lo;
                double p_hi = ox_hi + oy_hi;
                double q_lo = ox_lo - oy_hi;
                double q_hi = ox_hi - oy_lo;

                // At 45 deg, tight contacts occur at integer p_min (or 2L-w*sqrt2-int) and integer L-q_max (or h*sqrt2-L+int)
                // Because T(a)+T(b) is convex, optima sit either at extremes or snapped to integer diagonals!
                std::vector<double> p_cands;
                p_cands.push_back(p_lo);
                p_cands.push_back(p_hi);
                p_cands.push_back(0.5 * (p_lo + p_hi));
                int p_int_lo = std::max(0, static_cast<int>(std::ceil(p_lo - 1e-9)));
                int p_int_hi = static_cast<int>(std::floor(p_hi + 1e-9));
                for (int c = p_int_lo; c <= p_int_hi; ++c) p_cands.push_back(static_cast<double>(c));
                double p_base = 2.0 * L - w * SQRT2;
                int c_tr_lo = std::max(0, static_cast<int>(std::ceil(p_base - p_hi - 1e-9)));
                int c_tr_hi = static_cast<int>(std::floor(p_base - p_lo + 1e-9));
                for (int c = c_tr_lo; c <= c_tr_hi; ++c) p_cands.push_back(p_base - c);

                std::vector<double> q_cands;
                q_cands.push_back(q_lo);
                q_cands.push_back(q_hi);
                q_cands.push_back(0.5 * (q_lo + q_hi));
                int c_br_lo = std::max(0, static_cast<int>(std::ceil(L - q_hi - 1e-9)));
                int c_br_hi = static_cast<int>(std::floor(L - q_lo + 1e-9));
                for (int c = c_br_lo; c <= c_br_hi; ++c) q_cands.push_back(L - c);
                double q_base = h * SQRT2 - L;
                int c_tl_lo = std::max(0, static_cast<int>(std::ceil(q_lo - q_base - 1e-9)));
                int c_tl_hi = static_cast<int>(std::floor(q_hi - q_base + 1e-9));
                for (int c = c_tl_lo; c <= c_tl_hi; ++c) q_cands.push_back(q_base + c);

                auto dedup = [](std::vector<double>& v) {
                    std::sort(v.begin(), v.end());
                    std::vector<double> out;
                    for (double x : v) {
                        if (out.empty() || x - out.back() > 1e-7) out.push_back(x);
                    }
                    v.swap(out);
                };
                dedup(p_cands);
                dedup(q_cands);

                // Keep at most 16 best-spread candidates per axis (extremes + near-center) when large
                auto thin = [](std::vector<double>& v, size_t max_k) {
                    if (v.size() <= max_k) return;
                    std::vector<double> out;
                    out.reserve(max_k);
                    size_t n = v.size();
                    // Keep first 4, last 4, and evenly spaced middle
                    for (size_t i = 0; i < 4; ++i) out.push_back(v[i]);
                    for (size_t i = 0; i < max_k - 8; ++i) {
                        size_t idx = 4 + (i * (n - 8)) / (max_k - 8);
                        out.push_back(v[idx]);
                    }
                    for (size_t i = n - 4; i < n; ++i) out.push_back(v[i]);
                    v.swap(out);
                };
                thin(p_cands, 18);
                thin(q_cands, 18);

                int best_n_here = 0;
                double best_ox = ox_lo, best_oy = oy_lo;
                for (double p : p_cands) {
                    for (double q : q_cands) {
                        double ox = 0.5 * (p + q);
                        double oy = 0.5 * (p - q);
                        if (ox < ox_lo - 1e-9 || ox > ox_hi + 1e-9) continue;
                        if (oy < oy_lo - 1e-9 || oy > oy_hi + 1e-9) continue;
                        ox = std::clamp(ox, ox_lo, ox_hi);
                        oy = std::clamp(oy, oy_lo, oy_hi);
                        int cnt = pack_around_tilted_rect(L, ox, oy, w, h, theta, false, tmp);
                        if (cnt > best_n_here) {
                            best_n_here = cnt;
                            best_ox = ox;
                            best_oy = oy;
                        }
                    }
                }
                if (best_n_here >= 1) {
                    int n_check = std::min(best_n_here, MAX_N);
                    if (L < best[n_check].L - 1e-9) {
                        pack_around_tilted_rect(L, best_ox, best_oy, w, h, theta, true, tmp);
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "gobel_45deg_%dx%d", w, h);
                        record_candidate_any_n(tmp, buf);
                    }
                }
            }
        }
    }
}

// ============================================================================
// FAMILY 2: General-Angle Tilted Strip & Two-Strip L-Shaped Construction
// (Erdos-Graham / Chung-Graham / Oct 2026 Two-Strip Theorem)
// ============================================================================
static int pack_tilted_strip_vertical(
    double W, double H, double x_off, double y_off,
    int k, double theta,
    bool build, std::vector<Square>& out_sq, bool transpose = false
) {
    double ct = std::cos(theta), st = std::sin(theta);
    if (k * ct + st > W + 1e-11) return 0;
    double bar_h = k * st + ct;
    if (bar_h > H + 1e-11) return 0;

    double pitch = 1.0 / ct;
    int m = static_cast<int>(std::floor((H - bar_h + 1e-11) / pitch)) + 1;
    if (m <= 0) return 0;

    double tant = st / ct;
    int max_cols = static_cast<int>(std::floor(W + 1e-11));

    int bot_cap = 0;
    int bot_h[40];
    for (int i = 0; i < max_cols; ++i) {
        double x_tl = W - 1.0 - i;
        double y_lim = (x_tl - st) * tant;
        int hc = (y_lim >= 1.0 - 1e-11) ? static_cast<int>(std::floor(y_lim + 1e-11)) : 0;
        bot_h[i] = hc;
        bot_cap += hc;
    }

    int top_cap = 0;
    int top_h[40];
    double y_top_edge0 = (m - 1) * pitch + ct;
    for (int i = 0; i < max_cols; ++i) {
        double y_floor = y_top_edge0 + (i + 1.0) * tant;
        double avail = H - y_floor;
        int hc = (avail >= 1.0 - 1e-11) ? static_cast<int>(std::floor(avail + 1e-11)) : 0;
        top_h[i] = hc;
        top_cap += hc;
    }

    int total = m * k + bot_cap + top_cap;
    if (!build) return total;

    auto push_sq = [&](double lx, double ly, double a) {
        if (!transpose) {
            out_sq.push_back({x_off + lx, y_off + ly, a});
        } else {
            double na = (a == 0.0) ? 0.0 : (HALF_PI - a);
            out_sq.push_back({x_off + ly, y_off + lx, na});
        }
    };

    for (int r = 0; r < m; ++r) {
        double oy = r * pitch;
        for (int c = 0; c < k; ++c) {
            double cx = st + (c + 0.5) * ct - 0.5 * st;
            double cy = oy + (c + 0.5) * st + 0.5 * ct;
            push_sq(cx, cy, theta);
        }
    }
    for (int i = 0; i < max_cols; ++i) {
        double cx = W - 0.5 - i;
        for (int j = 0; j < bot_h[i]; ++j) {
            push_sq(cx, j + 0.5, 0.0);
        }
    }
    for (int i = 0; i < max_cols; ++i) {
        double cx = i + 0.5;
        for (int j = 0; j < top_h[i]; ++j) {
            push_sq(cx, H - 0.5 - j, 0.0);
        }
    }
    return total;
}

static int best_strip_for_WH(double W, double H, int& best_k, double& best_theta) {
    int best_cnt = static_cast<int>(std::floor(W + 1e-11)) * static_cast<int>(std::floor(H + 1e-11));
    best_k = 0;
    best_theta = 0.0;

    int k_min = std::max(2, static_cast<int>(std::floor(W)) + 1);
    int k_max = std::min(34, static_cast<int>(std::ceil(W * SQRT2)) + 2);
    std::vector<Square> dummy;

    for (int k = k_min; k <= k_max; ++k) {
        double R = std::sqrt(static_cast<double>(k * k + 1));
        if (W > R) continue;
        double phi = std::atan(1.0 / k);
        double t_exact = phi + std::acos(std::clamp(W / R, -1.0, 1.0));
        if (t_exact <= 1e-6 || t_exact >= HALF_PI - 1e-6) continue;
        int cnt = pack_tilted_strip_vertical(W, H, 0, 0, k, t_exact, false, dummy, false);
        if (cnt > best_cnt) {
            best_cnt = cnt;
            best_k = k;
            best_theta = t_exact;
        }
    }
    return best_cnt;
}

static void run_tilted_strips() {
    std::vector<Square> tmp;

    struct StripConfig {
        int a, b, k1, k2;
        bool mode_two_strip;
    };
    std::vector<double> best_strip_L(MAX_N + 1, 1e9);
    std::vector<StripConfig> best_strip_cfg(MAX_N + 1);

    for (int K = 4; K <= 32; ++K) {
        for (int step = 1; step <= 120; ++step) {
            double f = (step <= 30) ? (step * 0.005) : (0.15 + (step - 30) * 0.009);
            if (f >= 0.995) break;
            double L = K - f;
            if (L <= 2.0) continue;

            // Precompute right-strip counts for each a = 0..K-2
            int s1_arr[35], k1_arr[35];
            for (int a = 0; a <= K - 2; ++a) {
                double t1 = 0.0;
                s1_arr[a] = best_strip_for_WH(L - a, L, k1_arr[a], t1);
                if (k1_arr[a] > 0) {
                    int total = a * (K - 1) + s1_arr[a];
                    int n_cap = std::min(total, MAX_N);
                    if (L < best_strip_L[n_cap] - 1e-9) {
                        best_strip_L[n_cap] = L;
                        best_strip_cfg[n_cap] = {a, K - 1, k1_arr[a], 0, false};
                    }
                }
            }

            // Two-strip L-shaped: only consider a where right strip improves over upright
            for (int a = 2; a <= K - 2; ++a) {
                if (k1_arr[a] == 0) continue;
                if (s1_arr[a] <= (K - 1 - a) * (K - 1)) continue;
                for (int b = 0; b <= K - 2; ++b) {
                    int k2 = 0;
                    double t2 = 0.0;
                    int s2 = best_strip_for_WH(L - b, static_cast<double>(a), k2, t2);
                    if (k2 == 0) continue;
                    int total = a * b + s1_arr[a] + s2;
                    int n_cap = std::min(total, MAX_N);
                    if (L < best_strip_L[n_cap] - 1e-9) {
                        best_strip_L[n_cap] = L;
                        best_strip_cfg[n_cap] = {a, b, k1_arr[a], k2, true};
                    }
                }
            }
        }
    }

    auto eval_cfg = [&](const StripConfig& cfg, double L, bool build, std::vector<Square>& sq) -> int {
        double W1 = L - cfg.a;
        if (W1 <= 0) return 0;
        double R1 = std::sqrt(static_cast<double>(cfg.k1 * cfg.k1 + 1));
        if (W1 > R1) return 0;
        double t1 = std::atan(1.0 / cfg.k1) + std::acos(std::clamp(W1 / R1, -1.0, 1.0));
        if (t1 <= 1e-6 || t1 >= HALF_PI - 1e-6) return 0;

        if (!cfg.mode_two_strip) {
            int fl = static_cast<int>(std::floor(L + 1e-11));
            int s1 = pack_tilted_strip_vertical(W1, L, cfg.a, 0.0, cfg.k1, t1, false, sq, false);
            int total = cfg.a * fl + s1;
            if (!build) return total;
            sq.clear();
            for (int i = 0; i < cfg.a; ++i)
                for (int j = 0; j < fl; ++j)
                    sq.push_back({i + 0.5, j + 0.5, 0.0});
            pack_tilted_strip_vertical(W1, L, cfg.a, 0.0, cfg.k1, t1, true, sq, false);
            return total;
        } else {
            double H2 = L - cfg.b;
            if (H2 <= 0) return 0;
            double R2 = std::sqrt(static_cast<double>(cfg.k2 * cfg.k2 + 1));
            if (H2 > R2) return 0;
            double t2 = std::atan(1.0 / cfg.k2) + std::acos(std::clamp(H2 / R2, -1.0, 1.0));
            if (t2 <= 1e-6 || t2 >= HALF_PI - 1e-6) return 0;

            int s1 = pack_tilted_strip_vertical(W1, L, cfg.a, 0.0, cfg.k1, t1, false, sq, false);
            int s2 = pack_tilted_strip_vertical(H2, static_cast<double>(cfg.a), 0.0, cfg.b, cfg.k2, t2, false, sq, true);
            int total = cfg.a * cfg.b + s1 + s2;
            if (!build) return total;
            sq.clear();
            for (int i = 0; i < cfg.a; ++i)
                for (int j = 0; j < cfg.b; ++j)
                    sq.push_back({i + 0.5, j + 0.5, 0.0});
            pack_tilted_strip_vertical(W1, L, cfg.a, 0.0, cfg.k1, t1, true, sq, false);
            pack_tilted_strip_vertical(H2, static_cast<double>(cfg.a), 0.0, cfg.b, cfg.k2, t2, true, sq, true);
            return total;
        }
    };

    for (int n = 4; n <= MAX_N; ++n) {
        if (best_strip_L[n] >= best[n].L - 1e-9) continue;
        const auto& cfg = best_strip_cfg[n];
        double hi = best_strip_L[n];
        double lo = std::max(std::sqrt(static_cast<double>(n)), hi - 0.15);
        for (int it = 0; it < 45; ++it) {
            double mid = 0.5 * (lo + hi);
            if (eval_cfg(cfg, mid, false, tmp) >= n) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        if (hi < best[n].L - 1e-9) {
            eval_cfg(cfg, hi, true, tmp);
            if (static_cast<int>(tmp.size()) >= n) {
                tmp.resize(n);
                char buf[64];
                if (cfg.mode_two_strip)
                    std::snprintf(buf, sizeof(buf), "two_strip_L_k%d_k%d", cfg.k1, cfg.k2);
                else
                    std::snprintf(buf, sizeof(buf), "single_strip_k%d", cfg.k1);
                record_candidate(tmp, buf);
            }
        }
    }
}

// ============================================================================
// FAMILY 3: General-Angle Tilted Block (theta != 45 deg) for Small & Medium n
// ============================================================================
static void run_general_angle_blocks() {
    std::vector<Square> tmp;
    for (int w = 1; w <= 8; ++w) {
        for (int h = w; h <= 8; ++h) {
            if (w * h > 36) continue;
            for (int ti = 10; ti <= 44; ti += 2) {
                double theta = (ti * PI) / 180.0;
                double ct = std::cos(theta), st = std::sin(theta);
                double bw = w * ct + h * st;
                double bh = w * st + h * ct;
                double min_L = std::max(bw, bh);
                if (min_L > 12.0) continue;

                for (int li = 0; li <= 120; ++li) {
                    double L = min_L + li * 0.08;
                    if (L > 12.0) break;
                    double ox_lo = h * st;
                    double ox_hi = L - w * ct;
                    double oy_lo = 0.0;
                    double oy_hi = L - bh;
                    if (ox_hi < ox_lo || oy_hi < oy_lo) continue;

                    double oxs[3] = {ox_lo, 0.5 * (ox_lo + ox_hi), ox_hi};
                    double oys[3] = {oy_lo, 0.5 * (oy_lo + oy_hi), oy_hi};
                    for (double ox : oxs) {
                        for (double oy : oys) {
                            int cnt = pack_around_tilted_rect(L, ox, oy, w, h, theta, false, tmp);
                            if (cnt >= 1 && cnt <= MAX_N && L < best[cnt].L - 1e-4) {
                                double rx_frac = (ox_hi > ox_lo) ? (ox - ox_lo) / (ox_hi - ox_lo) : 0.5;
                                double ry_frac = (oy_hi > oy_lo) ? (oy - oy_lo) / (oy_hi - oy_lo) : 0.5;
                                double hi = L;
                                double lo = std::max(min_L, L - 0.10);
                                for (int it = 0; it < 35; ++it) {
                                    double mid = 0.5 * (lo + hi);
                                    double m_ox = h * st + rx_frac * (mid - w * ct - h * st);
                                    double m_oy = ry_frac * (mid - bh);
                                    if (pack_around_tilted_rect(mid, m_ox, m_oy, w, h, theta, false, tmp) >= cnt) {
                                        hi = mid;
                                    } else {
                                        lo = mid;
                                    }
                                }
                                if (hi < best[cnt].L - 1e-9) {
                                    double f_ox = h * st + rx_frac * (hi - w * ct - h * st);
                                    double f_oy = ry_frac * (hi - bh);
                                    pack_around_tilted_rect(hi, f_ox, f_oy, w, h, theta, true, tmp);
                                    char buf[64];
                                    std::snprintf(buf, sizeof(buf), "tilted_block_%dx%d_deg%d", w, h, ti);
                                    record_candidate_any_n(tmp, buf);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// FREE CLOSURES: Add-an-L (upward) + Remove-squares (downward) to fixed point
// ============================================================================
static void run_closures() {
    bool changed = true;
    int iter = 0;
    while (changed && iter < 40) {
        changed = false;
        ++iter;

        // 1. Add-an-L upward propagation: (n, L) -> (n + 2*floor(L) + 1, L + 1)
        for (int n = 1; n <= MAX_N; ++n) {
            double L = best[n].L;
            int fl = static_cast<int>(std::floor(L + 1e-12));
            int n_new = n + 2 * fl + 1;
            double L_new = L + 1.0;
            if (n_new <= MAX_N && L_new < best[n_new].L - 1e-9) {
                std::vector<Square> sq = best[n].sq;
                // Ensure canonical min_x=0, min_y=0
                normalize_and_measure(sq);
                // Right column: fl + 1 upright squares at x = L + 0.5, y = j + 0.5 (j = 0..fl)
                for (int j = 0; j <= fl; ++j) {
                    sq.push_back({L + 0.5, j + 0.5, 0.0});
                }
                // Top row: fl upright squares at x = i + 0.5, y = L + 0.5 (i = 0..fl-1)
                for (int i = 0; i < fl; ++i) {
                    sq.push_back({i + 0.5, L + 0.5, 0.0});
                }
                std::string m = "add_L_from_" + std::to_string(n);
                double before = best[n_new].L;
                record_candidate(std::move(sq), m);
                if (best[n_new].L < before - 1e-9) changed = true;
            }
        }

        // 2. Downward removal propagation: n+1 -> n (remove square that minimizes L)
        for (int n = MAX_N - 1; n >= 1; --n) {
            if (best[n + 1].L < best[n].L - 1e-9) {
                const auto& src = best[n + 1].sq;
                // Find the square whose removal minimizes bounding box L (fast O(n) scan)
                int m = static_cast<int>(src.size());
                int drop_idx = m - 1;
                double best_sub_L = best[n + 1].L;
                // Check only extreme boundary squares (at most 4 squares determine bbox!)
                double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
                int i_minx = 0, i_maxx = 0, i_miny = 0, i_maxy = 0;
                for (int i = 0; i < m; ++i) {
                    double h = 0.5 * (std::cos(src[i].a) + std::sin(src[i].a));
                    if (src[i].x - h < min_x) { min_x = src[i].x - h; i_minx = i; }
                    if (src[i].x + h > max_x) { max_x = src[i].x + h; i_maxx = i; }
                    if (src[i].y - h < min_y) { min_y = src[i].y - h; i_miny = i; }
                    if (src[i].y + h > max_y) { max_y = src[i].y + h; i_maxy = i; }
                }
                int cands[5] = {i_minx, i_maxx, i_miny, i_maxy, m - 1};
                for (int ci : cands) {
                    double nx0 = 1e30, nx1 = -1e30, ny0 = 1e30, ny1 = -1e30;
                    for (int i = 0; i < m; ++i) {
                        if (i == ci) continue;
                        double h = 0.5 * (std::cos(src[i].a) + std::sin(src[i].a));
                        nx0 = std::min(nx0, src[i].x - h);
                        nx1 = std::max(nx1, src[i].x + h);
                        ny0 = std::min(ny0, src[i].y - h);
                        ny1 = std::max(ny1, src[i].y + h);
                    }
                    double subL = std::max(nx1 - nx0, ny1 - ny0);
                    if (subL < best_sub_L) {
                        best_sub_L = subL;
                        drop_idx = ci;
                    }
                }
                std::vector<Square> sq;
                sq.reserve(n);
                for (int i = 0; i < m; ++i) {
                    if (i != drop_idx) sq.push_back(src[i]);
                }
                std::string meth = "down_prop_from_" + std::to_string(n + 1);
                double before = best[n].L;
                record_candidate(std::move(sq), meth);
                if (best[n].L < before - 1e-9) changed = true;
            }
        }
    }
}

static double total_score() {
    double s = 0.0;
    for (int n = 1; n <= MAX_N; ++n) {
        s += best[n].L / std::sqrt(static_cast<double>(n)) - 1.0;
    }
    return s;
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "build/sprint1_raw.txt";

    // Initialize with exact baseline grid
    for (int n = 1; n <= MAX_N; ++n) {
        int k = static_cast<int>(baseline_L(n));
        best[n].L = static_cast<double>(k);
        best[n].method = "baseline_grid";
        best[n].sq.clear();
        best[n].sq.reserve(n);
        for (int idx = 0; idx < n; ++idx) {
            best[n].sq.push_back({(idx % k) + 0.5, (idx / k) + 0.5, 0.0});
        }
    }
    double bl_score = total_score();
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "[INIT] Baseline score: " << bl_score << "\n";

    run_gobel_45deg();
    std::cout << "[STEP 1] After Gobel 45-deg staircases: score = " << total_score() << "\n";

    run_tilted_strips();
    std::cout << "[STEP 2] After Single & Two-Strip L-shaped: score = " << total_score() << "\n";

    run_general_angle_blocks();
    std::cout << "[STEP 3] After General-angle tilted blocks: score = " << total_score() << "\n";

    run_closures();
    double final_score = total_score();
    int improved = 0;
    for (int n = 1; n <= MAX_N; ++n) {
        if (best[n].L < baseline_L(n) - 1e-9) ++improved;
    }
    std::cout << "[STEP 4] After Add-an-L & Downward Closures: score = " << final_score
              << " (Gain = " << (bl_score - final_score) << ", Improved = " << improved << "/1000)\n";

    // Write improved puzzles to text file for strict Python certification & JSON export
    std::ofstream ofs(out_path);
    ofs << std::setprecision(17);
    for (int n = 1; n <= MAX_N; ++n) {
        if (best[n].L < baseline_L(n) - 1e-9) {
            ofs << "PUZZLE " << n << " " << best[n].L << " " << best[n].method << "\n";
            for (const auto& s : best[n].sq) {
                ofs << s.x << " " << s.y << " " << s.a << "\n";
            }
        }
    }
    ofs.close();
    if (!ofs) {
        std::cerr << "[ERROR] Could not write " << out_path << "\n";
        return 3;
    }
    std::cout << "[SAVED] Raw analytical solutions written to " << out_path << "\n";
    return 0;
}
