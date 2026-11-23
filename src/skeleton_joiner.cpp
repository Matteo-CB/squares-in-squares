// skeleton_joiner.cpp
// Modular Tilted-Skeleton Transfer, Diagonal Arm Swap, & End-Cap / Corner Transplant
// with Exact 4-Lattice Row/Col DP Upright Refill for Kaggle "Squares in Squares".
//
// Reads current best packings (n = 1..1000) from a compact dump file, canonicalizes
// every donor via D4 symmetry (upright core in TR, tilted arms along Left & Bottom),
// generates tens of thousands of modular recombined candidates in seconds, and emits
// every candidate with L <= best_L[n] + slack_margin to a candidates file for immediate
// Hard-Box L-BFGS squeeze + strict certification!
//
// Usage:
//   ./skeleton_joiner <donors_file> <out_candidates_file> [slack_margin]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

constexpr int MAX_N = 1000;
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double HALF_PI = PI * 0.5;

struct Square {
    double x, y, a;
};

struct Donor {
    int n = 0;
    double L = 0.0;
    int m = 0;
    double f = 0.0;
    std::vector<Square> tilted;      // canonical D4: tilted centroid in BL (x<=L/2, y<=L/2)
    std::vector<Square> tilted_flip; // diagonal mirror (swap x, y)
};

static double best_L[MAX_N + 1];

inline double fold_angle(double a) {
    a = std::fmod(a, HALF_PI);
    if (a < 0.0) a += HALF_PI;
    if (a >= HALF_PI - 1e-15 || a < 1e-15) a = 0.0;
    return a;
}

inline bool is_tilted(double a) {
    a = fold_angle(a);
    return (a > 0.008 && a < HALF_PI - 0.008);
}

// Exact SAT separation between two unit squares (> -tol means disjoint)
inline bool squares_disjoint(const Square& A, const Square& B, double tol = 0.0) {
    double dx = B.x - A.x;
    double dy = B.y - A.y;
    if (std::abs(dx) >= 1.42 || std::abs(dy) >= 1.42) return true;
    double ca = std::cos(A.a), sa = std::sin(A.a);
    double cb = std::cos(B.a), sb = std::sin(B.a);
    double c_rel = std::abs(ca * cb + sa * sb);
    double s_rel = std::abs(-sa * cb + ca * sb);
    double sum_ext = 0.5 * (1.0 + c_rel + s_rel) + tol;
    if (std::abs(dx * ca + dy * sa) >= sum_ext) return true;
    if (std::abs(-dx * sa + dy * ca) >= sum_ext) return true;
    if (std::abs(dx * cb + dy * sb) >= sum_ext) return true;
    if (std::abs(-dx * sb + dy * cb) >= sum_ext) return true;
    return false;
}

// Fast SAT check: upright unit square at center (ux, uy) vs tilted square B
inline bool upright_disjoint_tilted(double ux, double uy, const Square& B, double cb, double sb, double ext_b) {
    double dx = ux - B.x;
    double dy = uy - B.y;
    if (std::abs(dx) >= ext_b || std::abs(dy) >= ext_b) return true;
    if (std::abs(dx * cb + dy * sb) >= ext_b) return true;
    if (std::abs(-dx * sb + dy * cb) >= ext_b) return true;
    return false;
}

struct TiltedCache {
    std::vector<Square> sq;
    std::vector<double> c, s, ext;
    int gx = 0, gy = 0;
    std::vector<int> head, next;
    double cell = 1.5;

    void build(const std::vector<Square>& T, double L, double pad = -1e-4) {
        sq = T;
        int m = static_cast<int>(sq.size());
        c.resize(m); s.resize(m); ext.resize(m); next.resize(m);
        gx = std::max(1, static_cast<int>(L / cell) + 2);
        gy = gx;
        head.assign(gx * gy, -1);
        for (int i = 0; i < m; ++i) {
            c[i] = std::cos(sq[i].a);
            s[i] = std::sin(sq[i].a);
            // For upright (a=0) vs tilted (a=B.a): sum_ext = 0.5*(1 + |cos B.a| + |sin B.a|)
            ext[i] = 0.5 * (1.0 + std::abs(c[i]) + std::abs(s[i])) + pad;
            int ix = std::clamp(static_cast<int>(sq[i].x / cell), 0, gx - 1);
            int iy = std::clamp(static_cast<int>(sq[i].y / cell), 0, gy - 1);
            int cid = iy * gx + ix;
            next[i] = head[cid];
            head[cid] = i;
        }
    }

    inline bool free_upright(double ux, double uy) const {
        int ix = std::clamp(static_cast<int>(ux / cell), 0, gx - 1);
        int iy = std::clamp(static_cast<int>(uy / cell), 0, gy - 1);
        for (int dy = -1; dy <= 1; ++dy) {
            int jy = iy + dy;
            if (jy < 0 || jy >= gy) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int jx = ix + dx;
                if (jx < 0 || jx >= gx) continue;
                for (int i = head[jy * gx + jx]; i != -1; i = next[i]) {
                    if (!upright_disjoint_tilted(ux, uy, sq[i], c[i], s[i], ext[i])) return false;
                }
            }
        }
        return true;
    }
};

// Exact 4-corner-lattice row/column DP upright refill around fixed tilted squares T in [0, L]^2.
// Allows middle islands between two tilted patches in every row/column!
static int exact_upright_refill(
    const std::vector<Square>& T, double L,
    bool build, std::vector<Square>& out_sq, double pad = -1e-4
) {
    int K = static_cast<int>(std::floor(L + 1e-11));
    if (K <= 0) {
        if (build) out_sq = T;
        return static_cast<int>(T.size());
    }

    TiltedCache tc;
    tc.build(T, L, pad);

    // Helper: best 1D split for a row at y_center
    int bot_row_best[36], top_row_best[36];
    int bot_row_split[36], top_row_split[36];
    int pref_bot[37], pref_top[37];
    pref_bot[0] = 0; pref_top[0] = 0;

    auto eval_row = [&](double yc, int& best_c) -> int {
        int pl[37], pr[37];
        pl[0] = 0; pr[0] = 0;
        for (int i = 0; i < K; ++i) {
            pl[i + 1] = pl[i] + (tc.free_upright(i + 0.5, yc) ? 1 : 0);
            pr[i + 1] = pr[i] + (tc.free_upright(L - 0.5 - i, yc) ? 1 : 0);
        }
        int best_v = -1;
        best_c = 0;
        for (int c = 0; c <= K; ++c) {
            int v = pl[c] + pr[K - c];
            if (v > best_v) { best_v = v; best_c = c; }
        }
        return best_v;
    };

    for (int j = 0; j < K; ++j) {
        bot_row_best[j] = eval_row(j + 0.5, bot_row_split[j]);
        top_row_best[j] = eval_row(L - 0.5 - j, top_row_split[j]);
        pref_bot[j + 1] = pref_bot[j] + bot_row_best[j];
        pref_top[j + 1] = pref_top[j] + top_row_best[j];
    }

    int best_h = -1, best_ycut = 0;
    for (int yc = 0; yc <= K; ++yc) {
        int v = pref_bot[yc] + pref_top[K - yc];
        if (v > best_h) { best_h = v; best_ycut = yc; }
    }

    // Vertical column slicing
    int left_col_best[36], right_col_best[36];
    int left_col_split[36], right_col_split[36];
    int pref_left[37], pref_right[37];
    pref_left[0] = 0; pref_right[0] = 0;

    auto eval_col = [&](double xc, int& best_c) -> int {
        int pb[37], pt[37];
        pb[0] = 0; pt[0] = 0;
        for (int j = 0; j < K; ++j) {
            pb[j + 1] = pb[j] + (tc.free_upright(xc, j + 0.5) ? 1 : 0);
            pt[j + 1] = pt[j] + (tc.free_upright(xc, L - 0.5 - j) ? 1 : 0);
        }
        int best_v = -1;
        best_c = 0;
        for (int c = 0; c <= K; ++c) {
            int v = pb[c] + pt[K - c];
            if (v > best_v) { best_v = v; best_c = c; }
        }
        return best_v;
    };

    for (int i = 0; i < K; ++i) {
        left_col_best[i] = eval_col(i + 0.5, left_col_split[i]);
        right_col_best[i] = eval_col(L - 0.5 - i, right_col_split[i]);
        pref_left[i + 1] = pref_left[i] + left_col_best[i];
        pref_right[i + 1] = pref_right[i] + right_col_best[i];
    }

    int best_v = -1, best_xcut = 0;
    for (int xc = 0; xc <= K; ++xc) {
        int v = pref_left[xc] + pref_right[K - xc];
        if (v > best_v) { best_v = v; best_xcut = xc; }
    }

    int total = static_cast<int>(T.size()) + std::max(best_h, best_v);
    if (!build) return total;

    out_sq = T;
    out_sq.reserve(total);
    if (best_h >= best_v) {
        for (int j = 0; j < best_ycut; ++j) {
            double yc = j + 0.5;
            int sc = bot_row_split[j];
            for (int i = 0; i < sc; ++i)
                if (tc.free_upright(i + 0.5, yc)) out_sq.push_back({i + 0.5, yc, 0.0});
            for (int i = 0; i < K - sc; ++i)
                if (tc.free_upright(L - 0.5 - i, yc)) out_sq.push_back({L - 0.5 - i, yc, 0.0});
        }
        for (int j = 0; j < K - best_ycut; ++j) {
            double yc = L - 0.5 - j;
            int sc = top_row_split[j];
            for (int i = 0; i < sc; ++i)
                if (tc.free_upright(i + 0.5, yc)) out_sq.push_back({i + 0.5, yc, 0.0});
            for (int i = 0; i < K - sc; ++i)
                if (tc.free_upright(L - 0.5 - i, yc)) out_sq.push_back({L - 0.5 - i, yc, 0.0});
        }
    } else {
        for (int i = 0; i < best_xcut; ++i) {
            double xc = i + 0.5;
            int sc = left_col_split[i];
            for (int j = 0; j < sc; ++j)
                if (tc.free_upright(xc, j + 0.5)) out_sq.push_back({xc, j + 0.5, 0.0});
            for (int j = 0; j < K - sc; ++j)
                if (tc.free_upright(xc, L - 0.5 - j)) out_sq.push_back({xc, L - 0.5 - j, 0.0});
        }
        for (int i = 0; i < K - best_xcut; ++i) {
            double xc = L - 0.5 - i;
            int sc = right_col_split[i];
            for (int j = 0; j < sc; ++j)
                if (tc.free_upright(xc, j + 0.5)) out_sq.push_back({xc, j + 0.5, 0.0});
            for (int j = 0; j < K - sc; ++j)
                if (tc.free_upright(xc, L - 0.5 - j)) out_sq.push_back({xc, L - 0.5 - j, 0.0});
        }
    }
    return total;
}

// Keep only tilted squares inside [0, L]^2 (within slight tolerance) and mutually disjoint
static std::vector<Square> clean_tilted(const std::vector<Square>& raw, double L, double box_tol = 0.04) {
    std::vector<Square> out;
    out.reserve(raw.size());
    for (const auto& s : raw) {
        double a = fold_angle(s.a);
        double h = 0.5 * (std::cos(a) + std::sin(a));
        if (s.x - h < -box_tol || s.x + h > L + box_tol) continue;
        if (s.y - h < -box_tol || s.y + h > L + box_tol) continue;
        bool ok = true;
        for (const auto& q : out) {
            if (!squares_disjoint(s, q, -0.02)) { ok = false; break; }
        }
        if (ok) out.push_back({s.x, s.y, a});
    }
    return out;
}

struct CandidateRecord {
    int n;
    double L_est;
    double margin; // best_L[n] - L_est (positive = beats current best!)
    std::string tag;
    std::vector<Square> sq;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <donors_file> <out_candidates_file> [slack_margin]\n";
        return 1;
    }
    std::string donors_path = argv[1];
    std::string out_path = argv[2];
    double slack_margin = (argc > 3) ? std::atof(argv[3]) : 0.008;

    for (int n = 1; n <= MAX_N; ++n) best_L[n] = std::ceil(std::sqrt(static_cast<double>(n)));

    std::ifstream ifs(donors_path);
    if (!ifs.good()) { std::cerr << "Cannot open " << donors_path << "\n"; return 1; }

    std::vector<Donor> donors;
    std::string hdr;
    while (ifs >> hdr) {
        if (hdr != "DONOR") break;
        int n;
        double L;
        ifs >> n >> L;
        best_L[n] = L;
        std::vector<Square> all_sq(n);
        for (int i = 0; i < n; ++i) ifs >> all_sq[i].x >> all_sq[i].y >> all_sq[i].a;

        if (n < 120) continue; // Focus on medium/large shells where LB gap lives!
        std::vector<Square> tilt;
        for (const auto& s : all_sq) {
            if (is_tilted(s.a)) tilt.push_back({s.x, s.y, fold_angle(s.a)});
        }
        if (tilt.size() < 8) continue;

        // Canonicalize via D4 so tilted centroid is in bottom-left (x <= L/2, y <= L/2)
        double tx = 0.0, ty = 0.0;
        for (const auto& s : tilt) { tx += s.x; ty += s.y; }
        tx /= tilt.size(); ty /= tilt.size();
        bool fx = (tx > 0.5 * L);
        bool fy = (ty > 0.5 * L);
        for (auto& s : tilt) {
            if (fx) { s.x = L - s.x; s.a = HALF_PI - s.a; }
            if (fy) { s.y = L - s.y; s.a = HALF_PI - s.a; }
            s.a = fold_angle(s.a);
        }

        Donor d;
        d.n = n; d.L = L;
        d.m = static_cast<int>(std::floor(L));
        d.f = L - d.m;
        d.tilted = tilt;
        d.tilted_flip.reserve(tilt.size());
        for (const auto& s : tilt) d.tilted_flip.push_back({s.y, s.x, fold_angle(HALF_PI - s.a)});
        donors.push_back(std::move(d));
    }
    std::cout << "[JOINER] Loaded " << donors.size() << " tilted-skeleton donors (n >= 120)\n" << std::flush;

    // Best candidate per n (keep up to top 2 distinct best candidates per n)
    std::vector<CandidateRecord> best_cand(MAX_N + 1);
    std::vector<bool> has_cand(MAX_N + 1, false);
    int tested = 0;
    std::vector<Square> tmp_sq;

    auto consider = [&](const std::vector<Square>& T, double L_tgt, const std::string& tag) {
        ++tested;
        int cnt = exact_upright_refill(T, L_tgt, false, tmp_sq, -2e-4);
        if (cnt < 100 || cnt > MAX_N) return;
        double margin = best_L[cnt] - L_tgt;
        if (margin > -slack_margin) {
            if (!has_cand[cnt] || margin > best_cand[cnt].margin + 1e-6) {
                exact_upright_refill(T, L_tgt, true, tmp_sq, -2e-4);
                best_cand[cnt] = {cnt, L_tgt, margin, tag, tmp_sq};
                has_cand[cnt] = true;
            }
        }
    };

    // --- GENERATOR 1: Cross-Shell Skeleton Shift (dm in {-2, -1, +1, +2}) ---
    for (const auto& d : donors) {
        if (d.m < 14) continue;
        for (int dm : {-2, -1, 1, 2}) {
            int m_tgt = d.m + dm;
            if (m_tgt < 12 || m_tgt > 31) continue;
            double L_tgt = m_tgt + d.f;
            // Try 4 corner anchors + small integer shifts
            for (int anchor = 0; anchor < 4; ++anchor) {
                double sx = (anchor & 1) ? (L_tgt - d.L) : 0.0;
                double sy = (anchor & 2) ? (L_tgt - d.L) : 0.0;
                std::vector<Square> T;
                T.reserve(d.tilted.size());
                for (const auto& q : d.tilted) T.push_back({q.x + sx, q.y + sy, q.a});
                auto Tc = clean_tilted(T, L_tgt, 0.03);
                if (Tc.size() >= 6) {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "shift_%d_dm%d_a%d", d.n, dm, anchor);
                    consider(Tc, L_tgt, buf);
                }
            }
        }
    }
    std::cout << "[JOINER] After Gen 1 (Cross-Shell Shift): tested=" << tested << "\n" << std::flush;

    // --- GENERATOR 2 & 3: Two-Donor Diagonal Arm Swap + End-Cap / Corner Transplant ---
    // Sort donors by fractional part f so we only pair matching-f donors (|f_A - f_B| <= 0.025)
    std::sort(donors.begin(), donors.end(), [](const Donor& a, const Donor& b) { return a.f < b.f; });

    const size_t D = donors.size();
    for (size_t i = 0; i < D; ++i) {
        const auto& A = donors[i];
        if (A.m < 16) continue;
        for (size_t j = i + 1; j < D; ++j) {
            const auto& B = donors[j];
            if (B.f - A.f > 0.022) break;
            if (B.m < 16) continue;

            // Test target shells around A.m and B.m with average fractional part
            double f_mid = 0.5 * (A.f + B.f);
            int m_list[2] = {A.m, B.m};
            int nm = (A.m == B.m) ? 1 : 2;

            for (int mi = 0; mi < nm; ++mi) {
                double L_tgt = m_list[mi] + f_mid;

                // Gen 2: Diagonal Arm Swap (A's Left arm y >= x + B's Bottom arm y < x)
                for (int flipB = 0; flipB < 2; ++flipB) {
                    const auto& BT = (flipB == 0) ? B.tilted : B.tilted_flip;
                    std::vector<Square> comb;
                    comb.reserve(A.tilted.size() + BT.size());
                    for (const auto& q : A.tilted) {
                        if (q.y >= q.x - 0.1) comb.push_back(q);
                    }
                    for (const auto& q : BT) {
                        if (q.y < q.x + 0.1) comb.push_back(q);
                    }
                    auto Tc = clean_tilted(comb, L_tgt, 0.03);
                    if (Tc.size() >= 8) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "diag_%d_%d_f%d", A.n, B.n, flipB);
                        consider(Tc, L_tgt, buf);
                    }
                }

                // Gen 3: Corner / End-Cap Transplant (BL, TL, BR) with radius R = 7.5
                const double R = 7.5;
                // 3a. Replace A's BL shared corner with B's BL corner
                {
                    std::vector<Square> comb;
                    for (const auto& q : B.tilted)
                        if (q.x < R && q.y < R) comb.push_back(q);
                    for (const auto& q : A.tilted)
                        if (!(q.x < R && q.y < R)) comb.push_back(q);
                    auto Tc = clean_tilted(comb, L_tgt, 0.03);
                    if (Tc.size() >= 8) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "bl_%d_%d", A.n, B.n);
                        consider(Tc, L_tgt, buf);
                    }
                }
                // 3b. Replace A's TL far end-cap (anchored at y = L_tgt) with B's TL end-cap
                {
                    std::vector<Square> comb;
                    for (const auto& q : B.tilted) {
                        if (q.x < R && q.y > B.L - R) {
                            comb.push_back({q.x, q.y + (L_tgt - B.L), q.a});
                        }
                    }
                    for (const auto& q : A.tilted) {
                        if (!(q.x < R && q.y > A.L - R)) {
                            comb.push_back(q);
                        }
                    }
                    auto Tc = clean_tilted(comb, L_tgt, 0.03);
                    if (Tc.size() >= 8) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "tl_%d_%d", A.n, B.n);
                        consider(Tc, L_tgt, buf);
                    }
                }
                // 3c. Replace A's BR far end-cap (anchored at x = L_tgt) with B's BR end-cap
                {
                    std::vector<Square> comb;
                    for (const auto& q : B.tilted) {
                        if (q.x > B.L - R && q.y < R) {
                            comb.push_back({q.x + (L_tgt - B.L), q.y, q.a});
                        }
                    }
                    for (const auto& q : A.tilted) {
                        if (!(q.x > A.L - R && q.y < R)) {
                            comb.push_back(q);
                        }
                    }
                    auto Tc = clean_tilted(comb, L_tgt, 0.03);
                    if (Tc.size() >= 8) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "br_%d_%d", A.n, B.n);
                        consider(Tc, L_tgt, buf);
                    }
                }
            }
        }
    }

    int found = 0, direct_beat = 0;
    std::ofstream ofs(out_path);
    ofs << std::setprecision(17);
    for (int n = 100; n <= MAX_N; ++n) {
        if (!has_cand[n]) continue;
        ++found;
        if (best_cand[n].margin > 1e-6) ++direct_beat;
        ofs << "CAND " << n << " " << best_cand[n].L_est << " " << best_cand[n].margin
            << " " << best_cand[n].tag << "\n";
        for (const auto& s : best_cand[n].sq) {
            ofs << s.x << " " << s.y << " " << s.a << "\n";
        }
    }
    ofs.close();
    std::cout << "[JOINER DONE] Tested=" << tested << " | Promising candidates=" << found
              << " (direct L < best_L: " << direct_beat << ") written to " << out_path << "\n";
    return 0;
}
