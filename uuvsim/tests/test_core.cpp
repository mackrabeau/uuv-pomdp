// Minimal self-contained tests (no framework). Run: ./uuv_tests
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "uuv/belief.hpp"
#include "uuv/episode.hpp"
#include "uuv/policy.hpp"

using namespace uuv;

static int failures = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            ++failures;                                        \
            std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                          \
            std::printf("\n");                                 \
        }                                                      \
    } while (0)

static double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}

static double tv(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += std::abs(a[i] - b[i]);
    return 0.5 * d;
}

// n=4, r=1: the 2x2 interior shares one clipping pattern, so the position
// is genuinely ambiguous (on 3x3 every cell has a unique pattern).
static Config tiny(bool known) {
    Config c;
    c.n = 4;
    c.r = 1;
    c.L = 2;
    c.slip = 0.2;
    c.eps = 0.1;
    c.p0 = 5;
    c.known_position = known;
    c.particles = 4000;
    return c;
}

static void test_model() {
    std::printf("model kernels\n");
    for (int L : {2, 3}) {
        Config c;
        c.n = 6;
        c.r = 2;
        c.L = L;
        Model m(c);
        for (int o = 0; o < m.obs_len; ++o)
            for (int t = 0; t < L; ++t) {
                double s = 0;
                for (int l = 0; l < L; ++l) {
                    s += m.rho(o, t, l);
                    CHECK(m.rho(o, t, l) >= 0, "rho negative");
                }
                CHECK(std::abs(s - 1) < 1e-12, "rho row sum %g", s);
            }
        for (int p = 0; p < m.num_cells; ++p)
            for (int a = 0; a < Model::num_actions; ++a) {
                double s = 0;
                for (auto& t : m.trans(p, a)) s += t.prob;
                CHECK(std::abs(s - 1) < 1e-12, "trans row sum %g", s);
                CHECK(m.trans(p, a)[0].pos == m.tau(p, a), "first entry must be tau");
            }
        CHECK(m.obs_len == 13, "r=2 disk has 13 offsets, got %d", m.obs_len);
    }
}

// With the true position revealed, the joint posterior factorises exactly,
// so all three filters must agree with the exact one.
static void test_known_position_agreement() {
    std::printf("known position: exact == factored == rbpf\n");
    Config c = tiny(true);
    c.particles = 3;
    Model m(c);
    auto ex = make_belief("exact", m, c.p0);
    auto fa = make_belief("factored", m, c.p0);
    auto pf = make_belief("rbpf", m, c.p0);
    Rng rng(1), frng(2);
    auto map = m.sample_map(rng);
    int pos = c.p0;
    for (int t = 0; t < 25; ++t) {
        const int a = rng.below(Model::num_actions);
        pos = m.sample_next(pos, a, rng);
        Obs y = m.sample_observation(map, pos, rng);
        ex->update(a, y, frng);
        fa->update(a, y, frng);
        pf->update(a, y, frng);
        const double d1 = max_abs_diff(ex->cell_marginals(), fa->cell_marginals());
        const double d2 = max_abs_diff(ex->cell_marginals(), pf->cell_marginals());
        const double d3 = max_abs_diff(ex->pos_marginal(), fa->pos_marginal());
        CHECK(d1 < 1e-9 && d2 < 1e-9 && d3 < 1e-12, "t=%d diffs %g %g %g", t, d1, d2, d3);
    }
}

// Unknown position: the RBPF converges to the exact posterior as K grows.
static void test_rbpf_vs_exact() {
    std::printf("unknown position: rbpf ~ exact, factored error reported\n");
    Config c = tiny(false);
    Model m(c);
    double worst_pf = 0, worst_fa = 0;
    for (int ep = 0; ep < 3; ++ep) {
        auto ex = make_belief("exact", m, c.p0);
        auto fa = make_belief("factored", m, c.p0);
        auto pf = make_belief("rbpf", m, c.p0);
        Rng rng(100 + ep), frng(200 + ep);
        auto map = m.sample_map(rng);
        int pos = c.p0;
        for (int t = 0; t < 15; ++t) {
            const int a = rng.below(Model::num_actions);
            pos = m.sample_next(pos, a, rng);
            Obs y = m.sample_observation(map, pos, rng);
            ex->update(a, y, frng);
            fa->update(a, y, frng);
            pf->update(a, y, frng);
            worst_pf = std::max(worst_pf, tv(ex->pos_marginal(), pf->pos_marginal()));
            worst_pf = std::max(worst_pf, max_abs_diff(ex->cell_marginals(), pf->cell_marginals()));
            worst_fa = std::max(worst_fa, tv(ex->pos_marginal(), fa->pos_marginal()));
            worst_fa = std::max(worst_fa, max_abs_diff(ex->cell_marginals(), fa->cell_marginals()));
        }
    }
    std::printf("    worst error: rbpf(K=%d) %.4f   factored %.4f\n", c.particles, worst_pf, worst_fa);
    CHECK(worst_pf < 0.08, "rbpf too far from exact: %g", worst_pf);
}

static void test_policies_and_episode() {
    std::printf("policies + episode determinism\n");
    Config c;
    c.n = 8;
    c.horizon = 12;
    c.mcts_sims = 60;
    c.mcts_depth = 8;
    c.particles = 50;
    c.threads = 2;
    for (const auto& pk : policy_kinds()) {
        for (std::string fk : {"factored", "rbpf"}) {
            Episode a(c, fk, pk, 7), b(c, fk, pk, 7);
            a.run();
            b.run();
            CHECK(a.log().size() == (size_t)c.horizon + 1, "log size");
            bool same = true;
            for (size_t i = 0; i < a.log().size(); ++i)
                same &= a.log()[i].action == b.log()[i].action && a.log()[i].true_pos == b.log()[i].true_pos &&
                        a.log()[i].hamming == b.log()[i].hamming;
            CHECK(same || pk == "mcts", "%s/%s not deterministic", pk.c_str(), fk.c_str());
            CHECK(a.log().back().hamming < a.log().front().hamming, "%s/%s learned nothing", pk.c_str(), fk.c_str());
        }
    }
    // same seed -> same true map regardless of policy
    Episode x(c, "factored", "random", 3), y(c, "rbpf", "lawnmower", 3);
    CHECK(x.true_map() == y.true_map(), "maps differ across policies for same seed");
}

static void test_lawnmower_coverage() {
    std::printf("lawnmower sweeps the grid (known position)\n");
    Config c;
    c.n = 12;
    c.known_position = true;
    c.slip = 0.0;
    c.horizon = 120;
    Episode ep(c, "factored", "lawnmower", 1);
    ep.run();
    const auto& cells = ep.belief().cell_marginals();
    int unseen = 0;
    for (int k = 0; k < ep.model().num_cells; ++k)
        if (std::abs(cells[k * 3] - 1.0 / 3) < 1e-12) ++unseen;
    CHECK(unseen == 0, "%d cells never observed", unseen);
}

int main() {
    test_model();
    test_known_position_agreement();
    test_rbpf_vs_exact();
    test_policies_and_episode();
    test_lawnmower_coverage();
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
