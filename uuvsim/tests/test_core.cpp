// Minimal self-contained tests (no framework). Run: ./uuv_tests
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "uuv/magnetometer.hpp"
#include "uuv/belief.hpp"
#include "uuv/episode.hpp"
#include "uuv/evaluator.hpp"
#include "uuv/policy.hpp"
#include "uuv/snapshot.hpp"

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
        const int a = rng.below(m.active_actions());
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

// Inspect action: the identification sensor reads the Chebyshev square with
// accuracy id_acc; all filters agree under known position, and one inspect
// identifies the neighbouring cells.
static void test_inspect() {
    std::printf("inspect action: identification sensor\n");
    Config c = tiny(true);
    c.inspect = true;
    c.particles = 3;
    Model m(c);
    CHECK(m.active_actions() == 10 && m.sensor_of(Model::kInspect) == 1, "inspect must be action 9 with sensor 1");
    CHECK(m.trans(c.p0, Model::kInspect).size() == 1, "inspect must hold position");
    auto ex = make_belief("exact", m, c.p0);
    auto fa = make_belief("factored", m, c.p0);
    auto pf = make_belief("rbpf", m, c.p0);
    Rng rng(3), frng(4);
    auto map = m.sample_map(rng);
    int pos = c.p0;
    for (int t = 0; t < 25; ++t) {
        const int a = (t % 3 == 2) ? Model::kInspect : rng.below(9);
        pos = m.sample_next(pos, a, rng);
        Obs y = m.sample_observation(map, pos, rng, m.sensor_of(a));
        y.pos_hint = pos;
        CHECK(y.mask == m.mask(pos, y.sensor), "mask must match the sensor");
        ex->update(a, y, frng);
        fa->update(a, y, frng);
        pf->update(a, y, frng);
        const double d1 = max_abs_diff(ex->cell_marginals(), fa->cell_marginals());
        const double d2 = max_abs_diff(ex->cell_marginals(), pf->cell_marginals());
        CHECK(d1 < 1e-9 && d2 < 1e-9, "inspect t=%d diffs %g %g", t, d1, d2);
    }
    // a fresh belief: one inspect identifies every cell of the square
    FactoredBelief fb(m, c.p0);
    Rng r2(5);
    Obs y = m.sample_observation(map, c.p0, r2, 1);
    y.pos_hint = c.p0;
    fb.update(Model::kInspect, y, r2);
    for (const auto& fe : m.footprint(c.p0, 1)) {
        const double p = fb.cell_marginals()[fe.cell * m.L + map[fe.cell]];
        CHECK(p > 0.9 || y.y[fe.off] != map[fe.cell], "cell %d: P(true label) %g after inspect", fe.cell, p);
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
            const int a = rng.below(m.active_actions());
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

// sample_map draws from the belief: cell frequencies match the marginals for
// every filter, pairs match the exact joint, and sampling changes nothing.
static void test_sample_map() {
    std::printf("sample_map\n");
    const Config c = tiny(false);
    const Model m(c);
    const int nc = m.num_cells, N = 20000;
    for (const char* kind : {"exact", "factored", "rbpf"}) {
        Rng env(5), frng(6), srng(7);
        const auto truth = m.sample_map(env);
        auto b = make_belief(kind, m, c.p0);
        int pos = c.p0;
        for (int t = 0; t < 6; ++t) {
            const int a = env.below(9);
            pos = m.sample_next(pos, a, env);
            b->update(a, m.sample_observation(truth, pos, env), frng);
        }
        const auto before = b->cell_marginals();
        std::vector<double> freq(nc * m.L, 0.0), pair(nc * nc, 0.0);
        std::vector<int8_t> s;
        for (int i = 0; i < N; ++i) {
            b->sample_map(srng, s);
            for (int k = 0; k < nc; ++k) {
                freq[k * m.L + s[k]] += 1.0 / N;
                for (int j = 0; j < nc; ++j) pair[k * nc + j] += (s[k] == 1 && s[j] == 1) ? 1.0 / N : 0.0;
            }
        }
        CHECK(max_abs_diff(freq, before) < 0.02, "%s: frequencies off by %.4f", kind, max_abs_diff(freq, before));
        CHECK(max_abs_diff(before, b->cell_marginals()) == 0.0, "%s: sampling changed the belief", kind);
        if (auto e = dynamic_cast<const ExactBelief*>(b.get())) {
            std::vector<double> want(nc * nc, 0.0);
            for (int id = 0; id < e->num_maps(); ++id) {
                double w = 0;
                for (int p = 0; p < nc; ++p) w += e->joint()[(size_t)id * nc + p];
                // L = 2, cell 0 most significant
                for (int k = 0; k < nc; ++k)
                    for (int j = 0; j < nc; ++j)
                        if ((id >> (nc - 1 - k) & 1) && (id >> (nc - 1 - j) & 1)) want[k * nc + j] += w;
            }
            CHECK(max_abs_diff(pair, want) < 0.02, "exact: pairs off by %.4f", max_abs_diff(pair, want));
        }
    }
}

// Open water: the grid edge no longer reveals position, so even 3x3 has
// genuine localisation uncertainty; filters must still match the exact one.
static void test_open_water() {
    std::printf("open-water boundary: real ambiguity on 3x3, rbpf ~ exact\n");
    for (std::string bnd : {"clip", "water"}) {
        Config c;
        c.n = 3;
        c.r = 1;
        c.L = 2;
        c.slip = 0.2;
        c.eps = 0.1;
        c.p0 = 4;
        c.boundary = bnd;
        c.particles = 4000;
        Model m(c);
        double max_hpos = 0, worst = 0;
        for (int ep = 0; ep < 3; ++ep) {
            auto ex = make_belief("exact", m, c.p0);
            auto pf = make_belief("rbpf", m, c.p0);
            Rng rng(300 + ep), frng(400 + ep);
            auto map = m.sample_map(rng);
            int pos = c.p0;
            for (int t = 0; t < 15; ++t) {
                const int a = rng.below(m.active_actions());
                pos = m.sample_next(pos, a, rng);
                Obs y = m.sample_observation(map, pos, rng);
                {
                    bool all = true;
                    for (int o = 0; o < m.obs_len; ++o) all &= y.mask.test(o);
                    CHECK(bnd == "clip" || all, "water: every offset reads");
                }
                ex->update(a, y, frng);
                pf->update(a, y, frng);
                max_hpos = std::max(max_hpos, shannon_pos(ex->pos_marginal()));
                worst = std::max(worst, tv(ex->pos_marginal(), pf->pos_marginal()));
            }
        }
        std::printf("    %s: max H(pos) under exact filter %.3f, worst rbpf pos TV %.4f\n", bnd.c_str(), max_hpos, worst);
        if (bnd == "clip") CHECK(max_hpos < 1e-9, "clip on 3x3 should reveal position");
        if (bnd == "water") CHECK(max_hpos > 0.1, "water should leave position uncertain");
        CHECK(worst < 0.08, "rbpf too far from exact (%s)", bnd.c_str());
    }
}

// Safety on the joint belief: the particle filter's per-particle strike
// probability must track the exact one better than the marginal estimate.
static void test_joint_safety() {
    std::printf("joint-belief strike probability: rbpf ~ exact, marginal biased\n");
    Config c = tiny(false);
    Model m(c);
    double err_joint = 0, err_marg = 0, gap = 0;
    int n = 0;
    for (int ep = 0; ep < 4; ++ep) {
        auto ex = make_belief("exact", m, c.p0);
        auto pf = make_belief("rbpf", m, c.p0);
        Rng rng(500 + ep), frng(600 + ep);
        auto map = m.sample_map(rng);
        int pos = c.p0;
        for (int t = 0; t < 15; ++t) {
            const int a = rng.below(m.active_actions());
            pos = m.sample_next(pos, a, rng);
            Obs y = m.sample_observation(map, pos, rng);
            ex->update(a, y, frng);
            pf->update(a, y, frng);
            for (int b = 0; b < Model::num_actions; ++b) {
                const double truth = strike_prob(m, *ex, b);
                const double marg = ex->Belief::expect_next(m, b, [&](int q, const double* cl) { return cl[q * m.L + 1]; });
                err_joint += std::abs(strike_prob(m, *pf, b) - truth);
                err_marg += std::abs(marg - truth);
                gap = std::max(gap, std::abs(marg - truth));
                ++n;
            }
        }
    }
    std::printf("    mean |error| vs exact joint: rbpf-joint %.4f  marginal %.4f  (worst marginal %.3f)\n",
                err_joint / n, err_marg / n, gap);
    CHECK(err_joint < err_marg, "rbpf joint estimate should beat the marginal one");
}

static void test_stay_and_shield() {
    std::printf("stay_no_slip + shield\n");
    Config c;
    c.n = 8;
    c.stay_no_slip = true;
    Model m(c);
    for (int p = 0; p < m.num_cells; ++p) CHECK(m.trans(p, m.action_index(0, 0)).size() == 1, "stay must not slip");

    Config d;
    d.n = 12;
    d.horizon = 60;
    d.q = {0.9, 0.05, 0.05};
    d.shield_delta = 0.01;
    for (std::string pol : {"random", "lawnmower", "greedy", "rh"}) {
        Episode ep(d, "rbpf", pol, 11);
        ep.run();
        int over = 0;
        for (const auto& r : ep.log()) over += r.p_strike > d.shield_delta + 1e-12;
        // the shield may only be violated when no action meets the bound
        CHECK(over <= 3, "%s: %d steps above delta", pol.c_str(), over);
    }
}

static void test_launch_and_strike_counting() {
    std::printf("safe launch + strikes counted as entries\n");
    Config c;
    c.n = 6;
    c.horizon = 40;
    int mines_at_launch = 0;
    for (uint64_t s = 0; s < 60; ++s) {
        Episode ep(c, "factored", "random", s);
        mines_at_launch += ep.true_map()[c.p0] == 1;
        ep.run();
        const auto& L = ep.log().back();
        CHECK(L.mine_strikes <= L.mine_occupancy && L.obj_strikes <= L.obj_occupancy, "entries <= occupancy");
    }
    CHECK(mines_at_launch == 0, "launched on a mine %d times", mines_at_launch);
    c.safe_launch = false;
    int unsafe = 0;
    for (uint64_t s = 0; s < 60; ++s) unsafe += Episode(c, "factored", "random", s).true_map()[c.p0] == 1;
    CHECK(unsafe > 5, "without safe_launch the launch cell should sometimes be a mine (%d)", unsafe);
}

// Objects as obstacles: the UUV never moves into an object cell, collisions
// are counted, and the RBPF (which samples the attempted cell) tracks the
// exact filter whose transition kernel now depends on the map.
static void test_objects_block() {
    std::printf("objects block motion: dynamics + rbpf ~ exact\n");
    Config c;
    c.n = 8;
    c.horizon = 80;
    c.objects_block = true;
    c.q = {0.6, 0.1, 0.3};
    int collisions = 0;
    for (uint64_t sd = 0; sd < 10; ++sd) {
        Episode ep(c, "rbpf", "random", sd);
        ep.run();
        const bool launch_obj = ep.true_map()[c.p0] == 2;
        for (size_t t = 1; t < ep.path().size(); ++t) {
            const int q = ep.path()[t];
            CHECK(ep.true_map()[q] != 2 || (launch_obj && q == c.p0), "moved into an object cell");
        }
        collisions += ep.log().back().obj_strikes;
    }
    CHECK(collisions > 0, "random walk among 30%% objects should collide");

    Config e;
    e.n = 3;
    e.r = 1;
    e.L = 3;
    e.slip = 0.2;
    e.eps = 0.1;
    e.p0 = 4;
    e.boundary = "water";
    e.objects_block = true;
    e.particles = 4000;
    Model m(e);
    double worst = 0;
    for (int ep = 0; ep < 3; ++ep) {
        auto ex = make_belief("exact", m, e.p0);
        auto pf = make_belief("rbpf", m, e.p0);
        Rng rng(700 + ep), frng(800 + ep);
        auto map = m.sample_map(rng);
        int pos = e.p0;
        for (int t = 0; t < 12; ++t) {
            const int a = rng.below(m.active_actions());
            const int att = m.sample_next(pos, a, rng);
            if (!(att != pos && map[att] == 2)) pos = att;
            Obs y = m.sample_observation(map, pos, rng);
            ex->update(a, y, frng);
            pf->update(a, y, frng);
            worst = std::max(worst, tv(ex->pos_marginal(), pf->pos_marginal()));
            worst = std::max(worst, max_abs_diff(ex->cell_marginals(), pf->cell_marginals()));
        }
    }
    std::printf("    worst rbpf error vs exact under blocking: %.4f\n", worst);
    CHECK(worst < 0.08, "rbpf too far from exact under blocking (%g)", worst);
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
    c.path_block = 1.1;  // pure sweep: no risk-avoiding detours (tested below)
    c.path_risk_weight = 0.0;
    Episode ep(c, "factored", "lawnmower", 1);
    ep.run();
    const auto& cells = ep.belief().cell_marginals();
    int unseen = 0;
    for (int k = 0; k < ep.model().num_cells; ++k)
        if (std::abs(cells[k * 3] - 1.0 / 3) < 1e-12) ++unseen;
    CHECK(unseen == 0, "%d cells never observed", unseen);

    // with the shield on it must route around mines, not park in front of
    // them. Slip off: with slip, delta=0.01 < slip/8 forbids every cell next
    // to a known mine and the UUV waits to re-localise after each move,
    // which is the model, not a routing failure.
    Config d;
    d.n = 20;
    d.horizon = 200;
    d.q = {0.9, 0.05, 0.05};
    d.shield_delta = 0.01;
    d.stay_no_slip = true;
    d.slip = 0.0;
    d.p0 = d.n * d.n / 2 + d.n / 2;
    int still = 0, steps = 0;
    for (uint64_t s = 0; s < 8; ++s) {
        Episode e(d, "rbpf", "lawnmower", 100 + s);
        e.run();
        const auto& path = e.path();
        for (size_t t = 1; t < path.size(); ++t) still += path[t] == path[t - 1], ++steps;
    }
    CHECK(still < steps / 3, "shielded lawnmower stood still %d of %d steps", still, steps);
}

// A hand-written 1-layer net (1x1 conv picking the entropy channel) must
// evaluate to the sum of normalised cell entropies.
static void test_value_net_file() {
    std::printf("value net loader + forward\n");
    const std::string path = "uuv_test_net.bin";
    {
        std::ofstream f(path, std::ios::binary);
        auto i32 = [&](int32_t v) { f.write(reinterpret_cast<char*>(&v), 4); };
        auto f32 = [&](float v) { f.write(reinterpret_cast<char*>(&v), 4); };
        f.write("UUVN", 4);
        i32(1);
        i32(kFeatureChannels);
        i32(1);
        f32(2.0f);  // out_scale
        f32(0.5f);  // out_bias
        i32(kFeatureChannels);
        i32(1);
        i32(1);
        i32(1);
        i32(0);
        for (int c = 0; c < kFeatureChannels; ++c) f32(c == 3 ? 1.0f : 0.0f);
        f32(0.0f);
    }
    Config c;
    c.n = 9;
    c.eval = "net";
    c.value_net = path;
    Model m(c);
    FactoredBelief b(m, 0);
    auto ev = make_evaluator(m);
    const double expect = 2.0 * m.num_cells + 0.5;  // uniform prior: every cell entropy = log L
    CHECK(ev && std::abs(ev->value(b) - expect) < 1e-4, "net value %g expected %g", ev ? ev->value(b) : 0.0, expect);
    std::remove(path.c_str());
}

// v2 file: trunk picks the entropy channel; head R sums it (x2), head C is
// softplus of a zero layer (ln 2 per cell, x0.1).
static void test_value_net_v2() {
    std::printf("value net v2 (two heads)\n");
    const std::string path = "uuv_test_net2.bin";
    {
        std::ofstream f(path, std::ios::binary);
        auto i32 = [&](int32_t v) { f.write(reinterpret_cast<char*>(&v), 4); };
        auto f32 = [&](float v) { f.write(reinterpret_cast<char*>(&v), 4); };
        auto layer1x1 = [&](int cin, const std::vector<float>& w, bool relu) {
            i32(cin), i32(1), i32(1), i32(1), i32(relu);
            for (float v : w) f32(v);
            f32(0.0f);
        };
        f.write("UUVN", 4);
        i32(2), i32(kFeatureChannels), i32(1);
        std::vector<float> pick(kFeatureChannels, 0.0f);
        pick[3] = 1.0f;
        layer1x1(kFeatureChannels, pick, true);
        i32(2);
        i32(0), f32(2.0f), f32(0.5f), i32(1);
        layer1x1(1, {1.0f}, false);
        i32(1), f32(0.1f), f32(0.0f), i32(1);
        layer1x1(1, {0.0f}, false);
    }
    Config c;
    c.n = 9;
    c.eval = "net";
    c.value_net = path;
    Model m(c);
    FactoredBelief b(m, 0);
    auto ev = make_evaluator(m);
    double vr = 0, vc = 0;
    ev->values(b, &vr, &vc);
    const double er = 2.0 * m.num_cells + 0.5, ec = 0.1 * m.num_cells * std::log(2.0);
    CHECK(ev->has_cost_head(), "v2 net should have a cost head");
    CHECK(std::abs(vr - er) < 1e-4 && std::abs(vc - ec) < 1e-4, "v2 heads %g %g expected %g %g", vr, vc, er, ec);
    CHECK(std::abs(ev->value(b) - (er + c.strike_mine * ec)) < 1e-3, "v2 scalarised value");
    std::remove(path.c_str());
}

// CC-POMCP: runs, the shield still binds, lambda stays in [0, max], and the
// admissible budget follows c_hat <- (c_hat - p_strike) / beta.
static void test_cc_mcts() {
    std::printf("cc-pomcp mcts\n");
    Config d;
    d.n = 12;
    d.horizon = 30;
    d.q = {0.9, 0.05, 0.05};
    d.shield_delta = 0.01;
    d.stay_no_slip = true;
    d.mcts_sims = 200;
    d.mcts_cc = true;
    d.record_root = true;
    Episode ep(d, "rbpf", "mcts", 5);
    ep.run();
    int over = 0;
    double chat = d.cc_budget;
    for (size_t t = 1; t < ep.log().size(); ++t) {
        const auto& r = ep.log()[t];
        over += r.p_strike > d.shield_delta + 1e-12;
        CHECK(r.cc_lambda >= 0 && r.cc_lambda <= d.cc_lambda_max, "lambda out of range %g", r.cc_lambda);
        chat = std::max(0.0, (chat - r.p_strike) / d.beta);
        CHECK(std::abs(r.cc_hat - chat) < 1e-9, "c_hat %g expected %g at t=%zu", r.cc_hat, chat, t);
    }
    CHECK(over <= 3, "ccmcts: %d steps above delta", over);
    const RootInfo* ri = ep.policy().root_info();
    CHECK(ri && ri->chosen >= 0 && (int)ri->child_feat.size() == Model::num_actions * kFeatureChannels * 144,
          "root info missing");
}

// Clearance mission: home known clear in prior and world, clearance product,
// and the destination planner completes an easy mission (no mines, exact
// position, no slip): clear the channel, then come home -> episode ends early.
static void test_mission() {
    std::printf("clearance mission + destination planner\n");
    Config c;
    c.n = 10;
    c.mission = true;
    c.q = {0.9, 0.05, 0.05};
    c.known_position = true;
    c.slip = 0.0;
    c.horizon = 300;
    c.world_mines = 0;
    c.world_objects = 0;
    c.lambda_move = 0.5;
    Model m(c);
    for (int k : m.home_cells()) CHECK(m.cell_prior(k)[0] == 1.0, "home prior must be empty");
    CHECK((int)m.area_cells().size() == 40, "default channel: 4 rows x 10, got %d", (int)m.area_cells().size());
    FactoredBelief fb(m, 0);
    const double expect = 40 * std::log(0.95);
    CHECK(std::abs(fb.log_clear() - expect) < 1e-9 && std::abs(log_clear(m, fb.cell_marginals()) - expect) < 1e-9,
          "log clear %g expected %g", fb.log_clear(), expect);
    Episode ep(c, "rbpf", "dest", 4);
    for (int k : m.home_cells()) CHECK(ep.true_map()[k] == 0, "home must be empty in the world");
    ep.run();
    const auto& L = ep.log().back();
    CHECK(ep.complete() && L.complete && L.cleared && L.in_home, "mission not completed (t=%d, clearance %g)",
          L.t, L.clearance);
    CHECK((int)ep.log().size() - 1 < c.horizon, "episode should end early on return");
    CHECK(L.c_term == -c.mission_reward, "terminal reward missing");
    // abstract (macro-action) planner completes the same empty-world mission
    for (bool reloc : {true, false}) {
        Config ca = c;
        ca.abs_reloc = reloc;
        Episode ea(ca, "rbpf", "abstract", 4);
        ea.run();
        const auto& La = ea.log().back();
        CHECK(ea.complete() && La.complete, "abstract (reloc=%d) did not complete (t=%d, clearance %g)", (int)reloc,
              La.t, La.clearance);
        bool kinds_ok = true;
        for (const auto& s : ea.log()) kinds_ok &= s.choice == -1 || s.choice == 1 || (s.choice >= 5 && s.choice <= 9);
        CHECK(kinds_ok, "abstract logged a non-macro choice code");
    }
    // abstract with InspectCluster + H_pos-gated Relocalize, and the base
    // policy alone (base_action), complete it too
    {
        Config ca = c;
        ca.inspect = true;
        ca.abs_inspect_cluster = true;
        ca.abs_reloc_hpos = 0.3;
        Episode ea(ca, "rbpf", "abstract", 4);
        ea.run();
        CHECK(ea.complete(), "abstract (inspect cluster) did not complete (t=%d)", ea.log().back().t);
        bool kinds_ok = true;
        for (const auto& s : ea.log()) kinds_ok &= s.choice == -1 || s.choice == 1 || (s.choice >= 5 && s.choice <= 10);
        CHECK(kinds_ok, "abstract (inspect cluster) logged a non-macro choice code");
        Episode eb(c, "rbpf", "base", 4);
        eb.run();
        CHECK(eb.complete(), "base policy did not complete (t=%d)", eb.log().back().t);
        Episode es(c, "rbpf", "base_safe", 4);
        es.run();
        CHECK(es.complete(), "base_safe policy did not complete (t=%d)", es.log().back().t);
        for (int db : {1, 2}) {
            Config cd = c;
            cd.dest_base = db;
            Episode ed(cd, "rbpf", "dest", 4);
            ed.run();  // must run; completion not required for the degraded defaults
            CHECK(!ed.log().empty(), "dest (dest_base=%d) produced no log", db);
        }
    }
}

// ======================================================================
// infinite grid (boundary = "unknown"): Stage 1 tests
// Each T runs through guarded(), so a failure or exception in one does not
// hide the others.
// ======================================================================
static void guarded(const char* name, void (*f)()) {
    const int before = failures;
    try {
        f();
    } catch (const std::exception& e) {
        ++failures;
        std::printf("  FAIL %s: unexpected exception: %s\n", name, e.what());
    }
    std::printf("  [%s] %s\n", name, failures == before ? "ok" : "FAILED");
}

static bool config_throws(const Config& c) {
    try {
        Model m(c);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static int popcount_mask(const ObsMask& mk) {
    int s = 0;
    for (int o = 0; o < ObsMask::kMaxOffsets; ++o) s += mk.test(o);
    return s;
}

// mission on a window with p0 at the centre: 3x3 home centred on p0, area rows
// +4..+7 and cols -6..+6 relative to p0
static Config inf_mission(int n, int T, int r = 3) {
    Config c;
    c.n = n;
    c.r = r;
    c.L = 3;
    c.boundary = "unknown";
    const int ci = n / 2;
    c.p0 = ci * n + ci;
    c.mission = true;
    c.home_size = 3;
    c.home_r0 = ci - 1;
    c.home_c0 = ci - 1;
    c.area_r0 = ci + 4;
    c.area_r1 = ci + 7;
    c.area_c0 = ci - 6;
    c.area_c1 = ci + 6;
    c.world_q = {0.94, 0.03, 0.03};
    c.shield_delta = 0.02;
    c.slip = 0.1;
    c.stay_no_slip = true;
    c.particles = 64;
    c.dest_horizon = 15;
    c.dest_samples = 2;
    c.horizon = T;
    return c;
}

// T1: 256-bit mask / large r
static void test_mines_in_area() {
    std::printf("world_mines_in_area\n");
    Config c;
    c.n = 20;
    c.r = 3;
    c.mission = true;
    c.q = {0.9, 0.05, 0.05};
    c.world_mines = 4;
    c.world_objects = 10;
    c.world_mines_in_area = true;
    c.area_r0 = 12, c.area_r1 = 17, c.area_c0 = 2, c.area_c1 = 17;
    Model m(c);
    CHECK((int)m.area_cells().size() == 96, "area must have 6 x 16 cells, got %d", (int)m.area_cells().size());
    int outside_objects = 0;
    for (uint64_t s = 0; s < 200; ++s) {
        Rng rng(s);
        const auto w = m.sample_world(rng);
        int mines = 0, objects = 0, bad = 0;
        for (int k = 0; k < m.num_cells; ++k) {
            mines += w[k] == 1;
            objects += w[k] == 2;
            bad += (w[k] == 1 && !m.in_area(k)) || (w[k] != 0 && m.in_home(k));
            outside_objects += w[k] == 2 && !m.in_area(k);
        }
        CHECK(mines == 4 && objects == 10 && bad == 0, "seed %d: %d mines, %d objects, %d misplaced", (int)s, mines,
              objects, bad);
    }
    CHECK(outside_objects > 0, "objects must not be confined to the area");
    const auto throws = [](const Config& x) {
        try {
            x.validate();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    Config b = c;
    b.mission = false;
    CHECK(throws(b), "needs a mission");
    b = c;
    b.world_mines = -1;
    CHECK(throws(b), "needs world_mines");
    b = c;
    b.world_mines = 97;
    CHECK(throws(b), "more mines than area cells");
}

static void test_world_scale() {
    std::printf("world_scale\n");
    Config base;
    base.n = 20;
    base.mission = true;
    base.world_mines = 4;
    base.world_objects = 8;
    base.world_mines_in_area = true;
    base.area_r0 = 13, base.area_r1 = 16, base.area_c0 = 3, base.area_c1 = 16;
    const Model m1(base);
    for (int s : {2, 3}) {
        Config c = base;
        c.n = 20 * s;
        c.p0 = (s / 2) * c.n + s / 2;
        c.home_size = base.home_size * s;
        c.area_r0 = 13 * s, c.area_r1 = 17 * s - 1, c.area_c0 = 3 * s, c.area_c1 = 17 * s - 1;
        c.world_scale = s;
        const Model m(c);
        for (uint64_t seed = 0; seed < 100; ++seed) {
            Rng ra(seed), rb(seed);
            const auto coarse = m1.sample_world(ra);
            const auto fine = m.sample_world(rb);
            int bad = 0;
            for (int k = 0; k < m.num_cells; ++k) {
                const int i = m.row(k), j = m.col(k);
                const bool centre = i % s == s / 2 && j % s == s / 2;
                bad += fine[k] != (centre ? coarse[(i / s) * 20 + j / s] : 0);
                bad += (fine[k] == 1 && !m.in_area(k)) || (fine[k] != 0 && m.in_home(k));
            }
            CHECK(bad == 0, "scale %d, seed %d: %d wrong cells", s, (int)seed, bad);
        }
        Config b = c;
        b.area_r0 += 1;
        CHECK(config_throws(b), "the area must line up with the blocks");
        b = c;
        b.home_size -= 1;
        CHECK(config_throws(b), "the home square must line up with the blocks");
        b = c;
        b.world_mines = 57;  // fits the fine area, not its 56 blocks
        CHECK(config_throws(b), "more mines than blocks in the area");
        b = c;
        b.world_mines_in_area = false;
        b.world_mines = b.world_objects = -1;
        CHECK(config_throws(b), "needs exact counts");
    }
    Config b = base;
    b.world_scale = 0;
    CHECK(config_throws(b), "world_scale 0");
}

static void test_inf_mask() {
    for (int r = 5; r <= 8; ++r) {
        Config c;
        c.n = 25;
        c.r = r;
        c.p0 = 12 * 25 + 12;
        CHECK(!config_throws(c), "r=%d must validate", r);
        Model m(c);
        const int centre = 12 * 25 + 12;
        CHECK(popcount_mask(m.mask(centre)) == m.sonar_len, "r=%d interior mask has %d bits, sonar_len %d", r,
              popcount_mask(m.mask(centre)), m.sonar_len);
    }
    {
        Config c;
        c.n = 25;
        c.r = 9;  // disk of 253 offsets: still fits the 256-bit mask
        c.p0 = 12 * 25 + 12;
        CHECK(!config_throws(c), "r=9 must validate (253 offsets <= 256)");
        c.r = 10;  // 317 offsets
        CHECK(config_throws(c), "r=10 must throw (exceeds the 256-bit offset mask)");
    }
    Config c;
    c.n = 25;
    c.r = 6;
    c.p0 = 12 * 25 + 12;
    c.horizon = 15;
    c.particles = 32;
    c.stay_no_slip = true;
    for (std::string f : {"rbpf", "factored"}) {
        Episode ep(c, f, "random", 3);
        ep.run();
        CHECK((int)ep.log().size() == c.horizon + 1, "%s r=6 episode log size %d", f.c_str(), (int)ep.log().size());
        Model m(c);
        auto b = make_belief(f, m, c.p0);
        Rng rng(5), frng(6);
        auto map = m.sample_world(rng);
        for (int s = 0; s < 3; ++s) {
            Obs y = m.sample_observation(map, c.p0, rng);
            b->update(m.stay_action(), y, frng);
        }
        const double pl = b->cell_marginals()[c.p0 * m.L + map[c.p0]];
        CHECK(pl > 0.9, "%s: launch cell marginal on its true label %g after stay scans", f.c_str(), pl);
    }
}

// T2: sensor model under "unknown"
static void test_inf_sensor() {
    Config c;
    c.n = 15;
    c.r = 3;
    c.L = 3;
    c.q = {0.7, 0.2, 0.1};
    c.p0 = 7 * 15 + 7;
    c.boundary = "unknown";
    Model m(c);
    const auto q = c.prior();
    for (int p = 0; p < m.num_cells; ++p)
        CHECK(popcount_mask(m.mask(p)) == m.sonar_len, "cell %d: mask has %d bits, expected all %d", p,
              popcount_mask(m.mask(p)), m.sonar_len);
    double worst = 0;
    for (int o = 0; o < m.sonar_len; ++o) {
        const double* d = m.outside_obs_dist(o);
        for (int y = 0; y < m.L; ++y) {
            double e = 0;
            for (int l = 0; l < m.L; ++l) e += q[l] * m.rho(o, l, y);
            worst = std::max(worst, std::abs(d[y] - e));
        }
    }
    CHECK(worst < 1e-12, "outside_obs_dist deviates from sum_l q rho by %g", worst);
    {  // "water": outside_obs_dist == rho_row(off, 0)
        Config cw = c;
        cw.boundary = "water";
        Model mw(cw);
        double w = 0;
        for (int o = 0; o < mw.sonar_len; ++o)
            for (int y = 0; y < mw.L; ++y) w = std::max(w, std::abs(mw.outside_obs_dist(o)[y] - mw.rho_row(o, 0)[y]));
        CHECK(w < 1e-12, "water outside_obs_dist != rho_row(off,0): %g", w);
    }
    // the edge carries no position information under a prior-only belief
    Rng rng(11);
    const int edge = 0 * 15 + 7, corner = 0, centre = 7 * 15 + 7;
    for (int rep = 0; rep < 5; ++rep) {
        Obs y;
        y.y.assign(m.obs_len, 0);
        for (int o = 0; o < m.obs_len; ++o) y.y[o] = (int8_t)rng.below(m.L);
        double lik[3] = {0, 0, 0};
        int idx = 0;
        for (int p : {edge, corner, centre}) {
            y.mask = m.mask(p);
            double prod = 1.0;
            for (const auto& fe : m.footprint(p)) {
                double s = 0;
                for (int l = 0; l < m.L; ++l) s += m.cell_prior(fe.cell)[l] * m.rho(fe.off, l, y.y[fe.off]);
                prod *= s;
            }
            double outp = 1.0;
            for (int o : m.outside(p)) outp *= m.outside_obs_dist(o)[y.y[o]];
            const double ol = m.outside_likelihood(p, y);
            CHECK(std::abs(ol - outp) <= 1e-12 * std::max(outp, 1e-300), "p=%d outside_likelihood %g != product %g", p,
                  ol, outp);
            lik[idx++] = prod * ol;
        }
        const double ref = lik[2];
        CHECK(std::abs(lik[0] - ref) <= 1e-12 * ref && std::abs(lik[1] - ref) <= 1e-12 * ref,
              "rep %d: P(y|p) differs edge %g corner %g centre %g", rep, lik[0], lik[1], lik[2]);
    }
}

// T3: the hashed world
static void test_inf_world() {
    auto cfg_for = [](int n) {
        Config c;
        c.n = n;
        c.r = 3;
        c.boundary = "unknown";
        c.p0 = (n / 2) * n + n / 2;
        c.world_q = {0.8, 0.1, 0.1};
        return c;
    };
    Config c21 = cfg_for(21), c41 = cfg_for(41);
    Model m21(c21), m41(c41);
    Rng r1(77), r2(77);
    uint64_t ws1 = 0, ws2 = 0;
    auto map1 = m21.sample_world(r1, &ws1);
    auto map2 = m41.sample_world(r2, &ws2);
    CHECK(ws1 == ws2, "same Rng seed must give the same world seed (%llu vs %llu)", (unsigned long long)ws1,
          (unsigned long long)ws2);
    int bad = 0, bad_out = 0, bad_overlap = 0;
    for (int i = 0; i < 21; ++i)
        for (int j = 0; j < 21; ++j) {
            if (map1[i * 21 + j] != m21.world_label(ws1, i, j)) ++bad;
            if (map2[(i + 10) * 41 + (j + 10)] != map1[i * 21 + j]) ++bad_overlap;
        }
    for (int i = 0; i < 41; ++i)
        for (int j = 0; j < 41; ++j)
            if (map2[i * 41 + j] != m41.world_label(ws2, i, j)) ++bad;
    for (int i = -8; i < 29; ++i)
        for (int j = -8; j < 29; ++j)
            if (m21.world_label(ws1, i, j) != m41.world_label(ws1, i + 10, j + 10)) ++bad_out;
    CHECK(bad == 0, "sample_world vs world_label disagree at %d cells", bad);
    CHECK(bad_overlap == 0, "n=21 and n=41 windows differ on the overlap at %d cells", bad_overlap);
    CHECK(bad_out == 0, "world_label not translation invariant at %d coordinates (incl. outside the window)", bad_out);
    {   // empirical mine fraction
        Config c = cfg_for(101);
        c.world_q = {0.96, 0.02, 0.02};
        Model m(c);
        Rng rng(5);
        uint64_t ws = 0;
        auto map = m.sample_world(rng, &ws);
        int mines = 0;
        for (int8_t v : map) mines += v == 1;
        const double N = 101.0 * 101.0, frac = mines / N, sig = std::sqrt(0.02 * 0.98 / N);
        CHECK(std::abs(frac - 0.02) < 4 * sig, "mine fraction %g, expected 0.02 +- %g", frac, 4 * sig);
    }
    {   // safe launch
        Config c = cfg_for(9);
        c.world_q = {0.3, 0.6, 0.1};
        Model m(c);
        int mines = 0;
        for (int s = 0; s < 200; ++s) {
            Rng rng(1000 + s);
            uint64_t ws = 0;
            auto map = m.sample_world(rng, &ws);
            mines += map[c.p0] == 1 || m.world_label(ws, c.p0 / 9, c.p0 % 9) == 1;
        }
        CHECK(mines == 0, "launch cell was a mine in %d of 200 worlds", mines);
    }
    {   // ws == 0 under other boundaries
        for (std::string b : {"water", "clip"}) {
            Config c = cfg_for(9);
            c.boundary = b;
            Model m(c);
            Rng rng(3);
            uint64_t ws = 123;
            m.sample_world(rng, &ws);
            CHECK(ws == 0, "world seed must be 0 under %s, got %llu", b.c_str(), (unsigned long long)ws);
        }
    }
}

// T4: window invariance ("the edge has no effect"). A failure prints the policy,
// the filter and the first diverging step; nothing is loosened silently.
static void compare_windows(const std::string& filter, const std::string& policy, uint64_t seed) {
    const int T = 25, r = 3;
    const int n1 = 2 * (T + r) + 1, n2 = n1 + 10;
    Config c1 = inf_mission(n1, T, r), c2 = inf_mission(n2, T, r);
    Episode e1(c1, filter, policy, seed), e2(c2, filter, policy, seed);
    e1.run();
    e2.run();
    const auto &l1 = e1.log(), &l2 = e2.log();
    const std::string tag = "[" + filter + "/" + policy + "]";
    CHECK(l1.size() == l2.size(), "%s log lengths differ: %d vs %d", tag.c_str(), (int)l1.size(), (int)l2.size());
    const size_t len = std::min(l1.size(), l2.size());
    int first = -1;
    for (size_t t = 0; t < len && first < 0; ++t) {
        const auto &a = l1[t], &b = l2[t];
        const int dr1 = a.true_pos / n1 - n1 / 2, dc1 = a.true_pos % n1 - n1 / 2;
        const int dr2 = b.true_pos / n2 - n2 / 2, dc2 = b.true_pos % n2 - n2 / 2;
        if (a.action != b.action || dr1 != dr2 || dc1 != dc2 || std::abs(a.clearance - b.clearance) > 1e-9) {
            first = (int)t;
            CHECK(false,
                  "%s first divergence at step %d: action %d vs %d, rel pos (%d,%d) vs (%d,%d), clearance %.12g vs %.12g",
                  tag.c_str(), first, a.action, b.action, dr1, dc1, dr2, dc2, a.clearance, b.clearance);
        }
    }
    for (size_t t = 0; t < l1.size(); ++t)
        CHECK(l1[t].edge_margin >= 0, "%s n=%d edge_margin %d < 0 at step %d", tag.c_str(), n1, l1[t].edge_margin, (int)t);
    for (size_t t = 0; t < l2.size(); ++t)
        CHECK(l2[t].edge_margin >= 0, "%s n=%d edge_margin %d < 0 at step %d", tag.c_str(), n2, l2[t].edge_margin, (int)t);
}

static void test_inf_window_invariance() {
    for (std::string f : {"rbpf", "factored"})
        for (std::string p : {"random", "lawnmower", "dest"}) compare_windows(f, p, 7);
}

// T5: home square offset
static void test_inf_home_offset() {
    Config c;
    c.n = 15;
    c.mission = true;
    c.home_size = 3;
    c.home_r0 = 6;
    c.home_c0 = 5;
    c.p0 = 7 * 15 + 6;
    c.area_r0 = 11, c.area_r1 = 13, c.area_c0 = 0, c.area_c1 = 14;
    CHECK(!config_throws(c), "shifted home square must validate");
    Model m(c);
    CHECK(m.home_cells().size() == 9, "home has %d cells", (int)m.home_cells().size());
    for (int k = 0; k < m.num_cells; ++k) {
        const int i = k / 15, j = k % 15;
        const bool home = i >= 6 && i < 9 && j >= 5 && j < 8;
        CHECK(m.in_home(k) == home, "in_home(%d) wrong", k);
        CHECK((m.cell_prior(k)[0] == 1.0) == home, "cell_prior one-hot empty iff home, cell %d", k);
    }
    {
        Config b = c;
        b.p0 = 0;
        CHECK(config_throws(b), "p0 outside the home square must throw");
        Config d = c;
        d.area_r0 = 7, d.area_r1 = 9, d.area_c0 = 5, d.area_c1 = 9;
        CHECK(config_throws(d), "area overlapping the home square must throw");
    }
    {   // default home unchanged
        Config d;
        d.n = 10;
        d.mission = true;
        Model md(d);
        CHECK(md.home_cells().size() == 9 && md.in_home(0) && md.in_home(2 * 10 + 2) && !md.in_home(3 * 10 + 3),
              "default home square must stay the top-left 3x3");
    }
    {   // the hashed world respects the home square
        Config u = inf_mission(21, 10);
        Model mu(u);
        int bad = 0;
        for (int s = 0; s < 20; ++s) {
            Rng rng(50 + s);
            uint64_t ws = 0;
            auto map = mu.sample_world(rng, &ws);
            for (int k : mu.home_cells()) bad += map[k] != 0 || mu.world_label(ws, k / 21, k % 21) != 0;
        }
        CHECK(bad == 0, "home cells must be empty in the true world (%d violations)", bad);
    }
}

// T6: validation
static void test_inf_validation() {
    Config c = inf_mission(21, 10);
    CHECK(!config_throws(c), "baseline unknown mission with explicit area must validate");
    {
        Config b = c;
        b.mission = false;
        b.world_mines = 5;
        CHECK(config_throws(b), "unknown + world_mines must throw");
        b.world_mines = -1;
        b.world_objects = 2;
        CHECK(config_throws(b), "unknown + world_objects must throw");
    }
    {
        Config b = c;
        b.area_r0 = b.area_r1 = b.area_c0 = b.area_c1 = -1;
        CHECK(config_throws(b), "unknown + mission without explicit area must throw");
        Config d = c;
        d.area_c1 = -1;
        CHECK(config_throws(d), "unknown + mission with a partly set area must throw");
    }
    {
        Config b = c;
        b.boundary = "bogus";
        CHECK(config_throws(b), "boundary bogus must throw");
    }
}

// T7: edge_margin
static void test_inf_edge_margin() {
    for (std::string bnd : {"unknown", "clip"}) {
        Config c;
        c.n = 13;
        c.r = 3;
        c.boundary = bnd;
        c.p0 = 6 * 13 + 6;
        c.horizon = 3;
        c.slip = 0.0;
        Episode ep(c, "factored", "random", 1);
        ep.run();
        const int expect = ep.model().edge_distance(c.p0) - c.r;
        CHECK(!ep.log().empty() && ep.log()[0].edge_margin == expect, "%s: t=0 edge_margin %d, expected %d", bnd.c_str(),
              ep.log().empty() ? -999 : ep.log()[0].edge_margin, expect);
    }
    Config c;
    c.n = 13;
    c.r = 3;
    c.boundary = "unknown";
    c.p0 = 6 * 13 + 6;
    c.horizon = 30;
    int negative = 0;
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        Episode ep(c, "factored", "random", seed);
        ep.run();
        CHECK(!ep.log().empty() && ep.log()[0].edge_margin == ep.model().edge_distance(c.p0) - c.r,
              "seed %d: t=0 edge_margin", (int)seed);
        for (const auto& s : ep.log()) {
            CHECK(s.edge_margin <= ep.model().edge_distance(s.true_pos) - c.r,
                  "seed %d t=%d: edge_margin %d exceeds edge_distance(true_pos) - r = %d", (int)seed, s.t, s.edge_margin,
                  ep.model().edge_distance(s.true_pos) - c.r);
            negative += s.edge_margin < 0;
        }
    }
    CHECK(negative > 0, "edge_margin never went negative on the small window");
}

// T8: large-r smoke + determinism
static void test_inf_large_r() {
    Config c = inf_mission(41, 30, 6);
    Episode a(c, "rbpf", "dest", 9), b(c, "rbpf", "dest", 9);
    a.run();
    b.run();
    CHECK(!a.log().empty(), "r=6 run produced no log");
    CHECK(a.log().size() == b.log().size(), "r=6 repeat runs differ in length");
    const size_t len = std::min(a.log().size(), b.log().size());
    for (size_t t = 0; t < len; ++t)
        if (a.log()[t].action != b.log()[t].action || a.log()[t].true_pos != b.log()[t].true_pos) {
            CHECK(false, "r=6 repeat runs diverge at step %d", (int)t);
            break;
        }
}

// live view: snapshots round-trip, damaged files are rejected, and writing
// them does not change the run
static void test_snapshot() {
    std::printf("snapshots (live view)\n");
    Config c;
    c.n = 12;
    c.horizon = 15;
    c.q = {0.9, 0.05, 0.05};
    c.mission = true;
    c.particles = 50;
    c.dest_horizon = 10;
    const std::string path = "uuv_test_snapshot.frame";
    Episode plain(c, "rbpf", "dest", 4), live(c, "rbpf", "dest", 4);
    plain.run();
    run_until(live, 5, path, 0.0);
    Snapshot a, b;
    CHECK(load_snapshot(path, b) && b.t == live.t(), "snapshot at t=5");
    run_until(live, c.horizon, path, 0.0);
    CHECK(plain.path() == live.path(), "snapshots changed the path");
    CHECK(plain.belief().cell_marginals() == live.belief().cell_marginals(), "snapshots changed the belief");
    capture(live, a);
    CHECK(load_snapshot(path, b), "final snapshot");
    CHECK(b.done && b.t == a.t && b.n == a.n && b.seed == a.seed && b.policy == a.policy, "scalars");
    CHECK(b.map == a.map && b.path == a.path && b.pos == a.pos && b.cells == a.cells, "maps");
    CHECK(b.particles == a.particles && b.home == a.home && b.footprint == a.footprint, "lists");
    CHECK(b.ham_hist == a.ham_hist && b.rec.hamming == a.rec.hamming, "metrics");

    std::string buf;
    {
        std::ifstream f(path, std::ios::binary);
        buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    auto rejected = [&](const std::string& content) {
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f << content;
        }
        Snapshot s;
        s.t = -7;
        return !load_snapshot(path, s) && s.t == -7;
    };
    CHECK(rejected(""), "empty file");
    CHECK(rejected(buf.substr(0, buf.size() / 2)), "truncated file");
    CHECK(rejected(buf + "x"), "trailing bytes");
    CHECK(rejected("X" + buf.substr(1)), "wrong header");
    a.true_pos = a.n * a.n;
    CHECK(save_snapshot(a, path) && !load_snapshot(path, b), "position outside the grid");
    std::remove(path.c_str());
    CHECK(!load_snapshot(path, b), "missing file");
    // an unwritable path must not stop the run
    Episode bad(c, "rbpf", "dest", 4);
    run_until(bad, 3, "no_such_folder/x.frame", 0.0);
    CHECK(bad.t() == 3, "run stopped at %d", bad.t());
}

// GOSPA tracking must not change the run
static void test_gospa() {
    std::printf("gospa tracking\n");
    Config c;
    c.n = 14;
    c.horizon = 25;
    c.q = {0.9, 0.05, 0.05};
    c.mission = true;
    c.particles = 50;
    c.dest_horizon = 15;
    c.shield_delta = 0.02;
    Episode plain(c, "rbpf", "dest", 4), ep(c, "rbpf", "dest", 4);
    plain.run();
    GospaOptions o;
    o.every = 5, o.samples = 10;
    CHECK(ep.track_gospa(o), "tracking");
    ep.run();
    CHECK(plain.path() == ep.path(), "tracking changed the path");
    CHECK(plain.belief().cell_marginals() == ep.belief().cell_marginals(), "tracking changed the belief");
    CHECK(ep.gospa_scores().front().t == 0 && ep.gospa_scores().back().t == ep.t(), "gospa times");
    c.q = {};  // uniform prior, n = 20: about 133 expected mines
    c.n = 20;
    Episode dense(c, "rbpf", "dest", 4);
    CHECK(!dense.track_gospa(o) && dense.gospa_scores().empty(), "dense maps are not tracked");
    const Gospa g = gospa({{5, 5}, {10, 10}, {3, 15}}, {{5, 6}, {10, 10}, {18, 2}}, 2);
    CHECK(g.total == 3 && g.loc == 1 && g.missed == 1 && g.extra == 1, "gospa example");
}

static void test_infinite_grid() {
    std::printf("infinite grid (boundary=unknown)\n");
    guarded("T1 mask / large r", test_inf_mask);
    guarded("T2 sensor model", test_inf_sensor);
    guarded("T3 hashed world", test_inf_world);
    guarded("T4 window invariance", test_inf_window_invariance);
    guarded("T5 home offset", test_inf_home_offset);
    guarded("T6 validation", test_inf_validation);
    guarded("T7 edge_margin", test_inf_edge_margin);
    guarded("T8 large r smoke", test_inf_large_r);
}

static void test_seabed() {
    std::printf("seabed and depth sensor\n");
    Config c;  // sparse world, default mission layout (never the map drawn from q)
    c.n = 20;
    c.q = {0.9, 0.05, 0.05};
    c.mission = true;
    c.area_r0 = 13, c.area_r1 = 16, c.area_c0 = 3, c.area_c1 = 16;
    c.world_mines = 4, c.world_objects = 8, c.world_mines_in_area = true;
    c.horizon = 30;
    {  // off: no seabed, no depth reading, likelihood factor 1
        Model m(c);
        Rng r(1);
        std::vector<int8_t> map(m.num_cells, 0);
        CHECK(m.seabed().empty(), "seabed present without cfg.seabed");
        CHECK(std::isnan(m.sample_observation(map, 0, r).depth), "depth reading without depth_obs");
        CHECK(m.depth_likelihood(0, 12.0) == 1.0, "depth likelihood != 1 without depth_obs");
    }
    c.seabed = true;
    const double span = c.depth_deep - c.depth_shore;
    {  // per-seed seabed: deterministic, differs between seeds, explicit seed wins
        Episode a(c, "factored", "random", 3), b(c, "factored", "random", 3), d(c, "factored", "random", 4);
        CHECK(a.model().seabed() == b.model().seabed(), "same seed, different seabed");
        CHECK(a.model().seabed() != d.model().seabed(), "different seeds, same seabed");
        CHECK(a.model().cfg().seabed_seed >= 0, "seabed_seed not derived");
        Config e = c;
        e.seabed_seed = a.model().cfg().seabed_seed;
        Episode f(e, "factored", "random", 99);
        CHECK(f.model().seabed() == a.model().seabed(), "explicit seabed_seed ignored");
        Config off = c;
        off.seabed = false;
        Episode g(off, "factored", "random", 3);
        CHECK(g.true_map() == a.true_map(), "the seabed changed the mine map");
    }
    for (uint64_t s = 1; s <= 8; ++s) {  // shape: shallow shore, deep middle, not just a function of edge distance
        const auto d = Model::make_seabed(c, s);
        double edge = 0, mid = 0, lo = 1e9;
        int ne = 0, nm = 0;
        std::vector<double> ring;  // cells at edge distance 4
        for (int i = 0; i < c.n; ++i)
            for (int j = 0; j < c.n; ++j) {
                const int e = std::min(std::min(i, j), std::min(c.n - 1 - i, c.n - 1 - j));
                const double v = d[i * c.n + j];
                lo = std::min(lo, v);
                if (e == 0) edge += v, ++ne;
                if (e >= 7) mid += v, ++nm;
                if (e == 4) ring.push_back(v);
            }
        edge /= ne, mid /= nm;
        double rm = 0, rv = 0;
        for (double v : ring) rm += v;
        rm /= ring.size();
        for (double v : ring) rv += (v - rm) * (v - rm);
        const double rsd = std::sqrt(rv / ring.size());
        CHECK(mid > edge + 0.4 * span, "seed %llu: middle %.1f m not deeper than shore %.1f m", (unsigned long long)s, mid, edge);
        CHECK(lo >= 0.5 * c.depth_shore - 1e-12, "seed %llu: depth %.2f below the floor", (unsigned long long)s, lo);
        CHECK(rsd > 0.03 * span, "seed %llu: depth along a ring too uniform (sd %.2f m)", (unsigned long long)s, rsd);
    }
    {  // the same field on a 2x finer grid: each coarse cell ~ the mean of its 4 fine cells
        Config f = c;
        f.n = 40;
        const auto a = Model::make_seabed(c, 5), b = Model::make_seabed(f, 5);
        double err = 0;
        for (int i = 0; i < c.n; ++i)
            for (int j = 0; j < c.n; ++j) {
                double m = 0;
                for (int di = 0; di < 2; ++di)
                    for (int dj = 0; dj < 2; ++dj) m += b[(2 * i + di) * f.n + 2 * j + dj] / 4;
                err += std::abs(m - a[i * c.n + j]);
            }
        err /= c.n * c.n;
        CHECK(err < 0.03 * span, "finer grid gives another seabed (mean diff %.2f m)", err);
    }
    c.depth_obs = true;
    {  // depth channel: sonar draws unchanged, reading centred on min(seabed, depth_max)
        Config off = c;
        off.depth_obs = false;
        Model m(c), m0(off);
        std::vector<int8_t> map(m.num_cells, 0);
        map[45] = 1;
        Rng r1(7), r2(7);
        const Obs y = m.sample_observation(map, 44, r1), y0 = m0.sample_observation(map, 44, r2);
        CHECK(y.y == y0.y, "depth_obs changed the sonar readings");
        CHECK(!std::isnan(y.depth), "no depth reading with depth_obs");
        int deep = -1, shallow = -1;
        for (int k = 0; k < m.num_cells; ++k) {
            if (m.seabed()[k] > c.depth_max + 3 && deep < 0) deep = k;
            if (m.seabed()[k] < c.depth_max - 15 && shallow < 0) shallow = k;
        }
        CHECK(deep >= 0 && shallow >= 0, "seabed has no cells beyond / well above depth_max");
        if (deep >= 0 && shallow >= 0) {
            Rng r(3);
            double md = 0, ms = 0;
            const int N = 4000;
            for (int i = 0; i < N; ++i) md += m.sample_depth(deep, r) / N, ms += m.sample_depth(shallow, r) / N;
            CHECK(std::abs(md - c.depth_max) < 0.1, "deep cell reads %.2f, not depth_max %.1f", md, c.depth_max);
            CHECK(std::abs(ms - m.seabed()[shallow]) < 0.1, "shallow cell reads %.2f, seabed %.2f", ms, m.seabed()[shallow]);
            CHECK(m.depth_likelihood(shallow, m.seabed()[shallow]) > 1e3 * m.depth_likelihood(deep, m.seabed()[shallow]),
                  "depth reading doesn't separate a shallow from a deep cell");
        }
    }
    {  // episodes run with the depth reading, for both filters
        for (const char* fil : {"rbpf", "factored"}) {
            Config e = c;
            e.particles = 64;
            Episode ep(e, fil, "random", 2);
            ep.run();
            bool ok = true;
            for (const auto& rec : ep.log()) ok = ok && std::isfinite(rec.msee_pos) && !std::isnan(rec.depth);
            CHECK(ok, "%s: NaN in the log with depth_obs", fil);
        }
    }
}

static void test_magnetometer() {
    std::printf("magnetometer\n");
    Config c;  // sparse world, default mission layout
    c.n = 20;
    c.q = {0.9, 0.05, 0.05};
    c.mission = true;
    c.area_r0 = 13, c.area_r1 = 16, c.area_c0 = 3, c.area_c1 = 16;
    c.world_mines = 4, c.world_objects = 8, c.world_mines_in_area = true;
    c.horizon = 30;
    c.particles = 64;
    Config on = c;
    on.mag_map = on.mag_mines = true;
    {  // off: no reading; on: same world and same sonar readings
        Episode a(c, "factored", "random", 3), b(on, "factored", "random", 3);
        CHECK(std::isnan(a.last_obs().mag), "reading without the magnetometer");
        CHECK(!std::isnan(b.last_obs().mag), "no reading with the magnetometer");
        CHECK(a.true_map() == b.true_map(), "the magnetometer changed the mine map");
        for (int t = 0; t < 10; ++t) {
            a.step_with(t % 9), b.step_with(t % 9);
            CHECK(a.true_pos() == b.true_pos() && a.last_obs().y == b.last_obs().y, "the magnetometer changed step %d", t);
        }
    }
    {  // background: sd close to mag_map_sd, differs between episodes
        double v = 0;
        int cnt = 0;
        for (int s = 0; s < 40; ++s) {
            Config e = on;
            e.mag_seed = s;
            const Model m(e);
            for (int k = 0; k < m.num_cells; ++k) v += m.mag_map(k) * m.mag_map(k), ++cnt;
        }
        const double sd = std::sqrt(v / cnt);
        CHECK(std::abs(sd - on.mag_map_sd) < 0.15 * on.mag_map_sd, "background sd %.1f nT, not %.1f", sd, on.mag_map_sd);
    }
    {  // map error: the agent's map stays, the true field moves by about mag_map_err_sd, the agent's variance grows by it
        double v = 0;
        int cnt = 0;
        for (int s = 0; s < 40; ++s) {
            Config e = on, z = on;
            e.mag_seed = z.mag_seed = s;
            e.mag_map_err_sd = 20;
            const Model m(e), m0(z);
            CHECK(m.mag_background() == m0.mag_background(), "the map error changed the agent's map");
            CHECK(m0.true_background() == m0.mag_background(), "true field differs from the map without an error");
            CHECK(std::abs(m.mag_map_var(50) - m0.mag_map_var(50) - 400) < 1e-9, "the agent ignores the map error");
            const auto t = m.true_background();
            for (int k = 0; k < m.num_cells; ++k) v += std::pow(t[k] - m.mag_map(k), 2), ++cnt;
        }
        CHECK(std::abs(std::sqrt(v / cnt) - 20) < 3, "map error sd %.1f nT, not 20", std::sqrt(v / cnt));
    }
    {  // dipole straight below, tiny cells: 100 (3 cos^2 - 1) M / h^3 nT, cos = down part of Earth's field
        Config e = on;
        e.cell_m = 1e-3;
        const Model m(e);
        const double cos2 = 2500.0 / (18.0 * 18 + 16 + 2500);
        const double want = 100.0 * (3 * cos2 - 1) * e.mag_moment_mine / std::pow(e.mag_height, 3);
        for (const auto& f : m.mag_footprint(210))
            if (f.cell == 210) CHECK(std::abs(f.g * e.mag_moment_mine - want) < 0.01 * want, "dipole %.2f, not %.2f nT", f.g * e.mag_moment_mine, want);
    }
    {  // likelihood: integrates to 1 over the reading, and matches the sampler
        const Model m(on);
        const int q = 210;
        std::vector<double> cells((size_t)m.mag_slots() * m.L);
        for (int s = 0; s < m.mag_slots(); ++s)
            for (int l = 0; l < m.L; ++l) cells[s * m.L + l] = m.prior()[l];
        const MagDrift d{5.0, 100.0};
        double Z = 0, mean = 0, sq = 0;
        for (double z = -499.75; z < 500; z += 0.5) {
            MagPosterior p;
            mag_eval(m, q, m.mag_map(q) + z, cells.data(), d, 4, p);
            // without the flat outlier part, which is exactly mag_outlier over this range
            const double f = (p.lik - on.mag_outlier / 1000.0) * 0.5 / (1 - on.mag_outlier);
            Z += f, mean += f * z, sq += f * z * z;
        }
        CHECK(std::abs(Z - 1) < 0.01, "likelihood integrates to %.4f", Z);
        Rng r(5);
        double ms = 0, ss = 0;
        const int N = 40000;
        for (int i = 0; i < N; ++i) {
            const auto map = m.sample_map(r);
            const double z = m.sample_mag(q, {m.true_background(), m.sample_moments(map, r), 5.0 + 10.0 * r.normal()}, r) - m.mag_map(q);
            ms += z / N, ss += z * z / N;
        }
        const double s1 = std::sqrt(sq - mean * mean), s2 = std::sqrt(ss - ms * ms);
        CHECK(std::abs(mean - ms) < 1.0 && std::abs(s1 - s2) < 0.05 * s2, "model %.1f +- %.1f, sampler %.1f +- %.1f nT", mean, s1, ms, s2);
    }
    // sonar_class only changes which contact label is read, not whether there is one
    {
        Config s;
        s.sonar_class = 0;
        const Model a(Config{}), m(s);
        for (int o = 0; o < m.obs_len; ++o) {
            CHECK(std::abs(m.rho(o, 1, 1) - m.rho(o, 2, 1)) < 1e-12 && std::abs(m.rho(o, 1, 2) - m.rho(o, 2, 2)) < 1e-12,
                  "sonar_class=0 still separates mines from objects at offset %d", o);
            for (int t = 0; t < 3; ++t) CHECK(std::abs(m.rho(o, t, 0) - a.rho(o, t, 0)) < 1e-12, "sonar_class changed detection");
        }
    }
    // dest_check: with a sonar that can't classify, dest goes near contacts and resolves some
    {
        Config c;
        c.q = {0.9, 0.05, 0.05};
        c.stay_no_slip = c.mission = true;
        c.shield_delta = 0.02;
        c.r = 8, c.sonar_class = 0, c.mag_range = 2;
        c.area_r0 = 13, c.area_r1 = 16, c.area_c0 = 3, c.area_c1 = 16;
        c.world_mines = 4, c.world_objects = 8, c.world_mines_in_area = true;
        c.known_position = true, c.horizon = 150;
        c.mag_mines = c.dest_check = true;
        c.mag_drift_sd = 0;
        Episode ep(c, "rbpf", "dest", 7);
        ep.run();
        int checks = 0, declared = 0;
        for (const auto& r : ep.log()) checks += r.choice == 5;
        const auto cells = ep.belief().cell_marginals();
        for (int k = 0; k < ep.model().num_cells; ++k)
            declared += ep.true_map()[k] == 1 && cells[k * 3 + 1] >= c.declare_p;
        CHECK(checks > 0 && declared >= 2, "dest_check: %d check steps, %d of 4 mines declared", checks, declared);
        // mine_trigger < 1: it may pass above contacts; strikes are then rare
        c.mine_trigger = 0.01, c.strike_obj = 0;
        int above = 0, strikes = 0;
        for (const uint64_t seed : {7, 8, 9}) {
            Episode over(c, "rbpf", "dest", seed);
            over.run();
            above += over.log().back().mine_occupancy, strikes += over.log().back().mine_strikes;
        }
        CHECK(above > 0 && strikes <= above, "mine_trigger=0.01: %d steps above mines, %d strikes", above, strikes);
        const Model mo(c);
        const FactoredBelief fb(mo, c.p0);
        Config c1 = c;
        c1.mine_trigger = 1;
        const Model m1(c1);
        const FactoredBelief f1(m1, c.p0);
        for (int a = 0; a < 9; ++a)
            CHECK(std::abs(strike_prob(mo, fb, a) - 0.01 * strike_prob(m1, f1, a)) < 1e-12, "strike_prob doesn't scale with mine_trigger");
        c.mine_trigger = 0;
        Episode never(c, "rbpf", "dest", 7);
        never.run();
        CHECK(never.log().back().mine_strikes == 0, "mine_trigger=0 still gave a strike");
        c.mag_mines = false;
        bool threw = false;
        try { c.validate(); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "dest_check without mag_mines must be rejected");
    }
    // Filters against the exact belief on a tiny grid. With the kernel cut to
    // the UUV's own cell the cells stay independent given the path, so the rbpf
    // must converge to the exact belief. With the full kernel it is approximate.
    for (const int range : {0, 3}) {
        Config e = tiny(false);
        e.boundary = "water";
        e.q = {0.9, 0.1};
        e.particles = 4000;
        e.mag_map = e.mag_mines = true;
        e.mag_range = range;
        if (!range) e.mag_drift_sd = 0;  // the exact belief merges the drifts of paths that meet
        const Model m(e);
        double pos_err = 0, cell_err = 0, pos_gain = 0;
        int cnt = 0;
        for (int ep = 0; ep < 5; ++ep) {
            auto ex = make_belief("exact", m, e.p0), pf = make_belief("rbpf", m, e.p0), no = make_belief("exact", m, e.p0);
            Rng rng(100 + ep), frng(200 + ep);
            const auto map = m.sample_map(rng);
            MagTruth truth;
            truth.moments = m.sample_moments(map, rng);
            truth.background = m.true_background();
            int pos = e.p0;
            for (int t = 0; t < 10; ++t, ++cnt) {
                const int a = rng.below(m.active_actions());
                pos = m.sample_next(pos, a, rng);
                truth.drift = m.sample_drift(truth.drift, rng);
                Obs y = m.sample_observation(map, pos, rng, 0, 0, &truth);
                ex->update(a, y, frng), pf->update(a, y, frng);
                y.mag = std::nan("");
                no->update(a, y, frng);
                pos_err += tv(ex->pos_marginal(), pf->pos_marginal());
                cell_err += max_abs_diff(ex->cell_marginals(), pf->cell_marginals());
                pos_gain += tv(ex->pos_marginal(), no->pos_marginal());
            }
        }
        std::printf("    kernel %d: rbpf vs exact, position %.4f, worst cell %.4f; the reading moves the position belief by %.4f\n",
                    range, pos_err / cnt, cell_err / cnt, pos_gain / cnt);
        CHECK(pos_err / cnt < (range ? 0.08 : 0.03), "kernel %d: position error %g", range, pos_err / cnt);
        CHECK(range || cell_err / cnt < 0.03, "kernel 0: cell error %g", cell_err / cnt);
        CHECK(pos_gain / cnt > 0.1, "kernel %d: the reading has no effect on the position (%g)", range, pos_gain / cnt);
    }
    for (const char* fil : {"rbpf", "factored"})  // episodes, every planner that simulates readings
        for (const char* pol : {"random", "greedy", "dest", "abstract"}) {
            Config e = on;
            e.horizon = 6;
            e.shield_delta = 0.02;
            e.dest_horizon = 10, e.dest_samples = 1, e.abs_sims = 20, e.abs_scenarios = 2;
            Episode ep(e, fil, pol, 2), ep2(e, fil, pol, 2);
            ep.run(), ep2.run();
            bool ok = true;
            for (const auto& rec : ep.log()) ok = ok && std::isfinite(rec.msee_pos) && std::isfinite(rec.H_fact) && std::isfinite(rec.mag);
            CHECK(ok, "%s/%s: NaN in the log with the magnetometer", fil, pol);
            CHECK(ep.path() == ep2.path(), "%s/%s: same seed, different run", fil, pol);
        }
}

int main() {
    test_magnetometer();
    test_seabed();
    test_model();
    test_known_position_agreement();
    test_inspect();
    test_rbpf_vs_exact();
    test_sample_map();
    test_open_water();
    test_joint_safety();
    test_stay_and_shield();
    test_launch_and_strike_counting();
    test_objects_block();
    test_policies_and_episode();
    test_lawnmower_coverage();
    test_value_net_file();
    test_value_net_v2();
    test_cc_mcts();
    test_mission();
    test_mines_in_area();
    test_world_scale();
    test_snapshot();
    test_gospa();
    test_infinite_grid();
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
