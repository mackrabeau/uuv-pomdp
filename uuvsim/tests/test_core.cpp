// Minimal self-contained tests (no framework). Run: ./uuv_tests
#include <cmath>
#include <cstdint>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "uuv/belief.hpp"
#include "uuv/episode.hpp"
#include "uuv/evaluator.hpp"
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
    // to a known mine and the UUV waits to re-localise after each move
    // (paper.md §5k), which is the model, not a routing failure.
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

int main() {
    test_model();
    test_known_position_agreement();
    test_inspect();
    test_rbpf_vs_exact();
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
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
