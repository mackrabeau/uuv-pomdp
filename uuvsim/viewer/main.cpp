// uuv_viz -- live viewer for the UUV mine-countermeasures POMDP.
//
// Left: the true world (mines, objects, the UUV, its sensor footprint, trail).
// Right: what the UUV believes -- each cell shaded by its label marginals,
// plus the cloud of position hypotheses (particles).
//
// The simulation runs on a worker thread so planning never stalls the UI.
//
//   uuv_viz [--policy mcts|rh|greedy|lawnmower|random] [--filter rbpf|factored]
//           [--seed 1] [--speed 8] [--<any Config field> value ...]
//   headless capture (used for testing):  --screenshot out.png --auto_steps 60
//
// Keys: SPACE play/pause   RIGHT step   R restart   N new map   P policy
//       F filter   K known-position   M belief view   T truth overlay
//       UP/DOWN speed   S screenshot   H help

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "raylib.h"
#include "uuv/cli.hpp"
#include "uuv/episode.hpp"

namespace {

// ---------------------------------------------------------------- palette
const Color kBgTop = {11, 26, 46, 255};
const Color kBgBottom = {5, 13, 25, 255};
const Color kPanel = {15, 34, 56, 255};
const Color kPanelEdge = {35, 62, 92, 255};
const Color kText = {232, 238, 245, 255};
const Color kText2 = {159, 179, 200, 255};
const Color kText3 = {104, 126, 150, 255};
const Color kWater = {24, 72, 120, 255};
const Color kWaterDeep = {17, 52, 92, 255};
const Color kMine = {227, 73, 72, 255};
const Color kObject = {217, 181, 122, 255};
const Color kUnknown = {84, 96, 112, 255};
const Color kSensor = {95, 212, 255, 255};
const Color kUUV = {255, 207, 63, 255};
const Color kGood = {27, 175, 122, 255};

Color lerp(Color a, Color b, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return {(unsigned char)(a.r + (b.r - a.r) * t), (unsigned char)(a.g + (b.g - a.g) * t),
            (unsigned char)(a.b + (b.b - a.b) * t), (unsigned char)(a.a + (b.a - a.a) * t)};
}

// ---------------------------------------------------------------- shared state
struct Snapshot {
    bool valid = false;
    std::string error;
    int n = 0, L = 3, t = 0, horizon = 0, true_pos = 0, last_action = -1, fallbacks = 0, particles_k = 0;
    std::string policy, filter, eval;
    bool known = false;
    uint64_t seed = 0;
    std::vector<int8_t> map;
    std::vector<int> path;
    std::vector<double> pos, cells;
    std::vector<std::pair<int, double>> particles;
    std::vector<int> footprint;  // cells observed at the last step
    uuv::StepRecord rec;
    std::vector<float> ham_hist, pos_hist, cost_hist;
};

struct Shared {
    std::mutex mu;
    Snapshot snap;
    std::atomic<bool> playing{false}, quit{false};
    std::atomic<int> step_requests{0};
    std::atomic<float> speed{8.0f};  // steps per second
    // reset request (guarded by mu)
    bool reset = true;
    uuv::Config cfg;
    std::string policy = "mcts", filter = "rbpf";
    uint64_t seed = 1;
};

void publish(Shared& sh, const uuv::Episode& ep, Snapshot& s) {
    const auto& m = ep.model();
    s.valid = true;
    s.error.clear();
    s.n = m.n;
    s.L = m.L;
    s.t = ep.t();
    s.horizon = m.cfg().horizon;
    s.true_pos = ep.true_pos();
    s.map = ep.true_map();
    s.path = ep.path();
    s.pos = ep.belief().pos_marginal();
    s.cells = ep.belief().cell_marginals();
    ep.belief().particles(s.particles);
    s.fallbacks = ep.belief().fallbacks();
    s.rec = ep.log().back();
    s.last_action = s.rec.action;
    s.policy = ep.policy().name();
    s.filter = ep.belief().name();
    s.known = m.cfg().known_position;
    s.eval = m.cfg().eval;
    s.particles_k = m.cfg().particles;
    s.seed = ep.seed();
    s.footprint.clear();
    if (ep.t() > 0)
        for (const auto& fe : m.footprint(ep.true_pos())) s.footprint.push_back(fe.cell);
    s.ham_hist.clear();
    s.pos_hist.clear();
    s.cost_hist.clear();
    for (const auto& r : ep.log()) {
        s.ham_hist.push_back((float)r.hamming);
        s.pos_hist.push_back((float)r.msee_pos);
        s.cost_hist.push_back((float)r.disc_cost);
    }
    std::lock_guard<std::mutex> lk(sh.mu);
    sh.snap = s;
}

void worker(Shared& sh) {
    std::unique_ptr<uuv::Episode> ep;
    Snapshot local;
    auto last = std::chrono::steady_clock::now();
    while (!sh.quit) {
        bool do_reset = false;
        uuv::Config cfg;
        std::string pol, fil;
        uint64_t seed = 0;
        {
            std::lock_guard<std::mutex> lk(sh.mu);
            if (sh.reset) {
                do_reset = true;
                sh.reset = false;
                cfg = sh.cfg;
                pol = sh.policy;
                fil = sh.filter;
                seed = sh.seed;
            }
        }
        if (do_reset) {
            try {
                ep = std::make_unique<uuv::Episode>(cfg, fil, pol, seed);
                publish(sh, *ep, local);
            } catch (const std::exception& e) {
                ep.reset();
                std::lock_guard<std::mutex> lk(sh.mu);
                sh.snap.valid = false;
                sh.snap.error = e.what();
            }
        }
        const auto now = std::chrono::steady_clock::now();
        const double since = std::chrono::duration<double>(now - last).count();
        bool want = false;
        if (sh.step_requests > 0) {
            --sh.step_requests;
            want = true;
        } else if (sh.playing && since >= 1.0 / sh.speed) {
            want = true;
        }
        if (ep && want && !ep->done()) {
            last = now;
            ep->step();
            publish(sh, *ep, local);
            if (ep->done()) sh.playing = false;
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
}

// ---------------------------------------------------------------- drawing
struct GridView {
    float x, y, cell;
    int n;
    Vector2 center(int k) const {
        return {x + (k % n + 0.5f) * cell, y + (k / n + 0.5f) * cell};
    }
    Rectangle rect(int k) const { return {x + (k % n) * cell, y + (k / n) * cell, cell, cell}; }
};

void draw_mine(Vector2 c, float r) {
    for (int i = 0; i < 8; ++i) {
        const float a = i * PI / 4;
        DrawLineEx({c.x + cosf(a) * r * 0.55f, c.y + sinf(a) * r * 0.55f}, {c.x + cosf(a) * r, c.y + sinf(a) * r},
                   std::max(1.0f, r * 0.16f), kMine);
    }
    DrawCircleV(c, r * 0.62f, kMine);
    DrawCircleV({c.x - r * 0.2f, c.y - r * 0.2f}, r * 0.16f, ColorAlpha(WHITE, 0.55f));
}

void draw_object(Vector2 c, float r) {
    DrawEllipse((int)c.x, (int)(c.y + r * 0.1f), r * 0.85f, r * 0.6f, kObject);
    DrawEllipse((int)(c.x - r * 0.2f), (int)(c.y - r * 0.05f), r * 0.35f, r * 0.22f, ColorAlpha(WHITE, 0.25f));
}

void draw_uuv(Vector2 c, float cell, int di, int dj, float time) {
    // heading from the last action; (di, dj) = (row, col) so screen = (dj, di)
    float ang = 0;
    if (di != 0 || dj != 0) ang = atan2f((float)di, (float)dj);
    const float len = cell * 0.42f, wid = cell * 0.17f;
    const Vector2 f = {cosf(ang), sinf(ang)}, s = {-f.y, f.x};
    auto P = [&](float a, float b) { return Vector2{c.x + f.x * a + s.x * b, c.y + f.y * a + s.y * b}; };
    DrawCircleV(c, cell * 0.48f, ColorAlpha(kUUV, 0.12f + 0.05f * sinf(time * 4)));
    DrawLineEx(P(-len, 0), P(len * 0.7f, 0), wid * 2, kUUV);
    DrawCircleV(P(len * 0.7f, 0), wid, kUUV);
    DrawCircleV(P(-len, 0), wid, kUUV);
    DrawTriangle(P(-len * 1.15f, wid * 1.3f), P(-len * 1.15f, -wid * 1.3f), P(-len * 0.75f, 0), kUUV);
    DrawCircleV(P(len * 0.55f, 0), wid * 0.5f, ColorAlpha(BLACK, 0.45f));
}

void draw_true_map(const Snapshot& s, const GridView& g, float time, bool trail) {
    for (int k = 0; k < s.n * s.n; ++k) {
        const int i = k / s.n, j = k % s.n;
        const float wave = 0.5f + 0.5f * sinf(time * 1.3f + i * 0.45f + j * 0.3f);
        DrawRectangleRec(g.rect(k), lerp(kWaterDeep, kWater, 0.35f + 0.4f * wave));
    }
    for (int k : s.footprint) DrawRectangleRec(g.rect(k), ColorAlpha(kSensor, 0.16f));
    for (int k = 0; k < s.n * s.n; ++k) {
        if (s.map[k] == 1) draw_mine(g.center(k), g.cell * 0.36f);
        if (s.map[k] == 2) draw_object(g.center(k), g.cell * 0.36f);
    }
    if (trail && s.path.size() > 1) {
        const size_t start = s.path.size() > 400 ? s.path.size() - 400 : 0;
        for (size_t i = start + 1; i < s.path.size(); ++i) {
            const float a = 0.15f + 0.6f * float(i - start) / float(s.path.size() - start);
            DrawLineEx(g.center(s.path[i - 1]), g.center(s.path[i]), std::max(1.5f, g.cell * 0.08f),
                       ColorAlpha(kUUV, a * 0.6f));
        }
    }
    if (!s.footprint.empty()) {
        // outline of the sensed disk
        for (int k : s.footprint) DrawRectangleLinesEx(g.rect(k), 1, ColorAlpha(kSensor, 0.25f));
    }
    int di = 0, dj = 0;
    if (s.path.size() > 1) {
        const int a = s.path[s.path.size() - 2], b = s.path.back();
        di = b / s.n - a / s.n;
        dj = b % s.n - a % s.n;
    }
    draw_uuv(g.center(s.true_pos), g.cell, di, dj, time);
}

// belief view modes
enum Mode { kMixture = 0, kPMine, kPObject, kEntropy, kNumModes };
const char* kModeNames[] = {"label mixture (gray = unsure)", "P(mine)", "P(object)", "entropy"};

Color belief_color(const double* b, int L, Mode mode) {
    double H = 0;
    for (int l = 0; l < L; ++l)
        if (b[l] > 0) H -= b[l] * std::log(b[l]);
    const float u = (float)(H / std::log((double)L));
    switch (mode) {
        case kPMine: return lerp(kWaterDeep, kMine, (float)b[1]);
        case kPObject: return L > 2 ? lerp(kWaterDeep, kObject, (float)b[2]) : kWaterDeep;
        case kEntropy: return lerp({10, 22, 38, 255}, {170, 220, 255, 255}, u);
        default: {
            const Color cols[3] = {kWater, kMine, kObject};
            float r = 0, g = 0, bl = 0;
            for (int l = 0; l < L; ++l) {
                r += (float)b[l] * cols[l].r;
                g += (float)b[l] * cols[l].g;
                bl += (float)b[l] * cols[l].b;
            }
            const Color mix = {(unsigned char)r, (unsigned char)g, (unsigned char)bl, 255};
            return lerp(mix, kUnknown, u * 0.9f);
        }
    }
}

void draw_belief(const Snapshot& s, const GridView& g, Mode mode, bool truth) {
    for (int k = 0; k < s.n * s.n; ++k) {
        DrawRectangleRec(g.rect(k), belief_color(&s.cells[k * s.L], s.L, mode));
        if (truth && s.map[k] != 0) {
            const Color c = s.map[k] == 1 ? kMine : kObject;
            DrawRectangleLinesEx(g.rect(k), std::max(1.0f, g.cell * 0.06f), ColorAlpha(c, 0.9f));
        }
    }
    // position hypotheses: one dot per particle, jittered inside its cell
    const float r = std::max(1.5f, g.cell * 0.07f);
    double wmax = 1e-12;
    for (const auto& p : s.particles) wmax = std::max(wmax, p.second);
    for (size_t i = 0; i < s.particles.size(); ++i) {
        const auto& p = s.particles[i];
        const Vector2 c = g.center(p.first);
        const float jx = (float)((i * 7919) % 97) / 97.0f - 0.5f, jy = (float)((i * 104729) % 89) / 89.0f - 0.5f;
        const float a = 0.25f + 0.75f * (float)(p.second / wmax);
        DrawCircleV({c.x + jx * g.cell * 0.6f, c.y + jy * g.cell * 0.6f}, r, ColorAlpha(WHITE, a));
    }
    // MAP position estimate
    const int est = int(std::max_element(s.pos.begin(), s.pos.end()) - s.pos.begin());
    DrawRing(g.center(est), g.cell * 0.38f, g.cell * 0.46f, 0, 360, 32, kUUV);
    if (truth) DrawCircleLinesV(g.center(s.true_pos), g.cell * 0.25f, ColorAlpha(kSensor, 0.9f));
}

void panel(float x, float y, float w, float h) {
    DrawRectangleRounded({x, y, w, h}, 0.02f, 8, kPanel);
    DrawRectangleRoundedLinesEx({x, y, w, h}, 0.02f, 8, 1, kPanelEdge);
}

void sparkline(const std::vector<float>& v, float x, float y, float w, float h, Color c, const char* label,
               const char* value) {
    DrawText(label, (int)x, (int)y, 12, kText2);
    DrawText(value, (int)(x + w - MeasureText(value, 14)), (int)y - 1, 14, kText);
    const float top = y + 18, bot = y + h;
    DrawLineEx({x, bot}, {x + w, bot}, 1, kPanelEdge);
    if (v.size() < 2) return;
    float lo = *std::min_element(v.begin(), v.end()), hi = *std::max_element(v.begin(), v.end());
    if (hi - lo < 1e-6f) hi = lo + 1;
    for (size_t i = 1; i < v.size(); ++i) {
        const float x0 = x + w * (i - 1) / (v.size() - 1), x1 = x + w * i / (v.size() - 1);
        const float y0 = bot - (bot - top) * (v[i - 1] - lo) / (hi - lo);
        const float y1 = bot - (bot - top) * (v[i] - lo) / (hi - lo);
        DrawLineEx({x0, y0}, {x1, y1}, 2, c);
    }
}

void legend_swatch(float x, float y, Color c, const char* s) {
    DrawRectangleRounded({x, y, 12, 12}, 0.3f, 4, c);
    DrawText(s, (int)x + 18, (int)y, 12, kText2);
}

}  // namespace

int main(int argc, char** argv) {
    Shared sh;
    sh.cfg.threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    std::string screenshot;
    int auto_steps = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string k = std::string(argv[i]).rfind("--", 0) == 0 ? std::string(argv[i]).substr(2) : argv[i];
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for --%s\n", k.c_str());
            return 2;
        }
        const std::string v = argv[++i];
        try {
            if (k == "policy") sh.policy = v;
            else if (k == "filter") sh.filter = v;
            else if (k == "seed") sh.seed = std::stoull(v);
            else if (k == "speed") sh.speed = std::stof(v);
            else if (k == "screenshot") screenshot = v;
            else if (k == "auto_steps") auto_steps = std::stoi(v);
            else if (!uuv::apply_config_arg(sh.cfg, k, v)) {
                std::fprintf(stderr, "unknown option --%s\n", k.c_str());
                return 2;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "bad value for --%s: %s\n", k.c_str(), e.what());
            return 2;
        }
    }

    const std::vector<std::string> policies = {"mcts", "rh", "greedy", "lawnmower", "random"};
    const std::vector<std::string> filters = {"rbpf", "factored"};

    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE | FLAG_VSYNC_HINT);
    InitWindow(1500, 860, "UUV mine countermeasures - POMDP viewer");
    SetWindowMinSize(1000, 620);
    SetTargetFPS(60);

    std::thread sim(worker, std::ref(sh));
    if (auto_steps > 0) sh.step_requests = auto_steps;

    Mode mode = kMixture;
    bool truth = false, help = true;
    int frames = 0;
    Snapshot s;

    while (!WindowShouldClose()) {
        // ---- input
        auto request_reset = [&](bool new_seed) {
            std::lock_guard<std::mutex> lk(sh.mu);
            if (new_seed) ++sh.seed;
            sh.reset = true;
            sh.playing = false;
            sh.step_requests = 0;
        };
        if (IsKeyPressed(KEY_SPACE)) sh.playing = !sh.playing;
        if (IsKeyPressed(KEY_RIGHT)) ++sh.step_requests;
        if (IsKeyPressed(KEY_R)) request_reset(false);
        if (IsKeyPressed(KEY_N)) request_reset(true);
        if (IsKeyPressed(KEY_P)) {
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                auto it = std::find(policies.begin(), policies.end(), sh.policy);
                sh.policy = policies[((it - policies.begin()) + 1) % policies.size()];
            }
            request_reset(false);
        }
        if (IsKeyPressed(KEY_F)) {
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                sh.filter = sh.filter == filters[0] ? filters[1] : filters[0];
            }
            request_reset(false);
        }
        if (IsKeyPressed(KEY_K)) {
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                sh.cfg.known_position = !sh.cfg.known_position;
            }
            request_reset(false);
        }
        if (IsKeyPressed(KEY_M)) mode = Mode((mode + 1) % kNumModes);
        if (IsKeyPressed(KEY_T)) truth = !truth;
        if (IsKeyPressed(KEY_H)) help = !help;
        if (IsKeyPressed(KEY_UP)) sh.speed = std::min(60.0f, sh.speed * 1.5f);
        if (IsKeyPressed(KEY_DOWN)) sh.speed = std::max(0.5f, sh.speed / 1.5f);
        if (IsKeyPressed(KEY_S)) TakeScreenshot("uuv_viz.png");

        {
            std::lock_guard<std::mutex> lk(sh.mu);
            s = sh.snap;
        }

        // ---- layout
        const float W = (float)GetScreenWidth(), H = (float)GetScreenHeight();
        const float side = 310, pad = 18, head = 54;
        const float gridw = std::min((W - side - pad * 4) / 2, H - head - pad * 2 - 36);
        const float time = (float)GetTime();

        BeginDrawing();
        DrawRectangleGradientV(0, 0, (int)W, (int)H, kBgTop, kBgBottom);
        DrawText("UUV mine countermeasures", (int)pad, 14, 22, kText);
        DrawText("active SLAM as a POMDP", (int)pad + MeasureText("UUV mine countermeasures", 22) + 12, 20, 14,
                 kText3);

        if (!s.valid) {
            DrawText(s.error.empty() ? "starting..." : ("error: " + s.error).c_str(), (int)pad, (int)head + 10, 18,
                     kMine);
        } else {
            const GridView gt{pad, head + 26, gridw / s.n, s.n};
            const GridView gb{pad * 2 + gridw, head + 26, gridw / s.n, s.n};
            DrawText("TRUE WORLD", (int)gt.x, (int)head + 4, 14, kText2);
            DrawText("UUV BELIEF", (int)gb.x, (int)head + 4, 14, kText2);
            DrawText(kModeNames[mode], (int)(gb.x + gridw - MeasureText(kModeNames[mode], 12)), (int)head + 6, 12,
                     kText3);
            draw_true_map(s, gt, time, true);
            draw_belief(s, gb, mode, truth);
            DrawRectangleLinesEx({gt.x - 1, gt.y - 1, gridw + 2, gridw + 2}, 1, kPanelEdge);
            DrawRectangleLinesEx({gb.x - 1, gb.y - 1, gridw + 2, gridw + 2}, 1, kPanelEdge);

            // legend under the grids
            const float ly = gt.y + gridw + 12;
            legend_swatch(gt.x, ly, kWater, "water");
            legend_swatch(gt.x + 80, ly, kMine, "mine");
            legend_swatch(gt.x + 150, ly, kObject, "object");
            legend_swatch(gt.x + 230, ly, kSensor, "sensor footprint");
            legend_swatch(gb.x, ly, kUnknown, "unsure");
            legend_swatch(gb.x + 80, ly, WHITE, "position particles");
            legend_swatch(gb.x + 230, ly, kUUV, "estimated position");

            // side panel
            const float px = W - side - pad, py = head;
            panel(px, py, side, H - py - pad);
            float y = py + 14;
            const float x = px + 16, w = side - 32;
            char buf[160];
            std::snprintf(buf, sizeof buf, "t = %d / %d", s.t, s.horizon);
            DrawText(buf, (int)x, (int)y, 22, kText);
            const char* state = s.t >= s.horizon ? "done" : (sh.playing ? "playing" : "paused");
            DrawText(state, (int)(x + w - MeasureText(state, 14)), (int)y + 5, 14, sh.playing ? kGood : kText2);
            y += 34;
            std::snprintf(buf, sizeof buf, "policy  %s%s%s", s.policy.c_str(), s.eval == "none" ? "" : " + ",
                          s.eval == "none" ? "" : s.eval.c_str());
            DrawText(buf, (int)x, (int)y, 16, kText);
            y += 22;
            if (s.filter == "rbpf")
                std::snprintf(buf, sizeof buf, "filter  rbpf (K=%d)", s.particles_k);
            else
                std::snprintf(buf, sizeof buf, "filter  %s", s.filter.c_str());
            DrawText(buf, (int)x, (int)y, 16, kText);
            y += 22;
            std::snprintf(buf, sizeof buf, "n=%d  seed=%llu  %s", s.n, (unsigned long long)s.seed,
                          s.known ? "position known" : "position unknown");
            DrawText(buf, (int)x, (int)y, 13, kText2);
            y += 28;

            auto row = [&](const char* k, const char* v) {
                DrawText(k, (int)x, (int)y, 14, kText2);
                DrawText(v, (int)(x + w - MeasureText(v, 14)), (int)y, 14, kText);
                y += 20;
            };
            std::snprintf(buf, sizeof buf, "%.1f%%", 100 * s.rec.map_accuracy);
            row("map accuracy", buf);
            std::snprintf(buf, sizeof buf, "%.3f", s.rec.p_true_pos);
            row("P(true position)", buf);
            std::snprintf(buf, sizeof buf, "%d / %d", s.rec.mine_strikes, s.rec.obj_strikes);
            row("STRIKES mine / object", buf);
            std::snprintf(buf, sizeof buf, "%d / %d", s.rec.mine_occupancy, s.rec.obj_occupancy);
            row("steps on mine / object", buf);
            std::snprintf(buf, sizeof buf, "%d / %d", s.rec.mine_exposure, s.rec.obj_exposure);
            row("near mine / object", buf);
            std::snprintf(buf, sizeof buf, "%.4f", s.rec.p_strike);
            row("P(mine) of last move", buf);
            std::snprintf(buf, sizeof buf, "%.1f ms", s.rec.plan_ms);
            row("plan time (last step)", buf);
            std::snprintf(buf, sizeof buf, "%.1f / sec", sh.speed.load());
            row("speed", buf);
            y += 10;

            std::snprintf(buf, sizeof buf, "%.1f", s.rec.hamming);
            sparkline(s.ham_hist, x, y, w, 54, {57, 135, 229, 255}, "map MSEE  E[d_H(M,M*)]", buf);
            y += 70;
            std::snprintf(buf, sizeof buf, "%.3f", s.rec.msee_pos);
            sparkline(s.pos_hist, x, y, w, 54, kUUV, "position MSEE  E||p-p*||", buf);
            y += 70;
            std::snprintf(buf, sizeof buf, "%.1f", s.rec.disc_cost);
            sparkline(s.cost_hist, x, y, w, 54, {217, 89, 38, 255}, "discounted cost", buf);
            y += 78;

            if (help) {
                const char* keys[] = {"SPACE  play / pause",  "RIGHT  single step",   "R      restart episode",
                                      "N      new map (seed+1)", "P      cycle policy", "F      rbpf / factored",
                                      "K      known position", "M      belief view",    "T      truth overlay",
                                      "UP/DN  speed",         "S      screenshot",     "H      hide help"};
                for (const char* k : keys) {
                    if (y > H - pad - 18) break;
                    DrawText(k, (int)x, (int)y, 12, kText3);
                    y += 16;
                }
            }
        }
        EndDrawing();

        ++frames;
        if (!screenshot.empty() && s.valid && s.t >= auto_steps && frames > 5) {
            TakeScreenshot(screenshot.c_str());
            break;
        }
    }

    sh.quit = true;
    sim.join();
    CloseWindow();
    return 0;
}
