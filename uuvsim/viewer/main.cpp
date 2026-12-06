// uuv_viz -- live viewer for the UUV mine-countermeasures POMDP.
//
// Left: the true world (mines, objects, the UUV, its sensor footprint, trail).
// Right: what the UUV believes -- each cell shaded by its label marginals,
// plus the cloud of position hypotheses (particles).
// In a clearance mission the home square and the channel are outlined on both.
//
// The simulation runs on a worker thread so planning never stalls the UI.
// Everything is drawn into an offscreen texture at 2x and box-filtered down,
// so the window is anti-aliased and screenshots can be exported at any scale.
//
//   uuv_viz [--policy dest|mcts|rh|greedy|lawnmower|random] [--filter rbpf|factored]
//           [--seed 1] [--speed 8] [--<any Config field> value ...]
//   report figure (two maps + legend, no side panel):
//           --figure 1 [--width 1200] [--scale 2] [--caption 1]
//   watch a running experiment (files from uuvsim.live):  --watch folder
//   headless capture:  --screenshot out.png --auto_steps 60
//   belief view / overlay at start: --view mixture|pmine|pobject|entropy  --truth 1
//   map error graphs (missions): expected GOSPA, --gospa_c 2 (cut-off and padding around
//   the area, in cells), --gospa_scale 1, --gospa_every 1 (steps, 0 = Hamming graph)
//   font: --font path/to/font.ttf (default: Segoe UI / Arial / DejaVu Sans)
//   seabed (chart colours, isobaths): --seabed 1; with the depth sensor: --depth_obs 1
//           [--depth_max 40 --depth_sigma 1 --seabed_seed 7]
//
// Keys: SPACE play/pause   RIGHT step   R restart   N new map   P policy
//       F filter   K known-position   M belief view   T truth overlay
//       UP/DOWN speed   S screenshot   H help
// With --watch, LEFT/RIGHT switch episode and A turns auto-follow on/off
// (M, T, S, H still work; the keys that control the simulation do nothing).

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "raylib.h"
#include "uuv/cli.hpp"
#include "uuv/episode.hpp"
#include "uuv/snapshot.hpp"

namespace {

using uuv::Snapshot;

// ---------------------------------------------------------------- palette
// Light, print-friendly. Mine = red, object = blue (distinguishable in
// grayscale and for red-green colour blindness), unsure = neutral gray.
const Color kBg = {255, 255, 255, 255};
const Color kInk = {33, 37, 41, 255};
const Color kInk2 = {87, 95, 105, 255};
const Color kInk3 = {134, 142, 150, 255};
const Color kRule = {206, 212, 218, 255};
const Color kGridLine = {226, 230, 234, 255};
const Color kWater = {250, 251, 252, 255};
const Color kMine = {200, 55, 45, 255};
const Color kObject = {46, 104, 170, 255};
const Color kUnknown = {172, 177, 184, 255};
const Color kSensor = {0, 140, 140, 255};
const Color kUUV = {25, 28, 32, 255};
const Color kEstimate = {230, 145, 0, 255};
const Color kHome = {40, 140, 80, 255};
const Color kArea = {60, 66, 74, 255};
const Color kGood = {40, 140, 80, 255};
const Color kPad = {130, 80, 160, 255};

Color lerp(Color a, Color b, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return {(unsigned char)(a.r + (b.r - a.r) * t), (unsigned char)(a.g + (b.g - a.g) * t),
            (unsigned char)(a.b + (b.b - a.b) * t), (unsigned char)(a.a + (b.a - a.a) * t)};
}

// ---------------------------------------------------------------- text
Font g_font;

void load_font(const std::string& user_path) {
    std::vector<int> cps;
    for (int c = 32; c < 127; ++c) cps.push_back(c);
    for (int c : {0x00B7, 0x2013, 0x2014, 0x2265, 0x2264, 0x00D7}) cps.push_back(c);
    std::vector<std::string> paths;
    if (!user_path.empty()) paths.push_back(user_path);
    paths.insert(paths.end(), {"C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                               "/usr/share/fonts/TTF/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf",
                               "/System/Library/Fonts/Supplemental/Arial.ttf"});
    for (const auto& p : paths) {
        if (!FileExists(p.c_str())) continue;
        Font f = LoadFontEx(p.c_str(), 96, cps.data(), (int)cps.size());
        if (f.texture.id != 0 && f.glyphCount > 0) {
            GenTextureMipmaps(&f.texture);
            SetTextureFilter(f.texture, TEXTURE_FILTER_TRILINEAR);
            g_font = f;
            return;
        }
    }
    g_font = GetFontDefault();
}

float text_w(const std::string& s, float size) { return MeasureTextEx(g_font, s.c_str(), size, 0).x; }
void text(const std::string& s, float x, float y, float size, Color c) {
    DrawTextEx(g_font, s.c_str(), {x, y}, size, 0, c);
}
void text_r(const std::string& s, float xr, float y, float size, Color c) { text(s, xr - text_w(s, size), y, size, c); }

// ---------------------------------------------------------------- shared state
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
    uuv::GospaOptions gospa{2.0, 1.0, 1, 100};  // set before the threads start
    // --watch: show another process's episodes
    std::string watch_dir;                     // empty = simulate here; set before the threads start
    std::atomic<int> watch_move{0};            // LEFT / RIGHT presses
    std::atomic<bool> follow{true};            // move on to a running episode when this one ends
    std::string watch_name;                    // the rest is guarded by mu
    int watch_index = 0, watch_count = 0;
    std::filesystem::file_time_type watch_time{};
};

void publish(Shared& sh, const uuv::Episode& ep, Snapshot& s) {
    uuv::capture(ep, s);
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
                if (cfg.mission) ep->track_gospa(sh.gospa);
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

// --watch: loads the chosen episode's newest snapshot; never simulates
void watcher(Shared& sh) {
    namespace fs = std::filesystem;
    using clock = std::chrono::steady_clock;
    struct File {
        std::string name, path;
        fs::file_time_type time;
    };
    std::string current;
    fs::file_time_type shown{};
    bool done = false;
    auto next_check = clock::now();
    std::set<std::string> finished;  // a finished episode never changes again
    while (!sh.quit) {
        std::vector<File> files;
        std::error_code ec;
        for (fs::directory_iterator it(sh.watch_dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().extension() != ".frame") continue;
            std::error_code te;
            const auto time = fs::last_write_time(it->path(), te);
            if (!te) files.push_back({it->path().stem().string(), it->path().string(), time});
        }
        std::sort(files.begin(), files.end(), [](const File& a, const File& b) { return a.name < b.name; });
        const int count = (int)files.size();
        int idx = -1;
        for (int i = 0; i < count; ++i)
            if (files[i].name == current) idx = i;
        const int move = sh.watch_move.exchange(0);
        if (idx >= 0 && move != 0) {
            idx = ((idx + move) % count + count) % count;
            sh.follow = false;
        } else if (count > 0 && (idx < 0 || (sh.follow && done && clock::now() >= next_check))) {
            // the most recently updated episode that is still running
            std::vector<int> order(count);
            for (int i = 0; i < count; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return files[a].time > files[b].time; });
            if (idx < 0) idx = order[0];
            for (int i : order) {
                if (finished.count(files[i].name)) continue;
                Snapshot probe;
                if (!uuv::load_snapshot(files[i].path, probe)) continue;
                if (!probe.done) {
                    idx = i;
                    break;
                }
                finished.insert(files[i].name);
            }
            next_check = clock::now() + std::chrono::seconds(1);
        }
        if (idx >= 0 && (files[idx].name != current || files[idx].time != shown)) {
            Snapshot s;
            if (uuv::load_snapshot(files[idx].path, s)) {  // else try again on the next pass
                if (s.done && (!done || files[idx].name != current))
                    next_check = clock::now() + std::chrono::seconds(3);  // leave the result on screen
                current = files[idx].name;
                shown = files[idx].time;
                done = s.done;
                std::lock_guard<std::mutex> lk(sh.mu);
                sh.snap = std::move(s);
                sh.watch_name = current;
                sh.watch_time = shown;
            }
        }
        {
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.watch_count = count;
            for (int i = 0; i < count; ++i)
                if (files[i].name == current) sh.watch_index = i + 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

// ---------------------------------------------------------------- drawing
struct GridView {
    float x, y, cell;
    int n;
    Vector2 center(int k) const { return {x + (k % n + 0.5f) * cell, y + (k / n + 0.5f) * cell}; }
    Rectangle rect(int k) const { return {x + (k % n) * cell, y + (k / n) * cell, cell, cell}; }
    float size() const { return cell * n; }
};

void grid_lines(const GridView& g, Color c = kGridLine) {
    const float w = std::max(0.5f, g.cell * 0.03f);
    for (int i = 1; i < g.n; ++i) {
        DrawLineEx({g.x + i * g.cell, g.y}, {g.x + i * g.cell, g.y + g.size()}, w, c);
        DrawLineEx({g.x, g.y + i * g.cell}, {g.x + g.size(), g.y + i * g.cell}, w, c);
    }
}

// ---------------------------------------------------------------- seabed
// Chart-style: pale shallows, darker with depth; isobaths every `step` metres;
// a bold white line where the seabed passes the UUV's maximum depth.
const Color kHalo = {255, 255, 255, 235};

Color depth_color(double d, double scale) {
    const Color a = {228, 243, 247, 255}, b = {120, 172, 208, 255}, c = {28, 58, 104, 255};
    const float t = std::clamp(scale > 0 ? (float)(d / scale) : 0.0f, 0.0f, 1.0f);
    return t < 0.5f ? lerp(a, b, t * 2) : lerp(b, c, (t - 0.5f) * 2);
}
double depth_scale(const Snapshot& s) {
    double m = 1;
    for (double d : s.seabed) m = std::max(m, d);
    return m;
}
double isobath_step(double scale) { return scale > 150 ? 20 : scale > 25 ? 10 : 5; }

void draw_seabed(const Snapshot& s, const GridView& g) {
    const double scale = depth_scale(s), step = isobath_step(scale);
    const int n = s.n;
    for (int k = 0; k < n * n; ++k) DrawRectangleRec(g.rect(k), depth_color(s.seabed[k], scale));
    grid_lines(g, ColorAlpha(kHalo, 0.16f));
    // edges between cells in different bands, for the isobaths (pass 0) and the max depth (pass 1)
    const float wi = std::max(0.8f, g.cell * 0.045f), wm = std::max(1.6f, g.cell * 0.11f);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && !s.depth_obs) break;
        auto band = [&](double d) { return pass == 0 ? std::floor(d / step) : double(d >= s.depth_max); };
        const Color c = pass == 0 ? Color{14, 34, 64, 110} : kHalo;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const double b = band(s.seabed[i * n + j]);
                const float x1 = g.x + (j + 1) * g.cell, y1 = g.y + (i + 1) * g.cell;
                if (j + 1 < n && band(s.seabed[i * n + j + 1]) != b)
                    DrawLineEx({x1, y1 - g.cell}, {x1, y1}, pass ? wm : wi, c);
                if (i + 1 < n && band(s.seabed[(i + 1) * n + j]) != b)
                    DrawLineEx({x1 - g.cell, y1}, {x1, y1}, pass ? wm : wi, c);
            }
    }
    // soundings (depth in whole metres) on a sparse lattice, where nothing else is drawn
    if (g.cell >= 22) {
        const float fs = g.cell * 0.34f;
        for (int i = 1; i < n; i += 3)
            for (int j = 1; j < n; j += 3) {
                const int k = i * n + j;
                if (!s.map.empty() && s.map[k] != 0) continue;
                const std::string t = std::to_string((int)std::lround(s.seabed[k]));
                const Vector2 c = g.center(k);
                const bool dark = s.seabed[k] / scale > 0.55;
                text(t, c.x - text_w(t, fs) / 2, c.y - fs / 2, fs, dark ? ColorAlpha(kHalo, 0.8f) : ColorAlpha(kInk, 0.55f));
            }
    }
}

void frame(const GridView& g) { DrawRectangleLinesEx({g.x, g.y, g.size(), g.size()}, 1.0f, kRule); }

void draw_mine(Vector2 c, float cell) { DrawCircleV(c, cell * 0.30f, kMine); }

void draw_object(Vector2 c, float cell, Color col = kObject) {
    const float h = cell * 0.26f;
    DrawRectangleRec({c.x - h, c.y - h, 2 * h, 2 * h}, col);
}

void draw_uuv(Vector2 c, float cell, int di, int dj, Color col = kUUV) {
    // heading from the last move; (di, dj) = (row, col), so screen = (dj, di). Default: east.
    float ang = 0;
    if (di != 0 || dj != 0) ang = atan2f((float)di, (float)dj);
    const Vector2 f = {cosf(ang), sinf(ang)}, s = {-f.y, f.x};
    auto P = [&](float a, float b) { return Vector2{c.x + f.x * a + s.x * b, c.y + f.y * a + s.y * b}; };
    const float L = cell * 0.40f, Wd = cell * 0.26f;
    const Vector2 tip = P(L, 0), l = P(-L * 0.75f, -Wd), r = P(-L * 0.75f, Wd), notch = P(-L * 0.35f, 0);
    // raylib wants counter-clockwise vertices
    DrawTriangle(tip, l, notch, col);
    DrawTriangle(tip, notch, r, col);
    DrawTriangle(tip, notch, l, col);
    DrawTriangle(tip, r, notch, col);
}

// Outline of a cell set (edges between member and non-member cells).
void set_outline(const std::vector<int>& cells, const GridView& g, float w, Color c) {
    std::vector<char> in(g.n * g.n, 0);
    for (int k : cells) in[k] = 1;
    auto at = [&](int i, int j) { return i >= 0 && j >= 0 && i < g.n && j < g.n && in[i * g.n + j]; };
    for (int k : cells) {
        const int i = k / g.n, j = k % g.n;
        const float x0 = g.x + j * g.cell, y0 = g.y + i * g.cell, x1 = x0 + g.cell, y1 = y0 + g.cell;
        if (!at(i - 1, j)) DrawLineEx({x0, y0}, {x1, y0}, w, c);
        if (!at(i + 1, j)) DrawLineEx({x0, y1}, {x1, y1}, w, c);
        if (!at(i, j - 1)) DrawLineEx({x0, y0}, {x0, y1}, w, c);
        if (!at(i, j + 1)) DrawLineEx({x1, y0}, {x1, y1}, w, c);
    }
}

void dashed_line(Vector2 a, Vector2 b, float w, float dash, Color c) {
    const float dx = b.x - a.x, dy = b.y - a.y, len = std::sqrt(dx * dx + dy * dy);
    if (len <= 0) return;
    for (float s = 0; s < len; s += 2 * dash) {
        const float e = std::min(len, s + dash);
        DrawLineEx({a.x + dx * s / len, a.y + dy * s / len}, {a.x + dx * e / len, a.y + dy * e / len}, w, c);
    }
}

void dashed_rect(Rectangle r, float w, float dash, Color c) {
    dashed_line({r.x, r.y}, {r.x + r.width, r.y}, w, dash, c);
    dashed_line({r.x + r.width, r.y}, {r.x + r.width, r.y + r.height}, w, dash, c);
    dashed_line({r.x + r.width, r.y + r.height}, {r.x, r.y + r.height}, w, dash, c);
    dashed_line({r.x, r.y + r.height}, {r.x, r.y}, w, dash, c);
}

void mission_overlay(const Snapshot& s, const GridView& g, bool pad) {
    if (!s.mission) return;
    const float w = std::max(1.5f, g.cell * 0.08f);
    if (s.ar1 >= s.ar0 && s.ac1 >= s.ac0) {
        const Rectangle r = {g.x + s.ac0 * g.cell, g.y + s.ar0 * g.cell, (s.ac1 - s.ac0 + 1) * g.cell,
                             (s.ar1 - s.ar0 + 1) * g.cell};
        dashed_rect(r, w, g.cell * 0.35f, s.seabed.empty() ? kArea : kHalo);
        if (pad && !s.gospa_hist.empty()) {  // area + c cells: what the second GOSPA graph covers
            const uuv::CellRect& p = s.pad;
            dashed_rect({g.x + p.c0 * g.cell, g.y + p.r0 * g.cell, (p.c1 - p.c0 + 1) * g.cell,
                         (p.r1 - p.r0 + 1) * g.cell}, std::max(1.0f, w * 0.5f), g.cell * 0.18f, kPad);
        }
    }
    set_outline(s.home, g, w, kHome);
}

void draw_true_map(const Snapshot& s, const GridView& g, bool trail, bool pad) {
    const bool sea = !s.seabed.empty();
    if (sea) {
        draw_seabed(s, g);
        for (int k : s.footprint) DrawRectangleRec(g.rect(k), ColorAlpha(kHalo, 0.16f));
    } else {
        DrawRectangleRec({g.x, g.y, g.size(), g.size()}, kWater);
        for (int k : s.footprint) DrawRectangleRec(g.rect(k), ColorAlpha(kSensor, 0.10f));
        grid_lines(g);
    }
    if (!s.footprint.empty()) set_outline(s.footprint, g, std::max(1.0f, g.cell * 0.05f), ColorAlpha(kSensor, 0.85f));
    mission_overlay(s, g, pad);
    for (int k = 0; k < s.n * s.n; ++k) {
        if (s.map[k] == 1) {
            if (sea) DrawCircleV(g.center(k), g.cell * 0.36f, kHalo);
            draw_mine(g.center(k), g.cell);
        }
        if (s.map[k] == 2) {
            if (sea) draw_object(g.center(k), g.cell * 1.25f, kHalo);
            draw_object(g.center(k), g.cell);
        }
    }
    if (trail && s.path.size() > 1) {
        const float w = std::max(1.0f, g.cell * 0.06f);
        for (size_t i = 1; i < s.path.size(); ++i)
            if (s.path[i] != s.path[i - 1]) {
                if (sea) DrawLineEx(g.center(s.path[i - 1]), g.center(s.path[i]), w * 2.2f, ColorAlpha(kHalo, 0.45f));
                DrawLineEx(g.center(s.path[i - 1]), g.center(s.path[i]), w, ColorAlpha(kUUV, sea ? 0.6f : 0.35f));
            }
    }
    int di = 0, dj = 0;
    for (size_t i = s.path.size(); i > 1; --i) {  // heading of the last actual move
        const int a = s.path[i - 2], b = s.path[i - 1];
        if (a != b) {
            di = b / s.n - a / s.n;
            dj = b % s.n - a % s.n;
            break;
        }
    }
    if (sea) draw_uuv(g.center(s.true_pos), g.cell * 1.3f, di, dj, kHalo);
    draw_uuv(g.center(s.true_pos), g.cell, di, dj);
    frame(g);
}

// belief view modes
enum Mode { kMixture = 0, kPMine, kPObject, kEntropy, kNumModes };
const char* kModeNames[] = {"label mixture", "P(mine)", "P(object)", "entropy"};
const char* kModeKeys[] = {"mixture", "pmine", "pobject", "entropy"};

Color belief_color(const double* b, int L, Mode mode) {
    double H = 0;
    for (int l = 0; l < L; ++l)
        if (b[l] > 0) H -= b[l] * std::log(b[l]);
    const float u = (float)(H / std::log((double)L));
    switch (mode) {
        case kPMine: return lerp(kWater, kMine, (float)b[1]);
        case kPObject: return L > 2 ? lerp(kWater, kObject, (float)b[2]) : kWater;
        case kEntropy: return lerp(kWater, {60, 66, 74, 255}, u);
        default: {
            const Color cols[3] = {kWater, kMine, kObject};
            float r = 0, g = 0, bl = 0;
            for (int l = 0; l < L; ++l) {
                r += (float)b[l] * cols[l].r;
                g += (float)b[l] * cols[l].g;
                bl += (float)b[l] * cols[l].b;
            }
            const Color mix = {(unsigned char)r, (unsigned char)g, (unsigned char)bl, 255};
            return lerp(mix, kUnknown, u);
        }
    }
}

void draw_belief(const Snapshot& s, const GridView& g, Mode mode, bool truth, bool pad) {
    for (int k = 0; k < s.n * s.n; ++k) DrawRectangleRec(g.rect(k), belief_color(&s.cells[k * s.L], s.L, mode));
    grid_lines(g);
    mission_overlay(s, g, pad);
    if (truth)
        for (int k = 0; k < s.n * s.n; ++k)
            if (s.map[k] != 0) {
                const Color c = s.map[k] == 1 ? kMine : kObject;
                const Rectangle r = g.rect(k);
                const float in = g.cell * 0.12f;
                DrawRectangleLinesEx({r.x + in, r.y + in, r.width - 2 * in, r.height - 2 * in},
                                     std::max(1.0f, g.cell * 0.06f), c);
            }
    // position hypotheses: one dot per particle, jittered inside its cell
    const float r = std::max(1.0f, g.cell * 0.045f);
    double wmax = 1e-12;
    for (const auto& p : s.particles) wmax = std::max(wmax, p.second);
    for (size_t i = 0; i < s.particles.size(); ++i) {
        const auto& p = s.particles[i];
        const Vector2 c = g.center(p.first);
        const float jx = (float)((i * 7919) % 97) / 97.0f - 0.5f, jy = (float)((i * 104729) % 89) / 89.0f - 0.5f;
        const float a = 0.20f + 0.45f * (float)(p.second / wmax);
        DrawCircleV({c.x + jx * g.cell * 0.6f, c.y + jy * g.cell * 0.6f}, r, ColorAlpha(kUUV, a));
    }
    // MAP position estimate
    const int est = int(std::max_element(s.pos.begin(), s.pos.end()) - s.pos.begin());
    DrawRing(g.center(est), g.cell * 0.36f, g.cell * 0.46f, 0, 360, 48, kEstimate);
    if (truth) {
        const Vector2 c = g.center(s.true_pos);
        const float h = g.cell * 0.22f, w = std::max(1.0f, g.cell * 0.06f);
        DrawLineEx({c.x - h, c.y}, {c.x + h, c.y}, w, kUUV);
        DrawLineEx({c.x, c.y - h}, {c.x, c.y + h}, w, kUUV);
    }
    frame(g);
}

void sparkline(const std::vector<float>& v, float x, float y, float w, float h, Color c, const std::string& label,
               const std::string& value, float fs, const float* fixed_lo = nullptr, const float* fixed_hi = nullptr) {
    text(label, x, y, fs, kInk2);
    text_r(value, x + w, y, fs, kInk);
    const float top = y + fs + 6, bot = y + h;
    DrawLineEx({x, bot}, {x + w, bot}, 1, kRule);
    if (v.size() < 2) return;
    float lo = fixed_lo ? *fixed_lo : *std::min_element(v.begin(), v.end());
    float hi = fixed_hi ? *fixed_hi : *std::max_element(v.begin(), v.end());
    if (hi - lo < 1e-6f) hi = lo + 1;
    for (size_t i = 1; i < v.size(); ++i) {
        const float x0 = x + w * (i - 1) / (v.size() - 1), x1 = x + w * i / (v.size() - 1);
        const float y0 = bot - (bot - top) * (v[i - 1] - lo) / (hi - lo);
        const float y1 = bot - (bot - top) * (v[i] - lo) / (hi - lo);
        DrawLineEx({x0, y0}, {x1, y1}, 1.5f, c);
    }
}

// Legend entries draw their own marker so the legend matches the map exactly.
enum Marker { kSwatch, kMineM, kObjectM, kUUVM, kParticleM, kRingM, kOutlineM, kDashM, kTintM };

float legend_item(float x, float y, float fs, Marker m, Color c, const std::string& s) {
    const float b = fs * 1.0f;  // marker box
    const Vector2 mc = {x + b / 2, y + fs * 0.55f};
    switch (m) {
        case kSwatch:
            DrawRectangleRec({x, mc.y - b / 2, b, b}, c);
            DrawRectangleLinesEx({x, mc.y - b / 2, b, b}, 1, kRule);
            break;
        case kMineM: draw_mine(mc, b * 1.25f); break;
        case kObjectM: draw_object(mc, b * 1.25f); break;
        case kUUVM: draw_uuv(mc, b * 1.2f, 0, 1); break;
        case kParticleM:
            DrawCircleV({mc.x - b * 0.22f, mc.y + b * 0.1f}, b * 0.11f, ColorAlpha(kUUV, 0.8f));
            DrawCircleV({mc.x + b * 0.18f, mc.y - b * 0.18f}, b * 0.11f, ColorAlpha(kUUV, 0.6f));
            DrawCircleV({mc.x + b * 0.12f, mc.y + b * 0.25f}, b * 0.11f, ColorAlpha(kUUV, 0.4f));
            break;
        case kRingM: DrawRing(mc, b * 0.34f, b * 0.48f, 0, 360, 40, c); break;
        case kOutlineM: DrawRectangleLinesEx({x, mc.y - b / 2, b, b}, std::max(1.5f, b * 0.1f), c); break;
        case kDashM: dashed_rect({x, mc.y - b / 2, b, b}, std::max(1.5f, b * 0.1f), b * 0.22f, c); break;
        case kTintM:
            DrawRectangleRec({x, mc.y - b / 2, b, b}, ColorAlpha(c, 0.10f));
            DrawRectangleLinesEx({x, mc.y - b / 2, b, b}, std::max(1.0f, b * 0.08f), ColorAlpha(c, 0.85f));
            break;
    }
    text(s, x + b + fs * 0.45f, y, fs, kInk2);
    return x + b + fs * 0.45f + text_w(s, fs) + fs * 1.3f;
}

void colorbar(float x, float y, float w, float fs, Color lo, Color hi, const std::string& a, const std::string& b) {
    const int steps = 48;
    for (int i = 0; i < steps; ++i)
        DrawRectangleRec({x + w * i / steps, y + fs * 0.1f, w / steps + 0.5f, fs * 0.9f}, lerp(lo, hi, (i + 0.5f) / steps));
    DrawRectangleLinesEx({x, y + fs * 0.1f, w, fs * 0.9f}, 1, kRule);
    text(a, x, y + fs * 1.15f, fs * 0.85f, kInk3);
    text_r(b, x + w, y + fs * 1.15f, fs * 0.85f, kInk3);
}

void legend_true(const Snapshot& s, float x, float y, float fs) {
    x = legend_item(x, y, fs, kMineM, kMine, "mine");
    x = legend_item(x, y, fs, kObjectM, kObject, "object");
    x = legend_item(x, y, fs, kUUVM, kUUV, "UUV + track");
    x = legend_item(x, y, fs, kTintM, kSensor, "sensor footprint");
    if (s.mission) {
        x = legend_item(x, y, fs, kOutlineM, kHome, "home");
        legend_item(x, y, fs, kDashM, kArea, "clearance area");
    }
}

// second legend row (seabed only): depth scale, isobath step, max depth line
void legend_seabed(const Snapshot& s, float x, float y, float fs) {
    if (s.seabed.empty()) return;
    const double scale = depth_scale(s);
    const float w = fs * 9, steps = 48;
    for (int i = 0; i < steps; ++i)
        DrawRectangleRec({x + w * i / steps, y + fs * 0.1f, w / steps + 0.5f, fs * 0.9f},
                         depth_color(scale * (i + 0.5) / steps, scale));
    DrawRectangleLinesEx({x, y + fs * 0.1f, w, fs * 0.9f}, 1, kRule);
    text("0", x, y + fs * 1.15f, fs * 0.85f, kInk3);
    text_r(std::to_string((int)std::lround(scale)) + " m", x + w, y + fs * 1.15f, fs * 0.85f, kInk3);
    x += w + fs * 1.3f;
    {
        const std::string t = "isobaths every " + std::to_string((int)isobath_step(scale)) + " m";
        DrawRectangleRec({x, y + fs * 0.05f, fs, fs}, depth_color(scale * 0.5, scale));
        DrawLineEx({x + fs * 0.5f, y + fs * 0.05f}, {x + fs * 0.5f, y + fs * 1.05f}, 1.2f, {14, 34, 64, 200});
        text(t, x + fs * 1.45f, y, fs, kInk2);
        x += fs * 1.45f + text_w(t, fs) + fs * 1.3f;
    }
    if (s.depth_obs) {
        // white bar on a dark swatch, as on the map
        const float b = fs;
        DrawRectangleRec({x, y + fs * 0.05f, b, b}, depth_color(scale, scale));
        DrawRectangleRec({x + b * 0.42f, y + fs * 0.05f, b * 0.16f, b}, kHalo);
        text("max depth " + std::to_string((int)std::lround(s.depth_max)) + " m", x + b + fs * 0.45f, y, fs, kInk2);
    }
}

void legend_belief(const Snapshot& s, Mode mode, bool truth, float x, float y, float fs, float w) {
    (void)s;
    if (mode == kMixture) {
        x = legend_item(x, y, fs, kSwatch, kWater, "empty");
        x = legend_item(x, y, fs, kSwatch, kMine, "mine");
        x = legend_item(x, y, fs, kSwatch, kObject, "object");
        x = legend_item(x, y, fs, kSwatch, kUnknown, "uncertain");
    } else {
        const float cw = std::min(w * 0.3f, fs * 9);
        if (mode == kPMine) colorbar(x, y, cw, fs, kWater, kMine, "0", "P(mine) 1");
        if (mode == kPObject) colorbar(x, y, cw, fs, kWater, kObject, "0", "P(object) 1");
        if (mode == kEntropy) colorbar(x, y, cw, fs, kWater, {60, 66, 74, 255}, "0", "entropy 1");
        x += cw + fs * 1.3f;
    }
    x = legend_item(x, y, fs, kParticleM, kUUV, "particles");
    x = legend_item(x, y, fs, kRingM, kEstimate, "MAP position");
    if (truth) {
        x = legend_item(x, y, fs, kOutlineM, kMine, "true mine");
        legend_item(x, y, fs, kOutlineM, kObject, "true object");
    }
}

std::string fmt(const char* f, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

std::string caption(const Snapshot& s) {
    std::string pol = s.policy + (s.eval == "none" || s.eval.empty() ? "" : " + " + s.eval);
    std::string fil = s.filter == "rbpf" ? fmt("RBPF (K = %d)", s.particles_k) : s.filter;
    std::string c = fmt("t = %d / %d   \xC2\xB7   policy %s   \xC2\xB7   filter %s   \xC2\xB7   n = %d, seed %llu", s.t,
                        s.horizon, pol.c_str(), fil.c_str(), s.n, (unsigned long long)s.seed);
    if (s.known) c += "   \xC2\xB7   position known";
    if (s.mission) c += fmt("   \xC2\xB7   P(clear) = %.2f", s.rec.clearance);
    if (s.complete) c += "   \xC2\xB7   mission complete";
    return c;
}

void export_png(const RenderTexture2D& rt, int w, int h, const std::string& path) {
    Image img = LoadImageFromTexture(rt.texture);
    ImageFlipVertical(&img);
    if (img.width != w || img.height != h) ImageResize(&img, w, h);
    if (ExportImage(img, path.c_str()))
        std::printf("saved %s (%dx%d)\n", path.c_str(), w, h);
    else
        std::fprintf(stderr, "could not write %s\n", path.c_str());
    UnloadImage(img);
}

}  // namespace

int main(int argc, char** argv) {
    Shared sh;
    sh.cfg.threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    std::string screenshot, font_path;
    int auto_steps = 0;
    bool figure = false, show_caption = true, truth = false;
    float fig_width = 1200, out_scale = 2;
    Mode mode = kMixture;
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
            else if (k == "figure") figure = (v == "1" || v == "true");
            else if (k == "width") fig_width = std::stof(v);
            else if (k == "scale") out_scale = std::stof(v);
            else if (k == "caption") show_caption = (v == "1" || v == "true");
            else if (k == "truth") truth = (v == "1" || v == "true");
            else if (k == "font") font_path = v;
            else if (k == "watch") sh.watch_dir = v;
            else if (k == "gospa_c") sh.gospa.c = std::stod(v);
            else if (k == "gospa_scale") sh.gospa.scale = std::stod(v);
            else if (k == "gospa_every") sh.gospa.every = std::stoi(v);
            else if (k == "view") {
                const auto it = std::find_if(std::begin(kModeKeys), std::end(kModeKeys),
                                             [&](const char* m) { return v == m; });
                if (it == std::end(kModeKeys)) throw std::invalid_argument("mixture | pmine | pobject | entropy");
                mode = Mode(it - std::begin(kModeKeys));
            } else if (!uuv::apply_config_arg(sh.cfg, k, v)) {
                std::fprintf(stderr, "unknown option --%s\n", k.c_str());
                return 2;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "bad value for --%s: %s\n", k.c_str(), e.what());
            return 2;
        }
    }

    const std::vector<std::string> policies = {"dest", "mcts", "rh", "greedy", "lawnmower", "random"};
    const std::vector<std::string> filters = {"rbpf", "factored"};

    // figure layout (logical units): two square maps side by side + legends + caption
    const float fpad = 16, ftitle = 30, flegend = sh.cfg.seabed ? 58 : 30, fcap = 26;
    const float fgrid = (fig_width - 3 * fpad) / 2;
    const float fig_height = fpad + ftitle + fgrid + 10 + flegend + (show_caption ? fcap : 0) + fpad;

    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_VSYNC_HINT);
    if (figure) {
        const float k = std::min(1.0f, 1400.0f / fig_width);
        InitWindow((int)(fig_width * k), (int)(fig_height * k), "UUV mine countermeasures - POMDP viewer");
    } else {
        InitWindow(1500, 860, "UUV mine countermeasures - POMDP viewer");
    }
    SetWindowMinSize(800, 500);
    SetTargetFPS(60);
    load_font(font_path);

    const bool watch = !sh.watch_dir.empty();
    std::thread sim(watch ? watcher : worker, std::ref(sh));
    if (auto_steps > 0) sh.step_requests = auto_steps;

    bool help = true;
    int frames = 0;
    Snapshot s;
    RenderTexture2D rt = {};
    int rt_w = 0, rt_h = 0;
    std::string pending_shot;  // set by S or --screenshot

    while (!WindowShouldClose()) {
        // ---- input
        auto request_reset = [&](bool new_seed) {
            std::lock_guard<std::mutex> lk(sh.mu);
            if (new_seed) ++sh.seed;
            sh.reset = true;
            sh.playing = false;
            sh.step_requests = 0;
        };
        if (watch) {
            if (IsKeyPressed(KEY_RIGHT)) ++sh.watch_move;
            if (IsKeyPressed(KEY_LEFT)) --sh.watch_move;
            if (IsKeyPressed(KEY_A)) sh.follow = !sh.follow;
        }
        if (!watch && IsKeyPressed(KEY_SPACE)) sh.playing = !sh.playing;
        if (!watch && IsKeyPressed(KEY_RIGHT)) ++sh.step_requests;
        if (!watch && IsKeyPressed(KEY_R)) request_reset(false);
        if (!watch && IsKeyPressed(KEY_N)) request_reset(true);
        if (!watch && IsKeyPressed(KEY_P)) {
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                auto it = std::find(policies.begin(), policies.end(), sh.policy);
                sh.policy = it == policies.end() ? policies[0] : policies[((it - policies.begin()) + 1) % policies.size()];
            }
            request_reset(false);
        }
        if (!watch && IsKeyPressed(KEY_F)) {
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                sh.filter = sh.filter == filters[0] ? filters[1] : filters[0];
            }
            request_reset(false);
        }
        if (!watch && IsKeyPressed(KEY_K)) {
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
        if (IsKeyPressed(KEY_S)) pending_shot = std::string(GetWorkingDirectory()) + "/uuv_viz.png";

        std::string watch_name;
        double watch_age = 0;  // seconds since the shown snapshot was written
        {
            std::lock_guard<std::mutex> lk(sh.mu);
            s = sh.snap;
            if (watch && s.valid) {
                watch_name = sh.watch_name + fmt("  (%d/%d)", sh.watch_index, sh.watch_count);
                watch_age = std::chrono::duration<double>(std::filesystem::file_time_type::clock::now() -
                                                          sh.watch_time).count();
            }
        }
        ++frames;
        const bool auto_shot = !screenshot.empty() && s.valid && (s.t >= auto_steps || s.done) && frames > 5;
        if (auto_shot) pending_shot = screenshot;

        // ---- logical canvas size and supersampling
        const float Wwin = (float)GetScreenWidth(), Hwin = (float)GetScreenHeight();
        const float W = figure ? fig_width : Wwin, H = figure ? fig_height : Hwin;
        // export scale for screenshots of figures; on screen 2x supersampling
        const float out_k = figure ? out_scale : 1.0f;
        const float ss = pending_shot.empty() ? 2.0f : 2.0f * out_k;
        const int need_w = (int)std::lround(W * ss), need_h = (int)std::lround(H * ss);
        if (need_w != rt_w || need_h != rt_h) {
            if (rt.id) UnloadRenderTexture(rt);
            rt = LoadRenderTexture(need_w, need_h);
            SetTextureFilter(rt.texture, TEXTURE_FILTER_BILINEAR);
            rt_w = need_w;
            rt_h = need_h;
        }

        BeginTextureMode(rt);
        ClearBackground(kBg);
        Camera2D cam = {};
        cam.zoom = ss;
        BeginMode2D(cam);

        if (!s.valid) {
            text(!s.error.empty() ? "error: " + s.error : watch ? "waiting for a running episode..." : "starting...", 18, 18, 18, s.error.empty() ? kInk2 : kMine);
        } else if (figure) {
            const GridView gt{fpad, fpad + ftitle, fgrid / s.n, s.n};
            const GridView gb{fpad * 2 + fgrid, fpad + ftitle, fgrid / s.n, s.n};
            const float fs = 17, ls = 14;
            text("True world", gt.x, fpad + 2, fs, kInk);
            text(std::string("Belief  ") , gb.x, fpad + 2, fs, kInk);
            text(std::string("(") + kModeNames[mode] + ")", gb.x + text_w("Belief  ", fs), fpad + 4, ls, kInk3);
            draw_true_map(s, gt, true, false);
            draw_belief(s, gb, mode, truth, false);
            const float ly = gt.y + fgrid + 10;
            legend_true(s, gt.x, ly, ls);
            legend_seabed(s, gt.x, ly + ls * 1.9f, ls);
            legend_belief(s, mode, truth, gb.x, ly, ls, fgrid);
            if (show_caption) text(caption(s), gt.x, ly + flegend, 13, kInk3);
        } else {
            const float side = 320, pad = 20, head = 58;
            const float gridw = std::min((W - side - pad * 4) / 2, H - head - pad * 2 - 44);
            text("UUV mine countermeasures", pad, 16, 22, kInk);
            text("active SLAM as a POMDP", pad + text_w("UUV mine countermeasures", 22) + 12, 22, 15, kInk3);
            DrawLineEx({0, head - 8}, {W, head - 8}, 1, kRule);

            const GridView gt{pad, head + 26, gridw / s.n, s.n};
            const GridView gb{pad * 2 + gridw, head + 26, gridw / s.n, s.n};
            text("True world", gt.x, head + 2, 16, kInk);
            text("Belief", gb.x, head + 2, 16, kInk);
            text_r(kModeNames[mode], gb.x + gridw, head + 4, 13, kInk3);
            draw_true_map(s, gt, true, true);
            draw_belief(s, gb, mode, truth, true);
            const float ly = gt.y + gridw + 12;
            legend_true(s, gt.x, ly, 13);
            legend_seabed(s, gt.x, ly + 13 * 1.9f, 13);
            legend_belief(s, mode, truth, gb.x, ly, 13, gridw);

            // side panel: a plain column separated by a rule
            const float px = W - side, py = head - 8;
            DrawLineEx({px, py}, {px, H}, 1, kRule);
            float y = py + 18;
            const float x = px + 20, w = side - 40;
            text(fmt("t = %d / %d", s.t, s.horizon), x, y, 22, kInk);
            const char* state = s.complete ? "mission complete" : s.done ? "done" : watch ? "live"
                                : sh.playing ? "running" : "paused";
            text_r(state, x + w, y + 6, 14, (sh.playing || s.complete || (watch && !s.done)) ? kGood : kInk3);
            y += 36;
            auto kv = [&](const std::string& k, const std::string& v, float fs = 14) {
                text(k, x, y, fs, kInk2);
                text_r(v, x + w, y, fs, kInk);
                y += fs + 7;
            };
            if (watch) kv("episode", watch_name);
            kv("policy", s.policy + (s.eval == "none" || s.eval.empty() ? "" : " + " + s.eval));
            kv("filter", s.filter == "rbpf" ? fmt("RBPF (K = %d)", s.particles_k) : s.filter);
            kv("grid / seed", fmt("n = %d  /  %llu", s.n, (unsigned long long)s.seed));
            kv("position", s.known ? "known" : "unknown (SLAM)");
            y += 6;
            DrawLineEx({x, y}, {x + w, y}, 1, kGridLine);
            y += 10;
            kv("map accuracy", fmt("%.1f %%", 100 * s.rec.map_accuracy));
            kv("P(true position)", fmt("%.3f", s.rec.p_true_pos));
            if (s.mission) kv("P(channel clear)", fmt("%.3f  (target %.2f)", s.rec.clearance, s.clear_target));
            kv("strikes  mine / object", fmt("%d / %d", s.rec.mine_strikes, s.rec.obj_strikes));
            kv("steps on  mine / object", fmt("%d / %d", s.rec.mine_occupancy, s.rec.obj_occupancy));
            kv("near  mine / object", fmt("%d / %d", s.rec.mine_exposure, s.rec.obj_exposure));
            kv("P(mine) of last move", fmt("%.4f", s.rec.p_strike));
            if (!s.seabed.empty()) {
                const double sb = s.seabed[s.true_pos];
                kv("seabed / UUV depth", fmt("%.1f / %.1f m", sb, s.depth_obs ? std::min(sb, s.depth_max) : sb));
                if (s.depth_obs) kv("depth reading", std::isnan(s.rec.depth) ? "-" : fmt("%.1f m (max %.0f)", s.rec.depth, s.depth_max));
            }
            kv("plan time", fmt("%.1f ms", s.rec.plan_ms));
            if (watch) {
                kv("last update", fmt("%.0f s ago", std::max(0.0, watch_age)));
                kv("auto-follow", sh.follow ? "on" : "off");
            } else {
                kv("speed", fmt("%.1f steps/s", sh.speed.load()));
            }
            y += 6;
            DrawLineEx({x, y}, {x + w, y}, 1, kGridLine);
            y += 12;

            const float sh_h = 52, sh_gap = 66;
            if (!s.gospa_hist.empty()) {
                std::vector<float> all, area;
                for (const auto& p : s.gospa_hist) all.push_back((float)p.all), area.push_back((float)p.area);
                sparkline(all, x, y, w, sh_h, {46, 104, 170, 255}, "GOSPA, full map", fmt("%.2f", all.back()), 13);
                y += sh_gap;
                if (s.mission) {
                    const std::string label = s.gospa.scale == 1.0
                                                  ? fmt("GOSPA, area + %g cells", s.gospa.c)
                                                  : fmt("GOSPA, area + %g cells (old: %g)", s.gospa.c,
                                                        s.gospa.c / s.gospa.scale);
                    sparkline(area, x, y, w, sh_h, kPad, label, fmt("%.2f", area.back()), 13);
                    y += sh_gap;
                }
            } else {
                sparkline(s.ham_hist, x, y, w, sh_h, {46, 104, 170, 255}, "map error  E[d_H(M, M*)]",
                          fmt("%.1f", s.rec.hamming), 13);
                y += sh_gap;
            }
            sparkline(s.pos_hist, x, y, w, sh_h, kInk, "position error  E||p - p*||", fmt("%.3f", s.rec.msee_pos), 13);
            y += sh_gap;
            if (s.mission) {
                const float lo = 0, hi = 1;
                sparkline(s.clear_hist, x, y, w, sh_h, kGood, "P(channel clear)", fmt("%.3f", s.rec.clearance), 13,
                          &lo, &hi);
            } else {
                sparkline(s.cost_hist, x, y, w, sh_h, kMine, "discounted cost", fmt("%.1f", s.rec.disc_cost), 13);
            }
            y += sh_gap + 10;

            if (help) {
                const std::vector<std::pair<const char*, const char*>> sim_keys = {{"Space", "play / pause"},   {"Right", "single step"},
                                         {"R", "restart episode"},    {"N", "new map (seed + 1)"},
                                         {"P", "cycle policy"},       {"F", "RBPF / factored"},
                                         {"K", "known position"},     {"M", "belief view"},
                                         {"T", "truth overlay"},      {"Up / Down", "speed"},
                                         {"S", "screenshot"},         {"H", "hide help"}};
                const std::vector<std::pair<const char*, const char*>> watch_keys = {
                    {"Left / Right", "switch episode"}, {"A", "auto-follow on / off"}, {"M", "belief view"},
                    {"T", "truth overlay"}, {"S", "screenshot"}, {"H", "hide help"}};
                for (const auto& kd : watch ? watch_keys : sim_keys) {
                    if (y > H - 26) break;
                    text(kd.first, x, y, 12.5f, kInk2);
                    text(kd.second, x + 80, y, 12.5f, kInk3);
                    y += 17;
                }
            }
        }
        EndMode2D();
        EndTextureMode();

        if (!pending_shot.empty() && s.valid) {
            export_png(rt, (int)std::lround(W * out_k), (int)std::lround(H * out_k), pending_shot);
            pending_shot.clear();
            if (auto_shot) break;
        }

        BeginDrawing();
        ClearBackground(kBg);
        // fit the canvas into the window (exact 1:2 in interactive mode -> 2x2 box filter)
        const float fit = std::min(Wwin / W, Hwin / H);
        const float dw = W * fit, dh = H * fit;
        DrawTexturePro(rt.texture, {0, 0, (float)rt.texture.width, -(float)rt.texture.height},
                       {(Wwin - dw) / 2, (Hwin - dh) / 2, dw, dh}, {0, 0}, 0, WHITE);
        EndDrawing();
    }

    sh.quit = true;
    sim.join();
    if (rt.id) UnloadRenderTexture(rt);
    CloseWindow();
    return 0;
}
