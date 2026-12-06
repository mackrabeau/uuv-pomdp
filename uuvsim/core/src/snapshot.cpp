#include "uuv/snapshot.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace uuv {

namespace {

// Native byte layout (writer and reader are built together, on one machine).
// The header holds sizeof(StepRecord), so a different build is rejected.
constexpr char kMagic[8] = {'U', 'U', 'V', 'S', 'N', 'A', 'P', '3'};
static_assert(std::is_trivially_copyable<StepRecord>::value, "StepRecord is saved as raw bytes");

struct Writer {
    std::string buf;
    void raw(const void* p, size_t n) { buf.append(static_cast<const char*>(p), n); }
    template <class T> void operator()(const T& v) {
        static_assert(std::is_trivially_copyable<T>::value, "needs its own overload");
        raw(&v, sizeof v);
    }
    void operator()(const std::string& v) {
        (*this)((uint64_t)v.size());
        raw(v.data(), v.size());
    }
    template <class T> void operator()(const std::vector<T>& v) {
        (*this)((uint64_t)v.size());
        for (const auto& x : v) (*this)(x);
    }
    void operator()(const std::pair<int, double>& v) {
        (*this)(v.first);
        (*this)(v.second);
    }
};

struct Reader {
    const std::string& buf;
    size_t at = 0;
    void raw(void* p, size_t n) {
        if (n > buf.size() - at) throw std::runtime_error("truncated snapshot");
        if (n) std::memcpy(p, buf.data() + at, n);
        at += n;
    }
    size_t size() {  // every element takes at least one byte
        uint64_t n = 0;
        (*this)(n);
        if (n > buf.size() - at) throw std::runtime_error("bad snapshot length");
        return (size_t)n;
    }
    template <class T> void operator()(T& v) {
        static_assert(std::is_trivially_copyable<T>::value, "needs its own overload");
        raw(&v, sizeof v);
    }
    void operator()(std::string& v) {
        v.resize(size());
        raw(&v[0], v.size());
    }
    template <class T> void operator()(std::vector<T>& v) {
        v.resize(size());
        for (auto& x : v) (*this)(x);
    }
    void operator()(std::pair<int, double>& v) {
        (*this)(v.first);
        (*this)(v.second);
    }
};

// one list of the saved fields, used for both directions
template <class S, class Io> void fields(S& s, Io& io) {
    io(s.valid), io(s.done), io(s.complete);
    io(s.n), io(s.L), io(s.t), io(s.horizon), io(s.true_pos), io(s.last_action), io(s.fallbacks), io(s.particles_k);
    io(s.policy), io(s.filter), io(s.eval);
    io(s.known), io(s.mission);
    io(s.ar0), io(s.ar1), io(s.ac0), io(s.ac1);
    io(s.home), io(s.clear_target), io(s.seed);
    io(s.map), io(s.path), io(s.pos), io(s.cells), io(s.particles), io(s.footprint), io(s.rec);
    io(s.ham_hist), io(s.pos_hist), io(s.cost_hist), io(s.clear_hist);
    io(s.gospa), io(s.pad), io(s.gospa_hist);
    io(s.seabed), io(s.depth_obs), io(s.depth_max), io(s.depth_hist);
}

// the viewer indexes with these values, so check them before they are used
bool consistent(const Snapshot& s) {
    if (s.n <= 0 || s.n > 100000 || s.L < 2 || s.L > 3) return false;
    const size_t nc = (size_t)s.n * s.n;
    auto cells_ok = [&](const std::vector<int>& v) {
        for (int k : v)
            if (k < 0 || (size_t)k >= nc) return false;
        return true;
    };
    for (const auto& p : s.particles)
        if (p.first < 0 || (size_t)p.first >= nc) return false;
    for (int8_t l : s.map)
        if (l < 0 || l >= s.L) return false;
    return s.valid && s.map.size() == nc && s.pos.size() == nc && s.cells.size() == nc * s.L &&
           (s.seabed.empty() || s.seabed.size() == nc) &&
           cells_ok({s.true_pos}) && cells_ok(s.home) && cells_ok(s.path) && cells_ok(s.footprint);
}

}  // namespace

void capture(const Episode& ep, Snapshot& s) {
    const auto& m = ep.model();
    s.valid = true;
    s.error.clear();
    s.done = ep.done();
    s.complete = ep.complete();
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
    s.mission = m.cfg().mission;
    s.clear_target = m.cfg().clear_target;
    if (s.mission) {
        s.ar0 = m.area_r0();
        s.ar1 = m.area_r1();
        s.ac0 = m.area_c0();
        s.ac1 = m.area_c1();
        s.home = m.home_cells();
    } else {
        s.home.clear();
    }
    s.footprint.clear();
    if (ep.t() > 0)
        for (const auto& fe : m.footprint(ep.true_pos(), m.sensor_of(s.last_action))) s.footprint.push_back(fe.cell);
    s.ham_hist.clear();
    s.pos_hist.clear();
    s.cost_hist.clear();
    s.clear_hist.clear();
    s.depth_hist.clear();
    s.seabed = m.seabed();
    s.depth_obs = m.depth_obs();
    s.depth_max = m.cfg().depth_max;
    for (const auto& r : ep.log()) {
        s.depth_hist.push_back((float)r.depth);
        s.ham_hist.push_back((float)r.hamming);
        s.pos_hist.push_back((float)r.msee_pos);
        s.cost_hist.push_back((float)r.disc_cost);
        s.clear_hist.push_back((float)r.clearance);
    }
    s.gospa = ep.gospa_options();
    s.pad = padded_area(m, s.gospa.c);
    s.gospa_hist = ep.gospa_scores();
}

bool save_snapshot(const Snapshot& s, const std::string& path) noexcept {
    try {
        Writer w;
        w.raw(kMagic, sizeof kMagic);
        w((uint64_t)sizeof(StepRecord));
        fields(s, w);
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write(w.buf.data(), (std::streamsize)w.buf.size());
            f.close();
            if (!f) return false;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);  // replaces the old snapshot
        return !ec;
    } catch (...) {
        return false;
    }
}

bool load_snapshot(const std::string& path, Snapshot& s) noexcept {
    try {
        std::string buf;
        {
            std::ifstream f(path, std::ios::binary);
            if (!f) return false;
            buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        Reader r{buf};
        char magic[sizeof kMagic];
        uint64_t rec_size = 0;
        r.raw(magic, sizeof magic);
        r(rec_size);
        if (std::memcmp(magic, kMagic, sizeof magic) != 0 || rec_size != sizeof(StepRecord)) return false;
        Snapshot in;
        fields(in, r);
        if (r.at != buf.size() || !consistent(in)) return false;
        s = std::move(in);
        return true;
    } catch (...) {
        return false;
    }
}

void run_until(Episode& ep, int t, const std::string& path, double interval) {
    if (path.empty()) {
        while (!ep.done() && ep.t() < t) ep.step();
        return;
    }
    using clock = std::chrono::steady_clock;
    Snapshot s;
    auto save = [&]() {
        try {
            capture(ep, s);
        } catch (...) {  // e.g. out of memory: the display must not stop the run
            return false;
        }
        return save_snapshot(s, path);
    };
    save();
    auto last = clock::now();
    while (!ep.done() && ep.t() < t) {
        ep.step();
        if (std::chrono::duration<double>(clock::now() - last).count() >= interval) {
            save();
            last = clock::now();
        }
    }
    // the last one matters (it says the episode is over): retry if the viewer is reading
    for (int i = 0; i < 20 && !save(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

}  // namespace uuv
