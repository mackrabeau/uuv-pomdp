#pragma once
// Small, platform-independent RNG. std:: distributions are implementation
// defined, so the same seed would give different episodes on MSVC vs clang;
// everything here is bit-identical across compilers.

#include <cmath>
#include <cstdint>

namespace uuv {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Deterministic seed derivation: hash_seed(seed, stream) gives independent
// streams (map, per-step environment noise, filter, policy, ...).
inline uint64_t hash_seed(uint64_t a, uint64_t b) {
    uint64_t s = a * 0x9e3779b97f4a7c15ULL ^ (b + 0x632be59bd9b4e019ULL + (a << 6) + (a >> 2));
    return splitmix64(s);
}

// xoshiro256**
class Rng {
public:
    explicit Rng(uint64_t seed = 0) { reseed(seed); }

    void reseed(uint64_t seed) {
        for (auto& v : s_) v = splitmix64(seed);
    }

    uint64_t next() {
        const uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    // uniform in [0, 1)
    double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }

    // standard normal (Box-Muller, two uniforms per draw)
    double normal() {
        const double u1 = 1.0 - uniform(), u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }

    // uniform integer in [0, n)
    int below(int n) { return int(uniform() * n); }

    // sample index from unnormalised weights p[0..n)
    int categorical(const double* p, int n) {
        double total = 0.0;
        for (int i = 0; i < n; ++i) total += p[i];
        double u = uniform() * total;
        int last = 0;
        for (int i = 0; i < n; ++i) {
            if (p[i] <= 0.0) continue;
            last = i;
            u -= p[i];
            if (u < 0.0) return i;
        }
        return last;
    }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t s_[4];
};

}  // namespace uuv
