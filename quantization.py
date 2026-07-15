import numpy as np
import itertools as it
from math import comb

class TypeLattice:
    """Type-lattice quantization of the belief simplex (Saldi 2017).

    For resolution N, the lattice is
        Pi_N = { (k_1/N, ..., k_m/N) : k_i in Z_+, sum_i k_i = N },
    i.e. every probability vector on X whose entries are multiples of 1/N.
    |Pi_N| = C(N + m - 1, m - 1).

    The quantizer Q_N maps an arbitrary belief to the nearest lattice point
    under the Euclidean (l2) metric, computed directly (no brute-force search
    over Pi_N) via largest-remainder rounding, per Saldi 2017 Sec. V-A.
    """

    def __init__(self, m, N):
        self.m = m          # |X|, dimension of the simplex
        self.N = N          # lattice resolution
        self.size = comb(N + m - 1, m - 1)   # |Pi_N|

    # ==== distance metric ====
    # NOTE: this is the l2 metric on the BELIEF simplex (used by Q_N). The Rao
    # exploration term needs a metric d_M on MAPS (Hamming/semantic) instead --
    # that is a separate function and does not belong here.

    @staticmethod
    def distance(pi, pi_prime):
        """Euclidean (l2) distance between two probability vectors."""
        return np.linalg.norm(np.asarray(pi) - np.asarray(pi_prime))

    # ==== quantizer Q_N ====

    def quantize(self, pi):
        """Q_N(pi): nearest lattice point to pi under the l2 metric.

        Minimising sum_i (k_i/N - pi_i)^2 s.t. sum_i k_i = N, k_i in Z_+ is the
        largest-remainder rounding: floor(N*pi), then hand the leftover units to
        the largest fractional parts.
        """
        N = self.N
        x = np.asarray(pi, dtype=float) * N

        k = np.floor(x).astype(int)
        frac = x - k
        deficit = N - int(k.sum())

        if deficit > 0:
            # give +1 to the 'deficit' entries with the largest fractional part
            idx = np.argsort(-frac)[:deficit]
            k[idx] += 1
        elif deficit < 0:
            # numerical over-count: remove units from smallest fractional parts
            # (restricted to entries that still have mass to give back)
            givable = np.where(k > 0)[0]
            order = givable[np.argsort(frac[givable])]
            k[order[:(-deficit)]] -= 1

        return k / N

    # ==== covering radius ====

    def covering_radius(self):
        """Maximum l2 quantization error b_2 = (1/N) sqrt(a(m-a)/m), a=floor(m/2)."""
        a = self.m // 2
        return (1 / self.N) * np.sqrt(a * (self.m - a) / self.m)

    # ==== full enumeration of Pi_N (exponential -- small N/m only) ====

    def enumerate_lattice(self):
        """Yield every lattice point in Pi_N as a probability vector.

        There are C(N+m-1, m-1) of them, so only use for small N and m. We pick,
        with repetition, which of the m bins each of the N units falls into --
        every such multiset is one composition summing to N.
        """
        for bins in it.combinations_with_replacement(range(self.m), self.N):
            counts = np.zeros(self.m, dtype=np.int32)
            for b in bins:
                counts[b] += 1
            yield counts / self.N


