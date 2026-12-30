// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include <zynum/standard/cblas.h>

#include <array>
#include <atomic>
#include <complex>
#include <cstdio>
#include <thread>

namespace {
constexpr int m = 35, n = 29, k = 37;
constexpr int workers = 4, rounds = 24;
constexpr double sentinel = 12345.5;
using Complex = zynum_blas_complex_double;

// Small dyadics keep every product and sum exact in binary64.
double value(int i, int j) {
    return ((3 * i + 5 * j) % 17 - 8) / 8.0;
}
std::complex<double> a(int i, int p) {
    return {value(i, p), value(p + 1, i)};
}
std::complex<double> b(int p, int j) {
    return {value(p + 2, j), value(j, p + 3)};
}

struct Inputs {
    static constexpr int da = m + 3, db = n + 5;
    static constexpr int za = k + 3, zb = n + 5;
    std::array<double, k * da> real_a;
    std::array<double, k * db> real_b;
    std::array<Complex, m * za> complex_a;
    std::array<Complex, k * zb> complex_b;

    Inputs() {
        real_a.fill(sentinel);
        real_b.fill(sentinel);
        complex_a.fill({sentinel, -sentinel});
        complex_b.fill({sentinel, -sentinel});
        for (int p = 0; p < k; ++p) {
            for (int i = 0; i < m; ++i) {
                real_a[p * da + i] = a(i, p).real();
                complex_a[i * za + p] = {a(i, p).real(), a(i, p).imag()};
            }
            for (int j = 0; j < n; ++j) {
                real_b[p * db + j] = b(p, j).real();
                complex_b[p * zb + j] = {b(p, j).real(), b(p, j).imag()};
            }
        }
    }
};

void rendezvous(std::atomic<int>& arrivals, int phase) {
    // Monotone arrival count avoids a reset race between consecutive phases.
    arrivals.fetch_add(1);
    while (arrivals.load() < workers * (phase + 1))
        std::this_thread::yield();
}

bool real_gemm(const Inputs& input, double initial, std::atomic<int>& arrivals, int phase) {
    constexpr int ldc = n + 7;
    constexpr double alpha = 0.5, beta = -0.25;
    std::array<double, m * ldc> c;
    c.fill(sentinel);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            c[i * ldc + j] = initial;
    rendezvous(arrivals, phase);
    cblas_dgemm(CblasRowMajor, CblasConjTrans, CblasNoTrans, m, n, k,
                alpha, input.real_a.data(), Inputs::da, input.real_b.data(),
                Inputs::db, beta, c.data(), ldc);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < ldc; ++j) {
            double expected = sentinel;
            if (j < n) {
                double sum = 0;
                for (int p = 0; p < k; ++p)
                    sum += a(i, p).real() * b(p, j).real();
                expected = alpha * sum + beta * initial;
            }
            if (c[i * ldc + j] != expected)
                return false;
        }
    }
    return true;
}

bool complex_gemm(const Inputs& input, double initial, std::atomic<int>& arrivals, int phase) {
    constexpr int ldc = m + 7;
    constexpr Complex alpha{0.5, -0.25}, beta{-0.25, 0.5};
    std::array<Complex, n * ldc> c;
    c.fill({sentinel, -sentinel});
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            c[j * ldc + i] = {initial, -0.5 * initial};
    rendezvous(arrivals, phase);
    cblas_zgemm(CblasColMajor, CblasConjTrans, CblasConjTrans, m, n, k,
                &alpha, input.complex_a.data(), Inputs::za, input.complex_b.data(),
                Inputs::zb, &beta, c.data(), ldc);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ldc; ++i) {
            std::complex<double> expected{sentinel, -sentinel};
            if (i < m) {
                std::complex<double> sum{};
                for (int p = 0; p < k; ++p)
                    sum += std::conj(a(i, p)) * std::conj(b(p, j));
                expected = std::complex<double>{alpha.real, alpha.imag} * sum
                         + std::complex<double>{beta.real, beta.imag}
                         * std::complex<double>{initial, -0.5 * initial};
            }
            const auto actual = c[j * ldc + i];
            if (actual.real != expected.real() || actual.imag != expected.imag())
                return false;
        }
    }
    return true;
}
} // namespace

int main() {
    const Inputs input;
    std::atomic<int> arrivals{0};
    std::atomic<bool> passed{true};
    std::array<std::thread, workers> threads;
    for (int worker = 0; worker < workers; ++worker) {
        threads[worker] = std::thread([&, worker] {
            for (int phase = 0; phase < 2 * rounds; ++phase) {
                const double initial = (1 + worker + phase * workers) / 8.0;
                const bool real = (worker + phase) % 2 == 0;
                const bool ok = real ? real_gemm(input, initial, arrivals, phase)
                                     : complex_gemm(input, initial, arrivals, phase);
                if (!ok) {
                    std::fprintf(stderr, "%s failed: worker %d, phase %d\n",
                                 real ? "dgemm" : "zgemm", worker, phase);
                    passed.store(false);
                }
            }
        });
    }
    for (auto& thread : threads)
        thread.join();
    return passed.load() ? 0 : 1;
}
