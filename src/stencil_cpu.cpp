// Równoległa wersja wzorcowa dla CPU (OpenMP). Używają jej oba programy:
// cpu_omp mierzy jej czas, a gpu porównuje z nią swoje wyniki.
#include "common.h"

// Liczymy naraz paczkę CHUNK sąsiednich elementów jednego wiersza OUT.
// 128 liczb float = 16 rejestrów AVX2, czyli dokładnie tyle, ile ma procesor,
// więc sumy częściowe w ogóle nie wychodzą do pamięci.
constexpr int CHUNK = 128;

// Sumy otoczeń K x K dla n sąsiednich elementów OUT; src to lewy górny róg pierwszego z nich.
static inline void sumChunk(const float* src, float* dst, int N, int K, int n) {
    float sum[CHUNK] = {};
    for (int u = 0; u < K; ++u) {
        const float* row = src + static_cast<std::size_t>(u) * N;
        for (int v = 0; v < K; ++v) {
            // Instrukcje wektorowe: jedno dodawanie dla wielu elementów OUT.
#pragma omp simd
            for (int p = 0; p < n; ++p) sum[p] += row[v + p];
        }
    }
    for (int p = 0; p < n; ++p) dst[p] = sum[p];
}

void stencilCpu(const float* tab, float* out, int N, int R) {
    const int M = outSize(N, R);
    const int K = 2 * R + 1;

    // Każdy wątek dostaje własny, ciągły zakres wierszy OUT, więc nie ma wyścigów.
    // Współdzielone: tab, out, N, R, M, K. Prywatne: wszystko zadeklarowane w pętli.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const float* src = tab + static_cast<std::size_t>(i) * N;
        float* dst = out + static_cast<std::size_t>(i) * M;
        int j = 0;
        // Pełne paczki osobno: stała długość pozwala kompilatorowi trzymać sumy w rejestrach.
        for (; j + CHUNK <= M; j += CHUNK) sumChunk(src + j, dst + j, N, K, CHUNK);
        if (j < M) sumChunk(src + j, dst + j, N, K, M - j);
    }
}
