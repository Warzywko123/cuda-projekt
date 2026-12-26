// Równoległa wersja wzorcowa dla CPU (OpenMP). Używają jej oba programy:
// cpu_omp mierzy jej czas, a gpu porównuje z nią swoje wyniki.
#include "common.h"

// Liczymy naraz paczkę CHUNK sąsiednich elementów jednego wiersza OUT.
// 128 liczb float = 512 B, więc paczka sum stale siedzi w pamięci L1.
constexpr int CHUNK = 128;

void stencilCpu(const float* tab, float* out, int N, int R) {
    const int M = outSize(N, R);
    const int K = 2 * R + 1;

    // Każdy wątek dostaje własny, ciągły zakres wierszy OUT, więc nie ma wyścigów.
    // Współdzielone: tab, out, N, R, M, K. Prywatne: wszystko zadeklarowane w pętli.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        float* outRow = out + static_cast<std::size_t>(i) * M;

        for (int j0 = 0; j0 < M; j0 += CHUNK) {
            const int n = std::min(CHUNK, M - j0);
            float sum[CHUNK] = {};

            for (int u = 0; u < K; ++u) {
                const float* row = tab + static_cast<std::size_t>(i + u) * N + j0;
                for (int v = 0; v < K; ++v) {
                    // Instrukcje wektorowe: jedno dodawanie dla wielu elementów OUT.
#pragma omp simd
                    for (int p = 0; p < n; ++p) sum[p] += row[v + p];
                }
            }
            for (int p = 0; p < n; ++p) outRow[j0 + p] = sum[p];
        }
    }
}
