// Program CPU (OpenMP) — punkt odniesienia wydajności.
// Użycie: ./cpu_omp N R [wątki] [powtórzenia]
//   wątki       domyślnie wszystkie dostępne (0 = też wszystkie)
//   powtórzenia domyślnie 5
//   --naglowek  zamiast N R: wypisuje tylko nagłówek CSV (wspólny z programem gpu)
// Na stdout idzie wiersz CSV, na stderr opis dla człowieka.

#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common.h"

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--naglowek") == 0) {
        std::puts(kCsvHeader);
        return EXIT_SUCCESS;
    }
    if (argc < 3) {
        std::fprintf(stderr, "Użycie: %s N R [wątki] [powtórzenia]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int N = std::atoi(argv[1]);
    const int R = std::atoi(argv[2]);
    const int threadsArg = argc > 3 ? std::atoi(argv[3]) : 0;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    if (R < 1 || N <= 2 * R || threadsArg < 0 || reps < 1) {
        std::fprintf(stderr, "Błędne parametry: wymagane R >= 1, N > 2R, powtórzenia >= 1\n");
        return EXIT_FAILURE;
    }
    if (threadsArg > 0) omp_set_num_threads(threadsArg);
    const int threads = omp_get_max_threads();

    const int M = outSize(N, R);
    const std::vector<float> tab = generateInput(N);
    std::vector<float> out(static_cast<std::size_t>(M) * M);

    warmUp([&] { stencilCpu(tab.data(), out.data(), N, R); });

    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        const double start = omp_get_wtime();
        stencilCpu(tab.data(), out.data(), N, R);
        times.push_back(omp_get_wtime() - start);
    }

    const Timing t = summarize(times);
    const double gflops = flopCount(N, R) / t.median / 1e9;
    std::fprintf(stderr, "CPU: N=%d R=%d, %d wątków: %.6f s, %.1f GFLOP/s (OUT[0][0]=%g)\n",
                 N, R, threads, t.median, gflops, out[0]);
    std::printf("cpu,%d,%d,,,%d,%d,%.9f,%.9f,%.9f,%.3f,,,\n", N, R, threads, reps, t.median, t.min,
                t.max, gflops);
    return EXIT_SUCCESS;
}
