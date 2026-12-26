// Program GPU — kernel w dwóch wariantach dostępu do pamięci.
// Użycie: ./gpu N R BS WARIANT [powtórzenia] [test]
//   BS          16 | 32  (blok BS x BS wątków)
//   WARIANT     1 = efektywny   (odczyty globalne łączone, brak konfliktów banków)
//               2 = nieefektywny (odczyty niełączone, konflikty banków)
//   powtórzenia domyślnie 5
//   test        1 = porównaj wynik z CPU (domyślnie), 0 = pomiń (duże N)
// Na stdout idzie wiersz CSV, na stderr opis dla człowieka.
//
// Oba kernele działają tak samo:
//   1. blok wspólnie kopiuje z TAB do pamięci współdzielonej kafelek S x S, S = BS + 2R,
//   2. bariera __syncthreads(), żeby nikt nie czytał, zanim kafelek jest gotowy,
//   3. każdy wątek sumuje swoje otoczenie (2R+1) x (2R+1) już tylko z kafelka,
//   4. każdy wątek zapisuje jeden element OUT.
// Różnią się wyłącznie kolejnością adresów w krokach 1 i 3.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#include "common.h"

constexpr int WARP = 32;   // wątki warpa wykonują tę samą instrukcję jednocześnie
constexpr int BANKS = 32;  // bank słowa float w pamięci współdzielonej = indeks % 32

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        const cudaError_t err_ = (call);                                                   \
        if (err_ != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA: %s (%s:%d)\n", cudaGetErrorString(err_), __FILE__, \
                         __LINE__);                                                        \
            std::exit(EXIT_FAILURE);                                                       \
        }                                                                                  \
    } while (0)

// Długość wiersza kafelka w wariancie 1 (w liczbach float).
// BS=32: warp to jeden wiersz wątków, czyta 32 kolejne słowa, więc konfliktów nie ma nigdy.
// BS=16: warp to dwa wiersze po 16 wątków. Drugi wiersz trafia w pozostałe 16 banków tylko
//        wtedy, gdy długość wiersza % 32 == 16, dlatego w razie potrzeby ją powiększamy.
template <int BS>
__host__ __device__ inline int paddedWidth(int S) {
    if (BS % BANKS == 0) return S;
    return S + (BS - S % BANKS + BANKS) % BANKS;
}

// ---------------------------------------------------------------------------
// WARIANT 1 — efektywny
// ---------------------------------------------------------------------------
template <int BS>
__global__ void kernelEfficient(const float* TAB, float* OUT, int N, int R) {
    extern __shared__ float tile[];  // rozmiar podawany przy uruchomieniu kernela

    const int S = BS + 2 * R;
    const int W = paddedWidth<BS>(S);
    const int M = N - 2 * R;
    const int row0 = blockIdx.y * BS;  // lewy górny róg kafelka w TAB
    const int col0 = blockIdx.x * BS;
    // Na prawym i dolnym brzegu kafelek wystaje poza TAB, więc go przycinamy.
    const int rows = (N - row0 < S) ? N - row0 : S;
    const int cols = (N - col0 < S) ? N - col0 : S;

    const int tid = threadIdx.y * BS + threadIdx.x;
    const int lane = tid % WARP;  // numer wątku w warpie
    const int warp = tid / WARP;  // numer warpa w bloku
    const int warps = BS * BS / WARP;

    // Warp bierze cały wiersz, a jego wątki 32 sąsiednie kolumny:
    // 32 kolejne adresy = 128 B = jedna linia pamięci.
    for (int y = warp; y < rows; y += warps)
        for (int x = lane; x < cols; x += WARP)
            tile[y * W + x] = TAB[(row0 + y) * N + col0 + x];

    __syncthreads();

    const int i = row0 + threadIdx.y;
    const int j = col0 + threadIdx.x;
    if (i >= M || j >= M) return;  // wątek poza OUT (rozmiar niepodzielny przez BS)

    // Sąsiednie wątki czytają sąsiednie słowa, czyli różne banki.
    const int k = 2 * R + 1;
    float sum = 0.0f;
    for (int u = 0; u < k; ++u)
        for (int v = 0; v < k; ++v)
            sum += tile[(threadIdx.y + u) * W + threadIdx.x + v];

    OUT[i * M + j] = sum;
}

// ---------------------------------------------------------------------------
// WARIANT 2 — nieefektywny
// ---------------------------------------------------------------------------
template <int BS>
__global__ void kernelInefficient(const float* TAB, float* OUT, int N, int R) {
    extern __shared__ float tile[];

    const int S = BS + 2 * R;
    const int M = N - 2 * R;
    const int row0 = blockIdx.y * BS;
    const int col0 = blockIdx.x * BS;
    const int rows = (N - row0 < S) ? N - row0 : S;
    const int cols = (N - col0 < S) ? N - col0 : S;

    const int tid = threadIdx.y * BS + threadIdx.x;
    const int lane = tid % WARP;
    const int warp = tid / WARP;
    const int warps = BS * BS / WARP;

    // Zamiana ról: warp bierze kolumnę, a jego wątki 32 kolejne wiersze.
    // Adresy są odległe o N liczb, więc każdy wątek trafia w inną linię pamięci.
    // Kafelek jest zapisany kolumnami (transponowany): element (y, x) leży pod x*S + y.
    for (int x = warp; x < cols; x += warps)
        for (int y = lane; y < rows; y += WARP)
            tile[x * S + y] = TAB[(row0 + y) * N + col0 + x];

    __syncthreads();

    const int i = row0 + threadIdx.y;
    const int j = col0 + threadIdx.x;
    if (i >= M || j >= M) return;

    // Sąsiednie wątki czytają słowa odległe o S. Gdy S ma z 32 wspólny dzielnik,
    // wiele wątków warpa trafia w ten sam bank i odczyt idzie na raty.
    const int k = 2 * R + 1;
    float sum = 0.0f;
    for (int u = 0; u < k; ++u)
        for (int v = 0; v < k; ++v)
            sum += tile[(threadIdx.x + v) * S + threadIdx.y + u];

    OUT[i * M + j] = sum;
}

// ---------------------------------------------------------------------------
// Uruchomienie
// ---------------------------------------------------------------------------

// Pamięć współdzielona potrzebna na kafelek, w bajtach.
template <int BS>
std::size_t tileBytes(int R, int variant) {
    const int S = BS + 2 * R;
    const int W = variant == 1 ? paddedWidth<BS>(S) : S;
    return static_cast<std::size_t>(W) * S * sizeof(float);
}

template <int BS>
void launch(const float* dTab, float* dOut, int N, int R, int variant) {
    // Tyle bloków, żeby pokryć całe OUT, z zaokrągleniem w górę.
    const int blocks = (outSize(N, R) + BS - 1) / BS;
    const dim3 grid(blocks, blocks);
    const dim3 block(BS, BS);
    const std::size_t shared = tileBytes<BS>(R, variant);
    if (variant == 1) {
        kernelEfficient<BS><<<grid, block, shared>>>(dTab, dOut, N, R);
    } else {
        kernelInefficient<BS><<<grid, block, shared>>>(dTab, dOut, N, R);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Teoretyczny CGMA dla pełnego bloku: dodawania / (odczyty TAB + zapisy OUT).
double cgma(int BS, int R) {
    const double s = BS + 2.0 * R;
    const double k = 2.0 * R + 1.0;
    const double threads = static_cast<double>(BS) * BS;
    return threads * (k * k - 1.0) / (s * s + threads);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Użycie: %s N R BS(16|32) WARIANT(1|2) [powtórzenia] [test 0|1]\n",
                     argv[0]);
        return EXIT_FAILURE;
    }
    const int N = std::atoi(argv[1]);
    const int R = std::atoi(argv[2]);
    const int BS = std::atoi(argv[3]);
    const int variant = std::atoi(argv[4]);
    const int reps = argc > 5 ? std::atoi(argv[5]) : 5;
    const bool test = argc > 6 ? std::atoi(argv[6]) != 0 : true;
    // N <= 46340, bo indeksy w kernelu są typu int (N*N < 2^31).
    if (R < 1 || N <= 2 * R || N > 46340 || (BS != 16 && BS != 32) ||
        (variant != 1 && variant != 2) || reps < 1) {
        std::fprintf(stderr, "Błędne parametry: R >= 1, 2R < N <= 46340, BS 16|32, wariant 1|2\n");
        return EXIT_FAILURE;
    }

    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::fprintf(stderr, "Karta: %s, CC %d.%d, %d SM, %zu B pamięci współdzielonej na blok\n",
                 prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                 static_cast<std::size_t>(prop.sharedMemPerBlock));

    const std::size_t shared = BS == 16 ? tileBytes<16>(R, variant) : tileBytes<32>(R, variant);
    if (shared > static_cast<std::size_t>(prop.sharedMemPerBlock)) {
        std::fprintf(stderr, "Kafelek zajmuje %zu B i nie mieści się w pamięci współdzielonej: "
                             "zmniejsz R\n", shared);
        return EXIT_FAILURE;
    }

    const int M = outSize(N, R);
    const std::vector<float> tab = generateInput(N);
    std::vector<float> out(static_cast<std::size_t>(M) * M);

    float* dTab = nullptr;
    float* dOut = nullptr;
    CUDA_CHECK(cudaMalloc(&dTab, tab.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, out.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dTab, tab.data(), tab.size() * sizeof(float), cudaMemcpyHostToDevice));
    // Same bity 1 to NaN: element OUT, którego żaden wątek nie policzy, wyjdzie w teście.
    CUDA_CHECK(cudaMemset(dOut, 0xFF, out.size() * sizeof(float)));

    const auto run = [&] {
        if (BS == 16) launch<16>(dTab, dOut, N, R, variant);
        else launch<32>(dTab, dOut, N, R, variant);
    };

    warmUp([&] {
        run();
        CUDA_CHECK(cudaDeviceSynchronize());
    });

    // Kernel startuje asynchronicznie (CPU nie czeka na jego koniec), dlatego czas
    // odczytujemy ze znaczników, które stawia sama karta przed kernelem i po nim.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        run();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms / 1000.0);
    }

    const Timing t = summarize(times);
    const double gflops = flopCount(N, R) / t.median / 1e9;
    std::fprintf(stderr, "GPU: N=%d R=%d BS=%d wariant %d: %.6f s, %.1f GFLOP/s\n", N, R, BS,
                 variant, t.median, gflops);
    std::printf("gpu,%d,%d,%d,%d,%d,%d,%.9f,%.9f,%.9f,%.3f,%.3f,", N, R, BS, variant, BS * BS, reps,
                t.median, t.min, t.max, gflops, cgma(BS, R));

    int status = EXIT_SUCCESS;
    if (test) {
        CUDA_CHECK(cudaMemcpy(out.data(), dOut, out.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        std::vector<float> ref(out.size());
        stencilCpu(tab.data(), ref.data(), N, R);
        const Comparison c = compareResults(ref, out);
        std::printf("%zu,%.3e\n", c.errors, c.maxRelError);
        std::fprintf(stderr, "Test: %s (błędnych %zu z %zu, największy błąd względny %.2e)\n",
                     c.errors == 0 ? "OK" : "BŁĄD", c.errors, out.size(), c.maxRelError);
        if (c.errors != 0) status = EXIT_FAILURE;
    } else {
        std::printf(",\n");
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dTab));
    CUDA_CHECK(cudaFree(dOut));
    return status;
}
