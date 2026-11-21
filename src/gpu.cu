// Program GPU — kernele w dwóch wariantach dostępu do pamięci.
// Użycie: ./gpu N R BS WARIANT [powtórzenia]
//   BS      = 16 | 32         (blok BS x BS wątków)
//   WARIANT = 1 | 2           (1: łączony + bez konfliktów, 2: niełączony + konflikty)
//
// TODO (T):
//   - kernel wariantu 1: kolektywne, łączone ładowanie kafelka (BS+2R)^2
//     do pamięci współdzielonej, odczyt bez konfliktów banków,
//   - kernel wariantu 2: ładowanie niełączone, indeksowanie z konfliktami banków,
//   - siatka: ceil((N-2R)/BS) x ceil((N-2R)/BS), warunek brzegowy w kernelu,
//   - pomiar cudaEvent wokół samego kernela (rozgrzewka + powtórzenia, mediana),
//   - porównanie wyniku ze stencilCpu (common.h),
//   - wypisanie: N, R, BS, wariant, czas [s], GFLOP/s, energia [J], liczba błędów.
//
// Parametry kernela (wymóg z treści): wskaźnik TAB, wskaźnik OUT, N, R.

#include <cstdio>
#include <cstdlib>

#include "common.h"

// Sprawdzanie błędów wywołań CUDA.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA: %s (%s:%d)\n",                        \
                         cudaGetErrorString(err_), __FILE__, __LINE__);       \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    return 0;
}
