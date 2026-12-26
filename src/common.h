// Wspólne elementy programów CPU i GPU.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

// Wspólny nagłówek CSV — oba programy wypisują wiersze w tym samym układzie,
// więc wyniki CPU i GPU można skleić w jedną tabelę.
constexpr const char* kCsvHeader =
    "program,N,R,BS,wariant,watki,powtorzenia,czas_mediana_s,czas_min_s,czas_max_s,"
    "gflops,cgma,bledy,max_blad_wzgl";

// Bok tablicy wynikowej OUT: N - 2R.
inline int outSize(int N, int R) { return N - 2 * R; }

// Liczba operacji zmiennoprzecinkowych: (N-2R)^2 elementów, każdy jest sumą
// (2R+1)^2 liczb, czyli wymaga (2R+1)^2 - 1 dodawań. Adresowanie i pętle się nie liczą.
inline double flopCount(int N, int R) {
    const double m = outSize(N, R);
    const double k = 2.0 * R + 1.0;
    return m * m * (k * k - 1.0);
}

// Niejednorodne dane wejściowe: liczby losowe z [0, 1). Stałe ziarno sprawia,
// że program CPU i GPU liczą na identycznej tablicy.
inline std::vector<float> generateInput(int N, unsigned seed = 2026) {
    std::vector<float> tab(static_cast<std::size_t>(N) * N);
    std::mt19937 rng(seed);
    for (float& x : tab) x = static_cast<float>(rng() >> 8) * (1.0f / 16777216.0f);
    return tab;
}

struct Comparison {
    std::size_t errors = 0;   // ile elementów przekroczyło tolerancję
    double maxRelError = 0.0; // największy błąd względny
};

// Porównanie element po elemencie. Warunek zapisany jako !(blad <= tol),
// żeby NaN też został policzony jako błąd.
inline Comparison compareResults(const std::vector<float>& ref, const std::vector<float>& test,
                                 double relTol = 1e-5) {
    Comparison c;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double scale = std::max(std::fabs(static_cast<double>(ref[i])), 1e-30);
        const double err = std::fabs(static_cast<double>(ref[i]) - test[i]) / scale;
        if (!(err <= relTol)) ++c.errors;
        if (err > c.maxRelError) c.maxRelError = err;
    }
    return c;
}

// Czas reprezentatywny to mediana: pojedyncze zakłócenie (np. inny użytkownik
// serwera) nie zmienia jej tak jak średniej.
struct Timing {
    double median, min, max;
};

inline Timing summarize(std::vector<double> t) {
    std::sort(t.begin(), t.end());
    const std::size_t n = t.size();
    const double med = n % 2 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
    return {med, t.front(), t.back()};
}

// Rozgrzewka przed pomiarem: powtarza obliczenia przez co najmniej 0,5 s. Bezczynna karta
// i procesor mają obniżone taktowanie, więc jedno krótkie uruchomienie (małe N) nie
// wystarcza i zaniżałoby wydajność akurat tam, gdzie szukamy N_stab.
template <typename Work>
void warmUp(Work work) {
    using Clock = std::chrono::steady_clock;
    const auto end = Clock::now() + std::chrono::milliseconds(500);
    do work();
    while (Clock::now() < end);
}

// Wersja wzorcowa CPU (OpenMP), implementacja w stencil_cpu.cpp.
void stencilCpu(const float* tab, float* out, int N, int R);
