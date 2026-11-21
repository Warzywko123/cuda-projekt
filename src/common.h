// Wspólne elementy dla programu CPU i GPU.
// TODO (K): uzupełnić implementacje.
#pragma once

#include <cstddef>
#include <vector>

// Rozmiar tablicy wynikowej: (N - 2R) x (N - 2R).
inline int outSize(int N, int R) { return N - 2 * R; }

// Liczba operacji zmiennoprzecinkowych (tylko dodawania na danych):
// (N-2R)^2 elementów, każdy wymaga (2R+1)^2 - 1 dodawań.
inline double flopCount(int N, int R) {
    const double m = outSize(N, R);
    const double k = 2.0 * R + 1.0;
    return m * m * (k * k - 1.0);
}

// Wypełnia TAB (N*N) niejednorodnymi danymi losowymi ze stałym ziarnem,
// żeby CPU i GPU liczyły na identycznych danych.
void generateInput(std::vector<float>& tab, int N, unsigned seed = 2026);

// Wersja wzorcowa (OpenMP): OUT = suma otoczenia (2R+1)x(2R+1).
void stencilCpu(const float* tab, float* out, int N, int R);

// Porównanie element po elemencie z tolerancją względną.
// Zwraca liczbę niezgodnych elementów.
std::size_t compareResults(const float* ref, const float* test, std::size_t count,
                           float relTol = 1e-4f);
