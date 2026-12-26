# Lista zadań

Podział jest propozycją — zmieńcie inicjały w nawiasach, jak się dogadacie.
T = Tymon, K = kolega.

## 0. Start
- [ ] (T) Zgłosić skład grupy mailem prowadzącemu (tydzień od 2. zajęć lab)
- [ ] (T+K) Dostęp do repo, sklonowanie na Polluksie (`git clone`)
- [x] Sprawdzić CPU serwera (`lscpu`) i GPU (`nvidia-smi`), wpisać do `CLAUDE.md`
- [ ] (T+K) Potwierdzić R1 i R2 (w kodzie i ustaleniach: 16 i 36)

## 1. Kod
- [x] `src/common.h` — generowanie danych, porównanie z tolerancją, liczenie FLOP
- [x] `src/cpu_omp.cpp`, `src/stencil_cpu.cpp` — wersja OpenMP + pomiar czasu
- [x] `src/gpu.cu` — wariant 1 (efektywny), BS 16 i 32
- [x] `src/gpu.cu` — wariant 2 (nieefektywny), BS 16 i 32
- [x] Konfiguracja siatki dla N niebędących wielokrotnością BS
- [x] Kompilacja `nvcc` i `make test` na gpu-5 (26.12: 36 testów OK, 0 błędów)
- [ ] (T+K) Przeczytać kod i umieć go wyjaśnić

## 2. Pomiary
- [x] `skrypty/pomiary.sh` — seria uruchomień, zapis CSV
- [x] N_stab dla BS=32, R1 i R2 — pomiar gotowy (1536), tabele do sprawozdania
- [x] Porównanie CPU / GPU dla N ≥ N_stab — zmierzone (`cpu.csv`, `porownanie.csv`), tabele do sprawozdania
- [x] Wpływ BS (16 vs 32) i R — zmierzone, opis do sprawozdania

## 3. Sprawozdanie
- [x] Opis sprzętu (CPU i GPU, z podaniem źródeł mocy)
- [ ] (T+K) Otworzyć linki z rozdziału „Źródła” i sprawdzić moce 65 W i 180 W
- [x] Objaśnienie kodu wariantów
- [x] Rysunki dostępu do pamięci globalnej (wątki warpa → adresy, transakcje)
- [x] Rysunki pamięci współdzielonej (wątki → banki, konflikty)
- [x] Tabele wyników, CGMA, energia
- [x] Wnioski (szkic)
- [x] Poprawki po porównaniu z treścią zadania: lokalność w każdym wariancie, kod przy każdym
      rysunku dostępu, wszystkie 4 konfiguracje na rysunkach, uzasadnienie wyboru N i R
- [ ] (T+K) Sprawdzić na gpu-5 liczbę rejestrów kernela. Rozdz. 6.2 zakłada najwyżej 32 na wątek:
      `/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_61 --resource-usage -c src/gpu.cu -o rejestry.o 2>&1 | grep registers`
- [ ] (T+K) Wpisać autorów, indeksy i datę (początek `sprawozdanie.md`)
- [ ] (T+K) Przeczytać całość, poprawić po swojemu i umieć wyjaśnić każdy rysunek
- [ ] (T+K) Instrukcja kompilacji i uruchomienia w zipie

## 4. Oddanie
- [ ] Zip z kodem + PDF na eKursach (do 9.01.2027)
- [ ] Przygotowanie prezentacji (ok. 15 min)
