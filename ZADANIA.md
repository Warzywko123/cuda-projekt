# Lista zadań

Podział jest propozycją — zmieńcie inicjały w nawiasach, jak się dogadacie.
T = Tymon, K = kolega.

## 0. Start
- [ ] (T) Zgłosić skład grupy mailem prowadzącemu (tydzień od 2. zajęć lab)
- [ ] (T+K) Dostęp do repo, sklonowanie na Polluksie (`git clone`)
- [ ] (K) Sprawdzić CPU serwera (`lscpu`) i GPU (`nvidia-smi`, `deviceQuery`), wpisać do `CLAUDE.md`
- [ ] (T+K) Potwierdzić R1 i R2 (propozycja: 8 i 36)

## 1. Kod
- [ ] (K) `src/common.h` — generowanie danych, porównanie z tolerancją, liczenie FLOP
- [ ] (K) `src/cpu_omp.cpp` — wersja OpenMP + pomiar czasu
- [ ] (T) `src/gpu.cu` — wariant 1 (efektywny), BS 16 i 32
- [ ] (T) `src/gpu.cu` — wariant 2 (nieefektywny), BS 16 i 32
- [ ] (T) Konfiguracja siatki dla N niebędących wielokrotnością BS
- [ ] (T+K) Test poprawności GPU vs CPU dla kilku N i R

## 2. Pomiary
- [ ] (K) `skrypty/pomiary.sh` — seria uruchomień, zapis CSV
- [ ] (T+K) N_stab dla BS=32, R1 i R2 (2 tabele)
- [ ] (T+K) Porównanie CPU / GPU efektywny / GPU nieefektywny dla N ≥ N_stab
- [ ] (T+K) Wpływ BS (16 vs 32) i R

## 3. Sprawozdanie
- [ ] (K) Opis sprzętu (CPU i GPU, z podaniem źródeł mocy)
- [ ] (T) Objaśnienie kodu wariantów
- [ ] (T) Rysunki dostępu do pamięci globalnej (wątki warpa → adresy, transakcje)
- [ ] (K) Rysunki pamięci współdzielonej (wątki → banki, konflikty)
- [ ] (T+K) Tabele wyników, CGMA, energia
- [ ] (T+K) Wnioski
- [ ] (T+K) Instrukcja kompilacji i uruchomienia w zipie

## 4. Oddanie
- [ ] Zip z kodem + PDF na eKursach (do 9.01.2027)
- [ ] Przygotowanie prezentacji (ok. 15 min)
