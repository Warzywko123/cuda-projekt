# Projekt CUDA (PKG) — ustalenia wspólne dla obu członków grupy

Ten plik czytają sesje Claude obu osób z pary. Wpisuj tu każdą decyzję, która
ma obowiązywać obu (wartości parametrów, nazwy plików, sposób pomiaru).
Rozmawiamy po polsku, prosto. Treść zadania: `docs/tresc_projektu.pdf`.

**Repo jest prywatne i takie ma zostać** — inne grupy robią ten sam temat.
Nie zapisuj tu haseł ani loginów.

## Zadanie w jednym akapicie

Wejście: tablica `TAB` N×N (`float`). Wyjście: `OUT` (N−2R)×(N−2R), gdzie
`OUT[i][j]` = suma kwadratu (2R+1)×(2R+1) z `TAB` o środku w `TAB[i+R][j+R]`.
Kody: CPU z OpenMP (wzorzec + porównanie wydajności) i kernel GPU w 2 wariantach:

| Wariant | Pamięć globalna | Pamięć współdzielona |
|---|---|---|
| 1 — efektywny | dostęp łączony (coalescing) | bez konfliktów banków |
| 2 — nieefektywny | dostęp niełączony | z konfliktami banków |

Każdy wariant dla bloków BS = 16 (16×16) i BS = 32 (32×32). Ładowanie do pamięci
współdzielonej zawsze kolektywne — wszystkie wątki bloku.

## Sprzęt do pomiarów

- Serwer `gpu-5` (logowanie: Polluks → `ssh gpu`, wymaga VPN spoza uczelni).
- 2× NVIDIA GeForce GTX 1080: GP104, Pascal, **CC 6.1**, 20 SM, 8 GB GDDR5X,
  ok. 320 GB/s, TDP 180 W (potwierdzić u producenta i podać źródło).
- Pamięć współdzielona: **48 KB na blok** (Pascal nie pozwala więcej), 96 KB na SM,
  32 banki × 4 B. Maks. 1024 wątki w bloku, 2048 na SM.
- CUDA 12.5, kompilacja z `-arch=sm_61`.
- Przed pomiarem `nvidia-smi` — wybrać wolną kartę (`CUDA_VISIBLE_DEVICES`),
  na serwerze pracują inni studenci.
- CPU serwera: do sprawdzenia (`lscpu`) i wpisania tutaj.

## Ustalenia techniczne

- Kafelek w pamięci współdzielonej: (BS+2R)² floatów ≤ 48 KB ⇒
  **R ≤ 39 dla BS=32**, R ≤ 47 dla BS=16 (jeśli ładujemy cały kafelek naraz).
- Do wyznaczenia N_stab potrzebne R1 < 32 i R2 > 32 → R2 z przedziału 33–39.
  Propozycja (do potwierdzenia): **R1 = 8, R2 = 36**.
- FLOP na element `OUT`: (2R+1)² − 1 dodawań. Łącznie: (N−2R)² · ((2R+1)² − 1).
- Czas: `cudaEvent` wokół samego kernela, bez transferów; rozgrzewka + kilka
  powtórzeń, czas reprezentatywny = mediana (opisać w sprawozdaniu).
- Poprawność: porównanie z CPU element po elemencie z tolerancją względną
  (np. 1e-4), dane wejściowe niejednorodne (losowe, stałe ziarno).
- Wyniki pomiarów zapisywać jako CSV do `wyniki/`.

## Struktura repo

```
src/common.h       wspólne: generowanie danych, porównanie, liczenie FLOP
src/cpu_omp.cpp    program CPU (OpenMP)
src/gpu.cu         kernele (wariant 1 i 2, BS 16/32) + pomiar + porównanie z CPU
skrypty/pomiary.sh seria pomiarów → wyniki/*.csv
sprawozdanie/      sprawozdanie + rysunki dostępu do pamięci
ZADANIA.md         lista zadań i podział pracy
```

## Zasady pracy w parze

- Przed pracą `git pull`, po skończonym kawałku commit + push.
- Każdy na swojej gałęzi (`tymon/...`, `kolega/...`), scalanie do `main`.
- Postęp odhaczać w `ZADANIA.md`.
- Każdy z nas musi umieć wyjaśnić cały kod — Claude ma tłumaczyć, co i dlaczego
  robi, a nie tylko pisać kod.

## Terminy

- **9.01.2027** — oddanie `NRINDEKSU1_NRINDEKSU2.zip` (kod + instrukcja) i `.pdf`.
- 16.01.2027 — ostateczny termin (potem obrona w dniu egzaminu).
- Zajęcia zaliczające: ok. 15 min prezentacji, obaj odpowiadamy z całości.
