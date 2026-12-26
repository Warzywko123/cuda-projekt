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
- Karty są w trybie Exclusive Process: na jednej karcie naraz działa jeden program.
- Sterownik 535.309.01, limit mocy karty wg `nvidia-smi`: 180 W. Ubuntu 24.04.
- CPU serwera: Intel Core i7-8700, 3,2 GHz, 6 jednakowych rdzeni, 12 wątków
  (wg `lscpu`). Moc nominalna 65 W — do potwierdzenia na stronie Intela (źródło).

## Ustalenia techniczne

- Kafelek w pamięci współdzielonej: (BS+2R)² floatów ≤ 48 KB ⇒
  **R ≤ 39 dla BS=32**, a dla BS=16 R ≤ 46 w wariancie 1 (z dopełnieniem) i R ≤ 47 w wariancie 2.
- Do wyznaczenia N_stab potrzebne R1 < 32 i R2 > 32 → R2 z przedziału 33–39.
  Przyjęte: **R1 = 16, R2 = 36** (kolega ma jeszcze potwierdzić). R1 = 8 odpadło:
  przy BS=16 bok kafelka to 32 i wariant 1 miałby konflikty banków bez dopełnienia.
  Dlaczego te wartości: R=16 to jedyne R z zakresu 1–31, przy którym S bloku 32×32 dzieli się przez 32
  (najgorszy przypadek wariantu 2), a R=36 daje najwięcej konfliktów w zakresie 33–39.
  Przy nieparzystym R blok 16×16 nie ma w wariancie 2 żadnych konfliktów, więc takich R nie brać.
- Wariant 1, BS=16: wiersz kafelka dopełniamy tak, żeby długość % 32 == 16
  (`paddedWidth`), bo warp to dwa wiersze wątków. Dla R=36: 88 → 112 (38,5 KB).
- Wariant 2: kafelek transponowany, bez dopełnienia. Wątków warpa na jeden bank:
  R=16 → 32 (BS=32) i 8 (BS=16); R=36 → 8 (BS=32) i 4 (BS=16).
- Do pomiarów brać **N podzielne przez 32**, wtedy wiersze TAB zaczynają się na granicy
  128 B. Przy BS=16 co drugi blok i tak zaczyna się w połowie linii (2 transakcje).
- **N_stab = 1536** dla R1 i R2 (pomiar 26.12, `wyniki/nstab.csv`). Kryterium: najmniejsze
  N z wydajnością co najmniej 99% maksimum, po którym żaden kolejny wzrost nie
  przekracza 1%. Porównania robimy dla N = 4096 i 8192.
- **CPU zmierzone 26.12 na innym komputerze niż karta: AMD Ryzen 5 3600** (6 jednakowych
  rdzeni, 12 wątków, moc nominalna 65 W — podać źródło ze strony AMD), Ubuntu w WSL.
  Do porównań bierzemy 12 wątków, bo to szybsze niż 6. Ten procesor opisać w sprawozdaniu.
  Na gpu-5 się nie dało: od ponad 190 dni działa tam 13 cudzych, porzuconych procesów
  `sito_seq`, które zajmują cały procesor.
- FLOP na element `OUT`: (2R+1)² − 1 dodawań. Łącznie: (N−2R)² · ((2R+1)² − 1).
- Czas: `cudaEvent` wokół samego kernela, bez transferów; rozgrzewka min. 0,5 s
  (karta w spoczynku ma obniżone taktowanie) + kilka powtórzeń, czas reprezentatywny
  = mediana (opisać w sprawozdaniu).
- Poprawność: porównanie z CPU element po elemencie z tolerancją względną
  **1e-5**, dane wejściowe losowe [0, 1), stałe ziarno. Uzasadnienie: zaokrąglenia
  float dają do ok. 5e-6, a pominięcie jednego elementu ok. 2e-4 (przy R=36).
- CPU i GPU liczą tym samym algorytmem wprost (bez sum prefiksowych) i w tej samej
  kolejności dodawania, żeby liczba FLOP i porównanie były uczciwe.
- Wyniki pomiarów zapisywać jako CSV do `wyniki/`.
- Transakcje pamięci globalnej liczymy po 32 B (tak działa CC 6.x wg Best Practices Guide):
  odczyt 32 kolejnych słów = 4 transakcje, w wariancie 2 do 32 transakcji.
- Liczba przebiegów banków w wariancie 2: p = BS · NWD(S, 32) / 32. Wydajność wariantu 2
  zgadza się z modelem 20 · 32 · f / p dla f = 1,86 GHz we wszystkich 4 konfiguracjach.
- Zmiana `gpu.cu` we wzorach na adresy wymaga tej samej zmiany w `sprawozdanie/dostepy.py`.

## Struktura repo

```
src/common.h       wspólne: generowanie danych, porównanie, liczenie FLOP
src/stencil_cpu.cpp obliczenia CPU (OpenMP), używane przez oba programy
src/cpu_omp.cpp    program CPU: pomiar czasu
src/gpu.cu         kernele (wariant 1 i 2, BS 16/32) + pomiar + porównanie z CPU
skrypty/pomiary.sh pomiary GPU → wyniki/nstab.csv, porownanie.csv
skrypty/pomiary_cpu.sh pomiary CPU → wyniki/cpu.csv
sprawozdanie/      sprawozdanie.md (tekst, tu poprawiamy) → zbuduj.py → sprawozdanie.pdf
                   dostepy.py (adresy jak w kernelu), generuj.py (rysunki i tabele)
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
