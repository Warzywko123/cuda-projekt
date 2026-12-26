# Programowanie w CUDA — suma kwadratowego otoczenia (PKG 2026/27)

Projekt z przedmiotu Przetwarzanie równoległe (PUT, Informatyka NS).
Treść zadania: [`docs/tresc_projektu.pdf`](docs/tresc_projektu.pdf),
ustalenia i podział pracy: [`CLAUDE.md`](CLAUDE.md), [`ZADANIA.md`](ZADANIA.md).

## Kompilacja (serwer gpu-5)

```bash
make            # buduje cpu_omp i gpu
make test       # porównuje GPU z CPU dla wielu N, R, BS i obu wariantów
make clean
```

Kompilować na `gpu-5`, nie na Polluksie (kod CPU jest dobierany do procesora maszyny).
Makefile bierze `/usr/local/cuda/bin/nvcc`, a gdy go nie ma, `nvcc` z `PATH`.

## Uruchamianie

```bash
./cpu_omp N R [wątki] [powtórzenia]
./gpu N R BS WARIANT [powtórzenia] [test]   # test: 1 = porównaj z CPU, 0 = pomiń
```

BS = 16 lub 32, WARIANT = 1 (efektywny) lub 2 (nieefektywny). Przykład: `./gpu 4096 16 32 1`.
Wiersz CSV idzie na standardowe wyjście, opis na standardowe wyjście błędów.
Kolejność kolumn CSV: `kCsvHeader` w `src/common.h`.

Wybór wolnej karty: `nvidia-smi`, potem np. `CUDA_VISIBLE_DEVICES=1 ./gpu ...`.

## Pomiary

```bash
./skrypty/pomiary.sh           # GPU, na gpu-5
./skrypty/pomiary_cpu.sh       # CPU, na dowolnym Linuksie z wolnym procesorem
```

| Plik | Zawartość |
|---|---|
| `wyniki/sprzet.txt` | procesor, karta, wersje kompilatorów |
| `wyniki/nstab.csv` | wyznaczanie N_stab: wariant 1, BS=32, rosnące N |
| `wyniki/porownanie.csv` | oba warianty GPU dla N ≥ N_stab |
| `wyniki/cpu.csv`, `wyniki/sprzet_cpu.txt` | wersja CPU i procesor, na którym ją zmierzono |

## Sprawozdanie

Tekst jest w `sprawozdanie/sprawozdanie.md`. Rysunki, tabele i listingi wstawia skrypt,
prosto z `wyniki/*.csv` i kodu w `src/`:

```bash
python3 sprawozdanie/zbuduj.py   # → sprawozdanie/sprawozdanie.pdf
```

Potrzebne: python3 z `pygments`, `pandoc`, `node` z `playwright` (w sesji Claude są na miejscu).

## Struktura

| Ścieżka | Zawartość |
|---|---|
| `src/` | kod źródłowy (CPU i GPU) |
| `skrypty/` | skrypty pomiarowe |
| `wyniki/` | surowe wyniki pomiarów (CSV) |
| `sprawozdanie/` | sprawozdanie i rysunki |
