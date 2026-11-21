# Programowanie w CUDA — suma kwadratowego otoczenia (PKG 2026/27)

Projekt z przedmiotu Przetwarzanie równoległe (PUT, Informatyka NS).
Treść zadania: [`docs/tresc_projektu.pdf`](docs/tresc_projektu.pdf),
ustalenia i podział pracy: [`CLAUDE.md`](CLAUDE.md), [`ZADANIA.md`](ZADANIA.md).

## Kompilacja (serwer gpu-5)

```bash
make            # buduje cpu_omp i gpu
make clean
```

Jeśli `nvcc` nie jest w `PATH`: `make NVCC=/usr/local/cuda/bin/nvcc`.

## Uruchamianie

```bash
./cpu_omp N R [wątki]          # wersja CPU
./gpu N R BS WARIANT [powt]    # BS = 16 | 32, WARIANT = 1 (efektywny) | 2 (nieefektywny)
```

Wybór wolnej karty: `nvidia-smi`, potem np. `CUDA_VISIBLE_DEVICES=1 ./gpu ...`.

## Struktura

| Ścieżka | Zawartość |
|---|---|
| `src/` | kod źródłowy (CPU i GPU) |
| `skrypty/` | skrypty pomiarowe |
| `wyniki/` | surowe wyniki pomiarów (CSV) |
| `sprawozdanie/` | sprawozdanie i rysunki |
