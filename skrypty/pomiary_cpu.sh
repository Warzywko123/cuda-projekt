#!/usr/bin/env bash
# Pomiar wersji CPU → wyniki/cpu.csv i wyniki/sprzet_cpu.txt.
# Działa na dowolnym Linuksie z g++, karta graficzna nie jest potrzebna.
# Pomiar mimo zajętego procesora (wyniki będą zaniżone): MIMO_TO=1 ./skrypty/pomiary_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PROMIENIE="16 36"
N_POROWNANIE="${N_POROWNANIE:-4096 8192}"
RDZENIE=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
WATKI=$(nproc)

# Program budujemy poza repo: katalog domowy jest wspólny dla Polluksa i gpu-5,
# a -march=native dobiera instrukcje do konkretnego procesora.
KATALOG=$(mktemp -d)
trap 'rm -rf "$KATALOG"' EXIT
"${CXX:-g++}" -O3 -march=native -std=c++17 -fopenmp src/cpu_omp.cpp src/stencil_cpu.cpp \
    -o "$KATALOG/cpu_omp"

# Procent czasu, w którym procesor nic nie robi, mierzony przez 3 sekundy.
WOLNY=$({ grep '^cpu ' /proc/stat; sleep 3; grep '^cpu ' /proc/stat; } |
    awk '{ s = 0; for (i = 2; i <= 9; i++) s += $i; b = $5 + $6 }
         NR == 1 { s0 = s; b0 = b }
         NR == 2 { printf "%d", 100 * (b - b0) / (s - s0) }')
echo "Procesor wolny w $WOLNY%"
if [ "$WOLNY" -lt 95 ] && [ "${MIMO_TO:-0}" != 1 ]; then
    echo "Ktoś inny używa procesora, wynik byłby zaniżony. Spróbuj później albo gdzie indziej." >&2
    exit 1
fi

mkdir -p wyniki
{
    date '+%F %T'
    echo "Procesor wolny przed pomiarem: $WOLNY%"
    LC_ALL=C lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|CPU max MHz|L[123]|Hypervisor)'
    "${CXX:-g++}" --version | head -1
} | tee wyniki/sprzet_cpu.txt

"$KATALOG/cpu_omp" --naglowek > wyniki/cpu.csv
for n in $N_POROWNANIE; do
    for r in $PROMIENIE; do
        # Raz po jednym wątku na rdzeń, raz ze wszystkimi wątkami logicznymi (jeśli są).
        "$KATALOG/cpu_omp" "$n" "$r" "$RDZENIE" 5 >> wyniki/cpu.csv
        [ "$WATKI" -eq "$RDZENIE" ] || "$KATALOG/cpu_omp" "$n" "$r" "$WATKI" 5 >> wyniki/cpu.csv
    done
done
echo "Gotowe: wyniki/cpu.csv, wyniki/sprzet_cpu.txt"
