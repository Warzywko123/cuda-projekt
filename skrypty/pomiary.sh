#!/usr/bin/env bash
# Seria pomiarów → wyniki/*.csv. Uruchamiać na gpu-5.
# Inna karta:   CUDA_VISIBLE_DEVICES=1 ./skrypty/pomiary.sh
# Inne rozmiary: N_POROWNANIE="8192" ./skrypty/pomiary.sh
# Pomiar mimo zajętego procesora (wyniki CPU będą zaniżone): MIMO_TO=1 ./skrypty/pomiary.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
PROMIENIE="16 36"
# Wszystkie N są podzielne przez 32, więc wiersze TAB zaczynają się na granicy 128 B.
N_STAB="128 256 384 512 768 1024 1536 2048 3072 4096 6144 8192"
N_POROWNANIE="${N_POROWNANIE:-4096 8192}"
RDZENIE=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
WATKI=$(nproc)

# Procent czasu, w którym procesor nic nie robi, mierzony przez 3 sekundy.
wolny_cpu() {
    { grep '^cpu ' /proc/stat; sleep 3; grep '^cpu ' /proc/stat; } |
        awk '{ s = 0; for (i = 2; i <= 9; i++) s += $i; b = $5 + $6 }
             NR == 1 { s0 = s; b0 = b }
             NR == 2 { printf "%d", 100 * (b - b0) / (s - s0) }'
}

make
mkdir -p wyniki

# Cudze programy zabierają rdzenie i zaniżają wynik CPU, więc wtedy nie mierzymy.
WOLNY=$(wolny_cpu)
echo "Procesor wolny w $WOLNY%"
if [ "$WOLNY" -lt 95 ] && [ "${MIMO_TO:-0}" != 1 ]; then
    echo "Ktoś inny używa procesora. Spróbuj później (kto: top)." >&2
    exit 1
fi

{
    date '+%F %T'
    echo "Procesor wolny przed pomiarem: $WOLNY%"
    LC_ALL=C lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|CPU max MHz|L[123])'
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --format=csv \
        --query-gpu=name,driver_version,memory.total,power.default_limit,clocks.max.sm,clocks.max.memory
    g++ --version | head -1
    "$NVCC" --version | grep release
} | tee wyniki/sprzet.txt

echo "== 1/2: N_stab (wariant 1, BS=32)"
./cpu_omp --naglowek > wyniki/nstab.csv
for r in $PROMIENIE; do
    for n in $N_STAB; do
        ./gpu "$n" "$r" 32 1 11 0 >> wyniki/nstab.csv
    done
done

echo "== 2/2: CPU i GPU dla N = $N_POROWNANIE"
./cpu_omp --naglowek > wyniki/porownanie.csv
for n in $N_POROWNANIE; do
    for r in $PROMIENIE; do
        # Raz po jednym wątku na rdzeń, raz ze wszystkimi wątkami logicznymi.
        ./cpu_omp "$n" "$r" "$RDZENIE" 5 >> wyniki/porownanie.csv
        ./cpu_omp "$n" "$r" "$WATKI" 5 >> wyniki/porownanie.csv
        for bs in 16 32; do
            for w in 1 2; do
                ./gpu "$n" "$r" "$bs" "$w" 5 1 >> wyniki/porownanie.csv
            done
        done
    done
done

echo "Gotowe: wyniki/sprzet.txt, wyniki/nstab.csv, wyniki/porownanie.csv"
