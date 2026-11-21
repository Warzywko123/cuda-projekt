#!/usr/bin/env bash
# Seria pomiarów → wyniki/*.csv
# TODO (K): pętle po N, R, BS, wariancie; zapis wyjścia programów do CSV.
# Przed uruchomieniem: nvidia-smi i wybór wolnej karty (CUDA_VISIBLE_DEVICES).
set -euo pipefail

cd "$(dirname "$0")/.."
make

echo "TODO: uzupełnić serię pomiarów"
