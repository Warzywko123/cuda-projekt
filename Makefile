# Kompilować na gpu-5, nie na Polluksie: -march=native dobiera instrukcje do procesora,
# na którym trwa kompilacja.
# Na gpu-5 są dwa nvcc; ten z /usr/local/cuda to CUDA 12.5, więc ma pierwszeństwo.
NVCC     ?= $(firstword $(wildcard /usr/local/cuda/bin/nvcc) nvcc)
ARCH     ?= sm_61
CXXFLAGS ?= -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra
NVFLAGS  ?= -O3 -std=c++17 -arch=$(ARCH)

all: cpu_omp gpu

stencil_cpu.o: src/stencil_cpu.cpp src/common.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

cpu_omp: src/cpu_omp.cpp stencil_cpu.o src/common.h
	$(CXX) $(CXXFLAGS) src/cpu_omp.cpp stencil_cpu.o -o $@

gpu: src/gpu.cu stencil_cpu.o src/common.h
	$(NVCC) $(NVFLAGS) src/gpu.cu stencil_cpu.o -lgomp -o $@

# Test poprawności: oba warianty i bloki, R małe i duże, N podzielne i niepodzielne przez BS.
test: gpu
	@set -e; for n in 512 1000 1021; do for r in 1 16 36; do for bs in 16 32; do for w in 1 2; do \
	  ./gpu $$n $$r $$bs $$w 1 >/dev/null; done; done; done; done; echo "Wszystkie testy OK"

clean:
	rm -f cpu_omp gpu *.o

.PHONY: all test clean
