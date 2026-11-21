NVCC     ?= nvcc
CXX      ?= g++
ARCH     ?= sm_61
CXXFLAGS ?= -O3 -std=c++17 -fopenmp
NVFLAGS  ?= -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fopenmp

all: cpu_omp gpu

cpu_omp: src/cpu_omp.cpp src/common.h
	$(CXX) $(CXXFLAGS) -Isrc src/cpu_omp.cpp -o $@

gpu: src/gpu.cu src/common.h
	$(NVCC) $(NVFLAGS) -Isrc src/gpu.cu -o $@

clean:
	rm -f cpu_omp gpu

.PHONY: all clean
