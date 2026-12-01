# Build any program by its path without the extension, from the repo root:
#   make m03-first-kernels/vec_add          then   ./m03-first-kernels/vec_add
#   make m03-first-kernels/vec_add ARCH=sm_86   (RTX 30-series; sm_89 for RTX 40-series)
#   make all                                (everything that has a .cu or .cpp file)
# cuBLAS programs need:  make <path> LDLIBS=-lcublas
# Extra nvcc flags:      make <path> NVCC_EXTRA="-Xptxas -v"   (print registers and shared memory per kernel)

ARCH      ?= sm_75
NVCC      ?= nvcc
NVCCFLAGS ?= -arch=$(ARCH) -O3 -lineinfo -std=c++17 --extended-lambda -Icommon
CXX       ?= g++
CXXFLAGS  ?= -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined
LDLIBS    ?=
NVCC_EXTRA ?=

CU_SRCS  := $(wildcard m*/*.cu)
CPP_SRCS := $(wildcard m*/*.cpp)
BINS     := $(CU_SRCS:.cu=) $(CPP_SRCS:.cpp=)

.PHONY: all clean list
all: $(BINS)

%: %.cu common/cuda_check.cuh common/timer.cuh
	$(NVCC) $(NVCCFLAGS) $(NVCC_EXTRA) -o $@ $< $(LDLIBS)

%: %.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

list:
	@printf '%s\n' $(BINS)

clean:
	rm -f $(BINS) *.nsys-rep *.ncu-rep *.sqlite
