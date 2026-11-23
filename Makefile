# Build the C++ solvers into build/.
#   Linux/devbox : make
#   Windows      : mingw32-make   (MinGW-w64 g++ >= 9)
# No -ffast-math: the solvers rely on exact IEEE behaviour for their safety margins.

CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -Wall
BUILD    := build

ifeq ($(OS),Windows_NT)
  EXE := .exe
  # Static runtime: the .exe works even when MinGW's DLLs are not on PATH.
  LDFLAGS ?= -static
else
  EXE :=
endif

BINS := $(BUILD)/sprint1_analytical$(EXE) \
        $(BUILD)/sa_optimizer$(EXE) \
        $(BUILD)/super_optimizer$(EXE) \
        $(BUILD)/skeleton_joiner$(EXE)

.PHONY: all clean

all: $(BINS)

$(BUILD):
	mkdir $(BUILD)

$(BUILD)/%$(EXE): src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	-rm -f $(BINS)
