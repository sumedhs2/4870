CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -pthread -Wall -Wextra -Wno-unused-parameter
SOURCE := ML.cpp Model.cpp Quantization.cpp Utils.cpp \
          layers/Layer.cpp layers/Convolutional.cpp layers/Dense.cpp \
          layers/MaxPooling.cpp layers/Softmax.cpp
TEST_SOURCE := tests/test_layers.cpp $(filter-out ML.cpp,$(SOURCE))

.PHONY: all test x86-vnni test-vnni clean
all: build/ml

build:
	mkdir -p build

build/ml: $(SOURCE) $(wildcard *.h) $(wildcard layers/*.h) | build
	$(CXX) $(CXXFLAGS) $(SOURCE) -o $@

# Requires an x86 CPU with AVX-VNNI; do not run on CPUs lacking that feature.
x86-vnni: | build
	$(CXX) $(CXXFLAGS) -mavx2 -mavxvnni $(SOURCE) -o build/ml-vnni

# Tests use generated weights and inputs; no external dataset is required.
test: | build
	$(CXX) $(CXXFLAGS) $(TEST_SOURCE) -o build/test_layers
	LAB6_THREADS=4 ./build/test_layers

test-vnni: | build
	$(CXX) $(CXXFLAGS) -mavx2 -mavxvnni $(TEST_SOURCE) -o build/test_layers_vnni
	LAB6_THREADS=4 ./build/test_layers_vnni

clean:
	rm -rf build
