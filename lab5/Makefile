.PHONY: build clean run depend check_update pull_update submit format help test test_all ref vitis flash submission
.SUFFIXES: .o
SHELL := /bin/bash
.SECONDARY:

# Recursive Wildcard (https://stackoverflow.com/questions/2483182/recursive-wildcards-in-gnu-make/18258352#18258352)
rwildcard=$(foreach d,$(wildcard $(1:=/*)),$(call rwildcard,$d,$2) $(filter $(subst *,%,$2),$d))
GCCVERSIONLTQ9 := $(shell expr `gcc -dumpversion | cut -f1 -d.` \< 9)

DEBUG ?= true
SIMD ?= true
BDIR = build
BIN = $(BDIR)
SDIR = src
EXE = $(BIN)/ml
EXE_DEBUG = $(BIN)/ml_debug

# ifeq ($(OS), Windows_NT) # Windows
# 	CC_Linux = 
# 	CC_WIN = cl
# 	WIN_SETUP = vcvarsall.bat amd64
#	EXECUTE_EXT = .exe
# else # Linux
	CC_LINUX = g++ 
	CC_WIN = x86_64-w64-mingw32-g++ -static-libgcc -static-libstdc++ -fstack-protector
	CC_ALL = -Wall -Werror -pedantic -std=c++17
	CC_DEBUG = -g -Og
	CC_OPT_FLAGS = -O3 -ffast-math -funroll-loops
CC_SIMD_FLAGS = -mavx2
CC_FLAGS = $(CC_ALL) $(CC_OPT_FLAGS) $(if $(filter $(SIMD), true), $(CC_SIMD_FLAGS),)
CC_DEBUG_FLAGS = $(CC_ALL) $(CC_DEBUG) $(if $(filter $(SIMD), true), $(CC_SIMD_FLAGS),)


# Mac support provided by Penny Mayer
# support linux and mac
# g++ takes extra flags that make clang unhappy
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
	CC_OS = g++ -lstdc++ -fno-tree-pre
endif
ifeq ($(UNAME_S),Darwin)
	CC_OS = clang++
endif

# Libs
# CC_FLAGS_END += -pthread -lfmt
CC_FLAGS_END += -pthread

#	Check if GCC is version 9 or greater, and if not, include an additional flag for the filesystem lib
#	ifeq "$(GCCVERSIONLTQ9)" "1"
#    	CC_FLAGS_END += -lstdc++fs
#	endif
# endif

INC = -Iinc
SOURCE_FILES = $(call rwildcard, $(SDIR), *.cpp) $(call rwildcard, $(SDIR), *.c)	# Find all source files
HEADER_FILES = $(call rwildcard, $(SDIR), *.h)  $(call rwildcard, $(SDIR), *.hpp)	# Find all header files
DEPEND_FILES = $(call rwildcard, $(BDIR), *.d)

_OBJS = $(patsubst %.cpp, %.o, $(SOURCE_FILES))		# Calculate names of object files by replacing .c and .cpp with .o
OBJS = $(patsubst $(SDIR)/%, $(BDIR)/%, $(_OBJS))	# Create paths for those names by appending the build dir
_OBJS_DEBUG = $(patsubst %.cpp, %_debug.o, $(SOURCE_FILES))		# Calculate names of object files by replacing .c and .cpp with .o
OBJS_DEBUG = $(patsubst $(SDIR)/%, $(BDIR)/%, $(_OBJS_DEBUG))	# Create paths for those names by appending the build dir


# -include $(DEPEND_FILES)

# Debug Prints
# $(warning SOURCE_FILES: $(SOURCE_FILES))
# $(warning HEADER_FILES: $(HEADER_FILES))
# $(warning _OBJS: $(_OBJS))
# $(warning OBJS: $(OBJS))
# $(warning EXE: $(EXE))
# $(warning DEBUG: $(DEBUG))


# Make Rules
all: build 
update: check_update pull_update

# Build compiler from source
build: dir_struct $(EXE)
rebuild: clean build

build_debug: dir_struct $(EXE_DEBUG)
redebug: clean build_debug

# Generate object files
$(BIN)/ml: $(OBJS)
	$(CC_OS) $(CC_FLAGS) $(OBJS) -o $@ $(CC_FLAGS_END)

$(BIN)/ml_debug: $(OBJS_DEBUG)
	$(CC_OS) $(CC_FLAGS_DEBUG) $(OBJS_DEBUG) -o $@ $(CC_FLAGS_END)

$(BDIR)/%.o: $(SDIR)/%.cpp
	mkdir -p $(dir $@)
	$(CC_OS) $(CC_FLAGS) -c $(INC) -o $@ $< $(CFLAGS)

# Debug support debugged by Joshua Deaton
$(BDIR)/%_debug.o: $(SDIR)/%.cpp
	mkdir -p $(dir $@)
	$(CC_OS) $(CC_DEBUG_FLAGS) -c $(INC) -o $@ $< $(CFLAGS)

# Run the framework
#run:
	#@shift;
	#./$(BDIR)/ml $@


#debug:
	#@shift;
	#./$(BDIR)/ml_debug $@


# Update the framework
check_update:
	@git remote add framework-upstream https://git.ece.iastate.edu/dwyer/cpre487-587-lab2.git >/dev/null 2>&1 || true
	@git fetch framework-upstream

pull_update:
	@git pull --no-rebase framework-upstream master

submit: clean format build zip
	@echo "Submission Ziped: Submission.zip"

zip:
	zip -9 -x Makefile -x "*.o" -r Submission.zip .

# ---- Lab 5 ----
# BITS    quantization for 'test' and 'ref' (8, 4 or 2)
# GROUP   your Canvas group number, used in the submission file name
# XSA     hardware file for 'vitis'
BITS ?= 8
GROUP ?= 0
VARIANTS ?= 8 4 2
HW_DIR ?= hw
UTIL_DIR ?= util
SUB = $(BDIR)/submission

# Accelerated (MAC) inference vs naive, layer by layer. Fails if any layer is not an exact match.
test: build
	@mkdir -p $(BDIR)
	@QBITS=$(BITS) ACCEL=1 ./$(EXE) | tee $(BDIR)/test_$(BITS).log
	@! grep -q MISMATCH $(BDIR)/test_$(BITS).log

benchmark: build
	@QBITS=$(BITS) BENCHMARK=1 ./$(EXE)

test_all: build
	@for b in $(VARIANTS); do $(MAKE) --no-print-directory test BITS=$$b || exit 1; done

# Naive quantized layer tests (no MAC), for comparing against the fp32 reference
ref: build
	@QBITS=$(BITS) ./$(EXE)

# ZedBoard: create the Vitis workspace from an XSA, then build and flash
vitis:
	@test -n "$(XSA)" || { echo "usage: make vitis XSA=path/to/hardware.xsa"; exit 1; }
	./scripts/create_vitis -xsa_path $(XSA)

flash:
	./scripts/flash_vitis

# Builds build/submission and lab5_src_$(GROUP).tgz:
#   sw/<N>bit_integrated_framework   one copy of the framework per bit width (default bits set in src/QuantDefault.h)
#   hw/ and util/                    copied from $(HW_DIR)/ and $(UTIL_DIR)/ if they exist
# data/ is left out unless WITH_DATA=1. The variable precision framework is not generated here.
submission: clean
	@rm -rf $(SUB) && mkdir -p $(SUB)/sw
	@for b in $(VARIANTS); do \
		d=$(SUB)/sw/$${b}bit_integrated_framework; \
		mkdir -p $$d; \
		cp -r src Makefile scripts zedboard $$d/; \
		[ -f README.md ] && cp README.md $$d/; \
		[ "$(WITH_DATA)" = "1" ] && cp -r data $$d/; \
		echo "#define DEFAULT_QBITS $$b" > $$d/src/QuantDefault.h; \
	done
	@[ -d $(HW_DIR) ] && cp -r $(HW_DIR) $(SUB)/hw || echo "note: no $(HW_DIR)/ folder, skipping hardware"
	@[ -d $(UTIL_DIR) ] && cp -r $(UTIL_DIR) $(SUB)/util || echo "note: no $(UTIL_DIR)/ folder, skipping util"
	tar czf lab5_src_$(GROUP).tgz -C $(SUB) .
	@echo "Created lab5_src_$(GROUP).tgz"

help:
	@echo -e "487/587 ML Framework Help:\n" \
	      "\tUsage: make <target> [params]\n" \
	      "\n" \
	      "Targets:\n" \
	      "\tbuild: \t\tBuilds the framework (same as 'make')\n" \
	      "\t\t\tNOTE: header files (.h/.hpp) changes are not detected, please 'clean' first\n" \
	      "\trebuild: \tPerforms a 'clean' then 'build'\n" \
	      "\tbuild_debug: \tSame as 'build', but with without optimizations and debug information\n" \
	      "\tredebug: \tPerforms a 'clean' then 'debug' build\n" \
	      "\ttest: \t\tAccelerated vs naive check at BITS (default 8)\n" \
	      "\ttest_all: \tSame as 'test' for 8, 4 and 2 bits\n" \
	      "\tbenchmark: \tBenchmark native, 8-bit, tiled, threaded, and AVX-512 modes\n" \
	      "\tref: \t\tNaive quantized layer tests at BITS\n" \
	      "\tvitis: \t\tCreates the Vitis workspace, needs XSA=path/to/hardware.xsa\n" \
	      "\tflash: \t\tBuilds and flashes the Vitis project\n" \
	      "\tsubmission: \tBuilds lab5_src_<GROUP>.tgz (set GROUP=<number>)\n" \
	      "\tclean: \t\tCleans all build artifacts\n" \
	      "\tformat: \tFormats all source files\n" \
	      "\tupdate: \tChecks for a framework update. If one is found, it is pulled\n" \
	      "\tsubmit: \tZips directory for submission\n" \
	      "\thelp: \t\tShows this help message"

# Format source files
format:
	@clang-format -i --verbose -Werror -style=file $(SOURCE_FILES) $(HEADER_FILES)

# Clean build files
clean:
	@echo "Deleting $(shell test -d $(BDIR) && find .//$(BDIR) ! -name . -print | grep -c // || echo "0") Files in: ./$(BDIR)/"
	@rm -rf $(BDIR)/

# Generate the build folder structure
dir_struct:
	@mkdir -p $(BDIR)/

