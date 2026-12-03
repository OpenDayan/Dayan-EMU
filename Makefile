#***************************************************************************************
# Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of Sciences
#
# Dayan-emu is licensed under the Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#     http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
#
# See the Mulan PSL v2 for more details.
#***************************************************************************************

# 根目录 Makefile

# 项目配置
PROJECT_NAME := dayan-emu
SUB_DIRS := emu rvt64 main utils
BUILD_DIR := build
OUTPUT_DIR := bin
PERF_SIM ?= 0
ifneq ($(PERF_SIM),0)
ifneq ($(PERF_SIM),1)
$(error PERF_SIM must be 0 or 1)
endif
override BUILD_DIR := $(BUILD_DIR)/perf
override OUTPUT_DIR := $(OUTPUT_DIR)/perf
endif
LSU_DMA_TEST := $(BUILD_DIR)/lsu_dma_test
MAT_TEST := $(BUILD_DIR)/mat_test
QEMU_DIR ?= deps/QEMU
QEMU_BIN ?= $(QEMU_DIR)/build/dl-riscv64
QEMU_ENV := env -u CC -u CXX -u AR -u CFLAGS -u CXXFLAGS \
	-u CPPFLAGS -u LDFLAGS -u CROSS_COMPILE -u BUILD_TYPE
# Shared ClusterMMU behavioral core, owned by the QEMU tree and also
# linked into this emulator.
MMU_CORE_SRC := $(QEMU_DIR)/hw/riscv/dayan_mmu_core.c
MMU_CORE_HDR := $(QEMU_DIR)/include/hw/riscv/dayan_mmu_core.h
MMU_CORE_OBJ := $(BUILD_DIR)/dayan_mmu_core.o

.PHONY: all clean distclean help test device-tests deps qemu sim emu-bin embedded-libs perf-test force-qemu-build $(SUB_DIRS)

# 构建类型: Release（默认） / Debug
BUILD_TYPE ?= Release

# 工具链配置
CROSS_COMPILE ?=
CC := $(CROSS_COMPILE)gcc
CXX := $(CROSS_COMPILE)g++
AR := $(CROSS_COMPILE)ar

# 公共编译选项
ARCH_FLAGS ?= -march=native
COMMON_CFLAGS := -std=c11 -Wall -Wextra -ffast-math $(ARCH_FLAGS)
COMMON_CXXFLAGS := -std=c++20 -Wall -Wextra -ffast-math $(ARCH_FLAGS)

# 编译选项（按构建类型区分）
ifeq ($(BUILD_TYPE),Debug)
CFLAGS ?= $(COMMON_CFLAGS) -O0 -g -fsanitize=address
CXXFLAGS ?= $(COMMON_CXXFLAGS) -O0 -g -fsanitize=address
LDFLAGS ?= -lm -lpthread -fsanitize=address
else ifeq ($(BUILD_TYPE),Release)
CFLAGS ?= $(COMMON_CFLAGS) -O2 -DNDEBUG
CXXFLAGS ?= $(COMMON_CXXFLAGS) -O2 -DNDEBUG
LDFLAGS ?= -lm -lpthread -flto
else
$(error Unknown BUILD_TYPE: $(BUILD_TYPE). Use Debug or Release)
endif

CPPFLAGS ?= -I./include -I./emu -I./main -I./utils
CPPFLAGS += -I$(abspath $(QEMU_DIR))/include -DDAYAN_PERF_SIM=$(PERF_SIM)
CPPFLAGS += -DDAYAN_DEFAULT_QEMU=\"$(abspath $(QEMU_BIN))\"

# 导出变量到子 Makefile
export CC CXX AR CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CROSS_COMPILE BUILD_TYPE

# 目标文件列表（将在构建过程中填充）
OBJ_FILES := $(addprefix $(BUILD_DIR)/,$(notdir $(patsubst %.cpp,%.o,$(wildcard emu/*.cpp rvt64/*.cpp main/*.cpp utils/*.cpp))))

# 默认目标
ifeq ($(PERF_SIM),1)
all: sim
else
all: qemu emu-bin
endif

emu-bin: $(SUB_DIRS) $(MMU_CORE_OBJ) $(BUILD_DIR) $(OUTPUT_DIR)
	@echo "Linking final executable..."
	$(CXX) $(OBJ_FILES) $(MMU_CORE_OBJ) $(PERF_OBJECTS) $(LDFLAGS) -o $(OUTPUT_DIR)/$(PROJECT_NAME)
	@echo "Build completed: $(OUTPUT_DIR)/$(PROJECT_NAME)"

DAYAN_BASE_DIR ?= deps/dayan-base
DAYAN_DRIVER := $(abspath $(DAYAN_BASE_DIR))/host/driver
DAYAN_CFLAGS := -D_GNU_SOURCE -I$(DAYAN_DRIVER) -I$(DAYAN_DRIVER)/hal \
	-I$(DAYAN_DRIVER)/hal/include -I$(DAYAN_DRIVER)/server \
	-I$(abspath $(DAYAN_BASE_DIR))/host/include -iquote $(abspath $(DAYAN_BASE_DIR))/device/include

ifeq ($(PERF_SIM),1)
PERF_SOURCES := $(wildcard perf/*.cpp perf/model/*.cpp)
PERF_OBJECTS := $(addprefix $(BUILD_DIR)/,$(PERF_SOURCES:.cpp=.o))
PERF_INCLUDES := -Iperf -Iinclude -I$(abspath $(DAYAN_BASE_DIR))/host/include
CPPFLAGS += -I$(CURDIR)/perf -I$(abspath $(DAYAN_BASE_DIR))/host/include
emu-bin: $(PERF_OBJECTS)
$(BUILD_DIR)/perf/%.o: perf/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(PERF_INCLUDES) -MMD -MP -c $< -o $@
-include $(PERF_OBJECTS:.o=.d)
perf-test: $(BUILD_DIR)/perf_scheduler_test
	$<

$(BUILD_DIR)/perf_scheduler_test: tests/perf_scheduler_test.cpp $(PERF_OBJECTS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(PERF_INCLUDES) $^ $(LDFLAGS) -o $@
else
perf-test:
	$(MAKE) PERF_SIM=1 perf-test
endif

embedded-libs: emu rvt64 utils $(PERF_OBJECTS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(PERF_INCLUDES) -c integration/qemu/tensor.cpp -o $(BUILD_DIR)/embedded-tensor.o
	$(CC) $(CFLAGS) $(CPPFLAGS) $(DAYAN_CFLAGS) -c integration/qemu/server.c -o $(BUILD_DIR)/embedded-server.o
	$(CC) $(CFLAGS) $(DAYAN_CFLAGS) -c integration/qemu/shared_backend.c -o $(BUILD_DIR)/embedded-shared.o
	rm -f $(BUILD_DIR)/libDayanEmbedded.a.tmp
	$(AR) rcs $(BUILD_DIR)/libDayanEmbedded.a.tmp $(BUILD_DIR)/embedded-tensor.o $(BUILD_DIR)/embedded-server.o \
		$(BUILD_DIR)/embedded-shared.o $(filter-out $(BUILD_DIR)/emu_main.o,$(OBJ_FILES)) $(PERF_OBJECTS)
	mv -f $(BUILD_DIR)/libDayanEmbedded.a.tmp $(BUILD_DIR)/libDayanEmbedded.a

$(MMU_CORE_OBJ): $(MMU_CORE_SRC) $(MMU_CORE_HDR)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $< -o $@

test: override CPPFLAGS := $(filter-out -DDAYAN_PERF_SIM=1,$(CPPFLAGS)) -DDAYAN_PERF_SIM=0
test: $(BUILD_DIR) $(MMU_CORE_OBJ)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I./include tests/lsu_dma_test.cpp emu/lsu.cpp emu/mmu.cpp utils/interrupt.cpp $(MMU_CORE_OBJ) $(LDFLAGS) -o $(LSU_DMA_TEST)
	$(LSU_DMA_TEST)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I./include tests/mat_test.cpp emu/mat.cpp utils/interrupt.cpp $(LDFLAGS) -o $(MAT_TEST)
	$(MAT_TEST)
	$(MAKE) -C tests BUILD_DIR="$(abspath $(BUILD_DIR))/tests" QEMU_DIR="$(abspath $(QEMU_DIR))" test

deps:
	git submodule update --init deps/QEMU deps/dayan-base

sim:
	PERF_SIM=$(PERF_SIM) ./CI/build-sim.sh

device-tests:
	PERF_SIM=$(PERF_SIM) ./CI/build-sim.sh --device-tests $(DEVICE_TESTS)

qemu: $(QEMU_BIN)

ifeq ($(abspath $(QEMU_BIN)),$(abspath $(QEMU_DIR)/build/dl-riscv64))
$(QEMU_BIN): force-qemu-build
endif

force-qemu-build:

$(QEMU_BIN):
	@if [ ! -f "$(QEMU_DIR)/configure" ]; then \
		echo "Missing $(QEMU_DIR). Run 'make deps' first."; \
		exit 1; \
	fi
	mkdir -p $(QEMU_DIR)/build
	@if [ ! -f "$(QEMU_DIR)/build/build.ninja" ]; then \
		cd $(QEMU_DIR)/build && $(QEMU_ENV) \
			../configure --target-list=riscv64-softmmu --disable-rust; \
	fi
	$(QEMU_ENV) ninja -C $(QEMU_DIR)/build dl-riscv64

# 创建构建目录
$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(OUTPUT_DIR):
	@mkdir -p $(OUTPUT_DIR)

# 递归构建子目录
$(SUB_DIRS): $(BUILD_DIR)
	@echo "Building $@..."
	$(MAKE) -C $@ BUILD_DIR="$(abspath $(BUILD_DIR))"

# 清理目标
clean:
	@for dir in $(SUB_DIRS); do \
		echo "Cleaning $$dir..."; \
		$(MAKE) -C $$dir clean; \
	done
	@rm -rf $(BUILD_DIR)
	@rm -rf $(OUTPUT_DIR)
	@echo "Clean completed"

distclean: clean
	@rm -rf $(OUTPUT_DIR)
	@echo "Distclean completed"

# 帮助信息
help:
	@echo "Available targets:"
	@echo "  all       - Build the project (default)"
	@echo "  test      - Build and run unit tests"
	@echo "  device-tests - Build and run Dayan-base device tests [DEVICE_TESTS='smoke_test']"
	@echo "  deps      - Initialize git submodules"
	@echo "  qemu      - Configure and build deps/QEMU"
	@echo "  sim       - Build and package the Dayan simulator [PERF_SIM=1 enables performance simulation]"
	@echo "  perf-test - Run the performance Scheduler and PCU tests"
	@echo "  clean     - Remove object files and temporary files"
	@echo "  distclean - Remove all generated files"
	@echo "  help      - Show this help message"
	@echo ""
	@echo "Build type (BUILD_TYPE):"
	@echo "  make                    - Release build (default, optimized)"
	@echo "  make BUILD_TYPE=Debug   - Debug build (with debug output)"

# 包含依赖文件（如果存在）
-include $(OBJ_FILES:.o=.d)
