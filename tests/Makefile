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

.PHONY: all test clean

BUILD_DIR ?= ../build/tests
TARGETS := $(BUILD_DIR)/tensor_context_interrupt_test $(BUILD_DIR)/vec_scalar_test $(BUILD_DIR)/vec_unary_test $(BUILD_DIR)/vec_sfu_execution_test $(BUILD_DIR)/vec_convert_test $(BUILD_DIR)/vec_convert_execution_test $(BUILD_DIR)/vec_mul24_test $(BUILD_DIR)/vec_minmax_execution_test $(BUILD_DIR)/vec_channel_stride_test $(BUILD_DIR)/vec_shuffle_test $(BUILD_DIR)/vec_shuffle_execution_test $(BUILD_DIR)/vec_block_retirement_test $(BUILD_DIR)/mmu_test
TARGETS += $(BUILD_DIR)/resource_scheduler_test $(BUILD_DIR)/resource_integration_test
TARGETS += $(BUILD_DIR)/macro_address_validation_test $(BUILD_DIR)/macro_sfu_execution_test
TARGETS += $(BUILD_DIR)/vec_sparse_memory_test
TARGETS += $(BUILD_DIR)/vec_loop_execution_test
TARGETS += $(BUILD_DIR)/shared_mapping_test
CXXFLAGS ?= -std=c++20 -Wall -Wextra
QEMU_DIR ?= ../deps/QEMU
CPPFLAGS += -I$(abspath $(QEMU_DIR))/include

all: test

test: $(TARGETS)
	@for target in $(TARGETS); do $$target || exit $$?; done

$(BUILD_DIR)/shared_mapping_test: shared_mapping_test.cpp ../include/dayan-intf.h ../include/ipc_channel.h
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< -o $@

$(BUILD_DIR)/tensor_context_interrupt_test: tensor_context_interrupt_test.cpp ../utils/interrupt.cpp ../include/tensor_context.hpp ../include/interrupt.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../utils/interrupt.cpp $(LDFLAGS) -o $@

MMU_CORE_OBJ := $(BUILD_DIR)/dayan_mmu_core.o

$(MMU_CORE_OBJ): $(QEMU_DIR)/hw/riscv/dayan_mmu_core.c \
                 $(QEMU_DIR)/include/hw/riscv/dayan_mmu_core.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $< -o $@

$(BUILD_DIR)/mmu_test: mmu_test.cpp ../emu/mmu.cpp ../include/mmu.hpp $(MMU_CORE_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/mmu.cpp $(MMU_CORE_OBJ) $(LDFLAGS) -o $@

$(BUILD_DIR)/resource_scheduler_test: resource_scheduler_test.cpp ../emu/resource_scheduler.cpp ../utils/interrupt.cpp ../include/resource_scheduler.hpp ../include/tensor_context.hpp ../include/interrupt.hpp ../include/thread_safe_queue.h
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/resource_scheduler.cpp ../utils/interrupt.cpp $(LDFLAGS) -o $@

RESOURCE_CORE_SOURCES := ../emu/core_context.cpp ../emu/resource_scheduler.cpp ../emu/mmu.cpp ../emu/lsu.cpp ../emu/mat.cpp ../emu/vec.cpp ../rvt64/rvt64.cpp ../utils/interrupt.cpp
$(BUILD_DIR)/resource_integration_test: resource_integration_test.cpp $(RESOURCE_CORE_SOURCES) $(wildcard ../include/*.hpp) ../include/thread_safe_queue.h $(MMU_CORE_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< $(RESOURCE_CORE_SOURCES) $(MMU_CORE_OBJ) $(LDFLAGS) -pthread -o $@

$(BUILD_DIR)/vec_scalar_test: vec_scalar_test.cpp ../include/vec_scalar.hpp ../include/vec.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< -o $@

$(BUILD_DIR)/macro_address_validation_test: macro_address_validation_test.cpp ../rvt64/rvt64.cpp ../utils/interrupt.cpp $(wildcard ../include/*.hpp)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../rvt64/rvt64.cpp ../utils/interrupt.cpp $(LDFLAGS) -pthread -o $@

$(BUILD_DIR)/macro_sfu_execution_test: macro_sfu_execution_test.cpp ../rvt64/rvt64.cpp ../utils/interrupt.cpp $(wildcard ../include/*.hpp) ../include/thread_safe_queue.h
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../rvt64/rvt64.cpp ../utils/interrupt.cpp $(LDFLAGS) -pthread -o $@

$(BUILD_DIR)/vec_block_retirement_test: vec_block_retirement_test.cpp ../include/vec.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< -o $@

$(BUILD_DIR)/vec_unary_test: vec_unary_test.cpp ../include/vec_unary.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< -o $@

$(BUILD_DIR)/vec_sfu_execution_test: vec_sfu_execution_test.cpp ../emu/vec.cpp ../utils/interrupt.cpp ../include/vec.hpp ../include/vec_unary.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/vec.cpp ../utils/interrupt.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/vec_convert_test: vec_convert_test.cpp ../include/fputils.hpp ../include/vec_convert.hpp ../include/vec_shuffle.hpp ../include/vec_unary.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< -o $@

$(BUILD_DIR)/vec_convert_execution_test: vec_convert_execution_test.cpp ../emu/vec.cpp ../utils/interrupt.cpp ../include/vec.hpp ../include/vec_convert.hpp ../include/vec_unary.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/vec.cpp ../utils/interrupt.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/vec_mul24_test: vec_mul24_test.cpp ../include/vec_mul24.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< -o $@

$(BUILD_DIR)/vec_minmax_execution_test: vec_minmax_execution_test.cpp ../emu/vec.cpp ../utils/interrupt.cpp ../include/vec.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/vec.cpp ../utils/interrupt.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/vec_channel_stride_test: vec_channel_stride_test.cpp ../emu/vec.cpp ../utils/interrupt.cpp ../include/vec.hpp ../include/swizzle.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/vec.cpp ../utils/interrupt.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/vec_loop_execution_test: vec_loop_execution_test.cpp ../emu/vec.cpp ../utils/interrupt.cpp ../include/vec.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/vec.cpp ../utils/interrupt.cpp $(LDFLAGS) -pthread -o $@

$(BUILD_DIR)/vec_sparse_memory_test: vec_sparse_memory_test.cpp ../emu/vec.cpp ../utils/interrupt.cpp ../include/vec.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/vec.cpp ../utils/interrupt.cpp $(LDFLAGS) -pthread -o $@

$(BUILD_DIR)/vec_shuffle_test: vec_shuffle_test.cpp ../include/vec_shuffle.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< -o $@

$(BUILD_DIR)/vec_shuffle_execution_test: vec_shuffle_execution_test.cpp ../emu/vec.cpp ../utils/interrupt.cpp ../include/vec.hpp ../include/vec_shuffle.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I../include $< ../emu/vec.cpp ../utils/interrupt.cpp $(LDFLAGS) -o $@

clean:
	rm -f $(TARGETS)
