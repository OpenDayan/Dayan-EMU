/***************************************************************************************
 * Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of
 *Sciences
 *
 * Dayan-emu is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan
 *PSL v2. You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
 *KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 *NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 *
 * See the Mulan PSL v2 for more details.
 ***************************************************************************************/
#ifndef DAYAN_INTF_H
#define DAYAN_INTF_H

#include "utils.hpp"

#ifdef __cplusplus
extern "C" {
#endif

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "ipc_channel.h"

typedef struct {
	uint64_t inst;
    uint64_t rd;
    uint64_t rs1;
    uint64_t rs2;
    uint64_t timestamp;
} dayan_pack_t;

typedef struct {
	uint64_t rd;
	uint64_t data;
    uint64_t timestamp;
} dayan_commit_t;

typedef struct {
    int fdReq;
    int fdRsp;
} dayan_inst_socket_pair_t;

// v4.4k: 标量写 DRAM 计数 (rvt_emulator 侧定义) — 数据准备写 (~85cy/次) 与
// cflush 写 0x180000000 缓存区 (512 次 ~48cy/次)。perf_model 计费后非干净 kernel 可预测。
extern uint64_t *g_rvtng_scalar_counts;  // shm [0]=数据准备写, [1]=cflush 写

typedef struct {
    int fd;
} dayan_msg_socket_t;

#define DAYAN_MSG_SOCKET_PATH "/tmp/card0_dayan_msg"
#define DAYAN_INST_REQ_SOCKET_PATH "/tmp/card0_dayan_inst_req"
#define DAYAN_INST_RSP_SOCKET_PATH "/tmp/card0_dayan_inst_rsp"
/* ClusterMMU config-sync socket : the Dayan-emu owns the listening end;
 * the QEMU front end pushes {0x20, addr, value}
 * register writes and {0x21, mode|asid<<8} flush events as 8-byte word
 * records. Shared Resource initialization sends {0x22, physical_mask}
 * and waits for one reply word (0 = cleared, 1 = busy/invalid).
 * Deliberately a separate socket from the position-framed
 * msg socket so the two protocols can never be cross-read. */
#define DAYAN_MMU_SOCKET_PATH "/tmp/card0_dayan_mmu"

// Frontend Service API
int frontend_dram_read_service(char *buf, size_t size, off_t addr);
int frontend_dram_write_service(char *buf, size_t size, off_t addr);
int frontend_instruction_fetch_service(int coreIdx, dayan_pack_t* pkg);
int frontend_instruction_commit_service(int coreIdx, dayan_commit_t* pkg);

static inline void dayan_socket_fatal(const char *operation, const char *stage)
{
    int error = errno;

    fprintf(stderr,
            "Dayan IPC fatal: %s failed at %s: errno=%d (%s)\n",
            operation, stage, error, strerror(error));
    fflush(stderr);
    exit(EXIT_FAILURE);
}

static inline void dayan_socket_push_or_fatal(int sockfd, uint64_t data,
                                            const char *stage)
{
    if (dayan_socket_push(sockfd, data) != 0) {
        dayan_socket_fatal("send", stage);
    }
}

static inline void dayan_socket_pop_or_fatal(int sockfd, uint64_t *data,
                                           const char *stage)
{
    if (dayan_socket_pop(sockfd, data) != 0) {
        dayan_socket_fatal("receive", stage);
    }
}

static inline void backend_init(int* fdMsg, int* fdInstReq, int* fdInstRsp) {
    int retry = 0;
    while((*fdMsg = dayan_socket_client_init(DAYAN_MSG_SOCKET_PATH)) == -1) {
        if(retry >= 20) {
            exit(-1);
        }
        debugf("Backend Init msg client Fail, retrying %d...\n", ++retry);
        usleep(500000);
    }
    while((*fdInstReq = dayan_socket_client_init(DAYAN_INST_REQ_SOCKET_PATH)) == -1) {
        if(retry >= 20) {
            exit(-1);
        }
        debugf("Backend Init inst req client Fail, retrying %d...\n", ++retry);
        usleep(500000);
    }
    while((*fdInstRsp = dayan_socket_server_init(DAYAN_INST_RSP_SOCKET_PATH)) == -1) {
        if(retry >= 20) {
            exit(-1);
        }
        debugf("Backend Init inst rsp server Fail, retrying %d...\n", ++retry);
        usleep(500000);
    }
}

static inline void frontend_init(int* fdMsg, int* fdInstReq, int* fdInstRsp) {
    int retry = 0;
    while((*fdMsg = dayan_socket_server_init(DAYAN_MSG_SOCKET_PATH)) == -1) {
        if(retry >= 20) {
            exit(-1);
        }
        debugf("Frontend Init msg server Fail, retrying %d...\n", ++retry);
        usleep(500000);
    }
    while((*fdInstReq = dayan_socket_server_init(DAYAN_INST_REQ_SOCKET_PATH)) == -1) {
        if(retry >= 20) {
            exit(-1);
        }
        debugf("Frontend Init inst req server Fail, retrying %d...\n", ++retry);
        usleep(500000);
    }
    while((*fdInstRsp = dayan_socket_client_init(DAYAN_INST_RSP_SOCKET_PATH)) == -1) {
        if(retry >= 20) {
            exit(-1);
        }
        debugf("Frontend Init inst rsp client Fail, retrying %d...\n", ++retry);
        usleep(500000);
    }
}

static inline void* frontend_serve_inst_loop(void* arg) {
    dayan_inst_socket_pair_t* sockets = (dayan_inst_socket_pair_t*)arg;
    int fdInstReq = sockets->fdReq;
    int fdInstRsp = sockets->fdRsp;
    uint64_t msg;
    while(1) {
        // Waiting status;
        dayan_socket_pop_or_fatal(fdInstReq, &msg,
                                "frontend instruction request core index");
        dayan_pack_t instPkg{};
        int n = frontend_instruction_fetch_service(msg, &instPkg);
        dayan_socket_push_or_fatal(fdInstRsp, n,
                                 "frontend instruction response valid flag");
        if(n != 0) {
            dayan_socket_push_or_fatal(fdInstRsp, instPkg.inst,
                                     "frontend instruction response inst");
            dayan_socket_push_or_fatal(fdInstRsp, instPkg.rd,
                                     "frontend instruction response rd");
            dayan_socket_push_or_fatal(fdInstRsp, instPkg.rs1,
                                     "frontend instruction response rs1");
            dayan_socket_push_or_fatal(fdInstRsp, instPkg.rs2,
                                     "frontend instruction response rs2");
            dayan_socket_push_or_fatal(
                fdInstRsp, instPkg.timestamp,
                "frontend instruction response timestamp");
        }
    }
    return NULL;
}

// File-backed mappings are opt-in; the caller owns their private directory.
static inline int dayan_file_shm_enabled(void) {
    const char* dir = getenv("DAYAN_EMU_SHM_DIR");
    return dir && dir[0];
}

static inline int dayan_file_shm_name_valid(const char* name) {
    if (!name) {
        return 0;
    }
    if (strcmp(name, "/dram_shm_0") == 0) {
        return 1;
    }
    if (strncmp(name, "/uram_shm_", 10) != 0 || !name[10]) {
        return 0;
    }
    for (const char* p = name + 10; *p; ++p) {
        if (*p < '0' || *p > '9') {
            return 0;
        }
    }
    return 1;
}

static inline int dayan_mapping_open(const char* name, int create) {
    const char* dir = getenv("DAYAN_EMU_SHM_DIR");
    if (!dir || !*dir) {
        return shm_open(name, create ? O_CREAT | O_RDWR : O_RDWR, 0666);
    }
    if (!dayan_file_shm_name_valid(name)) {
        errno = EINVAL;
        return -1;
    }
    int dir_fd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) return -1;
    int fd = openat(dir_fd, name + 1,
                    O_RDWR | O_CLOEXEC | O_NOFOLLOW | (create ? O_CREAT | O_EXCL : 0), 0600);
    int saved_errno = errno;
    close(dir_fd);
    errno = saved_errno;
    return fd;
}

// backend端：创建共享内存区域
static inline void* backend_get_shm_ptr(const char* shm_name, size_t sz) {
    int shm_fd = dayan_mapping_open(shm_name, 1);
    if (shm_fd == -1) {
        perror("open shared memory failed");
        return NULL;
    }
    
    // 设置共享内存大小
    if (ftruncate(shm_fd, sz) == -1) {
        perror("ftruncate failed");
        close(shm_fd);
        return NULL;
    }
    
    // 内存映射
    void* ptr = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (ptr == MAP_FAILED) {
        perror("mmap failed");
        close(shm_fd);
        return NULL;
    }
    
    close(shm_fd); // 文件描述符可以关闭，映射仍然有效
    
    debugf("Backend: Created shared memory '%s' with size %zu at %p\n", 
           shm_name, sz, ptr);
    return ptr;
}

// frontend端：打开已创建的共享内存
static inline void* frontend_get_shm_ptr_sized(const char* shm_name,
                                               size_t minimum_size) {
    const int file_mode = dayan_file_shm_enabled();
    // 打开已存在的共享内存对象
    int shm_fd = dayan_mapping_open(shm_name, 0);
    if (shm_fd == -1) {
        perror("open shared memory failed");
        return NULL;
    }

    // 获取共享内存大小
    struct stat sb;
    if (fstat(shm_fd, &sb) == -1) {
        perror("fstat failed");
        close(shm_fd);
        return NULL;
    }
    if (file_mode && (!S_ISREG(sb.st_mode) || sb.st_size < 0 ||
                      (uint64_t)sb.st_size < minimum_size ||
                      (uint64_t)sb.st_size > SIZE_MAX)) {
        fprintf(stderr, "Invalid or undersized shared memory file '%s'\n",
                shm_name);
        close(shm_fd);
        return NULL;
    }
    size_t sz = sb.st_size;

    // 内存映射
    void* ptr = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (ptr == MAP_FAILED) {
        perror("mmap failed");
        close(shm_fd);
        return NULL;
    }
    
    close(shm_fd); // 文件描述符可以关闭，映射仍然有效
    
    debugf("Frontend: Opened shared memory '%s' with size %zu at %p\n",
           shm_name, sz, ptr);
    return ptr;
}

static inline void* frontend_get_shm_ptr(const char* shm_name) {
    return frontend_get_shm_ptr_sized(shm_name, 0);
}

// 清理共享内存（可选）
static inline void cleanup_shm_ptr(const char* shm_name, void* ptr, size_t sz) {
    if (ptr && ptr != MAP_FAILED) {
        munmap(ptr, sz);
    }
    /* File-backed regions are owned and removed by their creator. */
    if (!dayan_file_shm_enabled()) {
        shm_unlink(shm_name);
    }
    debugf("Cleaned up shared memory '%s'\n", shm_name);
}
static inline void* frontend_serve_msg_loop(void* arg) {
    dayan_msg_socket_t *socket = (dayan_msg_socket_t *)arg;
    int fdMsg = socket->fd;
    uint64_t msg;
    while(1) {
        // Waiting status;
        dayan_socket_pop_or_fatal(fdMsg, &msg,
                                "frontend message opcode");
        if(msg == 0x0) { // Instruction Commit
            // Get CoreIdx
            uint64_t coreIdx;
            dayan_commit_t commit_info;
            dayan_socket_pop_or_fatal(fdMsg, &coreIdx,
                                    "frontend commit core index");
            dayan_socket_pop_or_fatal(fdMsg, &commit_info.rd,
                                    "frontend commit destination register");
            dayan_socket_pop_or_fatal(fdMsg, &commit_info.data,
                                    "frontend commit data");
            dayan_socket_pop_or_fatal(fdMsg, &commit_info.timestamp,
                                    "frontend commit timestamp");
            frontend_instruction_commit_service(coreIdx, &commit_info);
        } else if(msg == 0x10) { // Memory Read
            // Get Addr and Size
            uint64_t addr, size, buf;
            dayan_socket_pop_or_fatal(fdMsg, &addr,
                                    "frontend memory read address");
            dayan_socket_pop_or_fatal(fdMsg, &size,
                                    "frontend memory read size");
            // Read Loop
            while(size) {
                uint64_t rSz = size < 8 ? size : 8;
                frontend_dram_read_service((char*)&buf, rSz, addr);
                dayan_socket_push_or_fatal(fdMsg, buf,
                                         "frontend memory read data");
                addr += rSz;
                size -= rSz;
            }
        } else if(msg == 0x11) { // Memory Write
            // Get Addr and Size
            uint64_t addr, size, buf;
            dayan_socket_pop_or_fatal(fdMsg, &addr,
                                    "frontend memory write address");
            dayan_socket_pop_or_fatal(fdMsg, &size,
                                    "frontend memory write size");
            // v4.4k: 标量写分类计数 — 0x180000000+ 为 cflush (cache_bypass_flush 512 次),
            // 其他 DRAM 地址为数据准备写
            if(addr >= 0x180000000ull) {
                if (g_rvtng_scalar_counts) g_rvtng_scalar_counts[1]++;
            } else {
                if (g_rvtng_scalar_counts) g_rvtng_scalar_counts[0]++;
            }
            // Write Loop
            while(size) {
                uint64_t rSz = size < 8 ? size : 8;
                dayan_socket_pop_or_fatal(fdMsg, &buf,
                                        "frontend memory write data");
                frontend_dram_write_service((char*)&buf, rSz, addr);
                addr += rSz;
                size -= rSz;
            }
        }
    }
    return NULL;
}

// Backend API
static inline int backend_dram_read(int fdMsg, char *buf, size_t size, size_t addr) {
    uint64_t t_buf;
    dayan_socket_push_or_fatal(fdMsg, 0x10ull,
                             "backend memory read opcode");
    dayan_socket_push_or_fatal(fdMsg, (uint64_t)addr,
                             "backend memory read address");
    dayan_socket_push_or_fatal(fdMsg, (uint64_t)size,
                             "backend memory read size");
    while(size) {
        uint64_t rSz = size < 8 ? size : 8;
        dayan_socket_pop_or_fatal(fdMsg, &t_buf,
                                "backend memory read data");
        memcpy(buf, &t_buf, rSz);
        buf += rSz;
        size -= rSz;
    }
    return 0;
}
static inline int backend_dram_write(int fdMsg, char *buf, size_t size, off_t addr) {
    uint64_t t_buf;
    dayan_socket_push_or_fatal(fdMsg, 0x11ull,
                             "backend memory write opcode");
    dayan_socket_push_or_fatal(fdMsg, (uint64_t)addr,
                             "backend memory write address");
    dayan_socket_push_or_fatal(fdMsg, (uint64_t)size,
                             "backend memory write size");
    while(size) {
        uint64_t rSz = size < 8 ? size : 8;
        memcpy(&t_buf, buf, rSz);
        dayan_socket_push_or_fatal(fdMsg, t_buf,
                                 "backend memory write data");
        buf += rSz;
        size -= rSz;
    }
    return 0;
}
static inline int backend_instruction_fetch(int fdInstReq, int fdInstRsp, int coreIdx, dayan_pack_t* pkg) {
    uint64_t msg;
    dayan_socket_push_or_fatal(fdInstReq, coreIdx,
                             "backend instruction request core index");
    dayan_socket_pop_or_fatal(fdInstRsp, &msg,
                            "backend instruction response valid flag");
    if(msg == 0) {
        // No Instruction Valid.
        return 0;
    }
    dayan_socket_pop_or_fatal(fdInstRsp, &(pkg->inst),
                            "backend instruction response inst");
    dayan_socket_pop_or_fatal(fdInstRsp, &(pkg->rd),
                            "backend instruction response rd");
    dayan_socket_pop_or_fatal(fdInstRsp, &(pkg->rs1),
                            "backend instruction response rs1");
    dayan_socket_pop_or_fatal(fdInstRsp, &(pkg->rs2),
                            "backend instruction response rs2");
    dayan_socket_pop_or_fatal(fdInstRsp, &(pkg->timestamp),
                            "backend instruction response timestamp");
    return 1;
}
static inline int backend_instruction_commit(int fdMsg, int coreIdx, const dayan_commit_t* pkg) {
    dayan_socket_push_or_fatal(fdMsg, 0x0,
                             "backend instruction commit opcode");
    dayan_socket_push_or_fatal(fdMsg, coreIdx,
                             "backend instruction commit core index");
    dayan_socket_push_or_fatal(fdMsg, pkg->rd,
                             "backend instruction commit register");
    dayan_socket_push_or_fatal(fdMsg, pkg->data,
                             "backend instruction commit data");
    dayan_socket_push_or_fatal(fdMsg, pkg->timestamp,
                             "backend instruction commit timestamp");
    return 1;
}

static inline int backend_interrupt_update(int fdMsg, int coreIdx, int level) {
    dayan_socket_push_or_fatal(fdMsg, 0x1,
                             "backend interrupt opcode");
    dayan_socket_push_or_fatal(fdMsg, coreIdx,
                             "backend interrupt core index");
    dayan_socket_push_or_fatal(fdMsg, level != 0,
                             "backend interrupt level");
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* INTERFACE_H */
