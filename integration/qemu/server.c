// SPDX-License-Identifier: MulanPSL-2.0
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hw/riscv/dayan-memory.h"
#include "hw/riscv/dayan-server-bridge.h"
#include "backend/inprocess/npu_hal_inprocess.h"
#include "server.h"

void dayan_set_shared_dram(int fd, size_t size);

static pthread_t thread;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static struct dayan_server_bridge bridge;
static dayan_server_t *active_server;
static atomic_bool finished;
static bool stopping;
static unsigned core_count;
static size_t memory_size;

static int read_address(void *context, uint32_t cluster, uint64_t address,
                        void *data, size_t size)
{
    return cluster ? -EINVAL : bridge.read(context, address, data, size);
}

static int write_address(void *context, uint32_t cluster, uint64_t address,
                         const void *data, size_t size)
{
    return cluster ? -EINVAL : bridge.write(context, address, data, size);
}

static void *serve(void *unused)
{
    const npu_hal_inprocess_device_desc_t desc = {
        .cluster_count = 1, .context = bridge.context,
        .read = read_address, .write = write_address,
    };
    uint64_t device;
    int status = npu_hal_inprocess_device_register(&desc, &device);
    (void)unused;
    if (status == 0) {
        npu_hal_inprocess_options_t backend;
        npu_hal_inprocess_options_init(&backend, device);
        dayan_server_options_t options;
        dayan_server_options_init(&options);
        options.hal.backend_options = &backend.base;
        options.hal.cluster_count = 1;
        options.hal.cores_per_cluster = core_count;
        options.hal.uram_size = DAYAN_V0_URAM_SIZE;
        options.hal.normal_memory_size_mib = memory_size >> 20;
        options.enabled_cluster_mask = 1;
        options.enabled_core_mask = strtoul(getenv("DAYAN_EMBEDDED_CORE_MASK"), NULL, 0);
        options.socket_path = getenv("DAYAN_EMBEDDED_SOCKET");
        options.firmware_path = getenv("DAYAN_EMBEDDED_FIRMWARE");
        options.api_elf_path = getenv("DAYAN_EMBEDDED_API");
        options.service.default_timeout_ms = strtoul(getenv("DAYAN_EMBEDDED_TIMEOUT"), NULL, 0);
        dayan_server_t *server;
        status = dayan_server_create(&server, &options);
        if (status == 0) {
            pthread_mutex_lock(&mutex);
            active_server = server;
            if (stopping) dayan_server_request_stop(server);
            pthread_mutex_unlock(&mutex);
            fputs("dayan_server: [ready] embedded Runtime server\n", stderr);
            status = dayan_server_run(server, NULL);
            pthread_mutex_lock(&mutex);
            active_server = NULL;
            pthread_mutex_unlock(&mutex);
            dayan_server_destroy(server);
        }
        npu_hal_inprocess_device_unregister(device);
    }
    if (status < 0) fprintf(stderr, "Embedded Dayan server failed: %s\n", strerror(-status));
    atomic_store(&finished, true);
    bridge.finished(status);
    return NULL;
}

bool dayan_embedded_server_start(const struct dayan_server_bridge *callbacks,
                                 int fd, size_t size, unsigned cores)
{
    if (!getenv("DAYAN_EMBEDDED_SOCKET") || !getenv("DAYAN_EMBEDDED_FIRMWARE") ||
        !getenv("DAYAN_EMBEDDED_API") || !getenv("DAYAN_EMBEDDED_CORE_MASK") ||
        !getenv("DAYAN_EMBEDDED_TIMEOUT")) {
        fputs("Start the embedded simulator through dayan-sim\n", stderr);
        return false;
    }
    bridge = *callbacks;
    core_count = cores;
    memory_size = size;
    dayan_set_shared_dram(fd, size);
    return pthread_create(&thread, NULL, serve, NULL) == 0;
}

void dayan_embedded_server_stop(void)
{
    pthread_mutex_lock(&mutex);
    stopping = true;
    if (active_server) dayan_server_request_stop(active_server);
    pthread_mutex_unlock(&mutex);
}

bool dayan_embedded_server_finished(void)
{
    return atomic_load(&finished);
}

void dayan_embedded_server_join(void)
{
    pthread_join(thread, NULL);
}
