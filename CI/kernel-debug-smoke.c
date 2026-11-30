#include <stdint.h>

#include <dayan_sys.h>

void sequence_kernel(uint64_t *output, uint64_t DEBUG_VALUE)
{
    *output = DEBUG_VALUE;
    dayan_thread_exit((int64_t)DEBUG_VALUE);
}
