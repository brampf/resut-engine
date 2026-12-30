#import <Metal/Metal.h>
#include <libproc.h>
#include <unistd.h>

int has_device(void) { return MTLCreateSystemDefaultDevice() != nil; }
uint64_t peak_bytes(void) {
    struct rusage_info_v4 r = {0};
    return proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&r)
        ? 0 : r.ri_lifetime_max_phys_footprint;
}
