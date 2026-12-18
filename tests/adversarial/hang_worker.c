/* Hangs the Futhark containment worker during allocation.
 * Used by the timeout/cleanup regression tests. It applies to a fork child
 * (old containment) and to an independently spawned worker marked with
 * OT_FUTHARK_WORKER_PROCESS=1.
 */
#define _GNU_SOURCE
#include <stddef.h>
#include <stdlib.h>
#include <unistd.h>

extern void *__libc_malloc(size_t size);

static pid_t root_pid = 0;
static int in_hook = 0;

__attribute__((constructor))
static void hang_init(void) {
    root_pid = getpid();
}

void *malloc(size_t size) {
    if (!in_hook && root_pid != 0 && getenv("OT_HANG_WORKER") != NULL &&
        (getpid() != root_pid || getenv("OT_FUTHARK_WORKER_PROCESS") != NULL) &&
        size >= 64) {
        in_hook = 1;
        for (;;) {
            pause();
        }
    }
    return __libc_malloc(size);
}
