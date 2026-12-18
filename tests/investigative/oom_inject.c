#define _GNU_SOURCE
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <unistd.h>

/* glibc allocator entry point avoids dlsym recursion during early loader
 * allocation in an independently spawned worker process. */
extern void *__libc_malloc(size_t size);

static pid_t root_pid = 0;
static int in_hook = 0;

__attribute__((constructor))
static void oom_init(void) {
    root_pid = getpid();
}

void *malloc(size_t size) {
    if (!in_hook && root_pid != 0 && getenv("OT_INJECT_OOM") != NULL &&
        (getpid() != root_pid || getenv("OT_FUTHARK_WORKER_PROCESS") != NULL)) {
        in_hook = 1;
        if (size >= 64) {
            errno = ENOMEM;
            in_hook = 0;
            return NULL;
        }
        void *ret = __libc_malloc(size);
        in_hook = 0;
        return ret;
    }
    return __libc_malloc(size);
}
