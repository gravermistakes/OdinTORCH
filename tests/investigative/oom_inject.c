#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <unistd.h>

static void *(*real_malloc)(size_t) = NULL;
static pid_t root_pid = 0;
static int in_hook = 0;

__attribute__((constructor))
static void oom_init(void) {
    root_pid = getpid();
}

void *malloc(size_t size) {
    if (!real_malloc) {
        real_malloc = (void *(*)(size_t))dlsym(RTLD_NEXT, "malloc");
    }
    if (!in_hook && root_pid != 0 && getpid() != root_pid &&
        getenv("OT_INJECT_OOM") != NULL) {
        in_hook = 1;
        if (size >= 64) {
            errno = ENOMEM;
            in_hook = 0;
            return NULL;
        }
        void *ret = real_malloc(size);
        in_hook = 0;
        return ret;
    }
    return real_malloc(size);
}
