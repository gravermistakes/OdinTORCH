/* Test worker that reports inherited file descriptors after reading the
 * request header, waits for a concurrent worker to start, then exits 9. */
#define _GNU_SOURCE
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    unsigned char hdr[64];
    size_t got = 0;
    while (got < sizeof(hdr)) {
        ssize_t n = read(0, hdr + got, sizeof(hdr) - got);
        if (n <= 0) {
            return 3;
        }
        got += (size_t)n;
    }

    int extra = 0;
    int extra_pipes = 0;
    DIR *dir = opendir("/proc/self/fd");
    if (dir != NULL) {
        int dir_fd = dirfd(dir);
        struct dirent *entry;
        while ((entry = readdir(dir)) != NULL) {
            int fd = atoi(entry->d_name);
            if (fd <= 2 || fd == dir_fd) {
                continue;
            }
            char path[64];
            char target[256];
            snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
            ssize_t n = readlink(path, target, sizeof(target) - 1);
            if (n < 0) {
                continue;
            }
            target[n] = '\0';
            extra += 1;
            if (strncmp(target, "pipe:", 5) == 0) {
                extra_pipes += 1;
            }
        }
        closedir(dir);
    }

    const char *log_path = getenv("OT_WORKER_FD_LOG");
    if (log_path != NULL) {
        int fd = open(log_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (fd >= 0) {
            char line[128];
            int len = snprintf(line, sizeof(line), "extra_fds=%d extra_pipes=%d\n", extra, extra_pipes);
            if (len > 0 && write(fd, line, (size_t)len) < 0) {
                /* Descriptor log write failure is reported by the test. */
            }
            close(fd);
        }
    }

    usleep(800000);
    return 9;
}
