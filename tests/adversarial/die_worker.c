/* Test worker that terminates after reading the request header and part of
 * the payload. Used to verify parent SIGPIPE/EPIPE survival during request
 * transmission. */
#include <stddef.h>
#include <unistd.h>

int main(void) {
    unsigned char buf[4096];
    size_t got = 0;
    while (got < sizeof(buf)) {
        ssize_t n = read(0, buf + got, sizeof(buf) - got);
        if (n <= 0) {
            return 3;
        }
        got += (size_t)n;
    }
    return 7;
}
