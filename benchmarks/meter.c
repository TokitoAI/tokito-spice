/* Launch from a small process so the Python driver's RSS cannot set the floor. */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double milliseconds(struct timeval value) {
    return 1000.0 * value.tv_sec + value.tv_usec / 1000.0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) < 0) return 2;
    pid_t child = fork();
    if (child < 0) return 2;
    if (child == 0) {
        if (!freopen("stdout", "w", stdout) || !freopen("stderr", "w", stderr)) _exit(126);
        execvp(argv[1], argv + 1);
        perror("execvp");
        _exit(127);
    }
    struct rusage usage;
    int status;
    pid_t waited;
    do {
        waited = wait4(child, &status, 0, &usage);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0 || clock_gettime(CLOCK_MONOTONIC, &end) < 0) return 2;
    if (!WIFEXITED(status)) return 1;
    if (WEXITSTATUS(status)) return WEXITSTATUS(status);
    double elapsed = 1000.0 * (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e6;
    printf("%.6f %.3f %.3f %ld\n", elapsed, milliseconds(usage.ru_utime),
           milliseconds(usage.ru_stime), usage.ru_maxrss);
    return 0;
}
