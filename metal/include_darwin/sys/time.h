#ifndef _GPUCC_DARWIN_SYS_TIME_H
#define _GPUCC_DARWIN_SYS_TIME_H

#include <sys/types.h>
#include <time.h>

struct timeval {
    time_t tv_sec;
    int    tv_usec;
};

int gettimeofday(struct timeval *tp, void *tzp);
int utimes(const char *path, const struct timeval times[2]);

#endif
