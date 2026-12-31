#ifndef _GPUCC_DARWIN_SIGNAL_H
#define _GPUCC_DARWIN_SIGNAL_H

typedef int sig_atomic_t;
typedef unsigned int sigset_t;

#define SIGHUP   1
#define SIGINT   2
#define SIGQUIT  3
#define SIGILL   4
#define SIGABRT  6
#define SIGFPE   8
#define SIGKILL  9
#define SIGSEGV  11
#define SIGPIPE  13
#define SIGALRM  14
#define SIGTERM  15

#define SIG_DFL ((void (*)(int))0)
#define SIG_IGN ((void (*)(int))1)
#define SIG_ERR ((void (*)(int))-1)

struct sigaction {
    void (*sa_handler)(int);
    sigset_t sa_mask;
    int sa_flags;
};

void (*signal(int sig, void (*func)(int)))(int);
int raise(int sig);
int sigaction(int sig, const struct sigaction *act, struct sigaction *oact);
static inline int sigemptyset(sigset_t *set) { *set = 0; return 0; }

#endif
