#ifndef _GPUCC_DARWIN_SYS_WAIT_H
#define _GPUCC_DARWIN_SYS_WAIT_H

#include <sys/types.h>

#define _WSTATUS(x)     ((x) & 0177)
#define _WSTOPPED       0177
#define WIFEXITED(x)    (_WSTATUS(x) == 0)
#define WEXITSTATUS(x)  (((x) >> 8) & 0xff)
#define WIFSIGNALED(x)  (_WSTATUS(x) != _WSTOPPED && _WSTATUS(x) != 0)
#define WTERMSIG(x)     (_WSTATUS(x))
#define WIFSTOPPED(x)   (_WSTATUS(x) == _WSTOPPED)
#define WSTOPSIG(x)     (((x) >> 8) & 0xff)

pid_t wait(int *stat_loc);
pid_t waitpid(pid_t pid, int *stat_loc, int options);

#endif
