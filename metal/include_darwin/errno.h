#ifndef _GPUCC_DARWIN_ERRNO_H
#define _GPUCC_DARWIN_ERRNO_H

extern int *__error(void);
#define errno (*__error())

#define EPERM   1
#define ENOENT  2
#define ESRCH   3
#define EINTR   4
#define EIO     5
#define EBADF   9
#define ENOMEM  12
#define EACCES  13
#define EEXIST  17
#define EINVAL  22
#define EMFILE  24
#define ENOSPC  28
#define EPIPE   32
#define ERANGE  34
#define EAGAIN  35

#endif
