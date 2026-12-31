#ifndef _GPUCC_DARWIN_UNISTD_H
#define _GPUCC_DARWIN_UNISTD_H

#include <sys/types.h>

#ifndef SEEK_SET
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#endif

ssize_t read(int fd, void *buf, size_t count);
ssize_t write(int fd, const void *buf, size_t count);
int close(int fd);
off_t lseek(int fd, off_t offset, int whence);
int unlink(const char *path);
int isatty(int fd);
int chown(const char *path, uid_t owner, gid_t group);
int fchown(int fd, uid_t owner, gid_t group);
unsigned int sleep(unsigned int seconds);
int usleep(unsigned int usec);
long sysconf(int name);
#define _SC_NPROCESSORS_ONLN 58
#define _POSIX_VERSION 200112L

#endif
