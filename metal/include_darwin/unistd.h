#ifndef _GPUCC_DARWIN_UNISTD_H
#define _GPUCC_DARWIN_UNISTD_H

#include <sys/types.h>

#ifndef SEEK_SET
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#endif

#define F_OK 0
#define X_OK 1
#define W_OK 2
#define R_OK 4

ssize_t read(int fd, void *buf, size_t count);
ssize_t write(int fd, const void *buf, size_t count);
ssize_t pread(int fd, void *buf, size_t count, off_t offset);
ssize_t pwrite(int fd, const void *buf, size_t count, off_t offset);
int close(int fd);
off_t lseek(int fd, off_t offset, int whence);
int unlink(const char *path);
int rmdir(const char *path);
int isatty(int fd);
int access(const char *path, int amode);
char *getcwd(char *buf, size_t size);
int ftruncate(int fd, off_t length);
int fsync(int fd);
ssize_t readlink(const char *path, char *buf, size_t bufsize);
pid_t getpid(void);
uid_t getuid(void);
uid_t geteuid(void);
int getpagesize(void);
int chown(const char *path, uid_t owner, gid_t group);
int fchown(int fd, uid_t owner, gid_t group);
unsigned int sleep(unsigned int seconds);
int usleep(unsigned int usec);
long sysconf(int name);
#define _SC_PAGESIZE         29
#define _SC_NPROCESSORS_ONLN 58
#define _POSIX_VERSION 200112L

#endif
