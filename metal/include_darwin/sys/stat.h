#ifndef _GPUCC_DARWIN_SYS_STAT_H
#define _GPUCC_DARWIN_SYS_STAT_H

#include <sys/types.h>
#include <time.h>

/* Darwin arm64 (LP64, 64-bit inode) struct stat layout: sizeof == 144 */
struct stat {
    dev_t           st_dev;           /* offset 0,  size 4 */
    mode_t          st_mode;          /* offset 4,  size 2 */
    nlink_t         st_nlink;         /* offset 6,  size 2 */
    ino_t           st_ino;           /* offset 8,  size 8 */
    uid_t           st_uid;           /* offset 16, size 4 */
    gid_t           st_gid;           /* offset 20, size 4 */
    dev_t           st_rdev;          /* offset 24, size 4 */
    struct timespec st_atimespec;     /* offset 32, size 16 */
    struct timespec st_mtimespec;     /* offset 48, size 16 */
    struct timespec st_ctimespec;     /* offset 64, size 16 */
    struct timespec st_birthtimespec; /* offset 80, size 16 */
    off_t           st_size;          /* offset 96, size 8 */
    blkcnt_t        st_blocks;        /* offset 104, size 8 */
    blksize_t       st_blksize;       /* offset 112, size 4 */
    unsigned int    st_flags;         /* offset 116, size 4 */
    unsigned int    st_gen;           /* offset 120, size 4 */
    int             st_lspare;        /* offset 124, size 4 */
    long long       st_qspare[2];     /* offset 128, size 16 */
};

#define st_atime st_atimespec.tv_sec
#define st_mtime st_mtimespec.tv_sec
#define st_ctime st_ctimespec.tv_sec
#define st_atim  st_atimespec
#define st_mtim  st_mtimespec
#define st_ctim  st_ctimespec

#define S_IFMT   0170000
#define S_IFIFO  0010000
#define S_IFCHR  0020000
#define S_IFDIR  0040000
#define S_IFBLK  0060000
#define S_IFREG  0100000
#define S_IFLNK  0120000
#define S_IFSOCK 0140000

#define S_ISFIFO(m) (((m) & S_IFMT) == S_IFIFO)
#define S_ISCHR(m)  (((m) & S_IFMT) == S_IFCHR)
#define S_ISDIR(m)  (((m) & S_IFMT) == S_IFDIR)
#define S_ISBLK(m)  (((m) & S_IFMT) == S_IFBLK)
#define S_ISREG(m)  (((m) & S_IFMT) == S_IFREG)
#define S_ISLNK(m)  (((m) & S_IFMT) == S_IFLNK)
#define S_ISSOCK(m) (((m) & S_IFMT) == S_IFSOCK)

#define S_ISUID 0004000
#define S_ISGID 0002000
#define S_ISVTX 0001000
#define S_IRWXU 0000700
#define S_IRUSR 0000400
#define S_IWUSR 0000200
#define S_IXUSR 0000100
#define S_IRWXG 0000070
#define S_IRGRP 0000040
#define S_IWGRP 0000020
#define S_IXGRP 0000010
#define S_IRWXO 0000007
#define S_IROTH 0000004
#define S_IWOTH 0000002
#define S_IXOTH 0000001

#define UTIME_NOW  (-1)
#define UTIME_OMIT (-2)

int stat(const char *path, struct stat *buf);
int fstat(int fd, struct stat *buf);
int lstat(const char *path, struct stat *buf);
int chmod(const char *path, mode_t mode);
int fchmod(int fd, mode_t mode);
int mkdir(const char *path, mode_t mode);
mode_t umask(mode_t mask);
int futimens(int fd, const struct timespec times[2]);

#endif
