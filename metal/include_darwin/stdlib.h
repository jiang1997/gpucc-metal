#ifndef _GPUCC_DARWIN_STDLIB_H
#define _GPUCC_DARWIN_STDLIB_H

#include <stddef.h>

#ifndef NULL
#define NULL ((void *)0)
#endif

void *malloc(size_t size);
void *calloc(size_t count, size_t size);
void *realloc(void *ptr, size_t size);
void free(void *ptr);
void exit(int status);
void abort(void);
int atoi(const char *s);
long atol(const char *s);
long strtol(const char *s, char **endptr, int base);
long long strtoll(const char *s, char **endptr, int base);
int abs(int x);
long labs(long x);

#endif
