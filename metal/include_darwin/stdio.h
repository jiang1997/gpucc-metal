#ifndef _GPUCC_DARWIN_STDIO_H
#define _GPUCC_DARWIN_STDIO_H

#include <stddef.h>

typedef struct __sFILE FILE;

#ifndef NULL
#define NULL ((void *)0)
#endif
#ifndef EOF
#define EOF (-1)
#endif

int printf(const char *format, ...);
int fprintf(FILE *stream, const char *format, ...);
int sprintf(char *str, const char *format, ...);
int snprintf(char *str, size_t size, const char *format, ...);
int vsnprintf(char *str, size_t size, const char *format, __builtin_va_list ap);
int puts(const char *s);
int putchar(int c);
int fflush(FILE *stream);

#endif
