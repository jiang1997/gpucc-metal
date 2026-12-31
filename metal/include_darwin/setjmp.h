#ifndef _GPUCC_DARWIN_SETJMP_H
#define _GPUCC_DARWIN_SETJMP_H

typedef int jmp_buf[48];
typedef int sigjmp_buf[49];

int setjmp(jmp_buf env);
void longjmp(jmp_buf env, int val);
int _setjmp(jmp_buf env);
void _longjmp(jmp_buf env, int val);

#endif
