#include "cond_once.h"
#include "cond_once.h"
#define O a ## b
#define KEY 9
#define F(x) x x ## Y
#define G(x) pre x ## fix
int o_val = O;
int f_val = F(KEY);
int g_val = G();
#if defined(__LINE__) && defined(__STDC__) && defined(__FILE__) && defined(__COUNTER__)
int builtin_defined_taken = 1;
#else
int builtin_defined_taken = 0;
#endif
#ifdef __STDC_VERSION__
int builtin_stdc_version_taken = 1;
#endif
int main_regress_val = COND_ONCE_VAL;
