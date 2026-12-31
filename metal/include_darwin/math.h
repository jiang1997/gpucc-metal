#ifndef _GPUCC_DARWIN_MATH_H
#define _GPUCC_DARWIN_MATH_H

#define HUGE_VAL (__builtin_inf())
#define INFINITY ((float)__builtin_inf())
#define NAN      ((float)__builtin_nan(""))
#define isnan(x) ((x) != (x))
#define isinf(x) (((x) == __builtin_inf()) || ((x) == -__builtin_inf()))
#define isfinite(x) (!isnan(x) && !isinf(x))
extern int __signbitd(double x);
#define signbit(x) __signbitd((double)(x))

double fabs(double x);
float fabsf(float x);
double sqrt(double x);
float sqrtf(float x);
double sin(double x);
double cos(double x);
double tan(double x);
double asin(double x);
double acos(double x);
double atan(double x);
double atan2(double y, double x);
double exp(double x);
double log(double x);
double log2(double x);
double log10(double x);
double pow(double x, double y);
double floor(double x);
double ceil(double x);
double fmod(double x, double y);
double modf(double x, double *iptr);
double frexp(double x, int *exp);
double ldexp(double x, int exp);

#endif
