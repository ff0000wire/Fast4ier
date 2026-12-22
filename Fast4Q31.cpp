#include "Fast4Q31.h"
#include "Fast4Core.h"   // shared templated FFT skeleton

// Largest FFT the RAM twiddle covers. The Q31 path is modem-only (PRBS11 8192).
// 8192/2 complex_q31 = 32 KB .bss — one table for all stages (#301), as the float Fast4.
#ifndef FAST4Q31_MAX_N
#define FAST4Q31_MAX_N 8192
#endif

// RAM-resident twiddle (.bss), the fixed-point analogue of Fast4's _static_twiddle.
static complex_q31 _tw[FAST4Q31_MAX_N / 2];

unsigned int Fast4Q31::_max_n = 0;
bool         Fast4Q31::_initialized = false;

bool Fast4Q31::init(unsigned int max_n)
{
    if (max_n < 2 || (max_n & (max_n - 1)) || max_n > FAST4Q31_MAX_N)
        return false;
    if (_initialized && _max_n == max_n)
        return true;
    fast4_fill_twiddle<complex_q31>(_tw, max_n);
    _max_n = max_n;
    _initialized = true;
    return true;
}

bool Fast4Q31::fft(complex_q31* data, unsigned int N, bool inverse)
{
    if (!data || N < 2 || (N & (N - 1)))
        return false;
    if (!_initialized || N > _max_n)
        return false;
    fast4_rearrange<complex_q31>(data, N);
    fast4_perform<complex_q31>(data, N, _tw, _max_n, inverse);
    return true;
}
