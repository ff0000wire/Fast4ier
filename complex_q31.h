//   complex_q31.h — fixed-point (Q31) complex element for the templated Fast4ier
//   FFT (#51). Provides exactly the interface Fast4Core.h needs, so
//   fast4_perform<complex_q31> is the same FFT skeleton as the float build.
//
//   Plain {re, im} int32 layout (8 bytes, == complex<float>), public fields so
//   the matched-filter code can do its bin-product/mirror arithmetic directly.

#ifndef _COMPLEX_Q31_H_
#define _COMPLEX_Q31_H_

#include <stdint.h>
#include <math.h>

struct complex_q31
{
    int32_t re;
    int32_t im;

    // Trivial default ctor (no member initializers) so a static complex_q31[]
    // twiddle table is plain .bss (zero-initialised, NO global constructor).
    // A non-trivial default ctor would emit a .init_array root that gc-sections
    // can't drop, pinning the 64 KB table into builds that never use it (e.g.
    // the float firmware would carry both twiddle tables). #51.
    complex_q31() = default;
    constexpr complex_q31(int32_t r, int32_t i) : re(r), im(i) {}

    //   Q31 complex multiply: (a+bi)(c+di), the products taken in int64 and
    //   shifted back to Q31 (>>31). Twiddles are stored in Q1.31 (see unit()),
    //   so this represents multiplication by a unit-magnitude factor.
    complex_q31 operator* (const complex_q31& o) const
    {
        return complex_q31(
            (int32_t)(((int64_t)re * o.re - (int64_t)im * o.im) >> 31),
            (int32_t)(((int64_t)re * o.im + (int64_t)im * o.re) >> 31));
    }

    complex_q31 operator+ (const complex_q31& o) const
    {
        return complex_q31(re + o.re, im + o.im);
    }

    complex_q31 operator- (const complex_q31& o) const
    {
        return complex_q31(re - o.re, im - o.im);
    }

    //   Per-stage descale for the scaled fixed-point FFT: halve both parts so
    //   the block magnitude is non-increasing (overflow-safe). Net 1/N over the
    //   transform == the float path's single final 1/N.
    complex_q31 scaled() const
    {
        return complex_q31(re >> 1, im >> 1);
    }

    complex_q31 conjugate() const
    {
        return complex_q31(re, -im);
    }

    //   Twiddle factory: e^{i*angle} in Q1.31 (x (2^31-1), so 1.0 -> 0x7FFFFFFF,
    //   no overflow; the multiply's >>31 undoes the scale).
    static complex_q31 unit(double angle)
    {
        const double SCALE = 2147483647.0;   // 2^31 - 1
        return complex_q31((int32_t)lround(cos(angle) * SCALE),
                           (int32_t)lround(sin(angle) * SCALE));
    }
};

static_assert(sizeof(complex_q31) == 8, "complex_q31 must pack to 8 bytes");

#endif  // _COMPLEX_Q31_H_
