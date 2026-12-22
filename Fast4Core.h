//   Fast4Core.h — the Fast4ier FFT, templated on the complex element type (#51).
//
//   This is the Fast4ier radix-2 DIT skeleton (Rearrange + Perform + twiddle
//   fill) extracted verbatim and templated on `Cplx`, so the SAME source drives
//   both the float build (`complex`) and the fixed-point build (`complex_q31`).
//   The ONLY type-specific behaviour is encapsulated in the element type:
//     Cplx::operator*        complex multiply (fixed-point shifts internally)
//     Cplx::operator+ / -     butterfly add / sub
//     Cplx::scaled()          per-stage descale  (float: identity; Q31: >>1)
//     Cplx::conjugate()       inverse twiddle
//     Cplx::unit(angle)       twiddle factory     (float: {cos,sin}; Q31: Q1.31)
//   so the butterfly below is line-for-line Fast4ier with `.scaled()` appended.
//
//   Storage of the twiddle table is left to the caller (Fast4 keeps its
//   static/malloc policy; Fast4Q31 uses a fixed .bss array) — only the math is
//   shared here.

#ifndef Fast4Core_h
#define Fast4Core_h

#include <math.h>
#include <stdint.h>

//   Bit-reversed index — hardware RBIT (ARM) or software fallback. Type-agnostic.
static inline unsigned int fast4_bitrev(unsigned int i, unsigned int bits)
{
#ifdef BUILD_NATIVE
    unsigned int j = 0;
    for (unsigned int b = 0; b < bits; ++b) { j = (j << 1) | (i & 1); i >>= 1; }
    return j;
#else
    return __builtin_arm_rbit(i) >> (32 - bits);
#endif
}

//   Precompute forward twiddle factors into `tw` (>= max_n/2 entries, AcquaTag
//   #301). Only the last stage is stored: tw[k] = exp(-i*pi*k/(max_n/2)). Every
//   earlier stage Step needs exp(-i*pi*g/Step) = tw[g * (max_n/2)/Step], so one
//   table serves all stages (half the memory of the old per-stage layout of
//   max_n-1 entries). The inverse conjugates at use time.
template <class Cplx>
inline void fast4_fill_twiddle(Cplx* tw, unsigned int max_n)
{
    const double pi = 3.14159265358979323846;
    const unsigned int count = max_n / 2;
    const double delta = -pi / (double)count;      // forward direction
    for (unsigned int k = 0; k < count; ++k)
        tw[k] = Cplx::unit(delta * (double)k);
}

//   In-place rearrange using bit-reversal.
template <class Cplx>
inline void fast4_rearrange(Cplx* const Data, const unsigned int N)
{
    const unsigned int bits = __builtin_ctz(N);
    for (unsigned int i = 0; i < N; ++i) {
        unsigned int j = fast4_bitrev(i, bits);
        if (j > i) {
            const Cplx Temp(Data[j]);
            Data[j] = Data[i];
            Data[i] = Temp;
        }
    }
}

//   Radix-2 DIT butterflies using the precomputed twiddle table `tw`, filled by
//   fast4_fill_twiddle for `tw_max_n` (any N <= tw_max_n works with it).
//   Identical to Fast4ier::Perform's precomputed branch, with `.scaled()`
//   on the butterfly outputs (the per-stage descale: no-op for float, >>1 for
//   fixed point to keep the block magnitude bounded).
template <class Cplx>
inline void fast4_perform(Cplx* const Data, const unsigned int N,
                          const Cplx* const tw, const unsigned int tw_max_n,
                          const bool Inverse)
{
    for (unsigned int Step = 1; Step < N; Step <<= 1) {
        const unsigned int Jump = Step << 1;
        const unsigned int tw_stride = (tw_max_n / 2) / Step;
        for (unsigned int Group = 0; Group < Step; ++Group) {
            Cplx Factor = tw[Group * tw_stride];
            if (Inverse)
                Factor = Factor.conjugate();
            for (unsigned int Pair = Group; Pair < N; Pair += Jump) {
                const unsigned int Match = Pair + Step;
                const Cplx Product(Factor * Data[Match]);
                Data[Match] = (Data[Pair] - Product).scaled();
                Data[Pair]  = (Data[Pair] + Product).scaled();
            }
        }
    }
}

#endif  // Fast4Core_h
