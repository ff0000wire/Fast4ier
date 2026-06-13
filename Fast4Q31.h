//   Fast4Q31.h — fixed-point (Q31) instantiation of the Fast4ier FFT (#51).
//
//   Same radix-2 DIT skeleton as Fast4 (shared via Fast4Core.h), but on
//   complex_q31: a RAM-resident (.bss) twiddle table — float speed by design,
//   and the SAME twiddle RAM as the float build (8 bytes/entry). Replaces CMSIS
//   arm_rfft_q31, whose flash-resident tables/code thrash the RP2350 XIP cache
//   (~13 ms vs ~4 ms). In-place; the inverse needs no separate output buffer.

#ifndef Fast4Q31_h
#define Fast4Q31_h

#include <stdint.h>
#include "complex_q31.h"

class Fast4Q31
{
public:
    //   Build the RAM twiddle for FFTs up to max_n (power of two, <= the
    //   compile-time cap). Idempotent for the same max_n.
    static bool init(unsigned int max_n);

    //   In-place radix-2 DIT FFT of N complex_q31 points (N power of two,
    //   <= max_n). inverse=false forward, true inverse. Scaled 1/2 per stage
    //   (=> 1/N overall). Returns false on bad args / uninitialised.
    static bool fft(complex_q31* data, unsigned int N, bool inverse);

private:
    static unsigned int _max_n;
    static bool _initialized;
};

#endif  // Fast4Q31_h
