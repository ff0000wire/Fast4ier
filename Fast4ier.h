//   fft.h - declaration of class
//   of fast Fourier transform - FFT
//
//   The code is property of LIBROW
//   You can use it on your own
//   When utilizing credit LIBROW site

//   http://www.librow.com/articles/article-10

//   Reworked from original from LIBROW (info above) to Arduino Lib in c++
//   Optimized with precomputed twiddle factors
//   Bit-reversal uses hardware RBIT instruction (ARM) or software fallback

#ifndef Fast4ier_h
#define Fast4ier_h
#include "Arduino.h"
//   Include complex numbers header
#include <complex.h>
//   Include math library
#include "math.h"
#include <stdint.h>
class Fast4
{
public:
	//   Precompute twiddle factors and bit-reversal table for sizes up to max_n.
	//   Must be called once before any FFT/IFFT calls.
	//   max_n must be a power of 2, max 65536.
	static void init(unsigned int max_n);

	//   FORWARD FOURIER TRANSFORM
	//     Input  - input data
	//     Output - transform result
	//     N      - length of both input data and result
	static bool FFT(const complex *const Input, complex *const Output, const unsigned int N);

	//   FORWARD FOURIER TRANSFORM, INPLACE VERSION
	//     Data - both input data and output
	//     N    - length of input data
	static bool FFT(complex *const Data, const unsigned int N);

	//   INVERSE FOURIER TRANSFORM
	//     Input  - input data
	//     Output - transform result
	//     N      - length of both input data and result
	//     Scale  - if to scale result
	static bool IFFT(const complex *const Input, complex *const Output, const unsigned int N, const bool Scale = true);

	//   INVERSE FOURIER TRANSFORM, INPLACE VERSION
	//     Data  - both input data and output
	//     N     - length of both input data and result
	//     Scale - if to scale result
	static bool IFFT(complex *const Data, const unsigned int N, const bool Scale = true);

	//   FORWARD FFT using RBIT hardware instruction for bit-reversal (no LUT needed)
	//     Data - both input data and output
	//     N    - length of input data
	static bool FFT_rbit(complex *const Data, const unsigned int N);

	//   INVERSE FFT using RBIT hardware instruction for bit-reversal (no LUT needed)
	//     Data  - both input data and output
	//     N     - length of both input data and result
	//     Scale - if to scale result
	static bool IFFT_rbit(complex *const Data, const unsigned int N, const bool Scale = true);

	//   The shared forward twiddle table for length N, a power of two (#301):
	//   table[k * stride] = exp(-2*pi*i*k/N) for k < N/2. nullptr if init() has not
	//   run or was smaller than N. Valid until the next init().
	static const complex *twiddle_table(unsigned int N, unsigned int &stride);

	//   #113: point the twiddle lookups at the flash-resident (.rodata) table
	//   instead of the 32 KB .bss one, or back again. .bss is FreeRTOS heap on
	//   this port, so the flash table would free 32 KB of heap outright — the
	//   open question is what it costs in TIME once XIP contention with the
	//   correlator's ~1 MB of precompiled PRBS tables is accounted for.
	//   AT+XCORRBENCH measures exactly that; this is the switch it flips.
	//
	//   Returns false if no flash table is compiled in, or if it was built for
	//   a different max_n than the current init() (a silent size mismatch would
	//   read past the table and corrupt correlation output rather than crash).
	//   Safe to call between transforms; NOT safe to call during one.
	static bool use_flash_twiddle(bool on);
	static bool flash_twiddle_available();
	static bool flash_twiddle_active();

	//   Max abs difference between the flash table and the runtime-computed
	//   one, over all max_n/2 entries. 0 means bit-identical. A benchmark that
	//   did not check this could time a table that is quietly wrong.
	static float flash_twiddle_max_error();

private:
	//   Rearrange function and its inplace version
	static void Rearrange(const complex *const Input, complex *const Output, const unsigned int N);
	static void Rearrange(complex *const Data, const unsigned int N);

	//   FFT implementation
	static void Perform(complex *const Data, const unsigned int N, const bool Inverse = false);

	//   Scaling of inverse FFT result
	static void Scale(complex *const Data, const unsigned int N);

	// Precomputed twiddle factors
	// Only forward twiddles stored; inverse = conjugate (negate im) at use time
	static complex *_twiddle;       // Forward twiddle factors, max_n/2 entries (#301)
	static unsigned int _max_n;     // Maximum FFT size tables are computed for
	static bool _initialized;
};

#endif
