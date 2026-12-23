//   fft.cpp - impelementation of class
//   of fast Fourier transform - FFT
//
//   The code is property of LIBROW
//   You can use it on your own
//   When utilizing credit LIBROW site

//   http://www.librow.com/articles/article-10

//   Reworked from original from LIBROW (info above) to Arduino Lib in c++
//   Optimized with precomputed twiddle factors
//   Bit-reversal uses hardware RBIT instruction (ARM) or software fallback

//   Include declaration file
#include <Fast4ier.h>
#include "Fast4Core.h"   // templated FFT skeleton shared with the Q31 build (#51)
#include <cstdlib>
#include <stdexcept>

// Static member definitions
complex *Fast4::_twiddle = nullptr;
unsigned int Fast4::_max_n = 0;
bool Fast4::_initialized = false;

// Compile-time static twiddle table. When FAST4_STATIC_MAX_N is defined
// (typically to MAX_FFT_BUFFER_LEN for the embedded build), Fast4::init()
// uses this .bss array instead of malloc — keeps ~32 KB out of the
// libc/FreeRTOS heap pool where it would otherwise cause heap pressure
// and fragmentation that audio-pipeline allocations are sensitive to.
//
// For builds without FAST4_STATIC_MAX_N (e.g. native USBL with max_n=
// 131072 = 512 KB twiddle table), or for any init(max_n) larger than the
// static cap, we fall back to malloc.
#ifdef FAST4_STATIC_MAX_N
static_assert(FAST4_STATIC_MAX_N >= 2, "FAST4_STATIC_MAX_N must be >= 2");
static complex _static_twiddle[FAST4_STATIC_MAX_N / 2];
#endif

// #113: optional flash-resident (.rodata) twiddle table. Same values, same
// layout, zero RAM. Gated on WANT_FLASH_TWIDDLE so builds that do not want to
// spend the 32 KB of flash (or do not have the generated header) are unchanged.
#ifdef WANT_FLASH_TWIDDLE
#include "twiddle_flash_generated.h"
static const complex *const _flash_twiddle = FAST4_FLASH_TWIDDLE;
static bool _using_flash_twiddle = false;
#endif

//   Precompute twiddle factors.
//
//   ONE table, the angles of the last stage: exp(-i*pi*k/(max_n/2)), k < max_n/2.
//   The stage with half-length Step needs exp(-i*pi*g/Step), which is entry
//   g * (max_n/2)/Step of the same table, bit for bit. Until #301 every stage had
//   its own copy: 8191 entries, half of them duplicates.
//
//   Memory usage for max_n=8192:
//     twiddle: (8192/2) * 8 bytes = 32KB
//
//   Only forward twiddles are stored. For IFFT, the conjugate
//   (negate imaginary part) is applied at use time — a single
//   sign flip per factor, much cheaper than computing sin/cos.
void Fast4::init(unsigned int max_n)
{
	if (_initialized) {
		if (_max_n == max_n) return;
		// Only free() a pointer that actually came from malloc. _static_twiddle
		// is .bss and the #113 flash table is .rodata — free()ing either would
		// corrupt the heap (or fault on a flash address).
		bool owned = true;
#ifdef FAST4_STATIC_MAX_N
		if (_twiddle == _static_twiddle) owned = false;
#endif
#ifdef WANT_FLASH_TWIDDLE
		if (_twiddle == _flash_twiddle) owned = false;
		_using_flash_twiddle = false;   // re-init always lands on the RAM table
#endif
		if (owned) free(_twiddle);
		_twiddle = nullptr;
	}

	_max_n = max_n;

	// max_n == 0 means deinit: free tables and use fallback paths
	if (max_n == 0) {
		_initialized = false;
		return;
	}

	const unsigned int twiddle_count = max_n / 2;
#ifdef FAST4_STATIC_MAX_N
	// When the static cap is in force, silently falling back to malloc
	// for an oversized init would re-introduce the exact heap-pressure
	// problem the static table is meant to prevent — and the symptom
	// would be a downstream audio-pipeline glitch impossible to trace
	// back to a wrong FAST4_STATIC_MAX_N. Fail loudly instead.
	if (max_n > FAST4_STATIC_MAX_N) {
		throw std::runtime_error(
			"Fast4::init: max_n exceeds compile-time FAST4_STATIC_MAX_N — "
			"raise the build flag to match");
	}
	_twiddle = _static_twiddle;
#else
	_twiddle = (complex *)malloc(twiddle_count * sizeof(complex));
#endif

	// One table of max_n/2 entries for all stages (#301), filled by the shared
	// core (#51) in double and rounded once (AcquaTag #321): the float FFT error
	// against an exact DFT is 1.3e-7 at N = 8192 instead of 3.0e-7 with a float fill.
	fast4_fill_twiddle<complex>(_twiddle, max_n);

	_initialized = true;
}


const complex *Fast4::twiddle_table(unsigned int N, unsigned int &stride)
{
	if (!_initialized || N == 0 || N > _max_n) return nullptr;
	stride = _max_n / N;
	return _twiddle;
}

//   #113: flash-resident twiddle table -------------------------------------
//
//   The table is read-only during a transform (Perform() only ever loads from
//   _twiddle), so pointing the same pointer at .rodata is safe; the const_cast
//   is about the declared type, not about mutating flash.

bool Fast4::flash_twiddle_available()
{
#ifdef WANT_FLASH_TWIDDLE
	return true;
#else
	return false;
#endif
}

bool Fast4::flash_twiddle_active()
{
#ifdef WANT_FLASH_TWIDDLE
	return _using_flash_twiddle;
#else
	return false;
#endif
}

bool Fast4::use_flash_twiddle(bool on)
{
#ifdef WANT_FLASH_TWIDDLE
	if (!_initialized) return false;
	// A table generated for a different max_n has a different angle step, not just
	// a different length -- using it would read the wrong angles and quietly
	// corrupt every correlation instead of failing.
	if (_max_n != FAST4_FLASH_TWIDDLE_MAX_N) return false;
	if (on) {
		_twiddle = const_cast<complex *>(_flash_twiddle);
	} else {
#ifdef FAST4_STATIC_MAX_N
		_twiddle = _static_twiddle;
#else
		return false;   // nothing to go back to
#endif
	}
	_using_flash_twiddle = on;
	return true;
#else
	(void)on;
	return false;
#endif
}

float Fast4::flash_twiddle_max_error()
{
#if defined(WANT_FLASH_TWIDDLE) && defined(FAST4_STATIC_MAX_N)
	if (!_initialized || _max_n != FAST4_FLASH_TWIDDLE_MAX_N) return -1.0f;
	float worst = 0.0f;
	for (unsigned int i = 0; i < _max_n / 2; ++i) {
		const float dr = (float)(_flash_twiddle[i].re() - _static_twiddle[i].re());
		const float di = (float)(_flash_twiddle[i].im() - _static_twiddle[i].im());
		const float ar = dr < 0 ? -dr : dr;
		const float ai = di < 0 ? -di : di;
		if (ar > worst) worst = ar;
		if (ai > worst) worst = ai;
	}
	return worst;
#else
	return -1.0f;
#endif
}


//   FORWARD FOURIER TRANSFORM
//     Input  - input data
//     Output - transform result
//     N      - length of both input data and result
bool Fast4::FFT(const complex *const Input, complex *const Output, const unsigned int N)
{
	//   Check input parameters
	if (!Input || !Output || N < 1 || N & (N - 1))
		return false;
	//   Initialize data
	Rearrange(Input, Output, N);
	//   Call FFT implementation
	Perform(Output, N);
	//   Succeeded
	return true;
}

//   FORWARD FOURIER TRANSFORM, INPLACE VERSION
//     Data - both input data and output
//     N    - length of input data
bool Fast4::FFT(complex *const Data, const unsigned int N)
{
	//   Check input parameters
	if (!Data || N < 1 || N & (N - 1))
		return false;
	//   Rearrange
	Rearrange(Data, N);
	//   Call FFT implementation
	Perform(Data, N);
	//   Succeeded
	return true;
}

//   INVERSE FOURIER TRANSFORM
//     Input  - input data
//     Output - transform result
//     N      - length of both input data and result
//     Scale  - if to scale result
bool Fast4::IFFT(const complex *const Input, complex *const Output, const unsigned int N, const bool Scale /* = true */)
{
	//   Check input parameters
	if (!Input || !Output || N < 1 || N & (N - 1))
		return false;
	//   Initialize data
	Rearrange(Input, Output, N);
	//   Call FFT implementation
	Perform(Output, N, true);
	//   Scale if necessary
	if (Scale)
		Fast4::Scale(Output, N);
	//   Succeeded
	return true;
}

//   INVERSE FOURIER TRANSFORM, INPLACE VERSION
//     Data  - both input data and output
//     N     - length of both input data and result
//     Scale - if to scale result
bool Fast4::IFFT(complex *const Data, const unsigned int N, const bool Scale /* = true */)
{
	//   Check input parameters
	if (!Data || N < 1 || N & (N - 1))
		return false;
	//   Rearrange
	Rearrange(Data, N);
	//   Call FFT implementation
	Perform(Data, N, true);
	//   Scale if necessary
	if (Scale)
		Fast4::Scale(Data, N);
	//   Succeeded
	return true;
}

//   Compute bit-reversed index using hardware RBIT or software fallback
static inline unsigned int bitrev(unsigned int i, unsigned int bits)
{
#ifdef BUILD_NATIVE
	// Software bit-reversal for x86/host builds
	unsigned int j = 0;
	for (unsigned int b = 0; b < bits; b++)
	{
		j = (j << 1) | (i & 1);
		i >>= 1;
	}
	return j;
#else
	return __builtin_arm_rbit(i) >> (32 - bits);
#endif
}

//   Out-of-place rearrange using bit-reversal
void Fast4::Rearrange(const complex *const Input, complex *const Output, const unsigned int N)
{
	const unsigned int bits = __builtin_ctz(N);
	for (unsigned int i = 0; i < N; ++i)
		Output[bitrev(i, bits)] = Input[i];
}

//   Inplace rearrange using bit-reversal (own loop, see Perform)
void Fast4::Rearrange(complex *const Data, const unsigned int N)
{
	const unsigned int bits = __builtin_ctz(N);
	for (unsigned int i = 0; i < N; ++i)
	{
		unsigned int j = bitrev(i, bits);
		if (j > i)
		{
			const complex Temp(Data[j]);
			Data[j] = Data[i];
			Data[i] = Temp;
		}
	}
}

//   FFT implementation using precomputed twiddle factors
void Fast4::Perform(complex *const Data, const unsigned int N, const bool Inverse /* = false */)
{
	if (_initialized && N <= _max_n)
	{
		// Own loop, not fast4_perform<complex> of the shared core (#51): this is the
		// loop tested on the AcquaTag boards. Measured on board 350 (AcquaTag #321,
		// AT+XCORRBENCH, 2 x A/B): this loop 1640 us (complex IFFT 2048), the core
		// loop 1656 and 1676 us in two builds that differ only in init(). Changes of
		// about 1 % between builds follow where the code lands in flash, not the loop.
		// Use precomputed twiddle factors.
		// One table for all stages, read with the stride (_max_n/2)/Step (see init()).
		// The twiddle values only depend on Step and Group index, not on N,
		// so the same table works for all FFT sizes <= _max_n.
		// For IFFT: conjugate the twiddle factor (negate imaginary part).

		//   Iteration through dyads, quadruples, octads and so on...
		for (unsigned int Step = 1; Step < N; Step <<= 1)
		{
			//   Jump to the next entry of the same transform factor
			const unsigned int Jump = Step << 1;
			const unsigned int tw_stride = (_max_n / 2) / Step;

			//   Iteration through groups of different transform factor
			for (unsigned int Group = 0; Group < Step; ++Group)
			{
				complex Factor = _twiddle[Group * tw_stride];
				if (Inverse)
				{
					// conjugate: negate imaginary part
					Factor = Factor.conjugate();
				}

				//   Iteration within group
				for (unsigned int Pair = Group; Pair < N; Pair += Jump)
				{
					//   Match position
					const unsigned int Match = Pair + Step;
					//   Second term of two-point transform
					const complex Product(Factor * Data[Match]);
					//   Transform for fi + pi
					Data[Match] = Data[Pair] - Product;
					//   Transform for fi
					Data[Pair] += Product;
				}
			}
		}
	}
	else
	{
		// Fallback: original algorithm with trigonometric recurrence
		const FLT pi = Inverse ? 3.14159265358979323846 : -3.14159265358979323846;
		//   Iteration through dyads, quadruples, octads and so on...
		for (unsigned int Step = 1; Step < N; Step <<= 1)
		{
			//   Jump to the next entry of the same transform factor
			const unsigned int Jump = Step << 1;
			//   Angle increment
			const FLT delta = pi / FLT(Step);
			//   Auxiliary sin(delta / 2)
			const FLT Sine = sin(delta * .5);
			//   Multiplier for trigonometric recurrence
			const complex Multiplier(-2. * Sine * Sine, sin(delta));
			//   Start value for transform factor, fi = 0
			complex Factor(1.);
			//   Iteration through groups of different transform factor
			for (unsigned int Group = 0; Group < Step; ++Group)
			{
				//   Iteration within group
				for (unsigned int Pair = Group; Pair < N; Pair += Jump)
				{
					//   Match position
					const unsigned int Match = Pair + Step;
					//   Second term of two-point transform
					const complex Product(Factor * Data[Match]);
					//   Transform for fi + pi
					Data[Match] = Data[Pair] - Product;
					//   Transform for fi
					Data[Pair] += Product;
				}
				//   Successive transform factor via trigonometric recurrence
				Factor = Multiplier * Factor + Factor;
			}
		}
	}
}

//   FORWARD FFT using RBIT for bit-reversal (kept for API compatibility)
bool Fast4::FFT_rbit(complex *const Data, const unsigned int N)
{
	return FFT(Data, N);
}

//   INVERSE FFT using RBIT for bit-reversal (kept for API compatibility)
bool Fast4::IFFT_rbit(complex *const Data, const unsigned int N, const bool Scale /* = true */)
{
	return IFFT(Data, N, Scale);
}

//   Scaling of inverse FFT result
void Fast4::Scale(complex *const Data, const unsigned int N)
{
	const FLT Factor = 1. / FLT(N);
	//   Scale all data entries
	for (unsigned int Position = 0; Position < N; ++Position)
		Data[Position] *= Factor;
}
