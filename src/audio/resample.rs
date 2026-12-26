//! Band-limited sample-rate conversion: a polyphase windowed-sinc filter with a
//! Kaiser window, for any rational ratio of integer rates.
//!
//! The filter keeps 64 zero crossings on each side of the cut-off, places the
//! cut-off at 94.5 % of the lower Nyquist frequency and uses a Kaiser window
//! with β = 8.6, so aliases and images are attenuated by about 85 dB and the
//! passband is flat to about 90 % of the lower Nyquist frequency. Large
//! reductions run in stages of at most 8:1, which bounds the filter length.

/// Zero crossings of the sinc kept on each side of the centre tap.
const ZEROS: f64 = 64.0;
/// Cut-off as a fraction of the lower of the two Nyquist frequencies.
const ROLLOFF: f64 = 0.945;
/// Kaiser window shape: stopband attenuation of about 86 dB.
const BETA: f64 = 8.6;
/// Ratios with more output phases than this interpolate between precomputed phases.
const MAX_PHASES: usize = 1024;
/// Largest rate reduction done in one stage; larger ones are chained.
const MAX_STAGE_RATIO: u64 = 8;

/// Number of output samples for `len` input samples: `ceil(len * to / from)`.
pub(crate) fn output_len(len: usize, from: u32, to: u32) -> usize {
    let numerator = len as u128 * u128::from(to);
    numerator.div_ceil(u128::from(from)) as usize
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Zeroth-order modified Bessel function of the first kind.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * 1e-17 {
        term *= quarter / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// One row of taps for an output instant `fraction` of an input sample after
/// the centre: tap `k` multiplies input sample `base + k - half + 1`.
/// Normalized to unit gain at DC.
fn taps(cutoff: f64, half: usize, fraction: f64, row: &mut [f32]) {
    let norm = bessel_i0(BETA);
    let mut sum = 0.0;
    for (k, out) in row.iter_mut().enumerate() {
        let distance = k as f64 - half as f64 + 1.0 - fraction;
        let x = distance / half as f64;
        let tap = if x.abs() >= 1.0 {
            0.0
        } else {
            let window = bessel_i0(BETA * (1.0 - x * x).sqrt()) / norm;
            let arg = std::f64::consts::PI * cutoff * distance;
            let sinc = if arg.abs() < 1e-12 { 1.0 } else { arg.sin() / arg };
            cutoff * sinc * window
        };
        sum += tap;
        // f32 keeps 24 bits: rounding before normalizing costs nothing audible (< -140 dB).
        *out = tap as f32;
    }
    let scale = (1.0 / sum) as f32;
    for out in row.iter_mut() {
        *out *= scale;
    }
}

/// Polyphase filter bank for one conversion.
struct Bank {
    /// Taps on each side of the centre, in input samples.
    half: usize,
    /// Row `p` holds `2 * half` taps for fractional delay `p / phases`.
    rows: Vec<f32>,
}

impl Bank {
    fn new(cutoff: f64, half: usize, phases: usize, interpolate: bool) -> Self {
        let width = 2 * half;
        // Only interpolation reads the upper endpoint of the last interval.
        let mut rows = vec![0f32; (phases + usize::from(interpolate)) * width];
        for (p, row) in rows.chunks_exact_mut(width).enumerate() {
            taps(cutoff, half, p as f64 / phases as f64, row);
        }
        Self { half, rows }
    }

    fn row(&self, p: usize) -> &[f32] {
        let width = 2 * self.half;
        &self.rows[p * width..(p + 1) * width]
    }
}

/// Independent lanes give LLVM a vectorizable inner loop on NEON and x86.
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (a_chunks, a_tail) = a.as_chunks::<8>();
    let (b_chunks, b_tail) = b.as_chunks::<8>();
    let mut lanes = [0f32; 8];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}

/// Convert `input` from `from` Hz to `to` Hz. Output sample `j` lies at input
/// time `j * from / to`; the signal is taken as zero outside the clip.
///
/// Reductions by more than [`MAX_STAGE_RATIO`] run as a chain of stages of at
/// most that ratio, so the filter never exceeds about a thousand taps and the
/// filter bank about 4 MB, whatever the rates. Short clips compute their taps
/// directly instead of building a bank.
pub(crate) fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return input.to_vec();
    }
    if from == 0 || to == 0 || input.is_empty() {
        return Vec::new();
    }
    let count = output_len(input.len(), from, to);
    let mut stage = std::borrow::Cow::Borrowed(input);
    let mut rate = from;
    while u64::from(rate) > u64::from(to) * MAX_STAGE_RATIO {
        // Stays above `to`, since `rate > to * MAX_STAGE_RATIO`.
        let next = rate.div_ceil(MAX_STAGE_RATIO as u32);
        let len = output_len(input.len(), from, next);
        stage = std::borrow::Cow::Owned(convert(&stage, rate, next, len));
        rate = next;
    }
    convert(&stage, rate, to, count)
}

/// One stage: `count` output samples, where `from / to <= MAX_STAGE_RATIO`.
fn convert(input: &[f32], from: u32, to: u32, count: usize) -> Vec<f32> {
    let g = gcd(u64::from(from), u64::from(to));
    let (up, down) = (u64::from(to) / g, u64::from(from) / g);
    let cutoff = ROLLOFF * (up as f64 / down as f64).min(1.0);
    let half = (ZEROS / cutoff).ceil() as usize;
    let width = 2 * half;
    let exact = up <= MAX_PHASES as u64;
    let phases = if exact { up as usize } else { MAX_PHASES };
    // A bank only pays off when there are more outputs than rows to build.
    let bank = (count > phases).then(|| Bank::new(cutoff, half, phases, !exact));
    let mut scratch = vec![0f32; if bank.is_some() { 0 } else { width }];

    // Only windows crossing a boundary need padding. Keep the first and last
    // filter widths together, omitting the middle of long clips.
    let kept = input.len().min(2 * width);
    let skipped = input.len() - kept;
    let mut edges = vec![0f32; kept + width];
    let split = width.min(kept);
    edges[half..half + split].copy_from_slice(&input[..split]);
    edges[half + split..half + kept].copy_from_slice(&input[split + skipped..]);
    let mut output = Vec::with_capacity(count);
    for j in 0..count as u128 {
        let position = j * u128::from(down);
        let base = (position / u128::from(up)) as usize;
        let phase = (position % u128::from(up)) as u64;
        // The padded window starts at base + 1, shifted for the omitted middle.
        let start = base + 1;
        let window = if start < half {
            &edges[start..start + width]
        } else if start + half > input.len() {
            &edges[start - skipped..start - skipped + width]
        } else {
            &input[start - half..start + half]
        };
        let value = match &bank {
            None => {
                taps(cutoff, half, phase as f64 / up as f64, &mut scratch);
                dot(&scratch, window)
            }
            Some(bank) if exact => dot(bank.row(phase as usize), window),
            Some(bank) => {
                let scaled = phase as f64 * MAX_PHASES as f64 / up as f64;
                let p = scaled.floor() as usize;
                let weight = (scaled - p as f64) as f32;
                let low = dot(bank.row(p), window);
                let high = dot(bank.row(p + 1), window);
                low + (high - low) * weight
            }
        };
        output.push(value);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, rate: u32, len: usize, phase: f64) -> Vec<f32> {
        (0..len)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / f64::from(rate) + phase).sin() as f32)
            .collect()
    }

    /// Signal-to-noise ratio in dB of `actual` against `expected`, ignoring
    /// `skip` samples at either end where the zero padding is felt.
    fn snr(actual: &[f32], expected: &[f32], skip: usize) -> f64 {
        assert_eq!(actual.len(), expected.len());
        let range = skip..actual.len() - skip;
        let (mut signal, mut noise) = (0.0, 0.0);
        for i in range {
            signal += f64::from(expected[i]).powi(2);
            noise += f64::from(actual[i] - expected[i]).powi(2);
        }
        10.0 * (signal / noise.max(1e-30)).log10()
    }

    #[test]
    fn lengths_follow_the_ceiling_rule() {
        assert_eq!(output_len(3, 2, 3), 5);
        assert_eq!(output_len(16_000, 16_000, 24_000), 24_000);
        assert_eq!(output_len(44_101, 44_100, 16_000), 16_001);
        assert_eq!(output_len(0, 8_000, 48_000), 0);
        for (from, to) in [(16_000, 24_000), (48_000, 16_000), (44_100, 16_000), (22_050, 24_000), (24_000, 44_100)] {
            for len in [1, 2, 99, 1000] {
                assert_eq!(resample(&vec![0.1; len], from, to).len(), output_len(len, from, to));
            }
        }
        assert_eq!(resample(&[], 16_000, 24_000), Vec::<f32>::new());
        assert_eq!(resample(&[0.5, -0.5], 16_000, 16_000), vec![0.5, -0.5]);
        assert!(resample(&[0.5], 0, 16_000).is_empty());
        for (from, to) in [(768_000, 16_000), (u32::MAX, 16_000), (1_000_000_000, 7), (192_000, 8_000)] {
            for len in [1, 10, 5_000] {
                assert_eq!(resample(&vec![0.1; len], from, to).len(), output_len(len, from, to), "{from} -> {to}");
            }
        }
    }

    #[test]
    fn edge_windows_match_explicit_silence() {
        // Whole rate periods keep the padded and unpadded clips phase-aligned.
        for (from, to) in [(3, 1), (2, 3)] {
            let pad = from as usize * 512;
            let offset = to as usize * 512;
            let half = (ZEROS / (ROLLOFF * (to as f64 / from as f64).min(1.0))).ceil() as usize;
            for len in [1, half, 4 * half - 1, 4 * half, 4 * half + 1, 4096] {
                let input = sine(0.1, from, len, 0.7);
                let mut padded = vec![0.; len + 2 * pad];
                padded[pad..pad + len].copy_from_slice(&input);
                let expected = resample(&padded, from, to);
                let actual = resample(&input, from, to);
                assert_eq!(actual, &expected[offset..offset + actual.len()], "{from} -> {to}, len {len}");
            }
        }
    }

    #[test]
    fn extreme_rates_stay_cheap() {
        // A billion-to-one reduction used to need a filter of billions of taps.
        let started = std::time::Instant::now();
        let output = resample(&[0.25; 10], u32::MAX, 16_000);
        assert_eq!(output.len(), 1);
        let output = resample(&vec![0.25; 100_000], 1_000_000_000, 16_000);
        assert_eq!(output.len(), 2);
        assert!(started.elapsed().as_secs_f64() < 5.0, "took {:?}", started.elapsed());
    }

    #[test]
    fn staged_reductions_keep_quality() {
        for (from, to, freq) in [(768_000, 16_000, 3_000.0), (192_000, 8_000, 1_000.0), (384_000, 44_100, 9_000.0)] {
            let input = sine(freq, from, from as usize / 4, 0.7);
            let output = resample(&input, from, to);
            let expected = sine(freq, to, output.len(), 0.7);
            let ratio = snr(&output, &expected, to as usize / 50);
            assert!(ratio > 70.0, "{from} -> {to} at {freq} Hz: SNR {ratio:.1} dB");
        }
        // 20 kHz at 768 kHz must not alias into the 8 kHz band of the 16 kHz result.
        let input = sine(20_000.0, 768_000, 192_000, 0.0);
        let output = resample(&input, 768_000, 16_000);
        let middle = &output[400..output.len() - 400];
        let rms = (middle.iter().map(|v| v * v).sum::<f32>() / middle.len() as f32).sqrt();
        assert!(20.0 * rms.log10() < -70.0, "alias at {:.1} dB", 20.0 * rms.log10());
    }

    #[test]
    fn direct_taps_match_the_bank() {
        let input = sine(3_000.0, 44_100, 4_000, 0.2);
        let direct = convert(&input, 44_100, 16_000, 100);
        let banked = convert(&input, 44_100, 16_000, 1_000);
        for (a, b) in direct.iter().zip(&banked) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn sines_survive_common_conversions() {
        let cases = [
            (16_000, 24_000, 1_000.0),
            (24_000, 16_000, 1_000.0),
            (48_000, 16_000, 3_000.0),
            (44_100, 16_000, 5_000.0),
            (22_050, 24_000, 7_000.0),
            (16_000, 44_100, 6_500.0),
            (8_000, 48_000, 3_000.0),
        ];
        for (from, to, freq) in cases {
            let input = sine(freq, from, from as usize / 2, 0.3);
            let output = resample(&input, from, to);
            let expected = sine(freq, to, output.len(), 0.3);
            let ratio = snr(&output, &expected, to as usize / 50);
            assert!(ratio > 70.0, "{from} -> {to} at {freq} Hz: SNR {ratio:.1} dB");
        }
    }

    #[test]
    fn irregular_ratios_interpolate_phases() {
        // 44_101 / 16_000 needs 16_000 phases, more than the bank keeps.
        let input = sine(2_000.0, 44_101, 22_050, 0.0);
        let output = resample(&input, 44_101, 16_000);
        let expected = sine(2_000.0, 16_000, output.len(), 0.0);
        let ratio = snr(&output, &expected, 400);
        assert!(ratio > 70.0, "SNR {ratio:.1} dB");
    }

    #[test]
    fn frequencies_above_the_new_nyquist_are_removed() {
        // 7 kHz cannot be represented at 8 kHz and must not alias to 1 kHz.
        let input = sine(7_000.0, 48_000, 24_000, 0.0);
        let output = resample(&input, 48_000, 8_000);
        let middle = &output[400..output.len() - 400];
        let rms = (middle.iter().map(|v| v * v).sum::<f32>() / middle.len() as f32).sqrt();
        assert!(20.0 * rms.log10() < -70.0, "alias at {:.1} dB", 20.0 * rms.log10());
    }

    #[test]
    fn dc_is_preserved() {
        let output = resample(&vec![0.25; 4_000], 16_000, 24_000);
        for value in &output[200..output.len() - 200] {
            assert!((value - 0.25).abs() < 1e-5);
        }
    }

    #[test]
    fn round_trip_is_transparent_in_band() {
        let input = sine(440.0, 16_000, 16_000, 1.0);
        let back = resample(&resample(&input, 16_000, 48_000), 48_000, 16_000);
        assert!(snr(&back, &input, 400) > 70.0);
    }
}
