//! Constant tables of the frontend and the encoder, computed from the configuration: the STFT
//! window, the Slaney mel filterbank, polyphase resampling filters and the rotary table.
//!
//! The mel filterbank and the rotary table are built with the same MLX operations that produced
//! the tables the original engine shipped, so that the quantized Nano keeps its exact numerics.

use mlx_rs::fast::rope;
use mlx_rs::ops::{concatenate, maximum, minimum, ones, select, zeros};
use mlx_rs::{Array, Dtype};

use crate::error::Result;
use crate::runtime::mlx::span;

/// Sample rates reported as supported. Any rate whose ratio to the model rate reduces to at most
/// [`MAX_PHASES`] phases works.
pub(crate) const COMMON_RATES: [u32; 13] =
    [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000];
/// Most polyphase branches of a resampler.
const MAX_PHASES: u32 = 640;
/// Lowest and highest input rates.
const RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;

use super::filters::hz_to_slaney;
pub(crate) use super::filters::window;
/// Slaney-normalized Slaney-scale triangular filters, `[n_mels, n_fft / 2 + 1]` float32. This is
/// `mlx_audio.dsp.mel_filters(..., norm="slaney", mel_scale="slaney")` op for op.
pub(crate) fn mel_filters(sample_rate: u32, n_fft: i32, n_mels: i32) -> Result<Array> {
    let options = |count| mlx_rs::ops::LinspaceOptions { count, endpoint: true };
    let n_freqs = n_fft / 2 + 1;
    let frequencies = mlx_rs::ops::linspace::<f32, f32>(0.0, (sample_rate / 2) as f32, options(n_freqs))?;
    let top = hz_to_slaney(f64::from(sample_rate) / 2.0);
    let mels = mlx_rs::ops::linspace::<f64, f32>(0.0, top, options(n_mels + 2))?;
    let f_sp = (200.0f64 / 3.0) as f32;
    let min_log_mel = (1000.0 / (200.0f64 / 3.0)) as f32;
    let log_step = (6.4f64.ln() / 27.0) as f32;
    let linear = &mels * f_sp;
    let logarithmic = ((&mels - min_log_mel) * log_step).exp()? * 1000.0f32;
    let points = select(&mels.ge(Array::from_f32(min_log_mel))?, &logarithmic, &linear)?;
    let count = n_mels + 2;
    let differences = span(&points, 0, 1..)? - span(&points, 0, ..count - 1)?;
    let slopes = points.reshape(&[1, count])? - frequencies.reshape(&[n_freqs, 1])?;
    let down = -span(&slopes, 1, ..count - 2)? / span(&differences, 0, ..count - 2)?;
    let up = span(&slopes, 1, 2..)? / span(&differences, 0, 1..)?;
    let bank = maximum(zeros::<f32>(down.shape())?, minimum(&down, &up)?)?;
    let norm = Array::from_f32(2.0) / (span(&points, 0, 2..)? - span(&points, 0, ..n_mels)?);
    // Contiguous, like the table the original engine loaded from disk.
    Ok((bank * norm.reshape(&[1, n_mels])?).transpose()?.contiguous()?)
}

/// The rotary table `[frames, head_dim]`: cosines of the first half of the frequencies, then
/// sines, from MLX's own `rope` so that kernel and reference agree bit for bit.
pub(crate) fn rotation(frames: i32, head_dim: i32, theta: f32) -> Result<Array> {
    let half = head_dim / 2;
    let basis = concatenate(&[ones::<f32>(&[1, frames, half])?, zeros::<f32>(&[1, frames, half])?], -1)?;
    let table = rope(basis, head_dim, false, theta, 1.0, 0, None)?;
    Ok(table.reshape(&[frames, head_dim])?.as_dtype(Dtype::Float32)?)
}

/// Polyphase filters converting `rate` to the model rate: the Kaiser-windowed sinc of
/// `mlx_audio.resample` (resampy's `kaiser_best`), laid out one phase per row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Polyphase {
    pub up: i32,
    pub down: i32,
    pub width: i32,
    pub radius: i32,
    /// `[up, width]` coefficients, row-major.
    pub table: Vec<f32>,
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The phases `(up, down)` from `rate` to `target`, when supported.
pub(crate) fn ratio(rate: u32, target: u32) -> Option<(u32, u32)> {
    let g = gcd(rate, target);
    let (up, down) = (target / g.max(1), rate / g.max(1));
    (RATES.contains(&rate) && g > 0 && up <= MAX_PHASES && down <= 4 * MAX_PHASES).then_some((up, down))
}

/// Modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, quarter) = (1.0, 1.0, x * x / 4.0);
    for k in 1..500 {
        term *= quarter / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// `scipy.signal.firwin(taps, cutoff, window=("kaiser", beta))`.
fn firwin(taps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = 0.5 * (taps as f64 - 1.0);
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
    let i0_beta = bessel_i0(beta);
    let mut h: Vec<f64> = (0..taps)
        .map(|n| {
            let m = n as f64 - alpha;
            let r = (n as f64 - alpha) / alpha;
            cutoff * sinc(cutoff * m) * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta
        })
        .collect();
    let sum: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= sum);
    h
}

impl Polyphase {
    /// Design the filter from `rate` to `target`, or `None` for unsupported rates.
    pub(crate) fn design(rate: u32, target: u32) -> Option<Self> {
        let (up, down) = ratio(rate, target)?;
        let widest = up.max(down) as usize;
        let taps = firwin(2 * 64 * widest + 1, 0.947_593_716_739_959_6 / widest as f64, 14.769_656_459_379_492);
        let (up, down) = (up as i64, down as i64);
        let center = taps.len() as i64 / 2;
        let radius = (center + up - 1) / up;
        let width = ((2 * radius + 32) / 32) * 32;
        let mut table = Vec::with_capacity((up * width) as usize);
        for phase in 0..up {
            for k in 0..width {
                let position = center + phase - (k - radius) * up;
                let tap = usize::try_from(position).ok().and_then(|p| taps.get(p)).copied().unwrap_or(0.0);
                table.push((up as f64 * tap) as f32);
            }
        }
        Some(Self { up: up as i32, down: down as i32, width: width as i32, radius: radius as i32, table })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;

    /// The `nano.*` float32 and int32 tables of the bundled `filters.safetensors`.
    pub(crate) fn shipped() -> HashMap<String, (Vec<usize>, Vec<f64>)> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/filters.safetensors");
        let Ok(bytes) = std::fs::read(path) else { return HashMap::new() };
        let size = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + size]).unwrap();
        let data = &bytes[8 + size..];
        let mut out = HashMap::new();
        for (name, info) in header.as_object().unwrap() {
            let Some(name) = name.strip_prefix("nano.") else { continue };
            let shape = info["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let [a, b] = [0, 1].map(|i| info["data_offsets"][i].as_u64().unwrap() as usize);
            let raw = data[a..b].as_chunks::<4>().0.iter().copied();
            let values = match info["dtype"].as_str().unwrap() {
                "F32" => raw.map(|c| f64::from(f32::from_le_bytes(c))).collect(),
                "I32" => raw.map(|c| f64::from(i32::from_le_bytes(c))).collect(),
                other => panic!("{other}"),
            };
            out.insert(name.to_string(), (shape, values));
        }
        out
    }

    fn close(name: &str, got: &[f64], want: &[f64], tolerance: f64) {
        assert_eq!(got.len(), want.len(), "{name} size");
        let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(worst <= tolerance, "{name}: max error {worst}");
    }

    fn values(array: &Array) -> Vec<f64> {
        array.as_slice::<f32>().iter().map(|&v| f64::from(v)).collect()
    }

    use super::super::filters::mel_filters_f64;
    /// The tables are built with MLX on the worker's GPU (bit for bit like the shipped ones, see
    /// `tables_are_bit_exact_on_the_gpu`); here the formulas and parameters are checked in float64
    /// on the CPU. The rotary table of the GPU uses fast trigonometry, within 4e-5 of exact.
    #[test]
    fn computed_tables_match_the_shipped_ones() {
        let tables = shipped();
        if tables.is_empty() {
            eprintln!("assets/filters.safetensors is gone; nothing to compare");
            return;
        }
        let window: Vec<f64> = window(400, 512).into_iter().map(f64::from).collect();
        close("window", &window, &tables["window"].1, 0.0);
        let mut rates = 0;
        for (rate, (_, filter)) in tables.iter().filter_map(|(k, v)| Some((k.strip_prefix("filter.")?, v))) {
            let design = Polyphase::design(rate.parse().unwrap(), 16_000).unwrap();
            let expected: Vec<i32> = filter.iter().map(|&v| v as i32).collect();
            assert_eq!([design.up, design.down, design.width, design.radius].to_vec(), expected, "filter.{rate}");
            let table: Vec<f64> = design.table.iter().map(|&v| f64::from(v)).collect();
            let fir = &tables[&format!("fir.{rate}")];
            assert_eq!(fir.0, [design.up as usize, design.width as usize]);
            close(&format!("fir.{rate}"), &table, &fir.1, 0.0);
            rates += 1;
        }
        assert_eq!(rates, 9);
        let bank: Vec<f64> = mel_filters_f64(16_000, 512, 128).into_iter().flatten().collect();
        close("fb", &bank, &tables["fb"].1, 5e-7);
        let rotation: Vec<f64> = (0..512)
            .flat_map(|t| {
                let angles: Vec<f64> =
                    (0..48).map(|i| f64::from(t) / 10_000f64.powf(2.0 * f64::from(i) / 96.0)).collect();
                let cos: Vec<f64> = angles.iter().map(|a| a.cos()).collect();
                cos.into_iter().chain(angles.iter().map(|a| a.sin())).collect::<Vec<_>>()
            })
            .collect();
        close("rotation", &rotation, &tables["encoder.layers.0.self_attn.rotation"].1, 4e-5);
    }

    /// SHA-256 of float32 values as little-endian bytes.
    pub(crate) fn digest(values: &[f32]) -> String {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        values.iter().for_each(|v| hash.update(v.to_le_bytes()));
        hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Digests of the tables the original engine shipped (`tests/fixtures/cohere/retired.json`).
    pub(crate) fn retired() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../tests/fixtures/cohere/retired.json")).unwrap()
    }

    #[test]
    fn window_and_resamplers_are_bit_exact() {
        let retired = retired();
        let tables = &retired["tables"];
        assert_eq!(digest(&window(400, 512)), tables["window"]["sha256"]);
        for rate in [8000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 192000] {
            let design = Polyphase::design(rate, 16_000).unwrap();
            let values = [design.up, design.down, design.width, design.radius];
            assert_eq!(serde_json::json!(values), tables[format!("filter.{rate}")]["values"], "{rate}");
            assert_eq!(digest(&design.table), tables[format!("fir.{rate}")]["sha256"], "{rate}");
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "needs a GPU"]
    fn tables_are_bit_exact_on_the_gpu() {
        let retired = retired();
        let tables = &retired["tables"];
        let mut test = Some(|| {
            let bank = mel_filters(16_000, 512, 128).unwrap();
            assert_eq!(bank.shape(), [128, 257]);
            assert_eq!(digest(bank.as_dtype(Dtype::Float32).unwrap().as_slice()), tables["fb"]["sha256"]);
            let rotation = rotation(512, 96, 10_000.0).unwrap();
            let expected = &tables["encoder.layers.0.self_attn.rotation"]["sha256"];
            assert_eq!(digest(rotation.as_slice()), *expected);
        });
        crate::runtime::mlx::on_device(&mut || test.take().unwrap()());
    }

    #[test]
    fn designs_any_reducible_rate() {
        assert_eq!(ratio(44_100, 16_000), Some((160, 441)));
        assert_eq!(ratio(11_025, 16_000), Some((640, 441)));
        assert_eq!(ratio(44_101, 16_000), None);
        assert_eq!(ratio(4_000, 16_000), None);
        for rate in COMMON_RATES {
            let design = Polyphase::design(rate, 16_000).unwrap();
            assert_eq!(design.table.len(), (design.up * design.width) as usize);
            // Each phase passes DC with unit gain.
            let gain: f32 = design.table[..design.width as usize].iter().sum();
            assert!((gain - 1.0).abs() < 1e-3, "{rate}: {gain}");
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn rotary_table_starts_at_identity() {
        crate::runtime::mlx::on_device(&mut || {
            let table = values(&rotation(4, 160, 10_000.0).unwrap());
            assert_eq!(table.len(), 4 * 160);
            assert!(table[..80].iter().all(|&c| c == 1.0) && table[80..160].iter().all(|&s| s == 0.0));
            assert!((table[160] - 1f64.cos()).abs() < 1e-5 && (table[240] - 1f64.sin()).abs() < 1e-5);
        });
    }
}
