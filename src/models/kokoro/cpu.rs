//! CPU vocoder residual blocks. Keep channels last and reuse two scratch
//! buffers, independent of kernel width and dilation.

use std::thread;

use mlx_rs::Array;

use crate::error::{Result, ensure};
use crate::runtime::CancelToken;
use crate::runtime::mlx::Weights;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        transpose_a: i32,
        transpose_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn vvsinf(output: *mut f32, input: *const f32, n: *const i32);
}

/// Resolve every MLX view on the model worker. The helper may borrow
/// ordinary slices, but never owns or operates on MLX objects.
struct Filter<'a> {
    width: i32,
    weights: &'a [f32],
}

impl<'a> Filter<'a> {
    fn new<const C: usize>(weight: &'a Array) -> Result<Self> {
        let channels = C as i32;
        let width = weight.shape().get(1).copied().unwrap_or(0);
        ensure!(
            matches!(C, 128 | 256)
                && weight.shape() == [channels, width, channels]
                && width > 0
                && width % 2 == 1
                && width <= i32::MAX / channels,
            "Unexpected Kokoro residual filter dimensions"
        );
        Ok(Self { width, weights: weight.try_as_slice::<f32>()? })
    }
}

/// Add the same-length convolution to an existing residual or bias buffer.
/// Each tap is a dense product over only the frames that overlap. The
/// weight matrix is [output, tap, input], with a full kernel between rows.
fn convolve<const C: usize>(
    input: &[[f32; C]],
    filter: &Filter<'_>,
    dilation: i32,
    out: &mut [[f32; C]],
) -> Result<()> {
    let channels = C as i32;
    let Filter { width, weights } = *filter;
    ensure!(
        matches!(C, 128 | 256)
            && width > 0
            && width <= i32::MAX / channels
            && dilation > 0
            && input.len() == out.len()
            && input.len() <= i32::MAX as usize,
        "Unexpected Kokoro residual convolution dimensions"
    );
    let stride = width * channels;
    ensure!(weights.len() == C * stride as usize, "Invalid Kokoro convolution weight count");
    for tap in 0..width {
        let offset = i64::from(tap - width / 2) * i64::from(dilation);
        let rows = input.len().saturating_sub(offset.unsigned_abs() as usize);
        if rows == 0 {
            continue;
        }
        let x = &input[offset.max(0) as usize..];
        let w = &weights[tap as usize * C..];
        let y = &mut out[(-offset).max(0) as usize..];
        // SAFETY: x and y have at least rows full, non-overlapping rows of C
        // floats. The last transposed weight row ends at or before C * stride.
        // All dimensions fit Accelerate's 32-bit CBLAS interface.
        unsafe {
            const ROW_MAJOR: i32 = 101;
            const NO_TRANSPOSE: i32 = 111;
            const TRANSPOSE: i32 = 112;
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANSPOSE,
                TRANSPOSE,
                rows as i32,
                channels,
                channels,
                1.0,
                x.as_ptr().cast(),
                channels,
                w.as_ptr(),
                stride,
                1.0,
                y.as_mut_ptr().cast(),
                channels,
            );
        }
    }
    Ok(())
}

/// Instance normalization, style transform and Snake. Tile the sine argument
/// and result so neither needs a full phrase-sized allocation.
fn activate<const C: usize>(input: &[[f32; C]], affine: &[f32], alpha: &[f32], out: &mut [[f32; C]]) -> Result<()> {
    const TILE: usize = 2048;
    ensure!(
        matches!(C, 128 | 256)
            && !input.is_empty()
            && out.len() == input.len()
            && affine.len() == 2 * C
            && alpha.len() == C,
        "Unexpected Kokoro activation dimensions"
    );
    let (scale, shift) = affine.split_at(C);
    let mut mean = [0f32; C];
    let mut gain = [0f32; C];
    // Limit rounding drift on long, nearly constant signals.
    for tile in input.chunks(128) {
        let mut sums = [0f32; C];
        let mut squares = [0f32; C];
        for row in tile {
            for j in 0..C {
                sums[j] += row[j];
                squares[j] += row[j] * row[j];
            }
        }
        for j in 0..C {
            mean[j] += sums[j];
            gain[j] += squares[j];
        }
    }
    let inv = 1.0 / input.len() as f32;
    for j in 0..C {
        mean[j] *= inv;
        let variance = (gain[j] * inv - mean[j] * mean[j]).max(0.0);
        gain[j] = (1.0 + scale[j]) / (variance + 1e-5).sqrt();
    }
    // Snake divides by the same per-channel alpha at every frame.
    // Keep division for exceptional values whose reciprocal overflows.
    let inverse = std::array::from_fn::<_, C, _>(|j| alpha[j].recip());
    let finite = inverse.iter().all(|v| v.is_finite());
    let mut angles = [0f32; TILE];
    let mut sine = [0f32; TILE];
    for (dst, src) in out.chunks_mut(TILE / C).zip(input.chunks(TILE / C)) {
        for ((y, x), theta) in dst.iter_mut().zip(src).zip(angles.as_chunks_mut::<C>().0) {
            for j in 0..C {
                y[j] = (x[j] - mean[j]) * gain[j] + shift[j];
                theta[j] = alpha[j] * y[j];
            }
        }
        let n = (dst.len() * C) as i32;
        // SAFETY: the disjoint input and output tiles each hold TILE >= n floats.
        unsafe { vvsinf(sine.as_mut_ptr(), angles.as_ptr(), &n) };
        for (row, s) in dst.iter_mut().zip(sine.as_chunks::<C>().0) {
            for j in 0..C {
                let square = s[j] * s[j];
                row[j] += if finite { square * inverse[j] } else { square / alpha[j] };
            }
        }
    }
    Ok(())
}

/// Each helper owns a residual and two scratch buffers. Limit their combined
/// storage to 96 MiB and keep the wider filter parallel for as long as possible.
pub(super) fn helper_count(available: usize, elements: usize) -> usize {
    const BUDGET: usize = 96 * 1024 * 1024 / (3 * size_of::<f32>());
    available.min(2).min(BUDGET.checked_div(elements).unwrap_or(0))
}

struct Layer<'a> {
    alpha: &'a [f32],
    affine: &'a [f32],
    filter: Filter<'a>,
    bias: Option<&'a [f32]>,
    dilation: i32,
}

pub(super) struct Block<'a, const C: usize> {
    layers: Vec<Layer<'a>>,
}

impl<'a, const C: usize> Block<'a, C> {
    pub(super) fn new(weights: &'a Weights, p: &str, params: &'a Array, dilations: &[i32]) -> Result<Self> {
        let params = params.try_as_slice::<f32>()?;
        ensure!(params.len() == 4 * C * dilations.len(), "Unexpected Kokoro block parameters");
        let mut layers = Vec::with_capacity(2 * dilations.len());
        for (i, &dilation) in dilations.iter().enumerate() {
            for (stage, name, step) in [(0, "first", dilation), (1, "second", 1)] {
                let layer = format!("{p}.{name}.{i}");
                let start = (2 * i + stage) * 2 * C;
                layers.push(Layer {
                    alpha: weights.tensor(&format!("{p}.alpha{}.{i}", stage + 1))?.try_as_slice::<f32>()?,
                    affine: &params[start..start + 2 * C],
                    filter: Filter::new::<C>(weights.param(&layer, "weight")?)?,
                    bias: weights.optional(&layer, "bias").map(|b| b.try_as_slice::<f32>()).transpose()?,
                    dilation: step,
                });
            }
        }
        Ok(Self { layers })
    }

    fn run(&self, job: &CancelToken, input: &[[f32; C]]) -> Result<Vec<[f32; C]>> {
        job.check()?;
        let mut residual = input.to_vec();
        let mut hidden = vec![[0f32; C]; residual.len()];
        let mut activated = vec![[0f32; C]; residual.len()];
        for (index, layer) in self.layers.iter().enumerate() {
            job.check()?;
            let first = index % 2 == 0;
            let input = if first { &residual } else { &hidden };
            activate(input, layer.affine, layer.alpha, &mut activated)?;
            let dst = if first {
                hidden.fill([0f32; C]);
                &mut hidden
            } else {
                &mut residual
            };
            convolve(&activated, &layer.filter, layer.dilation, dst)?;
            if let Some(bias) = layer.bias {
                ensure!(bias.len() == C, "Invalid Kokoro convolution bias");
                for row in dst {
                    for j in 0..C {
                        row[j] += bias[j];
                    }
                }
            }
        }
        Ok(residual)
    }

    pub(super) fn apply(&self, job: &CancelToken, x: &Array) -> Result<Array> {
        let source = x.contiguous()?;
        let values = self.run(job, Self::rows(&source)?)?;
        Ok(Array::from_slice(values.as_flattened(), x.shape()))
    }

    fn rows(x: &Array) -> Result<&[[f32; C]]> {
        ensure!(matches!(x.shape(), [1, _, c] if *c == C as i32), "Unexpected Kokoro residual block dimensions");
        Ok(x.try_as_slice::<f32>()?.as_chunks::<C>().0)
    }

    /// Resolve the three independent blocks before starting any helper.
    /// Only plain slices cross threads. Add results in model order.
    pub(super) fn sum(
        job: &CancelToken,
        weights: &'a Weights,
        names: &[String; 3],
        params: &'a [Array; 3],
        dilations: &[Vec<i32>],
        x: &Array,
        helpers: usize,
    ) -> Result<Array> {
        let block = |j: usize| Self::new(weights, &names[j], &params[j], &dilations[j]);
        let blocks = [block(0)?, block(1)?, block(2)?];
        let source = x.contiguous()?;
        let values = Self::sum_rows(job, &blocks, Self::rows(&source)?, helpers)?;
        Ok(Array::from_slice(values.as_flattened(), x.shape()))
    }

    fn sum_rows(job: &CancelToken, blocks: &[Self; 3], input: &[[f32; C]], helpers: usize) -> Result<Vec<[f32; C]>> {
        job.check()?;
        thread::scope(|scope| {
            // Schedule 11 taps first. With one helper the caller does 3 + 7.
            // If a thread cannot start, run its block on the caller instead.
            let spawn = |j: usize| {
                thread::Builder::new()
                    .name("epichord-vocoder".into())
                    .spawn_scoped(scope, move || blocks[j].run(job, input))
                    .ok()
            };
            let wide = if helpers > 0 { spawn(2) } else { None };
            let middle = if helpers > 1 { spawn(1) } else { None };
            let mut sum = blocks[0].run(job, input)?;
            for (block, handle) in blocks[1..].iter().zip([middle, wide]) {
                let values = match handle {
                    Some(h) => h.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))?,
                    None => block.run(job, input)?,
                };
                job.check()?;
                for (a, b) in sum.as_flattened_mut().iter_mut().zip(values.as_flattened()) {
                    *a += b;
                }
            }
            Ok(sum)
        })
    }
}

#[cfg(all(test, not(feature = "metal")))]
mod tests {
    use super::super::graph::Kokoro;
    use super::*;
    use mlx_rs::{Stream, ops::conv1d, with_stream};

    #[test]
    fn helpers_respect_parallelism_and_combined_buffer_limit() {
        assert_eq!(helper_count(0, 1), 0);
        assert_eq!(helper_count(1, 1), 1);
        assert_eq!(helper_count(16, 0), 0);
        let limit = 4 * 1024 * 1024;
        assert_eq!(helper_count(16, limit), 2);
        assert_eq!(helper_count(2, limit + 1), 1);
        assert_eq!(helper_count(2, 2 * limit), 1);
        assert_eq!(helper_count(2, 2 * limit + 1), 0);
    }

    #[test]
    fn concurrent_blocks_preserve_addition_order_and_cancellation() -> Result<()> {
        const C: usize = 128;
        let weights = vec![0.0; C * C];
        let biases = [[1e10; C], [-1e10; C], [1.0; C]];
        let layer = |bias| Layer {
            alpha: &[1.0; C],
            affine: &[0.0; 2 * C],
            filter: Filter { width: 1, weights: &weights },
            bias,
            dilation: 1,
        };
        let blocks = biases.each_ref().map(|b| Block::<C> { layers: vec![layer(None), layer(Some(b))] });
        let job = CancelToken::default();
        let input = [[0.0; C]; 2];
        for helpers in 0..=2 {
            assert_eq!(Block::sum_rows(&job, &blocks, &input, helpers)?, [[1.0; C]; 2]);
        }
        job.cancel();
        assert!(matches!(Block::sum_rows(&job, &blocks, &input, 2), Err(crate::Error::Cancelled)));
        Ok(())
    }

    fn check<const C: usize>() -> Result<()> {
        let values = |n: usize| (0..n).map(|j| (j as f32 * 0.17).sin() * 0.1).collect::<Vec<_>>();
        let affine = values(C * 2);
        let alpha: Vec<_> = values(C).iter().map(|a| a + 1.0).collect();
        let channels = C as i32;
        for frames in [1, 7, 17, 257] {
            let input = values(frames * C);
            let rows = input.as_chunks::<C>().0;
            let x = Array::from_slice(&input, &[1, frames as i32, channels]);
            let mut out = vec![[0.0; C]; frames];
            activate(rows, &affine, &alpha, &mut out)?;
            let plain = Kokoro::activation_plain(
                &x,
                &Array::from_slice(&affine, &[2 * channels]),
                &Array::from_slice(&alpha, &[channels]),
            )?;
            let expected = plain.try_as_slice::<f32>()?;
            assert!(out.as_flattened().iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4));
            if frames > 17 {
                continue;
            }
            for (kernel, dilation) in [(3, 1), (7, 3), (11, 5)] {
                let weight = Array::from_slice(&values(C * kernel * C), &[channels, kernel as i32, channels]);
                let filter = Filter::new::<C>(&weight)?;
                out.fill([0.25; C]);
                convolve(rows, &filter, dilation, &mut out)?;
                let pad = kernel as i32 / 2 * dilation;
                let expected = conv1d(&x, &weight, 1, pad, dilation, None)? + 0.25f32;
                let expected = expected.try_as_slice::<f32>()?;
                assert!(out.as_flattened().iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4));
                assert!(convolve(rows, &filter, 0, &mut out).is_err());
                assert!(convolve(rows, &filter, dilation, &mut out[..frames - 1]).is_err());
                assert!(Filter::new::<C>(&x).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn residual_stages_match_mlx_at_tile_and_padding_boundaries() -> Result<()> {
        with_stream(&Stream::cpu(), || {
            check::<128>()?;
            check::<256>()
        })
    }
}
