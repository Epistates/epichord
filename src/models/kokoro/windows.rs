//! Metal vocoder convolution. Snake writes one padded sequence per
//! residue modulo dilation. All filters then use unit-stride windows.

use mlx_rs::Array;
use mlx_rs::ops::addmm;

use crate::error::{Result, ensure};
#[cfg(feature = "metal")]
use crate::runtime::mlx::Kernel;
use crate::runtime::mlx::span;

#[cfg(feature = "metal")]
pub(super) fn window_snake() -> Result<Kernel> {
    Kernel::new(
        "epichord_kokoro_window_snake",
        &["x", "stats", "affine", "alpha"],
        "y",
        concat!("#define EPICHORD_WINDOWS 1\n", include_str!("../../../kernels/kokoro/snake.metal")),
    )
}

struct Windows {
    frames: i32,
    channels: i32,
    width: i32,
    dilation: i32,
    rows: i32,
    padded: i32,
}

/// Keep ordinary Snake and conv1d for other model layouts and precisions.
#[cfg(feature = "metal")]
pub(super) fn try_run(
    kernel: &Kernel,
    inputs: [&Array; 4],
    weight: &Array,
    bias: &Array,
    dilation: i32,
) -> Result<Option<Array>> {
    let Some(layout) = Windows::new(inputs[0].shape(), weight.shape(), bias.shape(), dilation) else {
        return Ok(None);
    };
    if inputs.into_iter().chain([weight, bias]).any(|a| a.dtype() != mlx_rs::Dtype::Float32) {
        return Ok(None);
    }
    let signal = layout.activate(kernel, inputs)?;
    layout.convolve(&signal, weight, bias).map(Some)
}

impl Windows {
    fn new(input: &[i32], weight: &[i32], bias: &[i32], dilation: i32) -> Option<Self> {
        let [1, frames, channels] = *input else { return None };
        let [out, width, inner] = *weight else { return None };
        if !matches!(channels, 128 | 256)
            || !matches!(width, 3 | 7 | 11)
            || !matches!(dilation, 1 | 3 | 5)
            || out != channels
            || inner != channels
            || bias != [channels]
            || frames <= 0
            // Rounding up each group adds at most dilation - 1 frames.
            // Leave room for width - 1 padding rows in every group.
            || frames > i32::MAX / channels - dilation * width
        {
            return None;
        }
        let rows = (frames + dilation - 1) / dilation;
        Some(Self { frames, channels, width, dilation, rows, padded: rows + width - 1 })
    }

    #[cfg(feature = "metal")]
    fn activate(&self, kernel: &Kernel, inputs: [&Array; 4]) -> Result<Array> {
        use mlx_rs::{Dtype, fast::TemplateArg};
        let Self { frames, channels, dilation, width, padded, .. } = *self;
        let [x, stats, affine, alpha] = inputs;
        ensure!(
            x.shape() == [1, frames, channels]
                && stats.size() == 2 * channels as usize
                && affine.size() == stats.size()
                && alpha.size() == channels as usize,
            "Unexpected Kokoro window activation inputs"
        );
        let template = [
            ("C", TemplateArg::Int(channels)),
            ("D", TemplateArg::Int(dilation)),
            ("PAD", TemplateArg::Int(width / 2)),
        ];
        kernel.run(
            &inputs,
            &[dilation, padded, channels],
            Dtype::Float32,
            (channels, padded, dilation),
            (channels, 1, 1),
            &template,
        )
    }

    fn convolve(&self, signal: &Array, weight: &Array, bias: &Array) -> Result<Array> {
        let Self { frames, channels, dilation, width, rows, padded } = *self;
        ensure!(
            signal.shape() == [dilation, padded, channels] && bias.shape() == [channels],
            "Unexpected Kokoro window input or bias"
        );
        // One product over all groups. Its last window ends exactly at
        // dilation * padded. Discard windows crossing a group boundary.
        let count = dilation * padded - width + 1;
        let windows = signal.as_strided(&[count, width * channels][..], &[i64::from(channels), 1][..], 0)?;
        // BLAS requires disjoint rows. Metal accepts the overlapping view.
        #[cfg(not(feature = "metal"))]
        let windows = windows.contiguous()?;
        let matrix = weight.reshape(&[channels, width * channels])?.transpose()?;
        let y = addmm(bias, windows, matrix, None, None)?;
        if dilation == 1 {
            return Ok(y.expand_dims(0)?);
        }
        // Output t comes from group t % dilation and row t / dilation.
        // The last valid row is (dilation - 1) * padded + rows - 1.
        let strides = [i64::from(channels), i64::from(padded * channels), 1];
        let y = y.as_strided(&[rows, dilation, channels][..], &strides[..], 0)?;
        span(&y.reshape(&[1, rows * dilation, channels])?, 1, ..frames)
    }
}

#[test]
fn only_supported_filter_shapes_use_windows() {
    let input = [1, 65, 128];
    let weight = [128, 7, 128];
    let bias = [128];
    assert!(Windows::new(&input, &weight, &bias, 3).is_some());
    for shape in [&[1, 65][..], &[2, 65, 128], &[1, 0, 128], &[1, i32::MAX, 128]] {
        assert!(Windows::new(shape, &weight, &bias, 3).is_none());
    }
    for filter in [[128, 5, 128], [128, 7, 256], [256, 7, 128]] {
        assert!(Windows::new(&input, &filter, &bias, 3).is_none());
    }
    assert!(Windows::new(&[1, 65, 64], &[64, 7, 64], &[64], 3).is_none());
    assert!(Windows::new(&input, &weight, &[1, 128], 3).is_none());
    for d in [0, 2, 7] {
        assert!(Windows::new(&input, &weight, &bias, d).is_none());
    }
}

/// Exercise the same strided views on both devices. The CPU packs from
/// source to destination, independently of the shader's inverse indexing.
#[test]
#[cfg_attr(feature = "metal", ignore = "needs a GPU")]
fn window_convolutions_match_mlx_at_boundaries() -> Result<()> {
    use mlx_rs::ops::conv1d;
    use mlx_rs::{Stream, with_stream};
    #[cfg(feature = "metal")]
    let stream = Stream::new_with_device(&mlx_rs::Device::gpu());
    #[cfg(not(feature = "metal"))]
    let stream = Stream::cpu();
    with_stream(&stream, || {
        let input = |shape: &[i32]| {
            let values: Vec<_> = (0..shape.iter().product::<i32>()).map(|i| (i as f32 * 0.031).sin() * 0.1).collect();
            Array::from_slice(&values, shape)
        };
        #[cfg(feature = "metal")]
        let (snake, regular) = (window_snake()?, super::kernels::snake()?);
        for c in [128, 256] {
            let bias = input(&[c]);
            for width in [3, 7, 11] {
                let weight = input(&[c, width, c]);
                for frames in [1, 7, 15, 65] {
                    let x = input(&[1, frames, c]);
                    for d in [1, 3, 5] {
                        #[cfg(not(feature = "metal"))]
                        let actual = {
                            let layout = Windows::new(x.shape(), weight.shape(), bias.shape(), d).unwrap();
                            let mut values = vec![0.0; (d * layout.padded * c) as usize];
                            for (t, row) in x.try_as_slice::<f32>()?.chunks_exact(c as usize).enumerate() {
                                let t = t as i32;
                                let start = ((t % d * layout.padded + width / 2 + t / d) * c) as usize;
                                values[start..start + row.len()].copy_from_slice(row);
                            }
                            let signal = Array::from_slice(&values, &[d, layout.padded, c]);
                            layout.convolve(&signal, &weight, &bias)?
                        };
                        #[cfg(feature = "metal")]
                        let (actual, x) = {
                            // Use a well-conditioned mean and variance at every input length.
                            let mut sums = vec![0.0; (2 * c) as usize];
                            sums[c as usize..].fill(frames as f32);
                            let stats = Array::from_slice(&sums, &[2 * c]);
                            let affine = input(&[2 * c]);
                            let alpha = input(&[c]) + 1.0f32;
                            let inputs = [&x, &stats, &affine, &alpha];
                            let actual = try_run(&snake, inputs, &weight, &bias, d)?.expect("supported Metal layout");
                            let plain = regular.run(
                                &inputs,
                                x.shape(),
                                mlx_rs::Dtype::Float32,
                                (frames * c, 1, 1),
                                (c, 1, 1),
                                &[("C", mlx_rs::fast::TemplateArg::Int(c))],
                            )?;
                            (actual, plain)
                        };
                        let reference = conv1d(&x, &weight, 1, width / 2 * d, d, None)? + &bias;
                        assert_eq!(actual.shape(), reference.shape());
                        let diff = (actual - reference).contiguous()?;
                        assert!(
                            diff.try_as_slice::<f32>()?.iter().all(|x| x.abs() < 1e-4),
                            "{frames} frames, {c} channels, width {width}, dilation {d}"
                        );
                    }
                }
            }
        }
        Ok(())
    })
}

/// Run in its own process before the model tests. Only time the 18 Snake
/// launches and completion, excluding model load, convolution and input setup.
/// The driver may still have cached compiled pipelines across processes.
#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "needs a GPU"]
fn metal_window_shader_first_use() -> Result<()> {
    use mlx_rs::{Device, Stream, with_stream};
    with_stream(&Stream::new_with_device(&Device::gpu()), || {
        let kernel = window_snake()?;
        let mut trials = Vec::new();
        for (frames, c) in [(2340, 256), (14041, 128)] {
            let x = Array::from_slice(&vec![0.1f32; (frames * c) as usize], &[1, frames, c]);
            let affine = Array::from_slice(&vec![0f32; 2 * c as usize], &[2 * c]);
            let alpha = Array::from_slice(&vec![1f32; c as usize], &[c]);
            let mut sums = vec![0f32; 2 * c as usize];
            sums[c as usize..].fill(frames as f32);
            let stats = Array::from_slice(&sums, &[2 * c]);
            let inputs = [x, stats, affine, alpha];
            // Initialize the stream and exercise the ordinary activation first.
            super::kernels::snake()?
                .run(
                    &inputs.each_ref(),
                    inputs[0].shape(),
                    mlx_rs::Dtype::Float32,
                    (frames * c, 1, 1),
                    (c, 1, 1),
                    &[("C", mlx_rs::fast::TemplateArg::Int(c))],
                )?
                .eval()?;
            for width in [3, 7, 11] {
                for dilation in [1, 3, 5] {
                    let layout = Windows::new(inputs[0].shape(), &[c, width, c], &[c], dilation).unwrap();
                    trials.push((layout, inputs.clone()));
                }
            }
        }
        let sweep = || -> Result<f64> {
            let start = std::time::Instant::now();
            for (layout, inputs) in &trials {
                layout.activate(&kernel, inputs.each_ref())?.eval()?;
            }
            Ok(start.elapsed().as_secs_f64() * 1000.0)
        };
        println!("18 Metal window activations, first / repeat ms, specialized {:.3} / {:.3}", sweep()?, sweep()?);
        Ok(())
    })
}
