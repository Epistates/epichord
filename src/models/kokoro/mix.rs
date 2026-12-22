//! One Metal pass for projected overlap, cropping, bias and noise.
use mlx_rs::{Array, Dtype, fast::TemplateArg};

use crate::error::Result;
use crate::runtime::mlx::Kernel;

pub(super) struct Mixer(Kernel);

impl Mixer {
    pub(super) fn new() -> Result<Self> {
        Ok(Self(Kernel::new(
            "epichord_kokoro_mix",
            &["projected", "bias", "noise"],
            "mixed",
            include_str!("../../../kernels/kokoro/mix.metal"),
        )?))
    }

    pub(super) fn try_run(
        &self,
        projected: &Array,
        bias: &Array,
        noise: &Array,
        rate: i32,
        last: bool,
    ) -> Result<Option<Array>> {
        let inputs = [projected, bias, noise];
        let Some(channels) = supported_channels(inputs.map(|a| (a.shape(), a.dtype())), rate, last) else {
            return Ok(None);
        };
        let lead = i32::from(last);
        self.0
            .run(
                &inputs,
                noise.shape(),
                Dtype::Float32,
                (channels, noise.shape()[1], 1),
                (channels, 1, 1),
                &[("C", TemplateArg::Int(channels)), ("R", TemplateArg::Int(rate)), ("LEAD", TemplateArg::Int(lead))],
            )
            .map(Some)
    }
}

// The cropped block index ranges from 0 through frames inclusive. The
// first and last blocks each have only one valid contributor.
fn supported_channels(inputs: [(&[i32], Dtype); 3], rate: i32, last: bool) -> Option<i32> {
    let channels = match (rate, last) {
        (10, false) => 256,
        (6, true) => 128,
        _ => return None,
    };
    let [([1, frames, width], Dtype::Float32), (bias, Dtype::Float32), (noise, Dtype::Float32)] = inputs else {
        return None;
    };
    let stride = 2 * rate * channels;
    (*frames > 0
        && *frames <= i32::MAX / stride
        && *width == stride
        && bias == [channels]
        && noise == [1, frames * rate + i32::from(last), channels])
    .then_some(channels)
}

#[test]
fn fused_mix_requires_matching_float32_stages() {
    for (rate, channels, last) in [(10, 256, false), (6, 128, true)] {
        let layout = |frames: i32, lead: bool, dtype| {
            let width = 2 * rate * channels;
            supported_channels(
                [
                    (&[1, frames, width], Dtype::Float32),
                    (&[channels], Dtype::Float32),
                    (&[1, rate * frames + i32::from(lead), channels], dtype),
                ],
                rate,
                last,
            )
        };
        for frames in [1, 320, 6080, i32::MAX / (2 * rate * channels)] {
            assert_eq!(layout(frames, last, Dtype::Float32), Some(channels));
            assert_eq!(layout(frames, !last, Dtype::Float32), None);
            assert_eq!(layout(frames, last, Dtype::Float16), None);
        }
        for frames in [0, -1, i32::MAX / (2 * rate * channels) + 1] {
            assert_eq!(layout(frames, last, Dtype::Float32), None);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn metal_mix_matches_projected_blocks() -> Result<()> {
    use mlx_rs::ops::{concatenate, zeros};
    use mlx_rs::{Device, Stream, with_stream};

    with_stream(&Stream::new_with_device(&Device::gpu()), || {
        let mixer = Mixer::new()?;
        let input = |shape: &[i32]| {
            let values: Vec<_> = (0..shape.iter().product::<i32>()).map(|i| (i as f32 * 0.031).sin()).collect();
            Array::from_slice(&values, shape)
        };
        for (rate, channels, last) in [(10, 256, false), (6, 128, true)] {
            let bias = input(&[channels]);
            for frames in [1, 2, 7, 65, 234] {
                let projected = input(&[1, frames, 2 * rate * channels]);
                let noise = input(&[1, frames * rate + i32::from(last), channels]);
                let mut reference = super::graph::overlap_blocks(&projected, rate, channels)? + &bias;
                if last {
                    reference = concatenate(&[&zeros::<f32>(&[1, 1, channels])?, &reference], 1)?;
                }
                let actual = mixer.try_run(&projected, &bias, &noise, rate, last)?.unwrap();
                assert_eq!(actual.shape(), noise.shape());
                let delta = actual - (reference + &noise);
                assert!(delta.try_as_slice::<f32>()?.iter().all(|v| v.abs() < 1e-6), "{frames} frames, rate {rate}");
                assert!(mixer.try_run(&projected, &bias, &bias, rate, last)?.is_none());
            }
        }
        Ok(())
    })
}

#[cfg(test)]
pub(super) struct Merge(Kernel);

#[cfg(test)]
impl Merge {
    pub(super) fn new() -> Result<Self> {
        Ok(Self(Kernel::new(
            "epichord_kokoro_merge",
            &["narrow", "medium", "wide"],
            "activated",
            include_str!("../../../kernels/kokoro/merge.metal"),
        )?))
    }

    pub(super) fn run(&self, branches: [&Array; 3], last: bool) -> Result<Array> {
        let shape = branches[0].shape();
        let count = i32::try_from(branches[0].size()).unwrap();
        assert!(count > 0 && branches.iter().all(|a| a.shape() == shape && a.dtype() == Dtype::Float32));
        self.0.run(
            &branches,
            shape,
            Dtype::Float32,
            (count, 1, 1),
            (256, 1, 1),
            &[("FINAL_STAGE", TemplateArg::Bool(last))],
        )
    }
}

#[test]
#[ignore = "needs a GPU"]
fn metal_merge_matches_three_residual_branches() -> Result<()> {
    use mlx_rs::{Device, Stream, with_stream};
    with_stream(&Stream::new_with_device(&Device::gpu()), || {
        let merge = Merge::new()?;
        for (channels, last) in [(256, false), (128, true)] {
            for frames in [1, 2, 31, 64, 321] {
                let input = |frequency: f32| {
                    let values: Vec<_> = (0..frames * channels).map(|i| (i as f32 * frequency).sin()).collect();
                    Array::from_slice(&values, &[1, frames, channels])
                };
                let (a, b, c) = (input(0.03), input(0.09), input(0.17));
                let actual = merge.run([&a, &b, &c], last)?;
                let mean = (&a + &b + &c) / 3.0f32;
                let slope = if last { 0.01f32 } else { 0.1f32 };
                let reference = mlx_rs::ops::maximum(&mean, &mean * slope)?;
                assert_eq!(actual.shape(), reference.shape());
                let delta = actual - reference;
                assert!(delta.try_as_slice::<f32>()?.iter().all(|v| v.abs() < 1e-6));
            }
        }
        Ok(())
    })
}
