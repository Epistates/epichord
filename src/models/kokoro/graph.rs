//! Kokoro-82M, one phrase at a time and unpadded, with channels last between
//! convolutions.
//!
//! The graph follows mlx-audio's Kokoro modules and takes its sizes from
//! `config.json`. For the released shapes ([`Config::fits_kernels`]) custom
//! Metal kernels run the text and duration scans, LSTM cell updates,
//! activation statistics, padded convolution windows, upsampling and overlap-add.
//! The MLX recurrences batch both directions on CPU and Metal.
//! The CPU uses Accelerate for residual blocks.
//! Plain MLX operators cover other shapes and provide a numerical reference.

use std::f32::consts::PI;

#[cfg(feature = "metal")]
use mlx_rs::Dtype;
use mlx_rs::fast::{ScaledDotProductAttentionMask, layer_norm, scaled_dot_product_attention};
use mlx_rs::fft::rfft;
use mlx_rs::ops::indexing::{IndexOp, take_axis};
use mlx_rs::ops::{
    addmm, arange, atan2, broadcast_to, concatenate, conv_transpose1d, conv1d, cos, cumsum, exp, maximum, minimum,
    repeat_axis, select, sigmoid, sin, tanh, zeros,
};
use mlx_rs::transforms::{async_eval, eval};
use mlx_rs::{Array, Axes, random};

use super::config::{Config, HARMONICS};
use super::cpu::{self, Block};
#[cfg(feature = "metal")]
use super::kernels;
use crate::error::{Result, ensure};
use crate::runtime::CancelToken;
#[cfg(feature = "metal")]
use crate::runtime::mlx::Kernel;
use crate::runtime::mlx::{StageTimer, Tensors, Weights, heads, merge, row, span};
#[cfg(feature = "metal")]
use mlx_rs::fast::TemplateArg;

/// Most acoustic frames in a phrase at natural pace, at 40 ms each: 45 seconds.
const MAX_FRAMES: usize = 1800;
/// Most frames a single phoneme may last, as in mlx-audio.
const MAX_PHONEME_FRAMES: i32 = 100;
/// Voiced/unvoiced threshold of the harmonic source, in Hz.
const VOICED_HZ: f32 = 10.0;
/// Dilations of the residual blocks on the noise branch, fixed by the architecture.
const NOISE_DILATIONS: [i32; 3] = [1, 3, 5];

// The released generator emits 300 samples per input frame at 24 kHz.
// Keep the short and long paths aligned with the cancellation boundary.
const LONG_FORM_FRAMES: i32 = 320;

#[cfg(any(feature = "metal", test))]
fn window_dilation_limit(long_form: bool) -> i32 {
    // Grouping helps short phrases. On longer phrases the interleave
    // costs more than using conv1d for the two dilated layers.
    if long_form { 1 } else { 5 }
}

/// Which implementation runs the hot loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    /// Custom Metal kernels when the configuration fits them, else plain MLX.
    #[cfg(feature = "metal")]
    Metal,
    /// Use Accelerate-compatible convolution layouts on the CPU.
    Cpu,
    /// Unmodified MLX operators for numerical comparisons on either device.
    #[cfg(test)]
    Plain,
}

impl Backend {
    pub(super) fn metal_kernels(self, config: &Config) -> bool {
        #[cfg(feature = "metal")]
        {
            self == Self::Metal && config.fits_kernels()
        }
        #[cfg(not(feature = "metal"))]
        {
            let _ = config;
            false
        }
    }
}

#[cfg(feature = "metal")]
struct Kernels {
    scan: Kernel,
    cell: Option<super::cell::FusedCell>,
    moments: Kernel,
    snake: Kernel,
    window_snake: Kernel,
    mixer: super::mix::Mixer,
    #[cfg(test)]
    merge: Option<super::mix::Merge>,
    overlap: Kernel,
}

/// Cap queued work at one residual block, or one layer for very long inputs.
struct BlockSchedule<'a> {
    job: &'a CancelToken,
    long_form: bool,
    pipeline: bool,
    pending: Option<Array>,
}

impl BlockSchedule<'_> {
    fn wait(&mut self) -> Result<()> {
        if let Some(previous) = self.pending.take() {
            eval([&previous])?;
        }
        Ok(())
    }

    fn checkpoint(&mut self, x: &Array, last_layer: bool) -> Result<()> {
        if !self.long_form || (!last_layer && x.shape()[1] <= 48000) {
            return Ok(());
        }
        // Cancellation may arrive while constructing a layer or while
        // waiting for the previous submission. Check again before dispatch.
        self.wait()?;
        self.job.check()?;
        if self.pipeline {
            // Build the next graph while the device runs the previous one.
            async_eval([x])?;
            self.pending = Some(x.clone());
            return Ok(());
        }
        eval([x])?;
        Ok(())
    }
}

impl Drop for BlockSchedule<'_> {
    fn drop(&mut self) {
        // Also drain the last submission on cancellation or an early error.
        let _ = self.wait();
    }
}

/// The Kokoro model.
pub(crate) struct Kokoro {
    config: Config,
    weights: Weights,
    cpu: bool,
    block_helpers: usize,
    projected_upsampling: bool,
    #[cfg(test)]
    separate_gates: bool,
    #[cfg(all(test, feature = "metal"))]
    window_dilation: Option<i32>,
    #[cfg(all(test, feature = "metal"))]
    fused_mix: Option<bool>,
    pipeline_blocks: bool,
    #[cfg(test)]
    early_scan: bool,
    batched_directions: bool,
    #[cfg(feature = "metal")]
    kernels: Option<Kernels>,
}

/// `p.0`, `p.1`, … without allocating at call sites.
fn indexed(p: &str, i: i32) -> String {
    format!("{p}.{i}")
}

fn leaky(x: &Array, slope: f32) -> Result<Array> {
    Ok(maximum(x, x * slope)?)
}

/// Bound `x` to `[-limit, limit]`.
fn bound(x: &Array, limit: f32) -> Result<Array> {
    Ok(maximum(minimum(x, Array::from_f32(limit))?, Array::from_f32(-limit))?)
}

/// Group frames with the same residue modulo dilation into a batch.
/// The resulting unit-dilation convolution goes through MLX's Accelerate
/// GEMM path. Pad only the last, incomplete group, then undo the shuffle.
fn dilated(x: &Array, weight: &Array, dilation: i32) -> Result<Array> {
    let (frames, channels) = (x.shape()[1], x.shape()[2]);
    let extra = (dilation - frames % dilation) % dilation;
    let padded = if extra == 0 { x.clone() } else { concatenate(&[x, &zeros::<f32>(&[1, extra, channels])?], 1)? };
    let batch = padded.reshape(&[-1, dilation, channels])?.transpose_axes(&[1, 0, 2])?;
    let y = conv1d(&batch, weight, 1, weight.shape()[1] / 2, 1, None)?;
    let interleaved = y.transpose_axes(&[1, 0, 2])?.reshape(&[1, frames + extra, weight.shape()[0]])?;
    span(&interleaved, 1, ..frames)
}

/// Project each frame onto two adjacent output blocks with one matrix
/// multiplication. The second block overlaps the next frame's first block.
/// Kokoro stores untransposed upsampling weights as [input, kernel, output].
/// This avoids the explicit unfold of a zero-inserted input on Metal.
fn project(x: &Array, weight: &Array) -> Result<Array> {
    Ok(x.matmul(&weight.reshape(&[weight.shape()[0], -1])?)?)
}

pub(super) fn overlap_blocks(projected: &Array, rate: i32, channels: i32) -> Result<Array> {
    let frames = projected.shape()[1];
    // [a0, b0, a1, b1, ...] → [(0, a0), (b0, a1), ..., (bN, 0)].
    // Pad the contiguous sequence once, before taking the strided views.
    let blocks = projected.reshape(&[2 * frames, rate, channels])?;
    let zero = zeros::<f32>(&[1, rate, channels])?;
    let blocks = concatenate(&[&zero, &blocks, &zero], 0)?.reshape(&[frames + 1, 2, rate, channels])?;
    let sum = (blocks.index((.., 1, .., ..)) + blocks.index((.., 0, .., ..))).reshape(&[1, -1, channels])?;
    span(&sum, 1, rate / 2..rate / 2 + frames * rate)
}

impl Kokoro {
    /// Build the model from repacked tensors (see [`checkpoint::kokoro`](super::checkpoint::kokoro)).
    pub(crate) fn new(tensors: Tensors, config: Config, backend: Backend) -> Result<Self> {
        #[cfg(feature = "metal")]
        let kernels = if backend.metal_kernels(&config) {
            Some(Kernels {
                scan: kernels::scan()?,
                cell: Some(super::cell::FusedCell::new()?),
                moments: kernels::moments()?,
                snake: kernels::snake()?,
                window_snake: super::windows::window_snake()?,
                mixer: super::mix::Mixer::new()?,
                #[cfg(test)]
                merge: None,
                overlap: kernels::overlap()?,
            })
        } else {
            None
        };
        let optimized = backend == Backend::Cpu || backend.metal_kernels(&config);
        Ok(Self {
            cpu: backend == Backend::Cpu,
            block_helpers: if backend == Backend::Cpu {
                std::thread::available_parallelism().map_or(0, |n| (n.get() - 1).min(2))
            } else {
                0
            },
            batched_directions: optimized,
            projected_upsampling: optimized,
            #[cfg(test)]
            separate_gates: backend == Backend::Plain,
            #[cfg(all(test, feature = "metal"))]
            window_dilation: None,
            #[cfg(all(test, feature = "metal"))]
            fused_mix: None,
            pipeline_blocks: backend.metal_kernels(&config),
            #[cfg(test)]
            early_scan: false,
            config,
            weights: Weights::new(tensors)?,
            #[cfg(feature = "metal")]
            kernels,
        })
    }

    pub(super) fn limit_block_helpers(&mut self, limit: usize) {
        self.block_helpers = self.block_helpers.min(limit);
    }

    pub(crate) fn config(&self) -> &Config {
        &self.config
    }

    #[cfg(all(test, feature = "metal"))]
    pub(super) fn set_projected_upsampling(&mut self, enabled: bool) {
        self.projected_upsampling = enabled;
    }

    #[cfg(all(test, not(feature = "metal")))]
    pub(super) fn set_parallel_blocks(&mut self, enabled: bool) {
        self.block_helpers = if enabled { 2 } else { 0 };
    }

    #[cfg(all(test, feature = "metal"))]
    pub(super) fn set_window_dilation(&mut self, max_dilation: Option<i32>) {
        self.window_dilation = max_dilation;
    }

    #[cfg(all(test, feature = "metal"))]
    pub(super) fn set_fused_mix(&mut self, enabled: bool) {
        self.fused_mix = Some(enabled);
    }

    #[cfg(all(test, feature = "metal"))]
    pub(super) fn set_fused_merge(&mut self, enabled: bool) {
        let k = self.kernels.as_mut().expect("expected the Metal graph");
        k.merge = enabled.then(|| super::mix::Merge::new().unwrap());
    }

    #[cfg(all(test, feature = "metal"))]
    pub(super) fn set_early_scan(&mut self, enabled: bool) {
        self.early_scan = enabled;
    }

    #[cfg(all(test, feature = "metal"))]
    pub(super) fn set_pipeline_blocks(&mut self, enabled: bool) {
        self.pipeline_blocks = enabled;
    }

    #[cfg(all(test, feature = "metal"))]
    pub(super) fn set_fused_cell(&mut self, enabled: bool) {
        let kernels = self.kernels.as_mut().expect("expected the Metal graph");
        kernels.cell = enabled.then(|| super::cell::FusedCell::new().unwrap());
    }

    #[cfg(test)]
    pub(super) fn set_batched_directions(&mut self, enabled: bool) {
        self.batched_directions = enabled;
    }

    #[cfg(test)]
    pub(super) fn set_combined_gates(&mut self, enabled: bool) {
        self.separate_gates = !enabled;
    }

    /// Whether the custom Metal kernels are in use.
    #[cfg(test)]
    pub(crate) fn uses_kernels(&self) -> bool {
        #[cfg(feature = "metal")]
        {
            self.kernels.is_some()
        }
        #[cfg(not(feature = "metal"))]
        {
            false
        }
    }

    fn w(&self, p: &str, name: &str) -> Result<&Array> {
        self.weights.param(p, name)
    }

    fn linear(&self, p: &str, x: &Array) -> Result<Array> {
        Ok(addmm(self.w(p, "bias")?, x, self.w(p, "weight")?.transpose()?, None, None)?)
    }

    fn layer_norm(&self, p: &str, x: &Array, eps: f32) -> Result<Array> {
        Ok(layer_norm(x, self.w(p, "weight")?, self.w(p, "bias")?, eps)?)
    }

    fn conv(&self, p: &str, x: &Array, pad: i32, stride: i32, dilation: i32) -> Result<Array> {
        let weight = self.w(p, "weight")?;
        let y = if self.cpu
            && stride == 1
            && (2..=5).contains(&dilation)
            && weight.shape()[1] % 2 == 1
            && pad == weight.shape()[1] / 2 * dilation
        {
            dilated(x, weight, dilation)?
        } else {
            conv1d(x, weight, stride, pad, dilation, None)?
        };
        Ok(match self.weights.optional(p, "bias") {
            Some(bias) => y + bias,
            None => y,
        })
    }

    /// Bidirectional LSTM over `[1, frames, features]` → `[1, frames, 2 × hidden]`.
    fn recurrent(&self, p: &str, x: &Array) -> Result<Array> {
        let both = addmm(self.w(p, "bias")?, row(x, 0)?, self.w(p, "input_weight")?.transpose()?, None, None)?;
        let weights = self.w(p, "weights")?;
        let frames = x.shape()[1];
        #[cfg(feature = "metal")]
        if let Some(k) = &self.kernels
            && weights.shape() == [2, 256, 256, 4]
        {
            ensure!(both.shape() == [frames, 2048], "Unexpected Kokoro scan dimensions");
            return k.scan.run(&[&both, weights], &[1, frames, 512], Dtype::Float32, (512, 1, 1), (256, 1, 1), &[]);
        }
        let hidden = weights.shape()[1];
        ensure!(
            both.shape() == [frames, 8 * hidden] && weights.shape() == [2, hidden, 4 * hidden],
            "Unexpected Kokoro recurrent dimensions"
        );
        if self.batched_directions {
            return self.recurrent_batched(&both, weights, frames, hidden);
        }
        self.recurrent_plain(&both, weights, frames, hidden)
    }

    /// Align step t of the forward recurrence with step n-1-t of the reverse
    /// one. A batch of two shares dispatches but keeps states independent.
    fn recurrent_batched(&self, both: &Array, weights: &Array, frames: i32, hidden: i32) -> Result<Array> {
        let halves = both.split_equal(2, 1)?;
        let backward = halves[1].flip(Axes::Axis(0))?;
        let aligned = mlx_rs::ops::stack(&[&halves[0], &backward], 1)?.reshape(&[frames * 2, 1, 4 * hidden])?;
        let steps = aligned.split_equal(frames, 0)?;
        let outputs = self.scan(&steps, weights, hidden)?;
        let directions = concatenate(&outputs, 1)?.split_equal(2, 0)?;
        Ok(concatenate(&[&directions[0], &directions[1].flip(Axes::Axis(1))?], 2)?)
    }

    /// The `scan` kernel's recurrence, one MLX step per frame and direction.
    fn recurrent_plain(&self, both: &Array, weights: &Array, frames: i32, hidden: i32) -> Result<Array> {
        let mut directions = Vec::with_capacity(2);
        for d in 0..2 {
            let recurrent = row(weights, d)?;
            let mut steps = span(both, 1, d * 4 * hidden..(d + 1) * 4 * hidden)?.split_equal(frames, 0)?;
            if d == 1 {
                steps.reverse();
            }
            let mut outputs = self.scan(&steps, &recurrent, hidden)?;
            if d == 1 {
                outputs.reverse();
            }
            directions.push(concatenate(&outputs, 0)?);
        }
        Ok(concatenate(&directions, 1)?.expand_dims(0)?)
    }

    /// One state per direction. A leading batch axis lets MLX evaluate both
    /// matrix products and all gate operations together at each step.
    fn scan(&self, steps: &[Array], weights: &Array, hidden: i32) -> Result<Vec<Array>> {
        let mut state = if weights.ndim() == 3 { zeros::<f32>(&[2, 1, hidden])? } else { zeros::<f32>(&[1, hidden])? };
        let mut cell = state.clone();
        let mut outputs = Vec::with_capacity(steps.len());
        for (step, projected) in steps.iter().enumerate() {
            (state, cell) = self.cell_step(projected, &state.matmul(weights)?, &cell, hidden)?;
            outputs.push(state.clone());
            // Start device work halfway through each batch while keeping
            // the same synchronous boundary and graph length limit.
            #[cfg(test)]
            if self.early_scan && step % 64 == 31 && step + 1 < steps.len() {
                async_eval([&state, &cell])?;
            }
            if step % 64 == 63 {
                eval([&state, &cell])?;
            }
        }
        Ok(outputs)
    }

    fn cell_step(&self, projected: &Array, recurrent: &Array, cell: &Array, hidden: i32) -> Result<(Array, Array)> {
        #[cfg(feature = "metal")]
        if let Some(kernel) = self.kernels.as_ref().and_then(|k| k.cell.as_ref())
            && let Some(pair) = kernel.try_run(projected, recurrent, cell)?
        {
            return Ok(pair);
        }
        let v = projected + recurrent;
        let (input, forget, candidate, output) = self.gates(&v, hidden)?;
        let cell = forget * cell + input * tanh(bound(&candidate, 10.0)?)?;
        let state = output * tanh(bound(&cell, 10.0)?)?;
        Ok((state, cell))
    }

    fn gates(&self, v: &Array, hidden: i32) -> Result<(Array, Array, Array, Array)> {
        #[cfg(test)]
        if self.separate_gates {
            let g = v.split_equal(4, -1)?;
            return Ok((sigmoid(&g[0])?, sigmoid(&g[1])?, g[2].clone(), sigmoid(&g[3])?));
        }
        // One sigmoid dispatch for all three gates. The candidate uses
        // the original, unsquashed third quarter of the projection.
        let g = sigmoid(v)?.split_equal(4, -1)?;
        let candidate = span(v, -1, 2 * hidden..3 * hidden)?;
        Ok((g[0].clone(), g[1].clone(), candidate, g[3].clone()))
    }

    /// ALBERT text encoder.
    fn bert(&self, job: &CancelToken, ids: &Array) -> Result<Array> {
        let embeddings = "bert.embeddings";
        let tokens = take_axis(self.w(embeddings, "word_embeddings.weight")?, ids, 0)?;
        let positions = span(self.w(embeddings, "position_embeddings.weight")?, 0, ..ids.shape()[1])?;
        let types = row(self.w(embeddings, "token_type_embeddings.weight")?, 0)?;
        let normalized = self.layer_norm(&format!("{embeddings}.LayerNorm"), &(tokens + positions + types), 1e-12)?;
        let mut x = self.linear("bert.encoder.embedding_hidden_mapping_in", &normalized)?;
        let layer = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let attention = format!("{layer}.attention");
        let bert = &self.config.plbert;
        let head = bert.hidden_size / bert.num_attention_heads;
        let scale = (head as f32).sqrt().recip();
        for i in 0..bert.num_hidden_layers {
            let project =
                |name: &str| -> Result<Array> { heads(&self.linear(&format!("{attention}.{name}"), &x)?, head) };
            let (q, k, v) = (project("query")?, project("key")?, project("value")?);
            let y = scaled_dot_product_attention(&q, &k, &v, scale, None::<ScaledDotProductAttentionMask>, None)?;
            x = self.layer_norm(
                &format!("{attention}.LayerNorm"),
                &(self.linear(&format!("{attention}.dense"), &merge(&y)?)? + &x),
                1e-12,
            )?;
            let f = self.linear(&format!("{layer}.ffn"), &x)?;
            let cubic = &f + (&f * 0.044715f32) * &f * &f;
            let gelu = (&f * 0.5f32) * (tanh(cubic * 0.797_884_6_f32)? + 1.0f32);
            let out = self.linear(&format!("{layer}.ffn_output"), &gelu)? + &x;
            x = self.layer_norm(&format!("{layer}.full_layer_layer_norm"), &out, 1e-12)?;
            if i % 6 == 5 {
                job.check()?;
                async_eval([&x])?;
            }
        }
        self.linear("bert_encoder", &x)
    }

    /// Adaptive instance norm: scale and shift from the style vector.
    fn normalize(&self, p: &str, x: &Array, style: &Array, axis: i32) -> Result<Array> {
        let params = self.linear(&format!("{p}.fc"), style)?.split_equal(2, -1)?;
        let normalized = (x - x.mean_axis(axis, true)?) / (x.var_axis(axis, true, None)? + 1e-5f32).sqrt()?;
        Ok((&params[0] + 1.0f32) * normalized + &params[1])
    }

    fn durations(&self, input: &Array, style: &Array) -> Result<Array> {
        let speaker = broadcast_to(style, &[1, input.shape()[1], self.config.style_dim])?;
        let mut x = concatenate(&[input, &speaker], 2)?;
        for i in (0..self.config.n_layer).map(|layer| 2 * layer) {
            let p = "predictor.text_encoder.lstms";
            x = self.recurrent(&indexed(p, i), &x)?;
            x = self.normalize(&indexed(p, i + 1), &x, style, 2)?;
            x = concatenate(&[&x, &speaker], 2)?;
        }
        Ok(x)
    }

    /// Frames per phoneme: the expected duration divided by `speed`, rounded
    /// and bounded to `1..=100`, as in the reference pipeline.
    fn frames(&self, x: &Array, speed: f32) -> Result<Vec<i32>> {
        let state = self.recurrent("predictor.lstm", x)?;
        let logits = self.linear("predictor.duration_proj.linear_layer", &state)?;
        let mut expected = sigmoid(&logits)?.sum_axis(-1, None)?;
        if speed != 1.0 {
            expected /= speed;
        }
        let counts = expected.round(None)?;
        let counts = counts.try_as_slice::<f32>()?;
        let mut frames = Vec::with_capacity(counts.len());
        for &count in counts {
            ensure!(count.is_finite(), "Nonfinite phoneme length");
            frames.push((count as i32).clamp(1, MAX_PHONEME_FRAMES));
        }
        Ok(frames)
    }

    /// Repeat each phoneme index for its number of frames.
    fn alignment(frames: &[i32], speed: f32) -> Result<Vec<i32>> {
        let limit = (MAX_FRAMES as f32 / speed.min(1.0)).ceil() as usize;
        let mut index = Vec::new();
        for (phoneme, &count) in frames.iter().enumerate() {
            index.extend(std::iter::repeat_n(phoneme as i32, count as usize));
            ensure!(index.len() <= limit, "Phrase exceeds 45 seconds");
        }
        Ok(index)
    }

    /// Residual AdaIN block, optionally upsampling time by two.
    fn residual(&self, p: &str, x: &Array, style: &Array, up: bool) -> Result<Array> {
        let part = |name: &str| format!("{p}.{name}");
        let mut y = leaky(&self.normalize(&part("norm1"), x, style, 1)?, 0.2)?;
        if up {
            let pool = conv_transpose1d(&y, self.w(&part("pool"), "weight")?, 2, 0, 1, 0, x.shape()[2])?;
            y = span(&pool, 1, 1..)? + self.w(&part("pool"), "bias")?;
        }
        y = self.conv(&part("conv1"), &y, 1, 1, 1)?;
        y = self.conv(&part("conv2"), &leaky(&self.normalize(&part("norm2"), &y, style, 1)?, 0.2)?, 1, 1, 1)?;
        let mut skip = if up { repeat_axis::<f32>(x, 2, 1)? } else { x.clone() };
        if skip.shape()[2] != y.shape()[2] {
            skip = self.conv(&part("conv1x1"), &skip, 0, 1, 1)?;
        }
        Ok((y + skip) / 2f32.sqrt())
    }

    /// Pitch or energy contour.
    fn prosody(&self, p: &str, x: &Array, style: &Array) -> Result<Array> {
        let mut x = x.clone();
        for i in 0..3 {
            x = self.residual(&indexed(p, i), &x, style, i == 1)?;
        }
        self.conv(&format!("{p}_proj"), &x, 0, 1, 1)
    }

    fn text(&self, ids: &Array) -> Result<Array> {
        let mut x = take_axis(self.weights.tensor("text_encoder.embedding.weight")?, ids, 0)?;
        let pad = self.config.text_encoder_kernel_size / 2;
        for i in 0..self.config.n_layer {
            let p = indexed("text_encoder.cnn", i);
            let convolved = self.conv(&format!("{p}.0"), &x, pad, 1, 1)?;
            x = leaky(&self.layer_norm(&format!("{p}.1"), &convolved, 1e-5)?, 0.2)?;
        }
        self.recurrent("text_encoder.lstm", &x)
    }

    /// Short-time spectrum of the sine-plus-noise excitation, as magnitude and
    /// phase stacked along the frequency axis.
    fn harmonics(&self, pitch: &Array) -> Result<Array> {
        let hop = self.config.source_hop();
        let samples = pitch.shape()[1] * hop;
        let harmonics = arange::<_, i32>(1, HARMONICS + 1, None)?;
        let cycles = (pitch * harmonics / self.config.sample_rate as f32) % 1f32;
        let phase = cumsum(&cycles, 1, None, None)? * 2f32 * PI * hop as f32;
        let noise = random::normal::<f32>(&[1, samples, HARMONICS][..], None, None, None)?;
        let linear = "decoder.generator.m_source.l_linear";
        let (weight, bias) = (self.w(linear, "weight")?, self.w(linear, "bias")?);
        // Keep the separate interpolation and sine operations on both
        // devices. Fusing them changes the phase at high harmonics.
        let signal = self.source(&phase, pitch, &noise, weight, bias)?;
        let (n_fft, stft_hop) = (self.config.istftnet.gen_istft_n_fft, self.config.istftnet.gen_istft_hop_size);
        let half = n_fft / 2;
        let leading = take_axis(&signal, arange::<_, i32>(half, 0, -1)?, 0)?;
        let trailing = take_axis(&signal, arange::<_, i32>(samples - 2, samples - 2 - half, -1)?, 0)?;
        let mirrored = concatenate(&[&leading, &signal, &trailing], 0)?;
        let windows = mirrored.as_strided(&[samples / stft_hop + 1, n_fft][..], &[i64::from(stft_hop), 1][..], 0)?;
        let spectrum = rfft(windows * self.weights.tensor("window")?, None, None)?;
        let angles = atan2(spectrum.imag()?, spectrum.real()?)?;
        Ok(concatenate(&[spectrum.abs()?, angles], 1)?.expand_dims(0)?)
    }

    /// Interpolate the frame-rate phases to the sample
    /// rate, add noise and merge the harmonics.
    fn source(&self, phase: &Array, pitch: &Array, noise: &Array, weight: &Array, bias: &Array) -> Result<Array> {
        let frames = pitch.shape()[1];
        let hop = self.config.source_hop();
        let samples = frames * hop;
        let (mut left, mut right, mut frame) = (vec![], vec![], vec![]);
        let (mut frac, mut rest) = (vec![], vec![]);
        for i in 0..samples {
            let x = (i as f32 * (1.0 / hop as f32) + 0.5 / hop as f32 - 0.5).max(0.0);
            let l = x as i32;
            left.push(l);
            right.push((l + 1).min(frames - 1));
            frac.push(x - l as f32);
            rest.push(1.0 - (x - l as f32));
            frame.push(i / hop);
        }
        let n = &[samples][..];
        let (left, right, frame) =
            (Array::from_slice(&left, n), Array::from_slice(&right, n), Array::from_slice(&frame, n));
        let (frac, rest) = (Array::from_slice(&frac, &[samples, 1]), Array::from_slice(&rest, &[samples, 1]));
        let phase = phase.reshape(&[frames, HARMONICS])?;
        let angle = take_axis(&phase, &left, 0)? * &rest + take_axis(&phase, &right, 0)? * &frac;
        let voiced = take_axis(&pitch.reshape(&[frames, 1])?, &frame, 0)?.gt(Array::from_f32(VOICED_HZ))?;
        let noise = noise.reshape(&[samples, HARMONICS])?;
        let excitation = select(&voiced, &noise * 0.003f32 + sin(&angle)? * 0.1f32, &noise * (0.1f32 / 3.0))?;
        Ok(tanh(addmm(bias, &excitation, weight.transpose()?, None, None)?)?.reshape(n)?)
    }

    /// Apply Snake and the following same-length residual convolution.
    fn activated_conv(
        &self,
        p: &str,
        x: &Array,
        affine: &Array,
        alpha: &Array,
        dilation: i32,
        long_form: bool,
    ) -> Result<Array> {
        #[cfg(not(feature = "metal"))]
        let _ = long_form;
        let weight = self.w(p, "weight")?;
        let pad = weight.shape()[1] / 2 * dilation;
        let c = x.shape()[2];
        ensure!(
            affine.size() == 2 * c as usize && alpha.size() == c as usize,
            "Unexpected Kokoro normalization dimensions"
        );
        #[cfg(feature = "metal")]
        if let Some(k) = self.kernels.as_ref().filter(|_| c == 128 || c == 256) {
            let frames = x.shape()[1];
            let tile = if c == 128 { 64 } else { 32 };
            let n = (frames + tile - 1) / tile;
            let template = [("C", TemplateArg::Int(c)), ("TILE", TemplateArg::Int(tile))];
            let partials = k.moments.run(&[x], &[n, 2 * c], Dtype::Float32, (c, n, 1), (128, 1, 1), &template)?;
            let stats = partials.sum_axis(0, None)?;
            let inputs = [x, &stats, affine, alpha];
            let limit = window_dilation_limit(long_form);
            #[cfg(test)]
            let limit = self.window_dilation.unwrap_or(limit);
            if dilation <= limit
                && let Some(bias) = self.weights.optional(p, "bias")
                && let Some(result) = super::windows::try_run(&k.window_snake, inputs, weight, bias, dilation)?
            {
                return Ok(result);
            }
            let signal = k.snake.run(
                &inputs,
                x.shape(),
                Dtype::Float32,
                (frames * c, 1, 1),
                (256, 1, 1),
                &[("C", TemplateArg::Int(c))],
            )?;
            return self.conv(p, &signal, pad, 1, dilation);
        }
        self.conv(p, &Self::activation_plain(x, affine, alpha)?, pad, 1, dilation)
    }

    /// The `moments` and `snake` kernels in plain MLX.
    pub(super) fn activation_plain(x: &Array, affine: &Array, alpha: &Array) -> Result<Array> {
        let c = x.shape()[2];
        let mean = x.mean_axis(1, true)?;
        let variance = maximum((x * x).mean_axis(1, true)? - &mean * &mean, Array::from_f32(0.0))?;
        let normalized = (x - &mean) * (variance + 1e-5f32).rsqrt()?;
        let (scale, shift) = (span(affine, 0, ..c)?, span(affine, 0, c..)?);
        let v = normalized * (scale + 1f32) + shift;
        let alpha = alpha.reshape(&[c])?;
        let s = sin(&alpha * &v)?;
        Ok(&v + &s * &s / &alpha)
    }

    /// Dilated residual convolutions with snake activations.
    fn block(
        &self,
        schedule: &mut BlockSchedule<'_>,
        p: &str,
        x: &Array,
        style: &Array,
        dilations: &[i32],
    ) -> Result<Array> {
        let (job, long_form) = (schedule.job, schedule.long_form);
        let count = dilations.len() as i32;
        let params = self.linear(p, style)?.reshape(&[2 * count, -1])?;
        if self.cpu {
            match x.shape() {
                [1, _, 128] => return Block::<128>::new(&self.weights, p, &params, dilations)?.apply(job, x),
                [1, _, 256] => return Block::<256>::new(&self.weights, p, &params, dilations)?.apply(job, x),
                _ => {}
            }
        }
        let mut x = x.clone();
        for (i, &dilation) in (0..count).zip(dilations) {
            job.check()?;
            let convolved = self.activated_conv(
                &format!("{p}.first.{i}"),
                &x,
                &row(&params, 2 * i)?,
                self.weights.tensor(&format!("{p}.alpha1.{i}"))?,
                dilation,
                long_form,
            )?;
            x = &x
                + self.activated_conv(
                    &format!("{p}.second.{i}"),
                    &convolved,
                    &row(&params, 2 * i + 1)?,
                    self.weights.tensor(&format!("{p}.alpha2.{i}"))?,
                    1,
                    long_form,
                )?;
            schedule.checkpoint(&x, i == count - 1)?;
        }
        Ok(x)
    }

    fn expand(&self, x: &Array, noise: &Array, up: &str, stage: usize, long_form: bool) -> Result<Array> {
        let net = &self.config.istftnet;
        let rate = net.upsample_rates[stage];
        let size = net.upsample_kernel_sizes[stage];
        let last = stage + 1 == net.upsample_rates.len();
        #[cfg(not(feature = "metal"))]
        let _ = long_form;
        let weights = self.w(up, "weight")?;
        let bias = self.w(up, "bias")?;
        let expanded = if self.projected_upsampling && size == 2 * rate && weights.shape()[1] == size {
            let projected = project(x, weights)?;
            // Both stages use the original phrase length, before any expansion.
            #[cfg(all(test, feature = "metal"))]
            let long_form = self.fused_mix.unwrap_or(long_form);
            #[cfg(feature = "metal")]
            if long_form
                && let Some(k) = &self.kernels
                && let Some(mixed) = k.mixer.try_run(&projected, bias, noise, rate, last)?
            {
                return Ok(mixed);
            }
            overlap_blocks(&projected, rate, weights.shape()[2])?
        } else {
            conv_transpose1d(x, weights.transpose()?, rate, (size - rate) / 2, None, None, None)?
        };
        let mut expanded = expanded + bias;
        if last {
            expanded = concatenate(&[&zeros::<f32>(&[1, 1, expanded.shape()[2]])?, &expanded], 1)?;
        }
        Ok(expanded + noise)
    }

    /// HiFi-GAN style generator ending in an inverse short-time Fourier transform.
    fn vocoder(&self, job: &CancelToken, x: &Array, pitch: &Array, style: &Array, max_samples: i32) -> Result<Array> {
        let har = self.harmonics(pitch)?;
        let mut schedule = BlockSchedule {
            job,
            long_form: x.shape()[1] >= LONG_FORM_FRAMES,
            pipeline: self.pipeline_blocks,
            pending: None,
        };
        let p = "decoder.generator";
        let net = &self.config.istftnet;
        let stages = net.upsample_rates.len();
        let kernels = net.resblock_kernel_sizes.len() as i32;
        // Each stage consumes the activated mean of the previous branches.
        let mut x = leaky(x, 0.1)?;
        for stage in 0..stages {
            let last = stage + 1 == stages;
            let slope = if last { 0.01 } else { 0.1 };
            let later: i32 = net.upsample_rates[stage + 1..].iter().product();
            let (pad, stride) = if last { (0, 1) } else { ((later + 1) / 2, later) };
            let i = stage as i32;
            let noise = self.conv(&indexed(&format!("{p}.noise_convs"), i), &har, pad, stride, 1)?;
            let noise =
                self.block(&mut schedule, &indexed(&format!("{p}.noise_res"), i), &noise, style, &NOISE_DILATIONS)?;
            let up = indexed(&format!("{p}.ups"), i);
            x = self.expand(&x, &noise, &up, stage, schedule.long_form)?;
            let name = |j| indexed(&format!("{p}.resblocks"), i * kernels + j);
            let dilations = &net.resblock_dilation_sizes;
            let helpers = cpu::helper_count(self.block_helpers, x.size());
            if helpers > 0 && net.resblock_kernel_sizes == [3, 7, 11] && matches!(x.shape(), [1, _, 128 | 256]) {
                job.check()?;
                let names = [name(0), name(1), name(2)];
                let [a, b, c] = names.each_ref().map(|p| self.linear(p, style));
                let params = [a?, b?, c?];
                let sum = if x.shape()[2] == 128 {
                    Block::<128>::sum(job, &self.weights, &names, &params, dilations, &x, helpers)?
                } else {
                    Block::<256>::sum(job, &self.weights, &names, &params, dilations, &x, helpers)?
                };
                x = leaky(&(sum / kernels as f32), slope)?;
                continue;
            }
            let mut branch = |j: i32| self.block(&mut schedule, &name(j), &x, style, &dilations[j as usize]);
            #[cfg(all(test, feature = "metal"))]
            if let Some(merge) = self.kernels.as_ref().and_then(|k| k.merge.as_ref()) {
                assert_eq!(kernels, 3);
                x = merge.run([&branch(0)?, &branch(1)?, &branch(2)?], last)?;
                continue;
            }
            let mut sum = branch(0)?;
            for j in 1..kernels {
                sum += branch(j)?;
            }
            x = leaky(&(sum / kernels as f32), slope)?;
        }
        schedule.wait()?;
        job.check()?;
        let post = format!("{p}.conv_post");
        let pad = self.w(&post, "weight")?.shape()[1] / 2;
        let post = self.conv(&post, &x, pad, 1, 1)?;
        let spectra = post.transpose_axes(&[0, 2, 1])?.split_equal(2, 1)?;
        let (magnitude, phase) = (exp(&spectra[0])?, sin(&spectra[1])?);
        let hop = net.gen_istft_hop_size;
        let samples = (magnitude.shape()[2] - 1) * hop;
        ensure!(
            samples > 0 && samples <= max_samples && magnitude.shape()[1] == self.config.bins(),
            "Invalid Kokoro audio length"
        );
        #[cfg(feature = "metal")]
        if let Some(k) = &self.kernels {
            return k.overlap.run(
                &[&magnitude, &phase, self.weights.tensor("basis")?, self.weights.tensor("window")?],
                &[samples],
                Dtype::Float32,
                (160 * ((samples + 159) / 160), 1, 1),
                (160, 1, 1),
                &[],
            );
        }
        self.overlap_plain(&magnitude, &phase)
    }

    /// The `overlap` kernel: inverse real DFT of each frame, Hann window,
    /// overlap-add and normalization by the summed squared window, with the
    /// centering padding removed.
    fn overlap_plain(&self, magnitude: &Array, phase: &Array) -> Result<Array> {
        let (n_fft, hop) = (self.config.istftnet.gen_istft_n_fft, self.config.istftnet.gen_istft_hop_size);
        let frames = magnitude.shape()[2];
        let samples = (frames - 1) * hop;
        let basis = self.weights.tensor("basis")?;
        let (real_basis, imaginary_basis) = (basis.index((.., .., 0)), basis.index((.., .., 1)));
        let real = (magnitude * cos(phase)?).squeeze_axes(&[0])?.transpose()?;
        let imaginary = (magnitude * sin(phase)?).squeeze_axes(&[0])?.transpose()?;
        let window = self.weights.tensor("window")?;
        let shapes = real.matmul(real_basis.transpose()?)? + imaginary.matmul(imaginary_basis.transpose()?)?;
        let shapes = (shapes * window).reshape(&[frames, n_fft / hop, hop])?;
        let chunks = n_fft / hop;
        let mut sum: Option<Array> = None;
        for c in 0..chunks {
            // Chunk `c` of frame `f` lands on output row `f + c`.
            let mut parts = Vec::with_capacity(3);
            if c > 0 {
                parts.push(zeros::<f32>(&[c, hop])?);
            }
            parts.push(shapes.index((.., c, ..)));
            if c + 1 < chunks {
                parts.push(zeros::<f32>(&[chunks - 1 - c, hop])?);
            }
            let piece = concatenate(&parts, 0)?;
            sum = Some(match sum {
                Some(total) => total + piece,
                None => piece,
            });
        }
        let total = sum.ok_or_else(|| crate::error::Error::invalid("Kokoro n_fft is smaller than its hop"))?;
        let total = total.reshape(&[(frames + chunks - 1) * hop])?;
        // Squared-window envelope of the frames that exist.
        let squared: Vec<f32> = super::checkpoint::window(n_fft as usize).iter().map(|w| w * w).collect();
        let half = n_fft / 2;
        let mut envelope = vec![0.0; samples as usize];
        for frame in 0..frames {
            let start = frame * hop - half;
            let lo = start.max(0);
            let hi = (start + n_fft).min(samples);
            if lo < hi {
                let source = &squared[(lo - start) as usize..(hi - start) as usize];
                for (dest, value) in envelope[lo as usize..hi as usize].iter_mut().zip(source) {
                    *dest += value;
                }
            }
        }
        Ok(span(&total, 0, half..half + samples)? / Array::from_slice(&envelope, &[samples]))
    }

    fn speak(
        &self,
        job: &CancelToken,
        ids: &Array,
        style: &Array,
        speed: f32,
        timer: &mut StageTimer,
    ) -> Result<Array> {
        let split = self.config.style_dim;
        let (s, context) = (span(style, 1, ..split)?, span(style, 1, split..)?);
        let d = self.durations(&self.bert(job, ids)?, &context)?;
        let frames = self.frames(&d, speed)?;
        timer.mark("tts.duration", &[])?;
        let index = Self::alignment(&frames, speed)?;
        let index = Array::from_slice(&index, &[index.len() as i32]);
        job.check()?;
        let shared = self.recurrent("predictor.shared", &take_axis(&d, &index, 1)?)?;
        let pitch = self.prosody("predictor.F0", &shared, &context)?;
        let noise = self.prosody("predictor.N", &shared, &context)?;
        let features = take_axis(&self.text(ids)?, &index, 1)?;
        async_eval([&pitch, &noise, &features])?;
        timer.mark("tts.prosody", &[&pitch, &noise, &features])?;
        job.check()?;
        let f = self.conv("decoder.F0_conv", &pitch, 1, 2, 1)?;
        let n = self.conv("decoder.N_conv", &noise, 1, 2, 1)?;
        let mut x = self.residual("decoder.encode", &concatenate(&[&features, &f, &n], 2)?, &s, false)?;
        let skip = self.conv("decoder.asr_res.0", &features, 0, 1, 1)?;
        for i in 0..4 {
            let input = concatenate(&[&x, &skip, &f, &n], 2)?;
            x = self.residual(&indexed("decoder.decode", i), &input, &s, i == 3)?;
        }
        async_eval([&x])?;
        timer.mark("tts.decoder", &[&x])?;
        job.check()?;
        let max_samples = index.shape()[0] * 2 * self.config.source_hop();
        self.vocoder(job, &x, &pitch, &s, max_samples)
    }

    /// Synthesize one phrase of phoneme `ids` (padded with `0` at both ends)
    /// whose phoneme count is `length`, in the voice `pack`
    /// (`[lengths, 1, 2 × style_dim]`), at `speed` × the natural pace.
    /// Returns PCM at the model's sample rate.
    pub(crate) fn synthesize(
        &self,
        job: &CancelToken,
        ids: &[i32],
        length: usize,
        pack: &Array,
        speed: f32,
    ) -> Result<Vec<f32>> {
        job.check()?;
        let n = ids.len();
        let lengths = pack.shape()[0] as usize;
        ensure!(
            (1..=self.config.max_phonemes().min(lengths)).contains(&length)
                && n >= 3
                && n <= length + 2
                && ids[0] == 0
                && ids[n - 1] == 0,
            "Invalid Kokoro phrase"
        );
        ensure!(ids.iter().all(|id| (0..self.config.n_token).contains(id)), "Invalid Kokoro phoneme");
        ensure!(speed.is_finite() && speed > 0.0, "Invalid speaking rate {speed}");
        let style = row(pack, length as i32 - 1)?;
        let mut timer = StageTimer::start();
        let audio = self.speak(job, &Array::from_slice(ids, &[1, n as i32]), &style, speed, &mut timer)?;
        eval([&audio])?;
        timer.mark("tts.vocoder", &[])?;
        job.check()?;
        Ok(audio.try_as_slice::<f32>()?.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_windows_are_reserved_for_short_phrases() {
        // Check the three native clips and either side of the four-second cutoff.
        for (samples, limit) in [(70200, 5), (95400, 5), (96000, 1), (109200, 1), (182400, 1)] {
            assert_eq!(window_dilation_limit(samples / 300 >= LONG_FORM_FRAMES), limit);
        }
    }

    #[cfg(not(feature = "metal"))]
    #[test]
    fn batched_scan_preserves_direction_and_state_across_eval_boundaries() -> Result<()> {
        mlx_rs::with_stream(&mlx_rs::Stream::cpu(), || {
            let config = Config::parse(include_bytes!("../../../tests/fixtures/kokoro/config.json"))?;
            let mut model = Kokoro::new(Tensors::new(), config, Backend::Cpu)?;
            let input = |shape: &[i32]| {
                let values: Vec<_> =
                    (0..shape.iter().product::<i32>()).map(|i| (i as f32 * 0.17).sin() * 0.4).collect();
                Array::from_slice(&values, shape)
            };
            for hidden in [3, 8] {
                let weights = input(&[2, hidden, 4 * hidden]);
                for frames in [1, 2, 31, 32, 33, 63, 64, 65, 129] {
                    let both = input(&[frames, 8 * hidden]);
                    model.early_scan = false;
                    let serial = model.recurrent_plain(&both, &weights, frames, hidden)?;
                    for early in [false, true] {
                        model.early_scan = early;
                        let batched = model.recurrent_batched(&both, &weights, frames, hidden)?;
                        assert_eq!(batched.shape(), [1, frames, 2 * hidden]);
                        let delta = batched - &serial;
                        assert!(
                            delta.try_as_slice::<f32>()?.iter().all(|x| x.abs() < 1e-5),
                            "{frames} frames, width {hidden}, early {early}"
                        );
                    }
                }
            }
            Ok(())
        })
    }

    #[cfg(not(feature = "metal"))]
    #[test]
    fn cpu_convolutions_match_mlx_at_frame_boundaries() -> Result<()> {
        fn input(shape: &[i32]) -> Array {
            let values: Vec<_> = (0..shape.iter().product::<i32>()).map(|i| (i as f32).sin()).collect();
            Array::from_slice(&values, shape)
        }

        fn compare(actual: Array, expected: Array) -> Result<()> {
            assert_eq!(actual.shape(), expected.shape());
            let diff = actual - expected;
            diff.eval()?;
            assert!(diff.try_as_slice::<f32>()?.iter().all(|v| v.abs() < 1e-4));
            Ok(())
        }

        mlx_rs::with_stream(&mlx_rs::Stream::cpu(), || {
            for frames in [1, 15, 17] {
                let x = input(&[1, frames, 4]);
                for dilation in [3, 5] {
                    let w = input(&[2, 3, 4]);
                    compare(dilated(&x, &w, dilation)?, conv1d(&x, &w, 1, dilation, dilation, None)?)?;
                }
                for rate in [6, 10] {
                    let w = input(&[4, 2 * rate, 2]);
                    let reference = conv_transpose1d(&x, w.transpose()?, rate, rate / 2, None, None, None)?;
                    compare(overlap_blocks(&project(&x, &w)?, rate, 2)?, reference)?;
                }
            }
            Ok(())
        })
    }

    #[cfg(not(feature = "metal"))]
    #[test]
    fn block_schedule_observes_cancellation_before_resubmitting() -> Result<()> {
        mlx_rs::with_stream(&mlx_rs::Stream::cpu(), || {
            let job = CancelToken::default();
            let mut schedule = BlockSchedule { job: &job, long_form: false, pipeline: true, pending: None };
            let x = zeros::<f32>(&[1, 48000, 1])? + 1.0f32;
            schedule.checkpoint(&x, true)?;
            assert!(schedule.pending.is_none());
            schedule.long_form = true;
            schedule.checkpoint(&x, false)?;
            assert!(schedule.pending.is_none());
            schedule.checkpoint(&x, true)?;
            assert!(schedule.pending.is_some());
            let y = zeros::<f32>(&[1, 48001, 1])? + 2.0f32;
            schedule.checkpoint(&y, false)?;
            assert_eq!(schedule.pending.as_ref().unwrap().shape(), y.shape());
            job.cancel();
            assert!(matches!(schedule.checkpoint(&(&y + 1.0f32), true), Err(crate::error::Error::Cancelled)));
            assert!(schedule.pending.is_none());
            schedule.pipeline = false;
            assert!(matches!(schedule.checkpoint(&y, true), Err(crate::error::Error::Cancelled)));
            Ok(())
        })
    }

    #[test]
    fn alignment_repeats_phonemes_within_the_limit() {
        assert_eq!(Kokoro::alignment(&[1, 3, 2], 1.0).unwrap(), [0, 1, 1, 1, 2, 2]);
        let long = vec![100; 19];
        assert!(Kokoro::alignment(&long, 1.0).is_err(), "1900 frames is too long at natural pace");
        assert!(Kokoro::alignment(&long, 0.5).is_ok(), "slow speech may run longer");
    }
}
