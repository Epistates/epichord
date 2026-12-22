//! Batch-one `cohere_asr_v2`: a Conformer encoder and a Transformer decoder, sized by the
//! configuration, quantized (affine) or in the checkpoint's precision.
//!
//! A rolling [`Prefix`] lets live previews re-encode only the newest audio: attention keys and
//! values, convolution tails and the encoder memory of the stable frames are kept between
//! requests. Custom Metal kernels handle the shapes they were written for (rotary head sizes up
//! to 128, odd convolution kernels, any vocabulary); plain MLX operations handle the rest.

use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rs::fast::{ScaledDotProductAttentionMask, rms_norm, rope, scaled_dot_product_attention};
use mlx_rs::fft::rfft;
use mlx_rs::nn::gelu;
use mlx_rs::ops::indexing::{argmax_axis, take_axis};
use mlx_rs::ops::{
    DequantizeOptions, QuantizedMatmulOptions, abs, concatenate, conv1d, conv2d, dequantize, lt, matmul, pad, power,
    quantized_matmul, sigmoid, zeros,
};
use mlx_rs::transforms::{async_eval, eval};
use mlx_rs::{Array, Dtype, random};

use super::checkpoint;
use super::config::{Config, Quantization};
#[cfg(feature = "metal")]
use super::kernels;
use super::tables::{self, Polyphase};
use crate::error::{Error, Result, ensure};
use crate::runtime::CancelToken;
#[cfg(feature = "metal")]
use crate::runtime::mlx::Kernel;
use crate::runtime::mlx::{StageTimer, Weights, heads, iota, merge, row, silu, span, typed};
#[cfg(feature = "metal")]
use mlx_rs::fast::TemplateArg;

/// Longest transcript, in tokens.
const MAX_TOKENS: usize = 1024;
/// Most draft tokens that may be verified at once.
pub(crate) const MAX_DRAFT: usize = 128;
/// Shortest draft worth verifying in one batched pass.
const MIN_DRAFT: usize = 4;
/// Encoder frames of left context re-encoded to warm up a rolling preview.
pub(crate) const WARMUP: i32 = 16;
/// `0x1p-24`, the mel filterbank floor.
const MEL_FLOOR: f32 = 1.0 / 16_777_216.0;
/// The epsilon the rotary kernel has built in.
#[cfg(feature = "metal")]
const KERNEL_EPS: f32 = 2.441_406_2e-10;

#[derive(Clone)]
struct Kv {
    k: Array,
    v: Array,
}

/// Encoder state of the audio that stays stable between rolling previews.
#[derive(Default)]
struct Prefix {
    frames: i32,
    attention: Vec<Kv>,
    convolution: Vec<Array>,
    memory: Option<Array>,
}

/// Named tensors are resolved once for the autoregressive decoder.
/// The encoder and alignment heads use borrowed views of the same operation.
struct Linear<T> {
    weight: T,
    affine: Option<(T, T, Quantization)>,
    bias: Option<T>,
}

impl<'a> Linear<&'a Array> {
    fn lookup(weights: &'a Weights, p: &str, q: Option<Quantization>) -> Result<Self> {
        let affine = match (weights.optional(p, "scales"), q) {
            (Some(scales), Some(q)) => Some((scales, weights.param(p, "biases")?, q)),
            _ => None,
        };
        Ok(Self { weight: weights.param(p, "weight")?, affine, bias: weights.optional(p, "bias") })
    }

    // Cloning MLX handles shares the underlying tensors.
    fn into_owned(self) -> Linear<Array> {
        Linear {
            weight: self.weight.clone(),
            affine: self.affine.map(|(s, b, q)| (s.clone(), b.clone(), q)),
            bias: self.bias.cloned(),
        }
    }
}

impl<T: std::borrow::Borrow<Array>> Linear<T> {
    fn apply(&self, x: &Array) -> Result<Array> {
        let weight = self.weight.borrow();
        let affine = self.affine.as_ref().map(|(s, b, q)| (s.borrow(), b.borrow(), *q));
        let bias = self.bias.as_ref().map(|b| b.borrow());
        let out = match affine {
            // MLX CPU's packed kernel decodes each weight once per input row.
            // For a batch, unpack one projection and let Accelerate reuse it.
            // Keep single-token decoding and the Metal path fully packed.
            #[cfg(not(feature = "metal"))]
            Some((scales, biases, q)) if x.shape()[1] >= 16 => {
                let options =
                    DequantizeOptions { group_size: Some(q.group_size), bits: Some(q.bits), ..Default::default() };
                let matrix = dequantize(weight, scales, biases, options)?;
                matmul(x, matrix.t())?
            }
            Some((scales, biases, q)) => {
                let options = QuantizedMatmulOptions {
                    group_size: Some(q.group_size),
                    bits: Some(q.bits),
                    transpose: true,
                    ..Default::default()
                };
                quantized_matmul(x, weight, scales, biases, options)?
            }
            None => matmul(x, weight.t())?,
        };
        Ok(match bias {
            Some(bias) => out + bias,
            None => out,
        })
    }
}

struct DecoderWeights {
    embedding: Linear<Array>,
    layers: Vec<LayerWeights>,
    norm: Array,
}

struct LayerWeights {
    input_norm: Array,
    qkv: Linear<Array>,
    q_norm: Array,
    k_norm: Array,
    out: Linear<Array>,
    post_norm: Array,
    cross_q: Linear<Array>,
    cross_q_norm: Array,
    cross_k: Linear<Array>,
    cross_k_norm: Array,
    cross_v: Linear<Array>,
    cross_out: Linear<Array>,
    final_norm: Array,
    gate_up: Linear<Array>,
    down: Linear<Array>,
}

impl DecoderWeights {
    fn load(weights: &Weights, q: Option<Quantization>, count: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let path = |name: &str| format!("decoder.layers.{i}.{name}");
            let linear = |name: &str| Linear::lookup(weights, &path(name), q).map(Linear::into_owned);
            let norm = |name: &str| weights.param(&path(name), "weight").cloned();
            layers.push(LayerWeights {
                input_norm: norm("input_layernorm")?,
                qkv: linear("self_attn.qkv")?,
                q_norm: norm("self_attn.q_norm")?,
                k_norm: norm("self_attn.k_norm")?,
                out: linear("self_attn.out")?,
                post_norm: norm("post_attention_layernorm")?,
                cross_q: linear("encoder_attn.q_proj")?,
                cross_q_norm: norm("encoder_attn.q_norm")?,
                cross_k: linear("encoder_attn.k_proj")?,
                cross_k_norm: norm("encoder_attn.k_norm")?,
                cross_v: linear("encoder_attn.v_proj")?,
                cross_out: linear("encoder_attn.o_proj")?,
                final_norm: norm("final_layernorm")?,
                gate_up: linear("mlp.gate_up")?,
                down: linear("mlp.down")?,
            });
        }
        Ok(Self {
            embedding: Linear::lookup(weights, "decoder.embed_tokens", q)?.into_owned(),
            layers,
            norm: weights.param("decoder.norm", "weight")?.clone(),
        })
    }
}

/// Decoder caches for one transcript.
#[derive(Clone, Default)]
struct Decoder {
    own: Option<Kv>,
    cross: Option<Kv>,
}

struct Encoded {
    memory: Array,
    mask: Array,
    /// Normalized features `[1, frames + 1, mels, 1]` and the valid frame count.
    features: Array,
    length: i32,
    /// Block outputs kept for the alignment heads, by layer.
    states: HashMap<usize, Array>,
}

/// One transcription request, as validated by [`Model::recognize`].
pub(crate) struct Request<'a> {
    /// Mono PCM, starting where the previous request's suffix began.
    pub pcm: &'a [f32],
    /// Sample rate of `pcm`.
    pub rate: u32,
    /// Prompt tokens followed by draft tokens to verify.
    pub ids: &'a [i32],
    /// Number of prompt tokens at the start of `ids`.
    pub prompt: usize,
    /// Whether this is a provisional preview.
    pub partial: bool,
    /// Encoder frames already cached by the previous request.
    pub previous: usize,
    /// Encoder frames to cache for the next request.
    pub keep: usize,
    /// Also compute the alignment heads' logits.
    pub align: bool,
}

/// Logits of the alignment heads.
pub(crate) struct Alignment {
    /// `[frames, vocabulary]` word timestamp (CTC) logits, one frame per encoder frame.
    pub ctc: Vec<f32>,
    /// `[length, 2]` word start and end logits, one row per spectrogram frame.
    pub boundary: Vec<f32>,
    /// Valid spectrogram frames.
    pub length: usize,
}

/// What a recognition produced.
pub(crate) struct Recognized {
    pub tokens: Vec<i32>,
    pub alignment: Option<Alignment>,
}

struct Resampler {
    design: Polyphase,
    #[cfg(feature = "metal")]
    fir: Array,
}

/// A loaded model with its rolling encoder cache.
pub(crate) struct Model {
    config: Config,
    weights: Weights,
    decoder: DecoderWeights,
    quantization: Option<Quantization>,
    dtype: Dtype,
    window: Array,
    filters: Array,
    rotation: Array,
    resamplers: HashMap<u32, Resampler>,
    prefix: Prefix,
    #[cfg(feature = "metal")]
    kernels: Kernels,
}

#[cfg(feature = "metal")]
struct Kernels {
    resample: Kernel,
    rotary: Option<Kernel>,
    depthwise: Option<Kernel>,
    verify: Kernel,
}

fn causal(multiple_tokens: bool) -> Option<ScaledDotProductAttentionMask<'static>> {
    multiple_tokens.then_some(ScaledDotProductAttentionMask::Causal)
}

/// `1 / sqrt(d)`, rounded once to float32 like the reference.
fn attention_scale(d: i32) -> f32 {
    (1.0 / f64::from(d).sqrt()) as f32
}

impl Model {
    /// Load and repack the weights in `files`, quantizing unquantized linear layers to
    /// `quantize` bits when asked.
    pub(crate) fn load(
        files: &[PathBuf],
        config: &Config,
        quantize: Option<u8>,
        cpu_unpack_encoder: bool,
        cpu_unpack_decoder: bool,
    ) -> Result<Self> {
        let mut timer = StageTimer::start();
        let weights =
            Weights::new(checkpoint::load_weights(files, config, quantize, cpu_unpack_encoder, cpu_unpack_decoder)?)?;
        let (e, f) = (&config.model.encoder_config, &config.processor.feature_extractor);
        let dtype = weights.tensor("encoder.subsampler.layers.0.weight")?.dtype();
        let window = Array::from_slice(&tables::window(f.win_length as usize, f.n_fft as usize), &[f.n_fft]);
        let filters = tables::mel_filters(f.sampling_rate, f.n_fft, e.num_mel_bins)?;
        let frames = config.encoder_frames(f.max_audio_clip_s);
        let rotation = tables::rotation(frames, e.head_dim(), e.rope_parameters.rope_theta)?;
        eval([&window, &filters, &rotation])?;
        #[cfg(feature = "metal")]
        let kernels = {
            let d = e.head_dim();
            Kernels {
                resample: kernels::resample()?,
                rotary: (d % 4 == 0 && d / 4 <= 32 && e.rms_norm_eps == KERNEL_EPS)
                    .then(kernels::rotary)
                    .transpose()?,
                depthwise: (e.conv_kernel_size % 2 == 1 && e.conv_kernel_size <= 63)
                    .then(kernels::conformer)
                    .transpose()?,
                verify: kernels::verify()?,
            }
        };
        let quantization = checkpoint::quantization(config, quantize);
        let decoder = DecoderWeights::load(&weights, quantization, config.model.decoder_config.num_hidden_layers)?;
        timer.mark("load.asr", &[])?;
        Ok(Self {
            config: config.clone(),
            weights,
            decoder,
            quantization,
            dtype,
            window,
            filters,
            rotation,
            resamplers: HashMap::new(),
            prefix: Prefix::default(),
            #[cfg(feature = "metal")]
            kernels,
        })
    }

    /// Forget the cached audio.
    pub(crate) fn reset(&mut self) {
        self.prefix = Prefix::default();
    }

    fn w(&self, p: &str, name: &str) -> Result<&Array> {
        self.weights.param(p, name)
    }

    fn linear(&self, p: &str, x: &Array) -> Result<Array> {
        Linear::lookup(&self.weights, p, self.quantization)?.apply(x)
    }

    fn norm(&self, p: &str, x: &Array, eps: f32) -> Result<Array> {
        Ok(rms_norm(x, Some(self.w(p, "weight")?), eps)?)
    }

    fn feed_forward(&self, p: &str, x: &Array) -> Result<Array> {
        let halves = self.linear(&format!("{p}.gate_up"), x)?.split_equal(2, -1)?;
        self.linear(&format!("{p}.down"), &(silu(&halves[0])? * &halves[1]))
    }

    /// Resample to the model rate, then compute normalized log-mel features as
    /// `[1, frames + 1, mels, 1]` in the model precision. Also returns the valid frame count.
    fn frontend(&mut self, audio: Array, rate: u32) -> Result<(Array, i32)> {
        let f = self.config.processor.feature_extractor.clone();
        let mels = self.config.model.encoder_config.num_mel_bins;
        let audio = if rate == f.sampling_rate { audio } else { self.resampled(audio, rate)? };
        let n = audio.shape()[0];
        let valid = n / f.hop_length;
        ensure!(valid > 0, "Audio is too short");
        let x = if f.dither > 0.0 {
            let noise = random::normal::<f32>(&[n][..], None, None, &random::key(n as u64)?)?;
            &audio + noise * f.dither
        } else {
            audio
        };
        let padding = zeros::<f32>(&[f.n_fft / 2])?;
        let head = span(&x, 0, ..1)?;
        let rest = span(&x, 0, 1..)? - span(&x, 0, ..n - 1)? * f.preemphasis;
        let signal = concatenate(&[&padding, &head, &rest, &padding], 0)?;
        let frames = signal.as_strided(&[valid + 1, f.n_fft][..], &[i64::from(f.hop_length), 1][..], 0)?;
        let power_spectrum = abs(&rfft(frames * &self.window, None, None)?)?.square()?;
        let mel = (matmul(&self.filters, power_spectrum.transpose()?)? + MEL_FLOOR).log()?;
        let values = span(&mel, 1, ..valid)?;
        let mean = values.mean_axis(1, true)?;
        // Match MLX Python's (values - mean) ** 2. Replacing power with square
        // can shift one BF16 rounding boundary and alter subsequent cached previews.
        let centered = &values - &mean;
        let variance = power(&centered, Array::from_f32(2.0))?.sum_axis(1, true)? / (valid - 1).max(1) as f32;
        let normalized = centered / (variance.sqrt()? + 1e-5f32);
        let masked = concatenate(&[normalized.transpose()?, zeros::<f32>(&[1, mels])?], 0)?;
        Ok((masked.as_dtype(self.dtype)?.reshape(&[1, valid + 1, mels, 1])?, valid))
    }

    fn resampled(&mut self, audio: Array, rate: u32) -> Result<Array> {
        let target = self.config.processor.feature_extractor.sampling_rate;
        if let std::collections::hash_map::Entry::Vacant(slot) = self.resamplers.entry(rate) {
            let design = Polyphase::design(rate, target)
                .ok_or_else(|| Error::UnsupportedAudio(format!("cannot resample {rate} Hz to {target} Hz")))?;
            slot.insert(Resampler {
                #[cfg(feature = "metal")]
                fir: Array::from_slice(&design.table, &[design.up, design.width]),
                design,
            });
        }
        let resampler = &self.resamplers[&rate];
        let design = &resampler.design;
        let (up, down) = (i64::from(design.up), i64::from(design.down));
        let n = (i64::from(audio.shape()[0]) * up + down - 1) / down;
        // The kernel indexes the input with 32-bit `output * DOWN`.
        ensure!(n * down < i64::from(u32::MAX), "Audio too long to resample");
        let n = n as i32;
        #[cfg(not(feature = "metal"))]
        {
            // Match the Metal phase table and nearest-edge extension.
            let pcm = audio.try_as_slice::<f32>()?;
            let mut out = Vec::with_capacity(n as usize);
            for i in 0..i64::from(n) {
                let first = i * down / up - i64::from(design.radius);
                let start = (i * down % up) as usize * design.width as usize;
                let taps = &design.table[start..start + design.width as usize];
                if first >= 0 && first as usize + taps.len() <= pcm.len() {
                    let window = &pcm[first as usize..][..taps.len()];
                    out.push(crate::audio::resample::dot(window, taps));
                    continue;
                }
                let mut sum = 0.0;
                for (k, tap) in taps.iter().enumerate() {
                    let at = (first + k as i64).clamp(0, pcm.len() as i64 - 1);
                    sum = pcm[at as usize].mul_add(*tap, sum);
                }
                out.push(sum);
            }
            Ok(Array::from_slice(&out, &[n]))
        }
        #[cfg(feature = "metal")]
        {
            let template = [
                ("UP", TemplateArg::Int(design.up)),
                ("DOWN", TemplateArg::Int(design.down)),
                ("WIDTH", TemplateArg::Int(design.width)),
                ("RADIUS", TemplateArg::Int(design.radius)),
            ];
            self.kernels.resample.run(
                &[&audio, &resampler.fir],
                &[n],
                Dtype::Float32,
                (32 * n, 1, 1),
                (128, 1, 1),
                &template,
            )
        }
    }

    /// Strided convolutions that reduce the frames by the subsampling factor. `valid` shrinks
    /// with the frames.
    fn subsample(&self, mut x: Array, valid: &mut i32) -> Result<Array> {
        let e = &self.config.model.encoder_config;
        let (stride, pad) = (e.subsampling_conv_stride, (e.subsampling_conv_kernel_size - 1) / 2);
        let mut layers = vec![(0, stride, pad, 1)];
        for j in 0..e.subsampling_layers() - 1 {
            layers.push((2 + 3 * j, stride, pad, e.subsampling_conv_channels));
            layers.push((3 + 3 * j, 1, 0, 1));
        }
        for (i, stride, pad, groups) in layers {
            let p = format!("encoder.subsampler.layers.{i}");
            let pointwise = stride == 1;
            x = conv2d(&x, self.w(&p, "weight")?, (stride, stride), (pad, pad), (1, 1), groups)?
                + self.w(&p, "bias")?;
            *valid = (*valid + stride - 1) / stride;
            if x.shape()[1] > *valid {
                let mask = lt(iota(x.shape()[1])?, Array::from_int(*valid))?;
                let mask = mask.as_dtype(x.dtype())?.reshape(&[1, -1, 1, 1])?;
                x *= mask;
            }
            if pointwise || i == 0 {
                x = silu(&x)?;
            }
        }
        let t = x.shape()[1];
        self.linear("encoder.subsampler.linear", &x.transpose_axes(&[0, 1, 3, 2])?.reshape(&[1, t, -1])?)
    }

    /// Query and key heads `[1, heads, t, head_dim]`, normalized and rotated.
    fn rotate(&self, p: &str, packed: &Array, t: i32) -> Result<(Array, Array)> {
        let e = &self.config.model.encoder_config;
        let (h, d, dtype) = (e.num_attention_heads, e.head_dim(), packed.dtype());
        let start = self.prefix.frames;
        ensure!(start + t <= self.rotation.shape()[0], "Audio exceeds the rotary table");
        let rotation = span(&self.rotation, 0, start..start + t)?;
        let weights = self.w(p, "weights")?;
        #[cfg(feature = "metal")]
        if let Some(kernel) = &self.kernels.rotary {
            let template = [("T", TemplateArg::Dtype(dtype)), ("D", TemplateArg::Int(d)), ("H", TemplateArg::Int(h))];
            let qk = kernel.run(
                &[packed, weights, &rotation],
                &[2, 1, h, t, d],
                dtype,
                (2 * h * 32, t, 1),
                (128, 1, 1),
                &template,
            )?;
            return Ok((row(&qk, 0)?, row(&qk, 1)?));
        }
        // Plain MLX: per-head RMS norm, then the rotation in float32.
        let half = d / 2;
        let (cos, sin) = (span(&rotation, 1, ..half)?, span(&rotation, 1, half..)?);
        let turn = |range: std::ops::Range<i32>, which: i32| -> Result<Array> {
            let x = heads(&span(packed, 2, range)?, d)?;
            let x = rms_norm(&x, Some(&row(weights, which)?), e.rms_norm_eps)?.as_dtype(Dtype::Float32)?;
            let (a, b) = (span(&x, -1, ..half)?, span(&x, -1, half..)?);
            let out = concatenate(&[&a * &cos - &b * &sin, &b * &cos + &a * &sin], -1)?;
            Ok(out.as_dtype(dtype)?)
        };
        Ok((turn(0..h * d, 0)?, turn(h * d..2 * h * d, 1)?))
    }

    fn attention(&self, p: &str, x: &Array, mask: &Array, layer: usize, next: &mut Prefix) -> Result<Array> {
        let e = &self.config.model.encoder_config;
        let (h, d) = (e.num_attention_heads, e.head_dim());
        let t = x.shape()[1];
        let packed = self.linear(&format!("{p}.qkv"), x)?;
        ensure!(packed.shape()[2] == 3 * h * d, "Unexpected encoder attention dimensions");
        let (q, mut k) = self.rotate(p, &packed, t)?;
        let mut v = heads(&span(&packed, 2, 2 * h * d..)?, d)?;
        if self.prefix.frames > 0 {
            let cached = &self.prefix.attention[layer];
            k = concatenate(&[&cached.k, &k], 2)?;
            v = concatenate(&[&cached.v, &v], 2)?;
        }
        if next.frames > 0 {
            next.attention.push(Kv { k: span(&k, 2, ..next.frames)?, v: span(&v, 2, ..next.frames)? });
        }
        let mask = ScaledDotProductAttentionMask::Array(mask);
        let out = scaled_dot_product_attention(&q, &k, &v, attention_scale(d), mask, None)?;
        self.linear(&format!("{p}.out"), &merge(&out)?)
    }

    /// Depthwise convolution, folded batch norm and SiLU over `[1, frames, channels]`.
    fn depthwise(&self, p: &str, x: &Array) -> Result<Array> {
        let mut inputs = vec![x];
        for j in 0..6 {
            inputs.push(self.w(p, &format!("conv.{j}"))?);
        }
        let channels = x.shape()[2];
        let size = self.config.model.encoder_config.conv_kernel_size;
        #[cfg(feature = "metal")]
        if let Some(kernel) = &self.kernels.depthwise {
            let (frames, dtype) = (x.shape()[1], x.dtype());
            let template =
                [("C", TemplateArg::Int(channels)), ("K", TemplateArg::Int(size)), ("T", TemplateArg::Dtype(dtype))];
            let grid = (channels, (frames + 3) / 4, 1);
            return kernel.run(&inputs, x.shape(), dtype, grid, (128, 1, 1), &template);
        }
        let weight = inputs[1].transpose()?.reshape(&[channels, size, 1])?;
        let y = conv1d(x, &weight, None, size / 2, None, channels)? + inputs[2];
        let y = (y - inputs[3]) * inputs[4];
        silu(&(inputs[5] * y + inputs[6]))
    }

    /// The Conformer convolution module. `valid` zeroes padded frames.
    fn convolution(&self, p: &str, input: &Array, valid: &Array, layer: usize, next: &mut Prefix) -> Result<Array> {
        let first = conv1d(input, self.w(p, "first.weight")?, None, None, None, None)? + self.w(p, "first.bias")?;
        let pieces = first.split_equal(2, -1)?;
        let mut x = &pieces[0] * sigmoid(&pieces[1])? * valid;
        let reach = self.config.model.encoder_config.conv_kernel_size / 2;
        let mut left = 0;
        if self.prefix.frames > 0 {
            let tail = &self.prefix.convolution[layer];
            left = tail.shape()[1];
            x = concatenate(&[tail, &x], 1)?;
        }
        if next.frames > 0 {
            let boundary = next.frames + left - self.prefix.frames;
            next.convolution.push(span(&x, 1, (boundary - reach).max(0)..boundary)?);
        }
        let y = self.depthwise(p, &x)?;
        Ok(conv1d(span(&y, 1, left..)?, self.w(p, "last.weight")?, None, None, None, None)? + self.w(p, "last.bias")?)
    }

    fn encode(
        &mut self,
        job: &CancelToken,
        audio: Array,
        rate: u32,
        next: &mut Prefix,
        capture: &[usize],
        timer: &mut StageTimer,
    ) -> Result<Encoded> {
        let (features, length) = self.frontend(audio, rate)?;
        let mut valid_frames = length;
        let x = self.subsample(features.clone(), &mut valid_frames)?;
        timer.mark("asr.frontend", &[&x])?;
        let e = &self.config.model.encoder_config;
        // A rolling suffix warms up the resampler and mel statistics. Only the
        // right-hand context and new signal enter the Conformer layers.
        let warmup = self.prefix.frames.min(WARMUP);
        let mut x = span(&x, 1, warmup..)?;
        let size = self.prefix.frames + x.shape()[1];
        let full = lt(iota(size)?, Array::from_int(valid_frames - warmup + self.prefix.frames))?;
        let mask = full.reshape(&[1, 1, 1, size])?;
        let valid = span(&full, 0, self.prefix.frames..)?.as_dtype(x.dtype())?.reshape(&[1, -1, 1])?;
        // C++ MLX promotes untyped float scalars to f32. Keep the residual
        // path in the checkpoint precision, just like MLX Python.
        let half = typed(e.feed_forward_residual_scale, x.dtype())?;
        let eps = e.rms_norm_eps;
        let mut states = HashMap::new();
        for layer in 0..e.num_hidden_layers {
            let p = format!("encoder.layers.{layer}");
            let part = |name: &str| format!("{p}.{name}");
            let y = self.norm(&part("norm_feed_forward1"), &x, eps)?;
            x = &x + &half * self.feed_forward(&part("feed_forward1"), &y)?;
            let y = self.norm(&part("norm_self_att"), &x, eps)?;
            x = &x + self.attention(&part("self_attn"), &y, &mask, layer, next)?;
            let y = self.norm(&part("norm_conv"), &x, eps)?;
            x = &x + self.convolution(&p, &y, &valid, layer, next)?;
            let y = self.norm(&part("norm_feed_forward2"), &x, eps)?;
            x = &x + &half * self.feed_forward(&part("feed_forward2"), &y)?;
            if capture.contains(&layer) {
                states.insert(layer, x.clone());
            }
            if layer % 6 == 5 {
                job.check()?;
                async_eval([&x])?;
            }
        }
        let mut memory = self.linear("decoder.proj", &self.norm("encoder.out_norm", &x, eps)?)?;
        if let Some(cached) = self.prefix.memory.as_ref().filter(|_| self.prefix.frames > 0) {
            memory = concatenate(&[cached, &memory], 1)?;
        }
        if next.frames > 0 {
            let stable = span(&memory, 1, ..next.frames)?;
            // Materialize cache views now to avoid retaining the previous
            // utterance graph through unevaluated slices.
            let mut retained: Vec<&Array> = next.convolution.iter().collect();
            retained.extend(next.attention.iter().flat_map(|kv| [&kv.k, &kv.v]));
            retained.push(&stable);
            async_eval(retained)?;
            next.memory = Some(stable);
        }
        Ok(Encoded { memory, mask, features, length, states })
    }

    /// The word timestamp and word boundary logits of an encoded clip.
    fn alignment(&self, encoded: &Encoded) -> Result<Alignment> {
        let head =
            self.config.model.alignment_head_config.as_ref().ok_or_else(|| Error::invalid("No alignment head"))?;
        let factor = self.config.model.encoder_config.subsampling_factor;
        let length = encoded.length;
        let frames = (length + factor - 1) / factor;
        let state = |layer: usize| -> Result<Array> {
            let x = encoded.states.get(&layer).ok_or_else(|| Error::invalid("Missing encoder state"))?;
            Ok(span(x, 1, ..frames.min(x.shape()[1]))?.as_dtype(Dtype::Float32)?)
        };
        let ctc = self.linear("align.ctc", &state(head.word_timestamp_layer)?)?;
        let b = |name: &str| format!("align.boundary.{name}");
        let mut x = self.linear(&b("encoder_projection"), &state(head.word_boundary_layer)?)?;
        let width = x.shape()[2];
        let subframes = self.weights.tensor(&b("subframe_embeddings"))?;
        x = (x.reshape(&[1, -1, 1, width])? + subframes).reshape(&[1, -1, width])?;
        if x.shape()[1] < length {
            x = pad(&x, &[(0, 0), (0, length - x.shape()[1]), (0, 0)][..], None, None)?;
        }
        x = span(&x, 1, ..length)?;
        let features = span(&encoded.features, 1, ..length)?.squeeze_axes(&[3])?.as_dtype(Dtype::Float32)?;
        let conv = |x: &Array, name: &str, padding: i32, dilation: i32| -> Result<Array> {
            Ok(conv1d(x, self.w(&b(name), "weight")?, None, padding, dilation, None)? + self.w(&b(name), "bias")?)
        };
        x += conv(&features, "mel_projection", 2, 1)?;
        for (i, &dilation) in head.word_boundary_dilations.iter().enumerate() {
            let block = format!("blocks.{i}");
            let mean = x.mean_axes(&[1, 2], true)?;
            let centered = &x - &mean;
            let variance = centered.square()?.mean_axes(&[1, 2], true)?;
            let normalized = centered * (variance + 1e-5f32).rsqrt()?;
            let y = normalized * self.w(&b(&format!("{block}.norm")), "weight")?
                + self.w(&b(&format!("{block}.norm")), "bias")?;
            let y = gelu(conv(&y, &format!("{block}.conv"), dilation * (head.kernel_size / 2), dilation)?)?;
            x = &x + conv(&y, &format!("{block}.pointwise_conv"), 0, 1)?;
        }
        let boundary = conv(&x, "classifier", 0, 1)?;
        eval([&ctc, &boundary])?;
        Ok(Alignment {
            ctc: ctc.as_slice::<f32>().to_vec(),
            boundary: boundary.as_slice::<f32>().to_vec(),
            length: length as usize,
        })
    }

    fn embed(&self, ids: &Array) -> Result<Array> {
        let embedding = &self.decoder.embedding;
        let selected = |tensor: &Array| take_axis(tensor, ids, 0);
        let weight = selected(&embedding.weight)?;
        match &embedding.affine {
            Some((scales, biases, q)) => Ok(dequantize(
                weight,
                selected(scales)?,
                &selected(biases)?,
                DequantizeOptions { group_size: Some(q.group_size), bits: Some(q.bits), ..Default::default() },
            )?),
            None => Ok(weight),
        }
    }

    /// One decoder pass over `ids`, extending the caches in `layers`.
    fn decode(&self, ids: &Array, encoded: &Encoded, layers: &mut [Decoder]) -> Result<Array> {
        let c = &self.config.model.decoder_config;
        let (h, kv, d, eps) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps);
        let scale = attention_scale(d);
        let mut x = self.embed(ids)?;
        let norm = |weight: &Array, x: &Array| rms_norm(x, Some(weight), eps);
        for (w, cache) in self.decoder.layers.iter().zip(layers) {
            let packed = w.qkv.apply(&norm(&w.input_norm, &x)?)?;
            let tokens = x.shape()[1];
            let offset = cache.own.as_ref().map_or(0, |own| own.k.shape()[2]);
            let rotated = |range: std::ops::Range<i32>, weight: &Array| -> Result<Array> {
                let y = span(&packed, 2, range)?.reshape(&[1, tokens, -1, d])?;
                let y = norm(weight, &y)?.transpose_axes(&[0, 2, 1, 3])?;
                Ok(rope(y, d, false, c.rope_parameters.rope_theta, 1.0, offset, None)?)
            };
            let q = rotated(0..h * d, &w.q_norm)?;
            let mut k = rotated(h * d..(h + kv) * d, &w.k_norm)?;
            let mut v = heads(&span(&packed, 2, (h + kv) * d..)?, d)?;
            if let Some(own) = &cache.own {
                k = concatenate(&[&own.k, &k], 2)?;
                v = concatenate(&[&own.v, &v], 2)?;
            }
            cache.own = Some(Kv { k: k.clone(), v: v.clone() });
            let attended = scaled_dot_product_attention(&q, &k, &v, scale, causal(tokens > 1), None)?;
            x = &x + w.out.apply(&merge(&attended)?)?;

            let y = norm(&w.post_norm, &x)?;
            let q = norm(&w.cross_q_norm, &heads(&w.cross_q.apply(&y)?, d)?)?;
            if cache.cross.is_none() {
                let keys = w.cross_k.apply(&encoded.memory)?;
                cache.cross = Some(Kv {
                    k: norm(&w.cross_k_norm, &heads(&keys, d)?)?,
                    v: heads(&w.cross_v.apply(&encoded.memory)?, d)?,
                });
            }
            let cross = cache.cross.as_ref().ok_or_else(|| Error::invalid("Missing cross-attention cache"))?;
            let mask = ScaledDotProductAttentionMask::Array(&encoded.mask);
            let attended = scaled_dot_product_attention(&q, &cross.k, &cross.v, scale, mask, None)?;
            x = &x + w.cross_out.apply(&merge(&attended)?)?;
            let y = norm(&w.final_norm, &x)?;
            let halves = w.gate_up.apply(&y)?.split_equal(2, -1)?;
            x = &x + w.down.apply(&(silu(&halves[0])? * &halves[1]))?;
        }
        Ok(norm(&self.decoder.norm, &x)?)
    }

    /// Scores over the vocabulary for the positions of `x` from `from` on.
    fn scores(&self, x: &Array, from: i32) -> Result<Array> {
        self.decoder.embedding.apply(&span(x, 1, from..)?)
    }

    /// Decode one step and launch the argmax without waiting for it.
    fn step(&self, job: &CancelToken, encoded: &Encoded, layers: &mut [Decoder], tokens: &Array) -> Result<Array> {
        job.check()?;
        let x = self.decode(tokens, encoded, layers)?;
        let winner = argmax_axis(self.scores(&x, x.shape()[1] - 1)?, -1, None)?.as_dtype(Dtype::Int32)?;
        async_eval([&winner])?;
        Ok(winner)
    }

    /// Verify a proposed draft in one batched pass. Returns the accepted tokens and, unless the
    /// draft ended the transcript or needs a serial replay, the token that follows them.
    fn verify_draft(
        &self,
        encoded: &Encoded,
        layers: &mut [Decoder],
        request: &Request,
    ) -> Result<(Vec<i32>, Verdict)> {
        let prompt = request.prompt;
        let eos = self.config.model.eos_token_id;
        let vocabulary = self.config.model.decoder_config.vocab_size;
        let ids = Array::from_slice(request.ids, &[1, request.ids.len() as i32]);
        let x = self.decode(&ids, encoded, layers)?;
        let scores = self.scores(&x, prompt as i32 - 1)?;
        ensure!(scores.shape()[2] == vocabulary, "Unexpected vocabulary size");
        #[cfg(not(feature = "metal"))]
        let winners = argmax_axis(&scores, -1, None)?.as_dtype(Dtype::Int32)?;
        #[cfg(feature = "metal")]
        let winners = if request.partial {
            argmax_axis(&scores, -1, None)?.as_dtype(Dtype::Int32)?
        } else {
            let n = (request.ids.len() - prompt + 1) as i32;
            let template = [("V", TemplateArg::Int(vocabulary))];
            self.kernels.verify.run(&[&scores], &[n], Dtype::Int32, (n * 256, 1, 1), (256, 1, 1), &template)?
        };
        eval([&winners])?;
        let predicted = winners.try_as_slice::<i32>()?;
        let proposal = &request.ids[prompt..];
        let accepted = predicted.iter().zip(proposal).take_while(|&(&p, &q)| p != eos && p == q).count();
        let tokens = proposal[..accepted].to_vec();
        let next = predicted[accepted];
        let verdict = match next {
            next if next == eos => Verdict::Finished,
            // Close ties in the quantized batched projection need greedy replay.
            // Cross-attention keys and values depend only on the same encoded audio.
            ..0 => Verdict::Replay,
            next => {
                for layer in layers.iter_mut() {
                    if let Some(own) = &layer.own {
                        let keep = (prompt + accepted) as i32;
                        layer.own = Some(Kv { k: span(&own.k, 2, ..keep)?, v: span(&own.v, 2, ..keep)? });
                    }
                }
                Verdict::Continue(next)
            }
        };
        Ok((if matches!(verdict, Verdict::Replay) { Vec::new() } else { tokens }, verdict))
    }

    fn generate(&self, job: &CancelToken, encoded: &Encoded, request: &Request) -> Result<Vec<i32>> {
        let model = &self.config.model;
        let mut layers = vec![Decoder::default(); model.decoder_config.num_hidden_layers];
        // Accepted draft tokens count toward output length, not prompt length.
        let budget = MAX_TOKENS.min(model.decoder_config.max_position_embeddings.saturating_sub(request.prompt));
        let draft = request.ids.len() - request.prompt;
        let mut output = Vec::new();
        let mut token = None;
        // CPU finals use greedy replay. Only the Metal verifier checks
        // the winning margin before accepting a batched final.
        if draft >= MIN_DRAFT && draft < budget && (request.partial || cfg!(feature = "metal")) {
            let (accepted, verdict) = self.verify_draft(encoded, &mut layers, request)?;
            output = accepted;
            match verdict {
                Verdict::Finished => return Ok(output),
                Verdict::Replay => layers.iter_mut().for_each(|layer| layer.own = None),
                Verdict::Continue(next) => token = Some(Array::from_slice(&[next], &[1, 1])),
            }
        }
        let mut token = match token {
            Some(token) => token,
            None => {
                let prompt = &request.ids[..request.prompt];
                self.step(job, encoded, &mut layers, &Array::from_slice(prompt, &[1, prompt.len() as i32]))?
            }
        };
        while output.len() < budget {
            // Overlap GPU dispatch with host readback. On CPU, checking EOS
            // first saves a whole decoder pass on every completed request.
            #[cfg(feature = "metal")]
            let following = self.step(job, encoded, &mut layers, &token)?;
            let id = token.try_item_exact::<i32>()?;
            if id == model.eos_token_id {
                return Ok(output);
            }
            output.push(id);
            #[cfg(not(feature = "metal"))]
            let following = self.step(job, encoded, &mut layers, &token)?;
            token = following;
        }
        Err(Error::Backend(format!("transcript exceeded the {budget}-token budget")))
    }

    /// Most encoder frames the rotary table and a rolling prefix cover.
    pub(crate) fn max_frames(&self) -> usize {
        self.rotation.shape()[0] as usize
    }

    /// Transcribe `request.pcm`, continuing from the cached prefix when `request.previous`
    /// frames are cached.
    pub(crate) fn recognize(&mut self, job: &CancelToken, request: &Request) -> Result<Recognized> {
        job.check()?;
        if request.previous == 0 {
            self.prefix = Prefix::default();
        }
        let size = request.pcm.len();
        let (rate, prompt) = (request.rate, request.prompt);
        let f = &self.config.processor.feature_extractor;
        let longest = (f64::from(rate) * f.max_audio_clip_s) as usize;
        let supported = rate == f.sampling_rate || tables::ratio(rate, f.sampling_rate).is_some();
        if !supported || !(1..=longest).contains(&size) {
            return Err(Error::UnsupportedAudio(format!("{size} samples at {rate} Hz")));
        }
        let draft = request.ids.len().saturating_sub(prompt);
        let valid = prompt > 0
            && request.ids.len() >= prompt
            && draft <= MAX_DRAFT
            && request.previous == self.prefix.frames as usize
            && request.keep <= self.max_frames()
            && (request.previous == 0 || request.keep >= request.previous)
            && (!request.align || request.previous == 0)
            && (request.partial || (request.keep == 0 && request.previous == 0));
        ensure!(valid, "Invalid recognition request");
        let vocabulary = self.config.model.decoder_config.vocab_size;
        ensure!(request.ids.iter().all(|id| (0..vocabulary).contains(id)), "Invalid token");
        let capture: Vec<usize> = match (&self.config.model.alignment_head_config, request.align) {
            (Some(head), true) => vec![head.word_timestamp_layer, head.word_boundary_layer],
            _ => Vec::new(),
        };
        let mut next = Prefix { frames: request.keep as i32, ..Prefix::default() };
        let mut timer = StageTimer::start();
        let encoded =
            self.encode(job, Array::from_slice(request.pcm, &[size as i32]), rate, &mut next, &capture, &mut timer)?;
        timer.mark("asr.encoder", &[&encoded.memory])?;
        job.check()?;
        let tokens = self.generate(job, &encoded, request)?;
        timer.mark("asr.decoder", &[])?;
        job.check()?;
        let alignment = if request.align { Some(self.alignment(&encoded)?) } else { None };
        if request.align {
            timer.mark("asr.alignment", &[])?;
        }
        self.prefix = next;
        Ok(Recognized { tokens, alignment })
    }
}

/// What a draft verification decided.
enum Verdict {
    /// The draft already is the whole transcript.
    Finished,
    /// The batched pass was too close to call; decode serially from the prompt.
    Replay,
    /// Continue greedy decoding from this token.
    Continue(i32),
}
