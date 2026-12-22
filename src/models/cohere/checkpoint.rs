//! Read `cohere_asr_v2` checkpoints, MLX conversions (`model.*` names, MLX layouts, often
//! quantized) and the original releases (`encoder.pre_encode.*`, `transf_decoder._decoder.*`,
//! `aux_ctc.*`, PyTorch layouts), and repack them once, in memory, into the layout the graph
//! expects: fused projections, folded batch norm and float32 alignment heads.
//!
//! The originals carry `residual_stream_scale` in their safetensors metadata. Neither the
//! Transformers reference nor the MLX port reads it, and their weights are used as stored: it
//! describes the FP8 calibration in `fp8_scales.safetensors`, which is ignored here too.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use mlx_rs::Dtype;
use mlx_rs::ops::{QuantizeOptions, concatenate, quantize, rsqrt, stack};

use super::config::{Config, Quantization};
use crate::error::{Error, Result};
use crate::runtime::mlx::{Tensors, load, typed};

/// A tensor as described by a safetensors header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub dtype: String,
    pub shape: Vec<i64>,
}

/// The weight files of a snapshot: every shard of `model.safetensors.index.json`, or
/// `model.safetensors`.
pub(crate) fn files(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&index)?)?;
        let map = json["weight_map"].as_object().ok_or_else(|| Error::checkpoint("invalid safetensors index"))?;
        let mut shards: Vec<PathBuf> = map.values().filter_map(|v| v.as_str()).map(|f| dir.join(f)).collect();
        shards.sort();
        shards.dedup();
        return Ok(shards);
    }
    Ok(vec![dir.join("model.safetensors")])
}

/// Read only the headers of the weight files.
pub(crate) fn headers(files: &[PathBuf]) -> Result<HashMap<String, Entry>> {
    use std::io::Read;
    let mut out = HashMap::new();
    for file in files {
        let mut reader = std::fs::File::open(file)?;
        let mut size = [0; 8];
        reader.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        if size > 100 << 20 {
            return Err(Error::checkpoint(format!("{} has an oversized header", file.display())));
        }
        let mut header = vec![0; size as usize];
        reader.read_exact(&mut header)?;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)?;
        for (name, info) in header {
            if name == "__metadata__" {
                continue;
            }
            let dtype = info["dtype"].as_str().unwrap_or_default().to_string();
            let shape = info["shape"].as_array().into_iter().flatten().filter_map(|d| d.as_i64()).collect();
            out.insert(name, Entry { dtype, shape });
        }
    }
    Ok(out)
}

/// Original release names, mapped to the MLX conversion's (without its `model.` prefix).
fn rename_original(key: &str) -> Option<String> {
    if key.starts_with("preprocessor.") || key.ends_with("num_batches_tracked") || key == "proj_out.weight" {
        return None;
    }
    let mut key = key.to_string();
    if key.starts_with("encoder.") {
        key = key
            .replace("encoder.pre_encode.conv.", "encoder.subsampler.layers.")
            .replace("encoder.pre_encode.out.", "encoder.subsampler.linear.")
            .replace("encoder.final_norm.", "encoder.out_norm.")
            .replace(".conv.batch_norm.", ".conv.norm.");
        for (from, to) in
            [("linear_q", "q_proj"), ("linear_k", "k_proj"), ("linear_v", "v_proj"), ("linear_out", "o_proj")]
        {
            key = key.replace(&format!(".self_attn.{from}."), &format!(".self_attn.{to}."));
        }
    } else if let Some(rest) = key.strip_prefix("transf_decoder._decoder.") {
        key = format!("decoder.{rest}");
        for (from, to) in [
            ("embedding.token_embedding", "embed_tokens"),
            ("encoder_bridge", "proj"),
            ("final_norm", "norm"),
            ("self_norm", "input_layernorm"),
            ("self_attention", "self_attn"),
            ("cross_norm", "post_attention_layernorm"),
            ("cross_attention", "encoder_attn"),
            ("ffn_norm", "final_layernorm"),
            ("ffn", "mlp"),
        ] {
            key = key.replace(&format!(".{from}."), &format!(".{to}."));
        }
    } else if let Some(rest) = key.strip_prefix("aux_ctc.heads.") {
        let (layer, tail) = rest.split_once('.')?;
        key = format!("word_timestamp_head.{layer}.{}", tail.strip_prefix("net.1.")?);
    } else {
        let rest = key.strip_prefix("aux_ctc.boundary_head.")?;
        key = format!(".{rest}");
        for (from, to) in [
            ("enc_proj", "encoder_projection"),
            ("mel_proj", "mel_projection"),
            ("pw", "pointwise_conv"),
            ("out", "classifier"),
        ] {
            key = key.replace(&format!(".{from}."), &format!(".{to}."));
        }
        key = if key == ".sub" {
            "word_boundary_head.subframe_embeddings".into()
        } else {
            format!("word_boundary_head{key}")
        };
    }
    Some(key)
}

/// Whether the checkpoint uses the original release's names.
pub(crate) fn is_original<'a>(mut names: impl Iterator<Item = &'a String>) -> bool {
    names.any(|n| n.starts_with("transf_decoder.") || n.starts_with("encoder.pre_encode."))
}

/// The checkpoint in MLX names and layouts.
fn canonical(source: Tensors) -> Result<Tensors> {
    if !is_original(source.keys()) {
        return Ok(source
            .into_iter()
            .filter_map(|(name, value)| {
                let name = name.strip_prefix("model.").map(str::to_string).or_else(|| {
                    name.starts_with("word_").then_some(name.clone()).filter(|n| !n.ends_with("num_batches_tracked"))
                })?;
                Some((name, value))
            })
            .collect());
    }
    let mut out = HashMap::with_capacity(source.len());
    for (name, value) in source {
        let Some(name) = rename_original(&name) else { continue };
        // PyTorch convolutions are [out, in, (h,) w]; MLX's are [out, (h,) w, in].
        let value = match value.ndim() {
            3 => value.transpose_axes(&[0, 2, 1])?,
            4 => value.transpose_axes(&[0, 2, 3, 1])?,
            _ => value,
        };
        out.insert(name, value);
    }
    Ok(out)
}

fn get<'a>(source: &'a Tensors, name: &str) -> Result<&'a mlx_rs::Array> {
    source.get(name).ok_or_else(|| Error::checkpoint(format!("missing tensor {name}")))
}

/// The alignment heads, as `align.ctc.*` and `align.boundary.*`, in float32.
fn alignment(source: &Tensors, config: &Config, out: &mut Tensors) -> Result<()> {
    let Some(head) = &config.model.alignment_head_config else { return Ok(()) };
    let layer = head.word_timestamp_layer;
    let Ok(weight) = get(source, &format!("word_timestamp_head.{layer}.weight")) else { return Ok(()) };
    let f32 = |a: &mlx_rs::Array| a.as_dtype(Dtype::Float32);
    out.insert("align.ctc.weight".into(), f32(&weight.reshape(&[head.vocab_size, -1])?)?);
    out.insert("align.ctc.bias".into(), f32(get(source, &format!("word_timestamp_head.{layer}.bias"))?)?);
    for (name, value) in source {
        if let Some(rest) = name.strip_prefix("word_boundary_head.") {
            out.insert(format!("align.boundary.{rest}"), f32(value)?);
        }
    }
    Ok(())
}

/// Whether the canonical tensor `name` is the weight of a linear layer worth quantizing.
fn quantizable(name: &str) -> bool {
    let Some(layer) = name.strip_suffix(".weight") else { return false };
    let last = layer.rsplit('.').next().unwrap_or_default();
    matches!(last, "qkv" | "out" | "gate_up" | "down" | "q_proj" | "k_proj" | "v_proj" | "o_proj")
        || matches!(layer, "decoder.proj" | "decoder.embed_tokens" | "encoder.subsampler.linear")
}

/// Load and repack every weight. With `quantize`, unquantized linear layers are quantized
/// (affine, `group_size` 64) as MLX conversions are.
pub(crate) fn load_weights(
    files: &[PathBuf],
    config: &Config,
    quantize_bits: Option<u8>,
    cpu_unpack_encoder: bool,
    cpu_unpack_decoder: bool,
) -> Result<Tensors> {
    #[cfg(feature = "metal")]
    let _ = (cpu_unpack_encoder, cpu_unpack_decoder);
    let mut source = HashMap::new();
    for file in files {
        source.extend(load(file)?);
    }
    let source = canonical(source)?;
    let mut out = Tensors::new();
    alignment(&source, config, &mut out)?;
    let tensor = |key: &str| get(&source, key);
    for (key, value) in &source {
        if key.starts_with("word_") {
            continue;
        }
        if let Some(i) = key.find(".conv.").filter(|_| key.starts_with("encoder.layers.")) {
            let (p, tail) = (&key[..=i], &key[i + 6..]);
            if let Some(rest) = tail.strip_prefix("pointwise_conv1.") {
                out.insert(format!("{p}first.{rest}"), value.clone());
            } else if let Some(rest) = tail.strip_prefix("pointwise_conv2.") {
                out.insert(format!("{p}last.{rest}"), value.clone());
            } else if tail == "depthwise_conv.weight" {
                let variance = tensor(&format!("{p}conv.norm.running_var"))?;
                let inverse = rsqrt(variance + typed(1e-5, variance.dtype())?)?;
                out.insert(format!("{p}conv.0"), value.squeeze_axes(&[2])?.transpose()?.contiguous()?);
                out.insert(format!("{p}conv.1"), tensor(&format!("{p}conv.depthwise_conv.bias"))?.clone());
                out.insert(format!("{p}conv.2"), tensor(&format!("{p}conv.norm.running_mean"))?.clone());
                out.insert(format!("{p}conv.3"), inverse);
                out.insert(format!("{p}conv.4"), tensor(&format!("{p}conv.norm.weight"))?.clone());
                out.insert(format!("{p}conv.5"), tensor(&format!("{p}conv.norm.bias"))?.clone());
            }
        } else if let Some(i) = key.find(".self_attn.") {
            let (p, tail) = (&key[..i + 11], &key[i + 11..]);
            if let Some(suffix) = tail.strip_prefix("q_proj.") {
                let parts = [value, tensor(&format!("{p}k_proj.{suffix}"))?, tensor(&format!("{p}v_proj.{suffix}"))?];
                out.insert(format!("{p}qkv.{suffix}"), concatenate(&parts, 0)?);
            } else if let Some(suffix) = tail.strip_prefix("o_proj.") {
                out.insert(format!("{p}out.{suffix}"), value.clone());
            } else if tail == "q_norm.weight" && key.starts_with("encoder.") {
                let norms = [value, tensor(&format!("{p}k_norm.weight"))?];
                out.insert(format!("{p}weights"), stack(&norms, 0)?);
            } else if tail.contains("_norm.") && key.starts_with("decoder.") {
                out.insert(key.to_string(), value.clone());
            }
        } else if let Some(i) = key.find(".gate_proj.") {
            let (p, suffix) = (&key[..=i], &key[i + 11..]);
            let parts = [value, tensor(&format!("{p}up_proj.{suffix}"))?];
            out.insert(format!("{p}gate_up.{suffix}"), concatenate(&parts, 0)?);
        } else if key.contains(".down_proj.") {
            out.insert(key.replacen(".down_proj.", ".down.", 1), value.clone());
        } else if !key.contains(".up_proj.") && !key.contains(".conv.norm.") {
            out.insert(key.to_string(), value.clone());
        }
    }
    if let Some(bits) = quantize_bits.filter(|_| config.model.quantization.is_none()) {
        let names: Vec<String> = out.keys().filter(|n| quantizable(n)).cloned().collect();
        let options = QuantizeOptions { group_size: Some(GROUP), bits: Some(i32::from(bits)), ..Default::default() };
        for name in names {
            let weight = &out[&name];
            if weight.ndim() != 2 || weight.shape()[1] % GROUP != 0 {
                continue;
            }
            let (packed, scales, biases) = quantize(weight, options)?;
            let layer = &name[..name.len() - ".weight".len()];
            out.insert(format!("{layer}.scales"), scales);
            if let Some(biases) = biases {
                out.insert(format!("{layer}.biases"), biases);
            }
            out.insert(name, packed);
        }
    }
    // MLX CPU can use Accelerate for f32 arithmetic. Either side of the
    // model can stay packed when memory is more important than throughput.
    #[cfg(not(feature = "metal"))]
    if let Some(q) = quantization(config, quantize_bits) {
        for tensor in out.values_mut() {
            if matches!(tensor.dtype(), Dtype::Bfloat16 | Dtype::Float16) {
                *tensor = tensor.as_dtype(Dtype::Float32)?;
            }
        }
        if cpu_unpack_encoder {
            unpack(&mut out, q, "encoder.")?;
        }
        if cpu_unpack_decoder {
            unpack(&mut out, q, "decoder.")?;
        }
    }
    Ok(out)
}

#[cfg(not(feature = "metal"))]
fn unpack(out: &mut Tensors, q: Quantization, prefix: &str) -> Result<()> {
    use mlx_rs::ops::{DequantizeOptions, dequantize};
    let names: Vec<_> = out
        .keys()
        .filter(|name| name.starts_with(prefix))
        .filter_map(|name| name.strip_suffix(".scales").map(str::to_owned))
        .collect();
    for layer in names {
        let weight = format!("{layer}.weight");
        let scales = format!("{layer}.scales");
        let biases = format!("{layer}.biases");
        let options = DequantizeOptions { group_size: Some(q.group_size), bits: Some(q.bits), ..Default::default() };
        let matrix = dequantize(get(out, &weight)?, get(out, &scales)?, get(out, &biases)?, options)?;
        out.insert(weight, matrix);
        out.remove(&scales);
        out.remove(&biases);
    }
    Ok(())
}

/// Group size of load-time quantization, as in MLX conversions.
pub(crate) const GROUP: i32 = 64;

/// The quantization the graph runs with.
pub(crate) fn quantization(config: &Config, quantize_bits: Option<u8>) -> Option<Quantization> {
    config.model.quantization.or(quantize_bits.map(|bits| Quantization { group_size: GROUP, bits: i32::from(bits) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_original_names() {
        let cases = [
            ("encoder.pre_encode.conv.0.weight", "encoder.subsampler.layers.0.weight"),
            ("encoder.pre_encode.out.bias", "encoder.subsampler.linear.bias"),
            ("encoder.final_norm.weight", "encoder.out_norm.weight"),
            ("encoder.layers.3.self_attn.linear_out.bias", "encoder.layers.3.self_attn.o_proj.bias"),
            ("encoder.layers.3.conv.batch_norm.running_var", "encoder.layers.3.conv.norm.running_var"),
            ("transf_decoder._decoder.embedding.token_embedding.weight", "decoder.embed_tokens.weight"),
            ("transf_decoder._decoder.encoder_bridge.weight", "decoder.proj.weight"),
            ("transf_decoder._decoder.final_norm.weight", "decoder.norm.weight"),
            ("transf_decoder._decoder.layers.1.ffn_norm.weight", "decoder.layers.1.final_layernorm.weight"),
            ("transf_decoder._decoder.layers.1.ffn.up_proj.weight", "decoder.layers.1.mlp.up_proj.weight"),
            (
                "transf_decoder._decoder.layers.1.cross_attention.k_norm.weight",
                "decoder.layers.1.encoder_attn.k_norm.weight",
            ),
            ("transf_decoder._decoder.layers.1.self_norm.weight", "decoder.layers.1.input_layernorm.weight"),
            ("aux_ctc.heads.8.net.1.weight", "word_timestamp_head.8.weight"),
            ("aux_ctc.boundary_head.blocks.2.pw.bias", "word_boundary_head.blocks.2.pointwise_conv.bias"),
            ("aux_ctc.boundary_head.out.weight", "word_boundary_head.classifier.weight"),
            ("aux_ctc.boundary_head.sub", "word_boundary_head.subframe_embeddings"),
        ];
        for (from, to) in cases {
            assert_eq!(rename_original(from).as_deref(), Some(to), "{from}");
        }
        assert_eq!(rename_original("preprocessor.featurizer.fb"), None);
        assert_eq!(rename_original("encoder.layers.0.conv.batch_norm.num_batches_tracked"), None);
    }

    #[test]
    fn quantizes_linear_layers_only() {
        assert!(quantizable("encoder.layers.0.self_attn.qkv.weight"));
        assert!(quantizable("decoder.embed_tokens.weight"));
        assert!(quantizable("decoder.layers.0.encoder_attn.k_proj.weight"));
        assert!(!quantizable("encoder.layers.0.conv.first.weight"));
        assert!(!quantizable("encoder.layers.0.norm_conv.weight"));
        assert!(!quantizable("align.ctc.weight"));
    }
}
