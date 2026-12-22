//! Load either Kokoro release, unmodified, and repack its tensors once, in
//! memory, into the layouts the graph expects.
//!
//! * `mlx-community/Kokoro-82M-*`: `kokoro-v1_0.safetensors` with flat names
//!   such as `decoder.generator.ups.0.weight_v`.
//! * `hexgrad/Kokoro-82M`: `kokoro-v1_0.pth`, a `torch.save` of one state dict
//!   per component (`bert`, `bert_encoder`, `predictor`, `decoder`,
//!   `text_encoder`) whose keys start with `module.`. After flattening and
//!   dropping `module.` the names and values are those of the MLX release
//!   (both hold the same float32 tensors in PyTorch layouts), so one repacking
//!   serves both, as in mlx-audio's `Model.sanitize`.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use mlx_rs::ops::{concatenate, sqrt, stack};
use mlx_rs::{Array, Dtype};

use super::config::{Config, HARMONICS};
use super::torch;
use crate::error::{Error, Result};
use crate::runtime::mlx::{Tensors, load};

/// Top-level modules of a Kokoro checkpoint.
const COMPONENTS: [&str; 5] = ["bert", "bert_encoder", "predictor", "decoder", "text_encoder"];

/// How a checkpoint is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Format {
    /// The MLX conversion.
    Safetensors,
    /// The original `torch.save` archive.
    Torch,
}

/// The weights file of a snapshot: `kokoro-v1_0.safetensors` or `kokoro-v1_0.pth`,
/// else any single top-level `*.safetensors` or `*.pth`.
pub(crate) fn weights_file(dir: &Path) -> Result<Option<(PathBuf, Format)>> {
    for (name, format) in [("kokoro-v1_0.safetensors", Format::Safetensors), ("kokoro-v1_0.pth", Format::Torch)] {
        if dir.join(name).is_file() {
            return Ok(Some((dir.join(name), format)));
        }
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let format = match path.extension().and_then(|e| e.to_str()) {
            Some("safetensors") => Format::Safetensors,
            Some("pth") => Format::Torch,
            _ => continue,
        };
        if path.is_file() {
            found.push((path, format));
        }
    }
    found.sort();
    Ok(found.into_iter().min_by_key(|(_, format)| *format != Format::Safetensors))
}

/// A float tensor from a PyTorch archive as a float32 MLX array.
pub(crate) fn array(tensor: &torch::Tensor) -> Result<Array> {
    let shape: Vec<i32> = tensor.shape.iter().map(|&n| n as i32).collect();
    Ok(Array::from_slice(&tensor.to_f32()?, &shape))
}

/// The MLX name of a PyTorch state-dict key: `bert.module.x` → `bert.x`.
pub(crate) fn torch_name(name: &str) -> String {
    name.split('.').filter(|part| *part != "module").collect::<Vec<_>>().join(".")
}

/// Every tensor of the checkpoint, under the MLX release's names, in float32.
pub(crate) fn source(path: &Path, format: Format) -> Result<Tensors> {
    let tensors: Tensors = match format {
        Format::Safetensors => load(path)?
            .into_iter()
            .map(|(name, value)| match value.dtype() {
                Dtype::Float32 => Ok((name, value)),
                _ => Ok((name, value.as_dtype(Dtype::Float32)?)),
            })
            .collect::<Result<_>>()?,
        Format::Torch => torch::read(path)?
            .iter()
            .map(|(name, tensor)| Ok((torch_name(name), array(tensor)?)))
            .collect::<Result<_>>()?,
    };
    let unknown = tensors.keys().find(|name| !COMPONENTS.iter().any(|c| name.split('.').next() == Some(*c)));
    if let Some(name) = unknown {
        return Err(Error::checkpoint(format!("{}: unexpected Kokoro tensor {name}", path.display())));
    }
    Ok(tensors)
}

/// The tensor `name` of the source checkpoint.
fn get<'a>(source: &'a Tensors, name: &str) -> Result<&'a Array> {
    source.get(name).ok_or_else(|| Error::checkpoint(format!("missing Kokoro tensor {name}")))
}

/// The periodic Hann window of the inverse STFT.
pub(crate) fn window(n_fft: usize) -> Vec<f32> {
    (0..n_fft).map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / n_fft as f64).cos()) as f32).collect()
}

/// The inverse real DFT as `[n_fft, bins, 2]`: sample `n` of a frame is
/// `Σ_k re_k·basis[n,k,0] + im_k·basis[n,k,1]`, with the DC and Nyquist bins
/// counted once and the others twice.
pub(crate) fn basis(n_fft: usize) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let mut out = Vec::with_capacity(n_fft * bins * 2);
    for n in 0..n_fft {
        for k in 0..bins {
            let weight = (if k == 0 || 2 * k == n_fft { 1.0 } else { 2.0 }) / n_fft as f64;
            let angle = 2.0 * PI * (n * k % n_fft) as f64 / n_fft as f64;
            out.push((weight * angle.cos()) as f32);
            out.push((-weight * angle.sin()) as f32);
        }
    }
    out
}

/// Each direction produces half the encoder width and stores four gates.
fn recurrent_shape(width: i32) -> Result<[Option<i32>; 2]> {
    let hidden = width / 2;
    let rows = hidden
        .checked_mul(4)
        .filter(|_| width > 0 && width % 2 == 0)
        .ok_or_else(|| Error::checkpoint("invalid bidirectional LSTM width"))?;
    Ok([Some(rows), Some(hidden)])
}

/// Check the shapes the graph relies on against the configuration.
fn validate(source: &Tensors, config: &Config) -> Result<()> {
    let expect = |name: &str, want: &[Option<i32>]| -> Result<()> {
        let shape = get(source, name)?.shape();
        let fits = shape.len() == want.len() && shape.iter().zip(want).all(|(&n, w)| w.is_none_or(|w| w == n));
        if fits {
            Ok(())
        } else {
            Err(Error::checkpoint(format!("Kokoro tensor {name} has shape {shape:?}, expected {want:?}")))
        }
    };
    let (tokens, hidden) = (Some(config.n_token), Some(config.hidden_dim));
    let bert = &config.plbert;
    expect("bert.embeddings.word_embeddings.weight", &[tokens, None])?;
    expect("bert.embeddings.position_embeddings.weight", &[Some(bert.max_position_embeddings), None])?;
    expect("bert.encoder.embedding_hidden_mapping_in.weight", &[Some(bert.hidden_size), None])?;
    expect("bert_encoder.weight", &[hidden, Some(bert.hidden_size)])?;
    expect("text_encoder.embedding.weight", &[tokens, hidden])?;
    let recurrent = recurrent_shape(config.hidden_dim)?;
    for encoder in ["text_encoder", "predictor"] {
        for suffix in ["", "_reverse"] {
            expect(&format!("{encoder}.lstm.weight_hh_l0{suffix}"), &recurrent)?;
        }
    }
    expect("predictor.duration_proj.linear_layer.weight", &[Some(config.max_dur), hidden])?;
    expect("decoder.encode.norm1.fc.weight", &[None, Some(config.style_dim)])?;
    expect("decoder.generator.m_source.l_linear.weight", &[Some(1), Some(HARMONICS)])?;
    expect("decoder.generator.conv_post.weight_v", &[Some(2 * config.bins()), None, None])
}

/// Kokoro 82M: merge LSTM directions, fold weight norm, flatten AdaIN
/// projections into one matrix per block, and add the inverse STFT tables.
pub(crate) fn kokoro(source: &Tensors, config: &Config, metal_scans: bool) -> Result<Tensors> {
    validate(source, config)?;
    let n_fft = config.istftnet.gen_istft_n_fft as usize;
    let mut out = Tensors::new();
    out.insert("window".into(), Array::from_slice(&window(n_fft), &[n_fft as i32]));
    let bins = config.bins();
    out.insert("basis".into(), Array::from_slice(&basis(n_fft), &[n_fft as i32, bins, 2]));
    for (name, value) in source {
        if name.contains("_l0") {
            if name.ends_with(".weight_ih_l0") {
                let p = &name[..=name.rfind('.').unwrap_or(0)];
                // Tiny differences in the prosody scans accumulate into
                // waveform differences. Keep those layers on plain MLX.
                let scan = metal_scans && matches!(p, "text_encoder.lstm." | "predictor.lstm.");
                lstm(source, p, value, &mut out, scan)?;
            }
            continue;
        }
        if name.ends_with("weight_g") || name.ends_with("position_ids") {
            continue;
        }
        if let Some(i) = name.find(".adain") {
            if name.contains(".adain1.0.fc.") {
                let p = &name[..=i];
                let suffix = &name[name.rfind('.').map_or(0, |dot| dot + 1)..];
                let mut parts = Vec::new();
                for j in 0..config.istftnet.resblock_kernel_sizes.len() {
                    for block in ["adain1", "adain2"] {
                        parts.push(get(source, &format!("{p}{block}.{j}.fc.{suffix}"))?);
                    }
                }
                out.insert(format!("{p}{suffix}"), concatenate(&parts, 0)?);
            }
            continue;
        }
        let key = name.replacen(".convs1.", ".first.", 1).replacen(".convs2.", ".second.", 1);
        let key = match (key.strip_suffix(".gamma"), key.strip_suffix(".beta")) {
            (Some(stem), _) => format!("{stem}.weight"),
            (_, Some(stem)) => format!("{stem}.bias"),
            _ => key,
        };
        if let Some(stem) = key.strip_suffix("weight_v") {
            let v = value.transpose_axes(&[0, 2, 1])?;
            let g = get(source, &format!("{}g", &name[..name.len() - 1]))?;
            let norm = sqrt((&v * &v).sum_axes(&[1, 2], true)?)?;
            out.insert(format!("{stem}weight"), (g * (&v / (norm + 1e-7f32))).contiguous()?);
        } else if value.ndim() == 3 && key.ends_with(".weight") {
            out.insert(key, value.transpose_axes(&[0, 2, 1])?.contiguous()?);
        } else {
            out.insert(key, value.clone());
        }
    }
    Ok(out)
}

/// Store one recurrent layout per LSTM. The Metal scan reads four gates
/// together. MLX multiplies by [input, gate × output] for each direction.
fn lstm(source: &Tensors, p: &str, forward: &Array, out: &mut Tensors, scan: bool) -> Result<()> {
    let tensor = |name: &str| get(source, &format!("{p}{name}"));
    out.insert(format!("{p}input_weight"), concatenate(&[forward, tensor("weight_ih_l0_reverse")?], 0)?);
    let forward_bias = tensor("bias_ih_l0")? + tensor("bias_hh_l0")?;
    let reverse_bias = tensor("bias_ih_l0_reverse")? + tensor("bias_hh_l0_reverse")?;
    out.insert(format!("{p}bias"), concatenate(&[forward_bias, reverse_bias], 0)?);
    let recurrent = tensor("weight_hh_l0")?;
    let hidden = recurrent.shape()[1];
    if recurrent.shape() != [4 * hidden, hidden] {
        return Err(Error::checkpoint(format!("unexpected LSTM shape {:?} at {p}", recurrent.shape())));
    }
    let both = stack(&[recurrent, tensor("weight_hh_l0_reverse")?], 0)?;
    let weights = if scan && hidden == 256 {
        both.reshape(&[2, 4, hidden, hidden])?.transpose_axes(&[0, 3, 2, 1])?.contiguous()?
    } else {
        both.transpose_axes(&[0, 2, 1])?.contiguous()?
    };
    out.insert(format!("{p}weights"), weights);
    Ok(())
}

/// Read safetensors files without MLX, for tests on machines without Metal.
#[cfg(test)]
pub(crate) mod raw {
    use std::collections::HashMap;

    /// Every float32 tensor of a safetensors file: name → (shape, values).
    /// Tensors of other types are skipped.
    pub(crate) fn safetensors(bytes: &[u8]) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        let size = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&bytes[8..8 + size]).unwrap();
        let body = &bytes[8 + size..];
        header
            .into_iter()
            .filter(|(name, entry)| name != "__metadata__" && entry["dtype"] == "F32")
            .map(|(name, entry)| {
                let shape = entry["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
                let range = entry["data_offsets"].as_array().unwrap();
                let (start, end) = (range[0].as_u64().unwrap() as usize, range[1].as_u64().unwrap() as usize);
                let data = body[start..end].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                (name, (shape, data))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    /// The tables once shipped in `assets/filters.safetensors` under `heart.`,
    /// kept as a fixture so the check outlives that file.
    #[test]
    fn stft_tables_match_the_shipped_filters() {
        let shipped: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/kokoro/stft.json")).unwrap();
        let table = |name: &str| -> Vec<f32> {
            shipped[name].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
        };
        assert!(worst(&window(20), &table("window")) <= 1e-7);
        assert!(worst(&basis(20), &table("basis")) <= 1e-7);
        // While the asset still exists, compare against its bytes as well.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/filters.safetensors");
        if let Ok(bytes) = std::fs::read(path) {
            let filters = raw::safetensors(&bytes);
            let (window_shape, shipped_window) = &filters["heart.window"];
            let (basis_shape, shipped_basis) = &filters["heart.basis"];
            assert_eq!((window_shape.as_slice(), basis_shape.as_slice()), (&[20][..], &[20, 11, 2][..]));
            assert!(worst(&window(20), shipped_window) <= 1e-7);
            assert!(worst(&basis(20), shipped_basis) <= 1e-7);
        }
    }

    #[test]
    fn recurrent_dimensions_match_the_original_checkpoint() {
        let config = Config::parse(include_bytes!("../../../tests/fixtures/kokoro/config.json")).unwrap();
        assert_eq!(recurrent_shape(config.hidden_dim).unwrap(), [Some(1024), Some(256)]);
        assert!(recurrent_shape(511).is_err());
    }

    #[cfg(not(feature = "metal"))]
    #[test]
    fn recurrent_layouts_preserve_both_directions_and_gate_order() -> Result<()> {
        mlx_rs::with_stream(&mlx_rs::Stream::cpu(), || {
            let mut source = Tensors::new();
            let zero = mlx_rs::ops::zeros::<f32>(&[1024])?;
            for (direction, suffix) in ["", "_reverse"].iter().enumerate() {
                let data = crate::runtime::mlx::iota(1024 * 256)?.reshape(&[1024, 256])?
                    + Array::from_int((direction * 1024 * 256) as i32);
                source.insert(format!("weight_hh_l0{suffix}"), data);
                source.insert(format!("bias_hh_l0{suffix}"), zero.clone());
                source.insert(format!("bias_ih_l0{suffix}"), zero.clone());
            }
            source.insert("weight_ih_l0_reverse".into(), zero.clone());
            let mut packed = Tensors::new();
            for scan in [true, false] {
                lstm(&source, "", &zero, &mut packed, scan)?;
                let w = &packed["weights"];
                let restored = if scan {
                    assert_eq!(w.shape(), [2, 256, 256, 4]);
                    w.transpose_axes(&[0, 3, 2, 1])?
                } else {
                    assert_eq!(w.shape(), [2, 256, 1024]);
                    w.transpose_axes(&[0, 2, 1])?
                };
                let restored = restored.contiguous()?;
                assert!(restored.try_as_slice::<i32>()?.iter().enumerate().all(|(i, &v)| v == i as i32));
            }
            Ok(())
        })
    }

    #[test]
    fn torch_names_drop_module() {
        assert_eq!(
            torch_name("bert.module.embeddings.word_embeddings.weight"),
            "bert.embeddings.word_embeddings.weight"
        );
        assert_eq!(torch_name("decoder.module.generator.ups.0.weight_v"), "decoder.generator.ups.0.weight_v");
        assert_eq!(torch_name("bert_encoder.module.weight"), "bert_encoder.weight");
    }

    #[test]
    fn inverse_dft_reconstructs_a_frame() {
        // A frame built from known bins comes back through the basis.
        let n_fft = 20;
        let signal: Vec<f64> = (0..n_fft).map(|n| (n as f64 * 0.7).sin() + 0.25).collect();
        let basis = basis(n_fft);
        let bins = n_fft / 2 + 1;
        let spectrum: Vec<(f64, f64)> = (0..bins)
            .map(|k| {
                signal.iter().enumerate().fold((0.0, 0.0), |(re, im), (n, x)| {
                    let a = 2.0 * PI * (n * k) as f64 / n_fft as f64;
                    (re + x * a.cos(), im - x * a.sin())
                })
            })
            .collect();
        for (n, x) in signal.iter().enumerate() {
            let y: f64 = (0..bins)
                .map(|k| {
                    let at = 2 * (n * bins + k);
                    spectrum[k].0 * f64::from(basis[at]) + spectrum[k].1 * f64::from(basis[at + 1])
                })
                .sum();
            assert!((x - y).abs() < 1e-5, "sample {n}: {x} vs {y}");
        }
        assert_eq!(window(4), [0.0, 0.5, 1.0, 0.5]);
    }
}
