//! Shared MLX plumbing: weights, slicing helpers, custom kernels and streams.

use std::collections::HashMap;
use std::ops::{Bound, RangeBounds};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[cfg(feature = "metal")]
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::ops::split_at_indices;
use mlx_rs::transforms::eval;
use mlx_rs::{Array, Device, Dtype, Stream, memory, with_stream};

use crate::error::{Error, Result, ensure};

// MLX 0.33 queries the GPU core count through IOKit. mlx-sys 0.7
// supplies the other frameworks but omits this link dependency.
#[cfg(feature = "metal")]
#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {}

/// Named tensors, as loaded from a checkpoint.
pub(crate) type Tensors = HashMap<String, Array>;

/// Largest buffer cache MLX may keep between requests, unless configured otherwise.
pub(crate) const DEFAULT_CACHE_LIMIT: usize = 384 * 1024 * 1024;

static CACHE_LIMIT: AtomicUsize = AtomicUsize::new(DEFAULT_CACHE_LIMIT);
static SETUP: OnceLock<std::result::Result<(), String>> = OnceLock::new();

/// CPU time charged to this worker alone, excluding MLX helper threads,
/// GPU execution and time asleep. This module builds only on macOS.
fn worker_cpu_ns() -> u64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock_id: u32) -> u64;
    }
    // SAFETY: Darwin's <time.h> defines this clock ID for the calling thread.
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) }
}

/// Diagnostic wall and worker time between materialized outputs. With profiling
/// off, leave the normal asynchronous graph and its evaluation order alone.
pub(crate) struct StageTimer(Option<(Instant, u64)>);

impl StageTimer {
    pub(crate) fn start() -> Self {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        let active = *ENABLED.get_or_init(|| std::env::var_os("EPICHORD_PROFILE").is_some_and(|v| v == "1"));
        Self(active.then(|| (Instant::now(), worker_cpu_ns())))
    }

    pub(crate) fn mark(&mut self, name: &str, outputs: &[&Array]) -> Result<()> {
        if let Some((start, cpu_start)) = self.0 {
            if !outputs.is_empty() {
                eval(outputs.iter().copied())?;
            }
            let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
            let cpu_ms = worker_cpu_ns().saturating_sub(cpu_start) as f64 / 1_000_000.0;
            eprintln!("epichord_stage {name} {wall_ms:.3} {cpu_ms:.3}");
            self.0 = Some((Instant::now(), worker_cpu_ns()));
        }
        Ok(())
    }
}

/// Read a safetensors file.
pub(crate) fn load(path: &Path) -> Result<Tensors> {
    let mut timer = StageTimer::start();
    crate::hub::verify_on_load(path)?;
    timer.mark("load.verify", &[])?;
    Ok(with_stream(&Stream::cpu(), || Array::load_safetensors(path))?)
}

/// A model's evaluated tensors.
pub(crate) struct Weights(Tensors);

impl Weights {
    /// Materialize every tensor once, so the first request is not slower.
    pub(crate) fn new(tensors: Tensors) -> Result<Self> {
        eval(tensors.values())?;
        Ok(Self(tensors))
    }

    /// The tensor called `name`.
    pub(crate) fn tensor(&self, name: &str) -> Result<&Array> {
        self.0.get(name).ok_or_else(|| Error::invalid(format!("Missing tensor {name}")))
    }

    /// The tensor `prefix.name`.
    pub(crate) fn param(&self, prefix: &str, name: &str) -> Result<&Array> {
        self.tensor(&format!("{prefix}.{name}"))
    }

    /// The tensor `prefix.name`, when the checkpoint has one.
    pub(crate) fn optional(&self, prefix: &str, name: &str) -> Option<&Array> {
        self.0.get(&format!("{prefix}.{name}"))
    }
}

/// Slice `x` along one axis. A negative axis counts from the end.
pub(crate) fn span(x: &Array, axis: i32, range: impl RangeBounds<i32>) -> Result<Array> {
    let axis = if axis < 0 { axis + x.ndim() as i32 } else { axis };
    let size = *x.shape().get(axis as usize).ok_or_else(|| Error::invalid("Invalid tensor slice"))?;
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s + 1,
        Bound::Unbounded => 0,
    };
    let stop = match range.end_bound() {
        Bound::Included(&e) => e + 1,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => size,
    };
    ensure!(0 <= start && start <= stop && stop <= size, "Invalid tensor slice");
    if start == 0 && stop == size {
        return Ok(x.clone());
    }
    let cuts = if stop == size { vec![start] } else { vec![start, stop] };
    let mut pieces = split_at_indices(x, &cuts, axis)?;
    Ok(pieces.swap_remove(1))
}

/// Row `i` of the leading axis, without that axis.
pub(crate) fn row(x: &Array, i: i32) -> Result<Array> {
    Ok(span(x, 0, i..i + 1)?.squeeze_axes(&[0])?)
}

pub(crate) fn silu(x: &Array) -> Result<Array> {
    Ok(x * mlx_rs::ops::sigmoid(x)?)
}

/// `[1, t, h * size]` → `[1, h, t, size]`.
pub(crate) fn heads(x: &Array, size: i32) -> Result<Array> {
    Ok(x.reshape(&[1, x.shape()[1], -1, size])?.transpose_axes(&[0, 2, 1, 3])?)
}

/// `[1, h, t, size]` → `[1, t, h * size]`.
pub(crate) fn merge(x: &Array) -> Result<Array> {
    Ok(x.transpose_axes(&[0, 2, 1, 3])?.reshape(&[1, x.shape()[2], -1])?)
}

/// A scalar in a given precision, for arithmetic that must not promote.
pub(crate) fn typed(value: f32, dtype: Dtype) -> Result<Array> {
    Ok(Array::from_f32(value).as_dtype(dtype)?)
}

/// `[0, 1, …, n)` as int32.
pub(crate) fn iota(n: i32) -> Result<Array> {
    Ok(mlx_rs::ops::arange::<_, i32>(0, n, 1)?)
}

#[cfg(feature = "metal")]
/// Thread count of a Metal dispatch.
pub(crate) type Grid = (i32, i32, i32);

#[cfg(feature = "metal")]
/// A single-output custom Metal kernel.
pub(crate) struct Kernel(MetalKernel);

#[cfg(feature = "metal")]
impl Kernel {
    pub(crate) fn new(name: &str, inputs: &[&str], output: &str, source: &str) -> Result<Self> {
        let options = MetalKernelOptions { ensure_row_contiguous: true, ..Default::default() };
        Ok(Self(MetalKernel::new(name, inputs, &[output], source, options)?))
    }

    /// Launch over `grid` threads in groups of `group`, producing one array.
    pub(crate) fn run(
        &self,
        inputs: &[&Array],
        shape: &[i32],
        dtype: Dtype,
        grid: Grid,
        group: Grid,
        template: &[(&str, TemplateArg)],
    ) -> Result<Array> {
        let output = MetalKernelOutput { shape: shape.to_vec(), dtype };
        let options = MetalKernelApplyOptions {
            template_args: template.iter().map(|(name, arg)| (name.to_string(), *arg)).collect(),
            ..Default::default()
        };
        // SAFETY: each call site sizes its grid so that every thread reads inside
        // its inputs and writes a distinct element of the single output, and the
        // output shape and dtype match what the kernel body stores.
        let mut outputs = unsafe { self.0.apply(inputs, &[output], grid, group, options)? };
        Ok(outputs.remove(0))
    }
}

/// Run `body` with a private MLX stream as this thread's default. MLX streams
/// and cached tensors stay confined to the thread that created them.
pub(crate) fn on_device(body: &mut dyn FnMut()) {
    #[cfg(feature = "metal")]
    let device = Device::gpu();
    #[cfg(not(feature = "metal"))]
    let device = Device::cpu();
    let stream = Stream::new_with_device(&device);
    with_stream(&stream, body);
}

#[cfg(feature = "metal")]
/// Check, once, that MLX can run on a Metal GPU. MLX panics without one
/// (headless or virtualized sessions); this turns that into an error that a
/// caller can see before any model is opened.
pub(crate) fn probe_gpu() -> Result<()> {
    static PROBE: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    PROBE
        .get_or_init(|| {
            let attempt = std::panic::catch_unwind(|| -> Result<()> {
                let stream = Stream::new_with_device(&Device::gpu());
                with_stream(&stream, || {
                    let one = Array::from_f32(1.0);
                    let two = &one + &one;
                    eval(std::iter::once(&two))?;
                    Ok(())
                })
            });
            match attempt {
                Ok(Ok(())) => Ok(()),
                Ok(Err(error)) => Err(error.to_string()),
                Err(payload) => Err(payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(ToString::to_string))
                    .unwrap_or_else(|| "unknown panic".into())),
            }
        })
        .clone()
        .map_err(|message| Error::Mlx(format!("no usable Metal GPU: {message}")))
}

/// One-time process configuration.
pub(crate) fn setup() -> Result<()> {
    SETUP
        .get_or_init(|| {
            memory::set_cache_limit(CACHE_LIMIT.load(Ordering::Relaxed)).map(drop).map_err(|e| e.to_string())
        })
        .clone()
        .map_err(Error::Mlx)
}

/// Choose the buffer cache limit. Takes effect at the next [`setup`], or
/// immediately when MLX is already configured. MLX's cache is process-wide, so
/// the last engine to set it wins.
pub(crate) fn set_cache_limit(bytes: usize) -> Result<()> {
    CACHE_LIMIT.store(bytes, Ordering::Relaxed);
    if SETUP.get().is_some() {
        memory::set_cache_limit(bytes)?;
    }
    Ok(())
}

/// Highest MLX memory use of this process, in bytes.
pub fn peak_memory() -> usize {
    memory::peak_memory().unwrap_or(0)
}

#[cfg(feature = "metal")]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gpu_probe_reports_instead_of_panicking() {
        // Passes on a machine with a Metal GPU; without one (CI, sandboxes) it is a clear error.
        match probe_gpu() {
            Ok(()) => {}
            Err(error) => assert!(error.to_string().contains("no usable Metal GPU"), "{error}"),
        }
        // The answer is cached.
        assert_eq!(probe_gpu().is_ok(), probe_gpu().is_ok());
    }
}
