//! Metal update for the two 256-wide directions of a Kokoro
//! LSTM. Keep the matrix reduction in MLX to preserve its rounding order.

use mlx_rs::fast::{MetalKernel, MetalKernelOptions, MetalKernelOutput};
use mlx_rs::{Array, Dtype};

use crate::error::{Result, ensure};

fn supports(inputs: [(&[i32], Dtype); 3]) -> bool {
    matches!(inputs, [([2, 1, 1024], Dtype::Float32), ([2, 1, 1024], Dtype::Float32), ([2, 1, 256], Dtype::Float32)])
}

pub(super) struct FusedCell(MetalKernel);

impl FusedCell {
    pub(super) fn new() -> Result<Self> {
        let options = MetalKernelOptions { ensure_row_contiguous: true, ..Default::default() };
        Ok(Self(MetalKernel::new(
            "epichord_cell",
            &["projected", "recurrent", "previous"],
            &["state", "next_cell"],
            include_str!("../../../kernels/kokoro/cell.metal"),
            options,
        )?))
    }

    /// Other layouts and precisions use the ordinary MLX recurrence.
    pub(super) fn try_run(
        &self,
        projected: &Array,
        recurrent: &Array,
        previous: &Array,
    ) -> Result<Option<(Array, Array)>> {
        let inputs = [projected, recurrent, previous];
        if !supports(inputs.map(|a| (a.shape(), a.dtype()))) {
            return Ok(None);
        }
        let output = MetalKernelOutput { shape: previous.shape().to_vec(), dtype: Dtype::Float32 };
        // SAFETY: the 512 threads read the four gates at offsets 0..1023
        // within their direction and one previous cell each. Each thread
        // writes its own element of both contiguous 512-float outputs.
        let mut values =
            unsafe { self.0.apply(&inputs, &[output.clone(), output], (512, 1, 1), (256, 1, 1), Default::default())? };
        ensure!(values.len() == 2, "Expected state and cell from the Kokoro update");
        Ok(Some((values.swap_remove(0), values.swap_remove(0))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_batched_float32_layout_uses_the_metal_cell() {
        let gates = (&[2, 1, 1024][..], Dtype::Float32);
        let cell = (&[2, 1, 256][..], Dtype::Float32);
        let layout = [gates, gates, cell];
        assert!(supports(layout));
        for i in 0..layout.len() {
            let mut other = layout;
            other[i].1 = Dtype::Float16;
            assert!(!supports(other));
            other[i] = if i == 2 { gates } else { cell };
            assert!(!supports(other));
        }
        assert!(!supports([(&[1, 1024], Dtype::Float32), gates, cell]));
    }
}
