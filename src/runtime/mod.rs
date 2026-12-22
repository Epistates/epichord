//! Execution plumbing shared by every model: worker threads, cancellation, MLX
//! helpers and custom Metal kernels.

mod cancel;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod mlx;
mod pending;
pub(crate) mod worker;

pub use cancel::CancelToken;
pub use pending::Pending;

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
/// Declare constructors for custom Metal kernels kept in `kernels/<dir>/<name>.metal`.
///
/// ```ignore
/// kernels! { "cohere" => rotary: ["packed", "scale", "rotation"] -> "out"; }
/// ```
macro_rules! kernels {
    ($dir:literal => $($name:ident: [$($input:literal),+] -> $output:literal;)+) => {$(
        pub(crate) fn $name() -> $crate::error::Result<$crate::runtime::mlx::Kernel> {
            $crate::runtime::mlx::Kernel::new(
                concat!("epichord_", $dir, "_", stringify!($name)),
                &[$($input),+],
                $output,
                include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/", $dir, "/", stringify!($name), ".metal")),
            )
        }
    )+};
}
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) use kernels;
