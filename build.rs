use std::env;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(epichord_onnx)");
    let apple_mlx = env::var_os("CARGO_FEATURE_MLX").is_some()
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64");
    if !apple_mlx && env::var_os("CARGO_FEATURE_ONNX").is_some() {
        println!("cargo::rustc-cfg=epichord_onnx");
    }
}
