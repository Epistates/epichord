#![allow(dead_code)]
#[path = "../../src/audio/resample.rs"]
mod candidate;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static HEAP: Counter = Counter;

// SAFETY: forward each allocation unchanged to System. Atomic increments
// neither allocate nor unwind. Count the full new size on reallocation.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, n: usize) -> *mut u8 {
        BYTES.fetch_add(n, Relaxed);
        unsafe { System.realloc(p, layout, n) }
    }
}
fn main() {
    let mut score = 0;
    for (from, to, freq) in
        [(44100u32, 16000u32, 997.), (48000, 16000, 11000.), (16000, 44100, 769.), (96000, 22050, 3100.)]
    {
        let tone = |i: usize, rate: u32| (std::f64::consts::TAU * freq * i as f64 / rate as f64).sin() as f32;
        let input: Vec<_> = (0..from as usize + 17).map(|i| tone(i, from)).collect();
        let before = BYTES.load(Relaxed);
        let out = candidate::resample(&input, from, to);
        score += BYTES.load(Relaxed) - before;
        assert_eq!(out.len(), (input.len() * to as usize).div_ceil(from as usize));
        assert!(out.iter().all(|x| x.is_finite()));
        let alias = freq > to as f64 / 2.;
        let mse = (256..out.len() - 256)
            .map(|i| {
                let expected = if alias { 0. } else { tone(i, to) };
                f64::from(out[i] - expected).powi(2)
            })
            .sum::<f64>()
            / (out.len() - 512) as f64;
        assert!(mse < if alias { 1e-7 } else { 5e-8 }, "{from} -> {to} MSE {mse}");
    }
    println!("{{\"score\":{score}}}");
}
