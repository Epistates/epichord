#![allow(dead_code)]
#[path = "../../src/audio/vad.rs"]
mod candidate;
// Only the sample container and error alias are needed outside the crate.
mod error {
    pub type Result<T> = std::result::Result<T, ()>;
}
pub struct Samples {
    values: Vec<f32>,
    rate: u32,
}
impl Samples {
    fn new(values: Vec<f32>, rate: u32) -> Self {
        Self { values, rate }
    }
    fn len(&self) -> usize {
        self.values.len()
    }
}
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
// Like ContinuousTranscription::next_segment, pass exactly one window
// plus the first sample beyond it. Use integer timestamps and binary
// fractions so the same fixtures work across platforms.
fn clip(rate: u32, millis: usize, pattern: usize) -> Samples {
    let len = millis * rate as usize / 1000;
    let values = (0..=len)
        .map(|i| {
            let t = i * 1000 / rate as usize;
            // The splitter reserves up to a second for the next segment.
            let limit = millis - (millis / 4).min(1000);
            let remaining = limit.saturating_sub(t);
            // A quiet lead-in sets the noise floor below the voiced frames.
            let quiet = t < millis / 6
                || match pattern {
                    0 => true,  // Silence, including the one-sample lookahead.
                    1 => false, // Uninterrupted voice, with a softer final section.
                    2 => (100..480).contains(&remaining),
                    3 => matches!(remaining, 160..340 | 500..680),
                    4 => t % 500 < 160,
                    5 => matches!(remaining, 120..460 | 560..1050),
                    _ => unreachable!(),
                };
            let level = if quiet {
                0.0
            } else if (40..80).contains(&remaining) {
                0.0625
            } else {
                0.125
            };
            if i % 32 < 16 { level } else { -level }
        })
        .collect();
    Samples::new(values, rate)
}

fn main() {
    let mut score = 0;
    // Lock the current first cut in source samples independently of the
    // editable batch splitter. Each row follows the pattern order above.
    for (rate, millis, expected) in [
        (8000, 1250, [7400, 7080, 6520, 6040, 5240, 6360]),
        (16000, 4000, [47920, 47280, 46320, 45360, 42480, 46000]),
        (22050, 4097, [68178, 67294, 65526, 64200, 58454, 65084]),
        (48000, 8000, [335760, 333840, 330960, 328080, 319440, 330000]),
        (44100, 20000, [837679, 835915, 833269, 830623, 822685, 832387]),
    ] {
        let seconds = millis as f64 / 1000.0;
        for (pattern, end) in expected.into_iter().enumerate() {
            let audio = clip(rate, millis, pattern);
            assert_eq!(audio.len(), (seconds * f64::from(rate)).floor() as usize + 1);
            let before = BYTES.load(Relaxed);
            let cut = candidate::first_cut(&audio.values, rate, seconds);
            score += BYTES.load(Relaxed) - before;
            assert_eq!(cut, end, "{rate} Hz, pattern {pattern}");
            let pieces = candidate::split_for_model(&audio, seconds, 0.0);
            assert_eq!(pieces, [0..cut, cut..audio.len()]);
        }
    }
    println!("{{\"score\":{score}}}");
}
