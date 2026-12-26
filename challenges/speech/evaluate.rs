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
fn main() {
    let mut score = 0;
    for (rate, noise) in [(8000u32, 0.001), (16000, 0.003), (22050, 0.006), (48000, 0.002)] {
        let mut seed = 42u32;
        let n = rate as usize * 4;
        let label = |i: usize| matches!(1000*i/rate as usize, 417..1173 | 1641..2367 | 2963..3579);
        let data = Samples::new(
            (0..n)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let hiss = noise * (seed as f32 / u32::MAX as f32 - 0.5);
                    let t = i as f32 / rate as f32;
                    hiss + if label(i) { 0.07 * (t * 1180.).sin() * (0.5 + 0.4 * (t * 21.).cos()) } else { 0. }
                })
                .collect(),
            rate,
        );
        let params = candidate::VadParams { padding_seconds: 0., ..Default::default() };
        let mut active = vec![false; n];
        let mut end = 0;
        for r in candidate::speech_regions(&data, &params) {
            assert!(end <= r.start && r.start < r.end && r.end <= n);
            end = r.end;
            active[r].fill(true);
        }
        let errors = (0..n).filter(|&i| active[i] != label(i)).count();
        assert!(errors < n / 10);
        score += errors;
    }
    println!("{{\"score\":{score}}}");
}
