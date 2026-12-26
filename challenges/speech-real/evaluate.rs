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
use std::io::{BufReader, Read};
fn score(mut reader: impl Read, clips: usize) -> u64 {
    let mut errors = 0u64;
    let params = candidate::VadParams { padding_seconds: 0., ..Default::default() };
    for _ in 0..clips {
        let mut header = [0; 4];
        reader.read_exact(&mut header).unwrap();
        let n = u32::from_le_bytes(header) as usize;
        assert!((1..=16000 * 120).contains(&n));
        let mut bytes = vec![0; 4 * n];
        reader.read_exact(&mut bytes).unwrap();
        let values = bytes.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let audio = Samples::new(values, 16000);
        let mut labels = vec![0; n];
        reader.read_exact(&mut labels).unwrap();
        assert!(labels.iter().all(|&label| label <= 1));
        let mut previous = None;
        for r in candidate::speech_regions(&audio, &params) {
            assert!(previous.is_none_or(|end| end < r.start) && r.start < r.end && r.end <= n);
            previous = Some(r.end);
            for label in &mut labels[r] {
                *label ^= 1;
            }
        }
        errors += labels.iter().map(|&x| u64::from(x)).sum::<u64>();
    }
    assert_eq!(reader.read(&mut [0]).unwrap(), 0);
    errors
}

fn main() {
    let input = BufReader::new(std::fs::File::open("clean.bin").unwrap());
    let errors = score(input, 2620);
    println!("{{\"score\":{errors}}}");
}

#[test]
fn counts_both_missed_and_extra_samples() {
    let mut input = Vec::from(16000u32.to_le_bytes());
    for i in 0..16000 {
        let value = if i < 8000 { 0f32 } else { 0.1 };
        input.extend(value.to_le_bytes());
    }
    // Detected speech spans samples 8000..16000. Labels span 6000..13000.
    input.extend([0; 6000]);
    input.extend([1; 7000]);
    input.extend([0; 3000]);
    assert_eq!(score(&input[..], 1), 5000);
}
