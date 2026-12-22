/// A symmetric Hann window of `length`, centered in `n_fft` zeros.
pub(crate) fn window(length: usize, n_fft: usize) -> Vec<f32> {
    let left = (n_fft - length) / 2;
    let mut out = vec![0.0; n_fft];
    let denominator = length.saturating_sub(1).max(1) as f64;
    for (n, slot) in out[left..left + length].iter_mut().enumerate() {
        *slot = (0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / denominator).cos())) as f32;
    }
    out
}

pub(super) fn hz_to_slaney(frequency: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    if frequency >= min_log_hz {
        min_log_mel + (frequency / min_log_hz).ln() / (6.4f64.ln() / 27.0)
    } else {
        frequency / f_sp
    }
}

#[cfg(any(test, epichord_onnx))]
/// The Slaney filterbank in float64, `[n_mels][n_fft / 2 + 1]`.
pub(crate) fn mel_filters_f64(sample_rate: u32, n_fft: usize, n_mels: usize) -> Vec<Vec<f64>> {
    let top = hz_to_slaney(f64::from(sample_rate) / 2.0);
    let points: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            let mel = top * i as f64 / (n_mels + 1) as f64;
            if mel >= 15.0 { 1000.0 * ((6.4f64.ln() / 27.0) * (mel - 15.0)).exp() } else { 200.0 / 3.0 * mel }
        })
        .collect();
    let bins = n_fft / 2 + 1;
    (0..n_mels)
        .map(|m| {
            (0..bins)
                .map(|k| {
                    let f = f64::from(sample_rate / 2) * k as f64 / (bins - 1) as f64;
                    let down = (f - points[m]) / (points[m + 1] - points[m]);
                    let up = (points[m + 2] - f) / (points[m + 2] - points[m + 1]);
                    down.min(up).max(0.0) * 2.0 / (points[m + 2] - points[m])
                })
                .collect()
        })
        .collect()
}
