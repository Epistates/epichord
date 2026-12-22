//! Mono PCM clips: WAV input and output, resampling, slicing, and voice
//! activity detection ([`vad`]).

use std::io::Cursor;
use std::ops::Range;
use std::path::Path;

use crate::error::{Error, Result};

pub(crate) mod resample;
pub mod vad;

pub(crate) const KOKORO_FLOOR: f32 = 0.0008;

/// Highest sample rate accepted from WAV files (and by the engine): 768 kHz.
pub const MAX_SAMPLE_RATE: u32 = 768_000;

/// Largest `data` chunk a RIFF/WAV file can describe.
const MAX_WAV_DATA: u64 = u32::MAX as u64 - 36;

/// Mono floating-point PCM at a known sample rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Samples {
    /// Samples in `-1.0..=1.0`.
    pub values: Vec<f32>,
    /// Samples per second.
    pub rate: u32,
}

impl Samples {
    /// A clip of `values` at `rate` samples per second.
    pub fn new(values: Vec<f32>, rate: u32) -> Self {
        Self { values, rate }
    }

    /// A clip from 16-bit PCM, scaled so that `i16::MAX` is `1.0`.
    pub fn from_i16(values: &[i16], rate: u32) -> Self {
        Self::new(values.iter().map(|&v| f32::from(v) / 32768.0).collect(), rate)
    }

    /// Read a WAV file of any bit depth, integer or float, and any channel
    /// count. Channels are averaged to mono.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the file cannot be read, [`Error::UnsupportedAudio`]
    /// when it is not a valid WAV file or its rate exceeds [`MAX_SAMPLE_RATE`].
    pub fn read_wav(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_wav_bytes(&std::fs::read(path)?)
    }

    /// Decode a WAV file held in memory, like [`Samples::read_wav`].
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedAudio`] when the bytes are not a valid WAV file or
    /// its rate exceeds [`MAX_SAMPLE_RATE`].
    pub fn from_wav_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |error: hound::Error| Error::UnsupportedAudio(format!("WAV: {error}"));
        let mut reader = hound::WavReader::new(Cursor::new(bytes)).map_err(bad)?;
        let spec = reader.spec();
        if spec.channels == 0 || spec.sample_rate == 0 || spec.sample_rate > MAX_SAMPLE_RATE {
            return Err(Error::UnsupportedAudio(format!(
                "WAV with {} channels at {} Hz",
                spec.channels, spec.sample_rate
            )));
        }
        let interleaved: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => {
                reader.samples::<f32>().collect::<std::result::Result<_, _>>().map_err(bad)?
            }
            hound::SampleFormat::Int => {
                let scale = 1.0 / (1u64 << (spec.bits_per_sample.clamp(1, 32) - 1)) as f64;
                reader
                    .samples::<i32>()
                    .map(|s| s.map(|v| (f64::from(v) * scale) as f32))
                    .collect::<std::result::Result<_, _>>()
                    .map_err(bad)?
            }
        };
        let channels = usize::from(spec.channels);
        let values = if channels == 1 {
            interleaved
        } else {
            interleaved.chunks_exact(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32).collect()
        };
        Ok(Self::new(values, spec.sample_rate))
    }

    /// Write a 16-bit mono WAV file (see [`Samples::to_wav`]).
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the file cannot be written, and the errors of [`Samples::to_wav`].
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        Ok(std::fs::write(path, self.to_wav()?)?)
    }

    /// Number of samples.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the clip has no samples.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Length in seconds.
    pub fn duration(&self) -> f64 {
        if self.rate == 0 {
            return 0.0;
        }
        self.values.len() as f64 / f64::from(self.rate)
    }

    /// Root-mean-square level.
    pub fn level(&self) -> f32 {
        if self.values.is_empty() {
            return 0.0;
        }
        let power: f32 = self.values.iter().map(|v| v * v).sum();
        (power / self.values.len() as f32).sqrt()
    }

    /// The same sound at `rate` samples per second.
    ///
    /// Uses a band-limited polyphase windowed-sinc (Kaiser) filter: content
    /// above the lower Nyquist frequency is removed rather than aliased, the
    /// passband is flat to about 90 % of it and stopband attenuation is about
    /// 85 dB. The result has `ceil(len * rate / self.rate)` samples and output
    /// sample `j` lies at input time `j / rate` seconds. A clip whose rate is
    /// zero, or a target rate of zero, gives an empty clip.
    pub fn resample(&self, rate: u32) -> Samples {
        Self::new(resample::resample(&self.values, self.rate, rate), rate)
    }

    /// Add `other` to the end, resampling it to this clip's rate if needed.
    pub fn append(&mut self, other: &Samples) {
        if other.rate == self.rate {
            self.values.extend_from_slice(&other.values);
        } else {
            self.values.extend(resample::resample(&other.values, other.rate, self.rate));
        }
    }

    /// Sample index nearest to `seconds`, clamped to the clip.
    pub fn index_at(&self, seconds: f64) -> usize {
        let index = (seconds * f64::from(self.rate)).round();
        if index.is_nan() || index <= 0.0 { 0 } else { (index as usize).min(self.values.len()) }
    }

    /// The part between two times in seconds, clamped to the clip.
    pub fn slice(&self, seconds: Range<f64>) -> Samples {
        let start = self.index_at(seconds.start);
        let end = self.index_at(seconds.end).max(start);
        Self::new(self.values[start..end].to_vec(), self.rate)
    }

    /// The samples in an index range, clamped to the clip.
    pub fn range(&self, samples: Range<usize>) -> Samples {
        let end = samples.end.min(self.values.len());
        let start = samples.start.min(end);
        Self::new(self.values[start..end].to_vec(), self.rate)
    }

    /// A 16-bit mono WAV file (values clamped to `-1.0..=1.0`).
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedAudio`] when the rate is zero or above
    /// [`MAX_SAMPLE_RATE`], or the samples exceed the 4 GiB WAV size limit.
    pub fn to_wav(&self) -> Result<Vec<u8>> {
        let mut wav = wav_header(self.values.len(), self.rate, 1, 2)?;
        wav.reserve(self.values.len() * 2);
        for value in &self.values {
            let pcm = (value.clamp(-1.0, 1.0) * 32767.0) as i16;
            wav.extend_from_slice(&pcm.to_le_bytes());
        }
        Ok(wav)
    }

    /// A 32-bit float mono WAV file (lossless, not clamped).
    ///
    /// # Errors
    ///
    /// As for [`Samples::to_wav`].
    pub fn to_wav_f32(&self) -> Result<Vec<u8>> {
        let mut wav = wav_header(self.values.len(), self.rate, 3, 4)?;
        wav.reserve(self.values.len() * 4);
        for value in &self.values {
            wav.extend_from_slice(&value.to_le_bytes());
        }
        Ok(wav)
    }

    /// Some voices prepend hundreds of milliseconds of near-silence to every
    /// phrase. Keep soft onsets, releases and the natural pause between
    /// sentences.
    pub fn trim_kokoro_padding(self) -> Self {
        let rate = f64::from(self.rate);
        let count = self.values.len();
        let search = (self.rate as usize).min(count);
        let loud = |v: &f32| v.abs() > KOKORO_FLOOR;
        let start = self.values[..search].iter().position(loud);
        let end = self.values[count - search..].iter().rposition(loud).map(|i| count - search + i);
        let lower = start.unwrap_or(0).saturating_sub((rate * 0.04) as usize);
        let upper = (end.unwrap_or(count) + (rate * 0.14) as usize + 1).min(count);
        if lower >= upper || (lower == 0 && upper == count) {
            return self;
        }
        Self { values: self.values[lower..upper].to_vec(), rate: self.rate }
    }
}

/// The 44-byte header of a mono WAV file of `len` samples of `width` bytes in
/// WAVE format `format` (1 = PCM, 3 = IEEE float).
fn wav_header(len: usize, rate: u32, format: u16, width: u16) -> Result<Vec<u8>> {
    if rate == 0 || rate > MAX_SAMPLE_RATE {
        return Err(Error::UnsupportedAudio(format!("cannot write WAV at {rate} Hz")));
    }
    let data = (len as u64)
        .checked_mul(u64::from(width))
        .filter(|&bytes| bytes <= MAX_WAV_DATA)
        .ok_or_else(|| Error::UnsupportedAudio(format!("{len} samples exceed the 4 GiB WAV size limit")))?
        as u32;
    let mut wav = Vec::with_capacity(44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&format.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * u32::from(width)).to_le_bytes());
    wav.extend_from_slice(&width.to_le_bytes());
    wav.extend_from_slice(&(width * 8).to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data.to_le_bytes());
    Ok(wav)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_limits() {
        let too_long = (MAX_WAV_DATA / 2 + 1) as usize;
        assert!(matches!(wav_header(too_long, 16_000, 1, 2), Err(Error::UnsupportedAudio(_))));
        assert!(matches!(wav_header(usize::MAX, 16_000, 3, 4), Err(Error::UnsupportedAudio(_))));
        let largest = wav_header((MAX_WAV_DATA / 4) as usize, MAX_SAMPLE_RATE, 3, 4).unwrap();
        assert_eq!(u32::from_le_bytes(largest[4..8].try_into().unwrap()), u32::MAX - 3);
        for rate in [0, MAX_SAMPLE_RATE + 1, u32::MAX] {
            assert!(matches!(Samples::new(vec![0.0], rate).to_wav(), Err(Error::UnsupportedAudio(_))), "{rate}");
        }
        // Reading refuses absurd rates before decoding anything.
        let mut header = Samples::new(vec![0.0; 4], 16_000).to_wav().unwrap();
        header[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(Samples::from_wav_bytes(&header), Err(Error::UnsupportedAudio(_))));
    }

    fn clip(values: Vec<f32>) -> Samples {
        Samples { values, rate: 1000 }
    }

    fn encode<S: hound::Sample + Copy>(spec: hound::WavSpec, frames: &[S]) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
        for &sample in frames {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();
        bytes.into_inner()
    }

    fn spec(channels: u16, bits: u16, format: hound::SampleFormat) -> hound::WavSpec {
        hound::WavSpec { channels, sample_rate: 8_000, bits_per_sample: bits, sample_format: format }
    }

    #[test]
    fn wav_round_trips() {
        let original = Samples::new(vec![0.0, 0.5, -0.5, 0.25, -1.0], 16_000);
        let decoded = Samples::from_wav_bytes(&original.to_wav().unwrap()).unwrap();
        assert_eq!(decoded.rate, 16_000);
        for (a, b) in decoded.values.iter().zip(&original.values) {
            assert!((a - b).abs() < 1.0 / 16_000.0, "{a} vs {b}");
        }
        let exact = Samples::new(vec![0.1, -0.7, 1.5], 24_000);
        assert_eq!(Samples::from_wav_bytes(&exact.to_wav_f32().unwrap()).unwrap(), exact);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.wav");
        original.write_wav(&path).unwrap();
        assert_eq!(Samples::read_wav(&path).unwrap().len(), 5);
        assert!(matches!(Samples::read_wav(dir.path().join("absent.wav")), Err(Error::Io(_))));
    }

    #[test]
    fn decodes_every_format_to_mono() {
        use hound::SampleFormat::{Float, Int};
        // Stereo frames (left, right) average to mono.
        let stereo_16 = encode(spec(2, 16, Int), &[16_384i16, 0, -32_768, -32_768]);
        assert_eq!(Samples::from_wav_bytes(&stereo_16).unwrap().values, vec![0.25, -1.0]);
        let mono_8 = encode(spec(1, 8, Int), &[64i8, -128]);
        assert_eq!(Samples::from_wav_bytes(&mono_8).unwrap().values, vec![0.5, -1.0]);
        let mono_24 = encode(spec(1, 24, Int), &[1i32 << 22, -(1 << 23)]);
        assert_eq!(Samples::from_wav_bytes(&mono_24).unwrap().values, vec![0.5, -1.0]);
        let mono_32 = encode(spec(1, 32, Int), &[i32::MIN]);
        assert_eq!(Samples::from_wav_bytes(&mono_32).unwrap().values, vec![-1.0]);
        let three = encode(spec(3, 32, Float), &[0.3f32, 0.6, 0.0]);
        let decoded = Samples::from_wav_bytes(&three).unwrap();
        assert_eq!(decoded.rate, 8_000);
        assert!((decoded.values[0] - 0.3).abs() < 1e-6);
        assert!(matches!(Samples::from_wav_bytes(b"RIFF....nonsense"), Err(Error::UnsupportedAudio(_))));
    }

    #[test]
    fn constructors_and_slices() {
        assert_eq!(Samples::from_i16(&[16_384, -32_768], 8).values, vec![0.5, -1.0]);
        let ramp = Samples::new((0..100).map(|i| i as f32).collect(), 10);
        assert_eq!(ramp.duration(), 10.0);
        assert_eq!(ramp.slice(1.0..2.5).values, (10..25).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(ramp.slice(-3.0..0.2).len(), 2);
        assert_eq!(ramp.slice(9.5..20.0).len(), 5);
        assert!(ramp.slice(5.0..1.0).is_empty());
        assert_eq!(ramp.range(98..200).values, vec![98.0, 99.0]);
        assert_eq!(ramp.index_at(f64::NAN), 0);
        assert_eq!(Samples::new(vec![], 0).duration(), 0.0);
    }

    #[test]
    fn append_matches_rates() {
        let mut clip = Samples::new(vec![0.0; 10], 16_000);
        clip.append(&Samples::new(vec![0.5; 4], 16_000));
        assert_eq!(clip.len(), 14);
        clip.append(&Samples::new(vec![0.5; 100], 8_000));
        assert_eq!(clip.len(), 214);
        assert_eq!(clip.rate, 16_000);
    }

    #[test]
    fn resample_changes_rate_and_length() {
        let clip = Samples::new(vec![0.0; 16_000], 16_000);
        let resampled = clip.resample(24_000);
        assert_eq!((resampled.rate, resampled.len()), (24_000, 24_000));
        assert_eq!(clip.resample(16_000), clip);
    }

    #[test]
    fn wav_header_and_clamping() {
        let wav = clip(vec![0.0, 1.0, -2.0]).to_wav().unwrap();
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 6);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 1000);
        assert_eq!(i16::from_le_bytes(wav[46..48].try_into().unwrap()), 32767);
        assert_eq!(i16::from_le_bytes(wav[48..50].try_into().unwrap()), -32767);
        assert_eq!(wav.len(), 50);
    }

    #[test]
    fn level_is_rms() {
        assert_eq!(clip(vec![]).level(), 0.0);
        assert!((clip(vec![0.5, -0.5]).level() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn trims_padding_around_speech() {
        let mut values = vec![0.0; 3000];
        values[500] = 0.5;
        values[2000] = 0.5;
        let trimmed = clip(values).trim_kokoro_padding();
        // 40 ms before the first sound, 140 ms after the last, inclusive.
        assert_eq!(trimmed.values.len(), (2000 + 140 + 1) - (500 - 40));
        assert_eq!(trimmed.values[40], 0.5);
    }

    #[test]
    fn keeps_clips_without_padding() {
        let values = vec![0.5; 10];
        assert_eq!(clip(values.clone()).trim_kokoro_padding().values, values);
        assert!(clip(vec![]).trim_kokoro_padding().values.is_empty());
    }
}
