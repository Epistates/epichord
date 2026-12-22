//! Cohere Transcribe 2 Nano, merged decoder with per-request attention caches.
use super::{
    align::Aligner,
    filters,
    processor::Processor,
    tokenizer::{Tokenizer, WORD_START},
};
use crate::models::{Make, SpeechToText, SttKind, SttRequest};
use crate::{Architecture, CancelToken, Error, ModelDir, Result, SpeechToTextInfo, Transcript};
use ort::{
    session::{Session, SessionInputValue},
    value::{DynValue, Tensor},
};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::{fs, path::PathBuf};

pub(crate) fn recognizer(dir: &ModelDir) -> Result<(SpeechToTextInfo, Make<dyn SpeechToText>)> {
    super::check(dir)?;
    let read = |file: &str| fs::read(dir.path.join(file));
    let p: Processor = serde_json::from_slice(&read("processor_config.json")?)?;
    let f = &p.feature_extractor;
    let tokenizer = Tokenizer::from_json(&read("tokenizer.json")?)?;
    if (f.feature_size, f.sampling_rate, f.n_fft, f.win_length, f.hop_length, p.subsampling_factor)
        != (128, 16000, 512, 400, 160, 8)
        || tokenizer.len() != 16384
        || !f.dither.is_finite()
        || !f.preemphasis.is_finite()
        || !(1.0..=35.0).contains(&f.max_audio_clip_s)
    {
        return Err(Error::checkpoint("expected the Cohere Transcribe 2 Nano ONNX processor and tokenizer"));
    }
    let eos = tokenizer.id("<|endoftext|>").ok_or_else(|| Error::checkpoint("missing end token"))?;
    let aligner = match read("alignment_tokenizer/tokenizer.json") {
        Ok(bytes) => {
            let labels = Tokenizer::from_json(&bytes)?;
            let blank = labels
                .id(&WORD_START.to_string())
                .filter(|v| *v == 14964)
                .ok_or_else(|| Error::checkpoint("incorrect alignment tokenizer"))?;
            Some(Aligner {
                labels,
                blank,
                subsampling: 8,
                hop: 0.01,
                window: p.word_boundary_window_frames,
                penalty: p.word_boundary_penalty,
                min_duration: p.word_boundary_min_duration_frames,
            })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    let info = SpeechToTextInfo {
        model: dir.name(),
        architecture: Architecture::CohereAsr,
        languages: p.languages().to_vec(),
        detects_language: p.prompt_slots.get("language").is_some_and(|s| s.auto.is_some()),
        max_seconds: f.max_audio_clip_s,
        default_window_seconds: Some(f.max_audio_clip_s.min(20.)),
        sample_rates: vec![16000],
        timestamps: aligner.is_some(),
        incremental_previews: false,
    };
    let model = Recognizer {
        dir: dir.path.join("onnx"),
        name: dir.name(),
        processor: p,
        tokenizer,
        eos,
        aligner,
        sessions: None,
    };
    Ok((info, Box::new(move || Box::new(model))))
}

struct Recognizer {
    dir: PathBuf,
    name: String,
    processor: Processor,
    tokenizer: Tokenizer,
    eos: i32,
    aligner: Option<Aligner>,
    sessions: Option<(Session, Session)>,
}

// Single unpadded clip, centered Hann STFT, Slaney filters and sample variance.
fn features(samples: &[f32], preemphasis: f32, job: &CancelToken) -> Result<Vec<f32>> {
    let n = samples.len() / 160;
    if n == 0 {
        return Err(Error::UnsupportedAudio("audio is too short".into()));
    }
    let mut signal = vec![0.; samples.len() + 512];
    let mut last = 0.;
    for (&x, y) in samples.iter().zip(&mut signal[256..]) {
        *y = x - last * preemphasis;
        last = x;
    }
    let window = filters::window(400, 512);
    let bank: Vec<Vec<_>> = filters::mel_filters_f64(16000, 512, 128)
        .into_iter()
        .map(|row| row.into_iter().enumerate().filter(|(_, w)| *w > 0.).collect())
        .collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(512);
    let mut frame = [Complex32::default(); 512];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let mut values = vec![0.; n * 128];
    for (t, row) in values.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        job.check()?;
        for i in 0..512 {
            frame[i] = Complex32::new(signal[t * 160 + i] * window[i], 0.);
        }
        fft.process_with_scratch(&mut frame, &mut scratch);
        for (value, filter) in row.iter_mut().zip(&bank) {
            let power = filter.iter().map(|&(k, w)| frame[k].norm_sqr() * w as f32).sum::<f32>();
            *value = (power + 2f32.powi(-24)).ln();
        }
    }
    for bin in 0..128 {
        let column = values[bin..].iter().step_by(128).map(|&x| f64::from(x));
        let mean = column.clone().sum::<f64>() / n as f64;
        let var = column.map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1).max(1) as f64;
        for x in values[bin..].iter_mut().step_by(128) {
            *x = ((f64::from(*x) - mean) / (var.sqrt() + 1e-5)) as f32;
        }
    }
    Ok(values)
}

fn decode(decoder: &mut Session, hidden: &DynValue, prompt: Vec<i32>, eos: i32, job: &CancelToken) -> Result<Vec<i32>> {
    let mut cache = Vec::new();
    for layer in 0..4 {
        for (side, heads) in [("decoder", 4), ("encoder", 8)] {
            for kind in ["key", "value"] {
                let key = format!("{layer}.{side}.{kind}");
                cache.push((
                    format!("past_key_values.{key}"),
                    format!("present.{key}"),
                    Tensor::from_array(([1, heads, 0, 128], Vec::<f32>::new()))?.into_dyn(),
                ));
            }
        }
    }
    let mut ids: Vec<i64> = prompt.into_iter().map(i64::from).collect();
    let mut tokens = Vec::new();
    for _ in 0..1024 {
        job.check()?;
        let input = Tensor::from_array(([1, ids.len()], ids))?;
        let mut inputs: Vec<(&str, SessionInputValue)> =
            vec![("input_ids", input.into()), ("encoder_hidden_states", hidden.into())];
        inputs.extend(cache.iter().map(|(name, _, v)| (name.as_str(), v.into())));
        let mut out = decoder.run(inputs)?;
        let (shape, scores) = out
            .get("logits")
            .ok_or_else(|| Error::checkpoint("missing decoder logits"))?
            .try_extract_tensor::<f32>()?;
        if shape.last() != Some(&16384) || scores.is_empty() {
            return Err(Error::checkpoint("unexpected decoder vocabulary"));
        }
        let next =
            scores[scores.len() - 16384..].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32;
        if next == eos {
            break;
        }
        tokens.push(next);
        ids = vec![i64::from(next)];
        for (_, key, value) in &mut cache {
            *value = out.remove(&*key).ok_or_else(|| Error::checkpoint(format!("missing {key}")))?;
        }
    }
    Ok(tokens)
}

impl SpeechToText for Recognizer {
    fn load(&mut self) -> Result<()> {
        if self.sessions.is_none() {
            self.sessions = Some((
                super::session(&self.dir.join("encoder_model.onnx"))?,
                super::session(&self.dir.join("decoder_model_merged.onnx"))?,
            ));
        }
        Ok(())
    }
    fn transcribe(&mut self, request: &SttRequest, job: &CancelToken) -> Result<Transcript> {
        let prompt = self.processor.prompt(&self.name, &self.tokenizer, &request.options)?;
        let language = self.processor.language(&self.name, &request.options)?;
        self.load()?;
        let (encoder, decoder) = self.sessions.as_mut().unwrap();
        let values = features(&request.audio.values, self.processor.feature_extractor.preemphasis, job)?;
        let length = values.len() / 128;
        let out = encoder.run(ort::inputs!["input_features" => Tensor::from_array(([1, length, 128], values))?])?;
        let get = |name: &str| out.get(name).ok_or_else(|| Error::checkpoint(format!("missing {name}")));
        let ids = decode(decoder, get("last_hidden_state")?, prompt, self.eos, job)?;
        let text = self.tokenizer.decode(&ids)?;
        let words = if let Some(aligner) = self.aligner.as_ref().filter(|_| request.options.timestamps) {
            let (_, ctc) = get("word_timestamp_logits")?.try_extract_tensor::<f32>()?;
            let (_, bounds) = get("word_boundary_logits")?.try_extract_tensor::<f32>()?;
            aligner.align(&self.tokenizer, &text, language.as_deref(), ctc, Some(bounds), length).0
        } else {
            Vec::new()
        };
        Ok(Transcript { text, words, preview: matches!(request.kind, SttKind::Preview { .. }) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontend_handles_silence_short_clips_and_cancellation() {
        let job = CancelToken::default();
        assert!(features(&[0.; 159], 0.97, &job).is_err());
        let silence = features(&[0.; 1600], 0.97, &job).unwrap();
        assert_eq!(silence, vec![0.; 1280]);
        job.cancel();
        assert!(matches!(features(&[1.; 160], 0.97, &job), Err(Error::Cancelled)));
    }
}
