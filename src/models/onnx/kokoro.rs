use crate::models::{Make, TextToSpeech};
use crate::{
    Architecture, CancelToken, Error, Gender, ModelDir, Result, Samples, SpeakOptions, TextToSpeechInfo, VoiceInfo,
    text,
};
use ort::{session::Session, value::Tensor};
use std::fs;
use std::path::{Path, PathBuf};

pub(super) fn voices(dir: &Path) -> Vec<VoiceInfo> {
    let mut voices: Vec<_> = fs::read_dir(dir.join("voices"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension()? != "bin" || !path.metadata().ok().is_some_and(|m| m.is_file() && m.len() > 0) {
                return None;
            }
            let id = crate::hub::english_id(&path)?;
            let language = if id.starts_with('a') { "en-US" } else { "en-GB" };
            let gender = match id.as_bytes()[1] {
                b'f' => Some(Gender::Female),
                b'm' => Some(Gender::Male),
                _ => None,
            };
            Some(VoiceInfo { id: id.into(), language: language.into(), gender })
        })
        .collect();
    voices.sort_by(|a, b| a.id.cmp(&b.id));
    voices
}

pub(crate) fn speaker(dir: &ModelDir) -> Result<(TextToSpeechInfo, Make<dyn TextToSpeech>)> {
    super::check(dir)?;
    let voices = voices(&dir.path);
    let default_voice = voices
        .iter()
        .find(|v| v.id == "af_heart")
        .or(voices.first())
        .ok_or_else(|| Error::checkpoint("no English voices"))?
        .id
        .clone();
    let info = TextToSpeechInfo {
        model: dir.name(),
        architecture: Architecture::Kokoro,
        voices,
        default_voice,
        sample_rate: 24000,
        speed: (0.5, 2.),
    };
    let json: serde_json::Value = serde_json::from_slice(&fs::read(dir.path.join("tokenizer.json"))?)?;
    let entries: std::collections::HashMap<String, i32> = serde_json::from_value(json["model"]["vocab"].clone())?;
    let vocab = text::Vocabulary::new(entries.into_iter().filter(|(_, id)| *id != 0))?;
    let model = Speaker { dir: dir.path.clone(), info: info.clone(), vocab, session: None };
    Ok((info, Box::new(move || Box::new(model))))
}

struct Speaker {
    dir: PathBuf,
    info: TextToSpeechInfo,
    vocab: text::Vocabulary,
    session: Option<Session>,
}

impl TextToSpeech for Speaker {
    fn load(&mut self) -> Result<()> {
        if self.session.is_none() {
            self.session = Some(super::session(&self.dir.join("onnx/model.onnx"))?);
        }
        Ok(())
    }

    fn synthesize(
        &mut self,
        text: &str,
        options: &SpeakOptions,
        job: &CancelToken,
        sink: &mut dyn FnMut(Samples) -> Result<()>,
    ) -> Result<()> {
        self.load()?;
        let session = self.session.as_mut().unwrap();
        let id = options.voice.as_ref().unwrap_or(&self.info.default_voice);
        let voice = self.info.voice(id).ok_or_else(|| Error::invalid("unknown Kokoro voice"))?;
        let frontend = text::phonemizer(&voice.language)?;
        let pack = fs::read(self.dir.join("voices").join(format!("{id}.bin")))?;
        let mut spoken = false;
        for phrase in frontend.phrases(text) {
            if !phrase.chars().any(char::is_alphanumeric) {
                continue;
            }
            for phones in frontend.phonemize(&phrase)? {
                job.check()?;
                let encoded = self.vocab.encode(&phones)?;
                let ids: Vec<i64> = encoded.ids.into_iter().map(i64::from).collect();
                // The first style row corresponds to one phoneme, excluding both boundary tokens.
                let start = (encoded.length - 1) * 256 * 4;
                let row = pack.get(start..start + 1024).ok_or_else(|| Error::checkpoint("Kokoro style row missing"))?;
                let style: Vec<_> = row.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
                let out = session.run(ort::inputs! {
                    "input_ids" => Tensor::from_array(([1, ids.len()], ids))?,
                    "style" => Tensor::from_array(([1, 256], style))?,
                    "speed" => Tensor::from_array(([1], vec![options.speed]))?
                })?;
                job.check()?;
                let (_, samples) = out
                    .get("waveform")
                    .ok_or_else(|| Error::checkpoint("missing waveform"))?
                    .try_extract_tensor::<f32>()?;
                sink(Samples { rate: self.info.sample_rate, values: samples.to_vec() }.trim_kokoro_padding())?;
                spoken = true;
            }
        }
        if spoken { Ok(()) } else { Err(Error::UnsupportedText("nothing to say".into())) }
    }
}
