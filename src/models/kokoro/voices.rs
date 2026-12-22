//! Kokoro voice packs: `voices/<id>.safetensors` (MLX release, tensor
//! `voice`) or `voices/<id>.pt` (PyTorch release, a bare tensor). Both hold
//! one style vector per phrase length, shaped `[510, 1, 256]`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mlx_rs::{Array, Dtype};

use super::checkpoint;
use super::torch;
use crate::error::{Error, Result};
use crate::text::LANGUAGES;
use crate::types::{Gender, VoiceInfo};

/// The language of a voice from the first letter of its id, as Kokoro names them.
pub(crate) fn language(id: &str) -> Option<&'static str> {
    Some(match id.chars().next()? {
        'a' => "en-US",
        'b' => "en-GB",
        'j' => "ja",
        'z' => "zh",
        'e' => "es",
        'f' => "fr-FR",
        'h' => "hi",
        'i' => "it",
        'p' => "pt-BR",
        _ => return None,
    })
}

/// The presented gender from the second letter of a voice id.
pub(crate) fn gender(id: &str) -> Option<Gender> {
    match id.chars().nth(1)? {
        'f' => Some(Gender::Female),
        'm' => Some(Gender::Male),
        _ => None,
    }
}

/// An installed voice and the file that holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Voice {
    pub info: VoiceInfo,
    pub path: PathBuf,
}

/// Voices in `dir/voices` that a built-in phonemizer can speak, sorted by id.
/// A `.safetensors` pack wins over a `.pt` pack of the same voice.
pub(crate) fn installed(dir: &Path, roots: &[PathBuf]) -> Result<Vec<Voice>> {
    let mut found: BTreeMap<String, PathBuf> = BTreeMap::new();
    for snapshot in crate::hub::voice_dirs(dir, roots) {
        let Ok(entries) = std::fs::read_dir(snapshot.join("voices")) else { continue };
        let mut local = BTreeMap::new();
        for entry in entries {
            let path = entry?.path();
            let Some(id) = crate::hub::voice_id(&path) else { continue };
            if !path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
                continue;
            }
            if path.extension().is_some_and(|ext| ext == "safetensors") {
                local.insert(id.to_owned(), path);
            } else {
                local.entry(id.to_owned()).or_insert(path);
            }
        }
        for (id, path) in local {
            found.entry(id).or_insert(path);
        }
    }
    Ok(found
        .into_iter()
        .filter_map(|(id, path)| {
            let language = language(&id).filter(|l| LANGUAGES.contains(l))?;
            let info = VoiceInfo { gender: gender(&id), language: language.to_string(), id };
            Some(Voice { info, path })
        })
        .collect())
}

/// The voice to use when none is chosen: `af_heart` if present, else the first.
pub(crate) fn default_voice(voices: &[Voice]) -> Option<&Voice> {
    voices.iter().find(|v| v.info.id == "af_heart").or(voices.first())
}

/// Load a voice pack as a float32 `[lengths, 1, 2 × style_dim]` array.
pub(crate) fn load(path: &Path, style_dim: i32) -> Result<Array> {
    let invalid = |reason: &str| Error::checkpoint(format!("{}: {reason}", path.display()));
    let style = match path.extension().and_then(|e| e.to_str()) {
        Some("pt") => {
            let mut tensors = torch::read(path)?;
            if tensors.len() != 1 {
                return Err(invalid("expected a single tensor"));
            }
            checkpoint::array(&tensors.remove(0).1)?
        }
        _ => crate::runtime::mlx::load(path)?.remove("voice").ok_or_else(|| invalid("no tensor named voice"))?,
    };
    let style = if style.dtype() == Dtype::Float32 { style } else { style.as_dtype(Dtype::Float32)? };
    let shape = style.shape();
    if shape.len() != 3 || shape[0] < 1 || shape[1] != 1 || shape[2] != 2 * style_dim {
        return Err(invalid(&format!("unexpected voice shape {shape:?}")));
    }
    Ok(style)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_carry_language_and_gender() {
        assert_eq!(language("bf_emma"), Some("en-GB"));
        assert_eq!(language("zf_xiaobei"), Some("zh"));
        assert_eq!(language("xx_nobody"), None);
        assert_eq!(gender("am_adam"), Some(Gender::Male));
        assert_eq!(gender("af_heart"), Some(Gender::Female));
    }

    #[test]
    fn lists_speakable_voices() {
        let dir = std::env::temp_dir().join(format!("epichord-voices-{}", uuid::Uuid::new_v4()));
        let voices = dir.join("voices");
        std::fs::create_dir_all(&voices).unwrap();
        for file in ["am_adam.pt", "am_adam.safetensors", "bf_emma.pt", "jf_alpha.pt", "README.md", "zz.pt"] {
            std::fs::write(voices.join(file), b"style").unwrap();
        }
        let found = installed(&dir, &[]).unwrap();
        let ids: Vec<&str> = found.iter().map(|v| v.info.id.as_str()).collect();
        assert_eq!(ids, ["am_adam", "bf_emma"]);
        assert_eq!(found[0].path.extension().unwrap(), "safetensors");
        assert_eq!(found[1].info.language, "en-GB");
        assert_eq!(default_voice(&found).unwrap().info.id, "am_adam");
        assert!(installed(&dir.join("missing"), &[]).unwrap().is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
