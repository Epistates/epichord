//! Fetch model snapshots from the Hugging Face Hub into a standard cache.

use std::path::{Path, PathBuf};

use hf_hub::{HFClient, HFError, split_id};

use super::Search;
use crate::error::{Error, Result};
use crate::types::ModelDir;

/// Download a repository snapshot into the standard Hugging Face cache (the
/// first default root of [`Search::new`]) and return it.
///
/// `revision` is a branch, tag or commit; `None` means `main`. Only the files
/// needed to run are fetched: configuration, tokenizer and processor JSON,
/// weights (including FP32 graphs and sidecars in ONNX builds),
/// `voices/*` and `alignment_tokenizer/tokenizer.json`. Files already in the
/// cache are not fetched again, but the hub is always asked which commit the
/// revision names. Honors `HF_ENDPOINT` and `HF_TOKEN`.
///
/// # Errors
///
/// [`Error::Download`] when the hub cannot be reached or refuses, and the
/// errors of [`Search::resolve`] for what was downloaded.
pub fn download(repo: &str, revision: Option<&str>) -> Result<ModelDir> {
    Search::new().download(repo, revision)
}

/// Download into the hub cache folder `cache`.
pub(super) fn into(cache: &Path, repo: &str, revision: Option<&str>) -> Result<ModelDir> {
    if !super::is_repo_id(repo) {
        return Err(Error::Invalid(format!("invalid repository id {repo:?}")));
    }
    let revision = revision.unwrap_or("main");
    if !super::cache::valid_revision(revision) {
        return Err(Error::Invalid(format!(
            "invalid revision {revision:?}: expected a commit or a branch or tag name"
        )));
    }
    let failed = |error: HFError| Error::Download(format!("{repo}: {error}"));
    let mut builder = HFClient::builder().cache_dir(cache);
    if std::env::var_os("HF_HUB_DISABLE_IMPLICIT_TOKEN").is_none_or(|v| v.is_empty()) {
        let home = std::env::home_dir();
        if let Some(value) = token(|key| std::env::var(key).ok(), home.as_deref()) {
            builder = builder.token(value);
        } else if std::env::var_os("HF_TOKEN_PATH").is_some_and(|v| !v.is_empty()) {
            // The client would otherwise fall back to a different cached credential.
            return Err(Error::Download("HF_TOKEN_PATH does not point to a readable, nonempty token".into()));
        }
    }
    let api = builder.build_sync().map_err(failed)?;
    let (owner, name) = split_id(repo);
    let remote = api.model(owner, name);
    let info = remote.info().revision(revision).send().map_err(failed)?;
    let sha = info
        .sha
        .filter(|s| super::cache::is_commit(s))
        .ok_or_else(|| Error::Download(format!("{repo}: invalid commit returned by hub")))?;
    // Pin every file to the commit we just inspected, even for moving branches.
    let files: Vec<&str> = info.siblings.iter().flatten().map(|s| s.rfilename.as_str()).filter(|f| wanted(f)).collect();
    if !files.contains(&"config.json") {
        return Err(Error::Download(format!("{repo}@{revision} has no config.json")));
    }
    for file in files {
        remote.download_file().filename(file).revision(&sha).send().map_err(failed)?;
    }
    let dir = Search::empty().path(cache).resolve(&format!("{repo}@{sha}"))?;
    super::verify(&dir, true)?;
    // Pinned downloads populate the snapshot only. Publish the branch or tag
    // after verification so a failed transfer leaves the previous ref intact.
    if revision != sha {
        let refs = cache.join(format!("models--{}", repo.replace('/', "--"))).join("refs");
        let path = refs.join(revision);
        std::fs::create_dir_all(path.parent().expect("validated nonempty revision"))?;
        std::fs::write(path, sha)?;
    }
    Ok(dir)
}

/// The user's Hugging Face token, looked up the way `huggingface_hub` does:
/// `HF_TOKEN` (or the older `HUGGING_FACE_HUB_TOKEN`), then the file named by
/// `HF_TOKEN_PATH`, then `token` in `HF_HOME` (default
/// `$XDG_CACHE_HOME/huggingface`, else `~/.cache/huggingface`). It does not depend
/// on which cache the files are downloaded into.
fn token(environment: impl Fn(&str) -> Option<String>, home: Option<&Path>) -> Option<String> {
    let named = |key: &str| environment(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let read = |path: PathBuf| {
        let text = std::fs::read_to_string(path).ok()?;
        let text = text.trim();
        (!text.is_empty()).then(|| text.to_string())
    };
    if let Some(token) = named("HF_TOKEN").or_else(|| named("HUGGING_FACE_HUB_TOKEN")) {
        return Some(token);
    }
    let expand = |value: String| super::expand_home(Path::new(&value), home);
    if let Some(path) = named("HF_TOKEN_PATH") {
        return read(expand(path));
    }
    let hf_home = named("HF_HOME")
        .map(expand)
        .or_else(|| named("XDG_CACHE_HOME").map(|cache| expand(cache).join("huggingface")))
        .or_else(|| home.map(|home| home.join(".cache/huggingface")))?;
    read(hf_home.join("token"))
}

/// Whether a repository file is needed to run the model.
pub(super) fn wanted(file: &str) -> bool {
    if file.split('/').any(|part| part.is_empty() || part.starts_with('.')) {
        return false;
    }
    if let Some(voice) = file.strip_prefix("voices/") {
        return !voice.contains('/');
    }
    if file == "alignment_tokenizer/tokenizer.json" {
        return true;
    }
    #[cfg(epichord_onnx)]
    if file.starts_with("onnx/") {
        return crate::models::onnx::graph_file(file);
    }
    if file.contains('/') || file == "fp8_scales.safetensors" {
        return false;
    }
    let lower = file.to_ascii_lowercase();
    let json = lower.ends_with(".json")
        && (lower == "config.json"
            || lower == "generation_config.json"
            || lower == "special_tokens_map.json"
            || lower.contains("tokenizer")
            || lower.contains("processor")
            || lower.contains("vocab")
            || lower.ends_with(".index.json"));
    json || lower.ends_with(".safetensors") || lower.ends_with(".pth") || lower == "tokenizer.model"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_found_like_huggingface_hub_does() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        std::fs::create_dir_all(home.join(".cache/huggingface")).unwrap();
        std::fs::write(home.join(".cache/huggingface/token"), "hf_default\n").unwrap();
        std::fs::create_dir_all(dir.path().join("hf-home")).unwrap();
        std::fs::write(dir.path().join("hf-home/token"), "hf_home").unwrap();
        std::fs::write(dir.path().join("explicit"), " hf_path ").unwrap();
        let hf_home = dir.path().join("hf-home").display().to_string();
        let explicit = dir.path().join("explicit").display().to_string();
        let lookup = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            token(move |key| pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()), Some(&home))
        };
        let all = [("HF_TOKEN", "hf_env"), ("HF_TOKEN_PATH", explicit.as_str()), ("HF_HOME", hf_home.as_str())];
        assert_eq!(lookup(&all).as_deref(), Some("hf_env"));
        assert_eq!(lookup(&[("HUGGING_FACE_HUB_TOKEN", "hf_old")]).as_deref(), Some("hf_old"));
        assert_eq!(lookup(&all[1..]).as_deref(), Some("hf_path"));
        assert_eq!(lookup(&[("HF_TOKEN", " "), ("HF_HOME", hf_home.as_str())]).as_deref(), Some("hf_home"));
        assert_eq!(lookup(&[]).as_deref(), Some("hf_default"));
        // An explicit token path that does not exist means no token, as in huggingface_hub.
        assert_eq!(lookup(&[("HF_TOKEN_PATH", "/nonexistent/token")]), None);
        assert_eq!(token(|_| None, None), None);
    }

    #[test]
    fn only_runtime_files_are_fetched() {
        for file in ["onnx/model.onnx", "onnx/decoder_model_merged.onnx_data", "onnx/encoder_model.onnx_data_1"] {
            assert_eq!(wanted(file), crate::HAS_ONNX);
        }
        assert!(!wanted("onnx/model_fp16.onnx"));
        for file in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "preprocessor_config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "kokoro-v1_0.pth",
            "voices/af_heart.pt",
            "voices/af_heart.safetensors",
            "alignment_tokenizer/tokenizer.json",
        ] {
            assert!(wanted(file), "{file}");
        }
        for file in [
            "README.md",
            ".gitattributes",
            "chat_template.jinja",
            "samples/a.wav",
            "tests/config.json",
            "assets/x.safetensors",
            "voices/",
            "eval.json",
            "fp8_scales.safetensors",
            "alignment_tokenizer/tokenizer_config.json",
            "voices/..",
            "voices/.hidden.pt",
            "../config.json",
        ] {
            assert!(!wanted(file), "{file}");
        }
    }
}
