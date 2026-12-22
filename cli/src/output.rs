//! How results are printed. Pure functions, so they can be tested.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use epichord::hub::Search;
use epichord::{ModelDir, Task, Transcript, VoiceInfo};
use serde_json::{Value, json};

/// A transcript as plain text; with `timestamps`, one `[start - end] word` line per word.
pub fn transcript_text(transcript: &Transcript, timestamps: bool) -> String {
    if !timestamps || transcript.words.is_empty() {
        return transcript.text.clone();
    }
    let mut out = String::new();
    for word in &transcript.words {
        let _ = writeln!(out, "[{:7.2} - {:7.2}] {}", word.start, word.end, word.text);
    }
    out.trim_end().to_string()
}

/// One JSON object per transcribed file.
pub fn transcript_json(file: &Path, transcript: &Transcript) -> Value {
    json!({
        "file": file.display().to_string(),
        "text": transcript.text,
        "words": transcript.words,
    })
}

/// A model for `epichord models --json`.
pub fn model_json(model: &ModelDir, default: bool) -> Value {
    json!({
        "model": model.name(),
        "repo": model.repo,
        "path": model.path.display().to_string(),
        "architecture": model.architecture.to_string(),
        "task": model.architecture.task().name(),
        "default": default,
    })
}

/// The `epichord models` table.
pub fn model_table(models: &[ModelDir], defaults: &[PathBuf], search: &Search) -> String {
    if models.is_empty() {
        let roots: Vec<String> = search.roots().iter().map(|root| root.display().to_string()).collect();
        return format!(
            "No models found.\nSearched: {}\nRun epichord models --supported to find compatible repositories. Pass --model-path <dir> to use local files.",
            roots.join(", ")
        );
    }
    let mut rows = vec![["TASK", "ARCHITECTURE", "MODEL", "", "PATH"].map(String::from)];
    for model in models {
        let default = is_default(model, defaults);
        rows.push([
            model.architecture.task().name().to_string(),
            model.architecture.to_string(),
            model.name(),
            if default { "(default)".into() } else { String::new() },
            model.path.display().to_string(),
        ]);
    }
    columns(&rows)
}

/// The folders an engine would pick by default, one per task. Scans the disk,
/// so compute it once and pass it to [`is_default`] and [`model_table`].
pub fn defaults(found: &[ModelDir]) -> Vec<PathBuf> {
    [Task::SpeechToText, Task::TextToSpeech]
        .into_iter()
        .filter_map(|task| epichord::hub::preferred(found, task))
        .map(|best| best.path.clone())
        .collect()
}

/// Whether `model` is one of the `defaults`.
pub fn is_default(model: &ModelDir, defaults: &[PathBuf]) -> bool {
    defaults.contains(&model.path)
}

/// The `epichord voices` table.
pub fn voice_table(voices: &[VoiceInfo], default: &str) -> String {
    let mut rows = vec![["VOICE", "LANGUAGE", "GENDER", ""].map(String::from)];
    for voice in voices {
        rows.push([
            voice.id.clone(),
            voice.language.clone(),
            voice.gender.map_or_else(String::new, |gender| format!("{gender:?}").to_lowercase()),
            if voice.id == default { "(default)".into() } else { String::new() },
        ]);
    }
    columns(&rows)
}

/// Left-aligned columns separated by two spaces, without trailing blanks.
fn columns<const N: usize>(rows: &[[String; N]]) -> String {
    let widths: Vec<usize> =
        (0..N).map(|column| rows.iter().map(|row| row[column].chars().count()).max().unwrap_or(0)).collect();
    let lines: Vec<String> = rows
        .iter()
        .map(|row| {
            let cells: Vec<String> = row.iter().zip(&widths).map(|(cell, width)| format!("{cell:<width$}")).collect();
            cells.join("  ").trim_end().to_string()
        })
        .collect();
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use epichord::{Architecture, Gender, Word};

    use super::*;

    fn transcript() -> Transcript {
        let mut transcript = Transcript::default();
        transcript.text = "hello world".into();
        transcript.words = vec![
            Word { text: "hello".into(), start: 0.0, end: 0.5 },
            Word { text: "world".into(), start: 0.6, end: 1.25 },
        ];
        transcript
    }

    #[test]
    fn text_output_has_optional_timestamps() {
        assert_eq!(transcript_text(&transcript(), false), "hello world");
        let timed = transcript_text(&transcript(), true);
        assert_eq!(timed.lines().count(), 2);
        assert!(timed.lines().next().unwrap().ends_with("hello"));
        assert!(timed.contains("1.25"));
        let mut untimed = transcript();
        untimed.words.clear();
        assert_eq!(transcript_text(&untimed, true), "hello world");
    }

    #[test]
    fn json_output_carries_file_text_and_words() {
        let value = transcript_json(&PathBuf::from("a.wav"), &transcript());
        assert_eq!(value["file"], "a.wav");
        assert_eq!(value["text"], "hello world");
        assert_eq!(value["words"][1]["end"], 1.25);
    }

    #[test]
    fn models_serialize_with_task_and_architecture() {
        let model = ModelDir { path: "/m".into(), repo: Some("org/name".into()), architecture: Architecture::Kokoro };
        let value = model_json(&model, true);
        assert_eq!(value["task"], "text-to-speech");
        assert_eq!(value["architecture"], "kokoro");
        assert_eq!(value["model"], "org/name");
        assert_eq!(value["default"], true);
    }

    #[test]
    fn tables_align_and_mark_the_default() {
        let voices = vec![
            VoiceInfo { id: "af_heart".into(), language: "en-US".into(), gender: Some(Gender::Female) },
            VoiceInfo { id: "bm_george".into(), language: "en-GB".into(), gender: Some(Gender::Male) },
        ];
        let table = voice_table(&voices, "af_heart");
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[1].ends_with("(default)") && !lines[2].contains("default"));
        assert_eq!(lines[1].find("en-US"), lines[2].find("en-GB"));
    }

    #[test]
    fn defaults_are_marked_without_rescanning() {
        let model = |name: &str, architecture| ModelDir {
            path: format!("/m/{name}").into(),
            repo: Some(name.into()),
            architecture,
        };
        let models = [model("a/stt", Architecture::CohereAsr), model("b/stt", Architecture::CohereAsr)];
        let defaults = vec![PathBuf::from("/m/b/stt")];
        assert!(!is_default(&models[0], &defaults) && is_default(&models[1], &defaults));
        let table = model_table(&models, &defaults, &Search::empty());
        let marked: Vec<&str> = table.lines().filter(|line| line.contains("(default)")).collect();
        assert_eq!(marked.len(), 1);
        assert!(marked[0].contains("b/stt"));
    }

    #[test]
    fn an_empty_model_list_says_where_it_looked() {
        let search = Search::empty().path("/nowhere");
        let text = model_table(&[], &[], &search);
        assert!(text.contains("/nowhere") && text.contains("--model-path"));
    }
}
