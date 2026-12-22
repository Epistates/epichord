//! Find models on disk, wherever they are.
//!
//! A [`Search`] looks through Hugging Face caches (`HF_HUB_CACHE`, `HF_HOME`,
//! `~/.cache/huggingface/hub`) and any folders you add: another cache, an
//! `HF_HOME`, a single model folder, or a folder of model folders.
//!
//! ```no_run
//! use epichord::hub::Search;
//! use epichord::Task;
//!
//! let search = Search::new().path("./models");
//! let kokoro = search.resolve("hexgrad/Kokoro-82M")?;
//! let any_recognizer = search.best(Task::SpeechToText);
//! # Ok::<(), epichord::Error>(())
//! ```
//!
//! Nothing here touches the network except `download`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::types::{ModelDir, Task};

mod cache;
#[cfg(feature = "download")]
mod download;
mod verify;

use cache::Entry;
#[cfg(feature = "download")]
pub use download::download;
pub use verify::verify;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) use verify::verify_on_load;

/// What [`EngineBuilder::download`](crate::EngineBuilder::download) fetches for a task left on
/// automatic when nothing is installed: small, fast models, not the largest ones in [`PREFERRED`].
#[cfg(epichord_onnx)]
pub const DOWNLOAD_DEFAULTS: &[(Task, &str)] = &[
    (Task::SpeechToText, "onnx-community/cohere-transcribe-2.0-nano-ONNX"),
    (Task::TextToSpeech, "onnx-community/Kokoro-82M-v1.0-ONNX"),
];

/// Models fetched by default when downloads are enabled.
#[cfg(not(epichord_onnx))]
pub const DOWNLOAD_DEFAULTS: &[(Task, &str)] = &[
    (Task::SpeechToText, "mlx-community/cohere-transcribe-2.0-nano-8bit"),
    (Task::TextToSpeech, "mlx-community/Kokoro-82M-bf16"),
];

/// Repositories to prefer for each task, best first, when several are installed.
#[cfg(epichord_onnx)]
pub const PREFERRED: &[(Task, &str)] = DOWNLOAD_DEFAULTS;

/// Preferred MLX repositories, best first.
#[cfg(not(epichord_onnx))]
pub const PREFERRED: &[(Task, &str)] = MLX_REPOS;

const MLX_REPOS: &[(Task, &str)] = &[
    (Task::SpeechToText, "CohereLabs/cohere-transcribe-2.0"),
    (Task::SpeechToText, "CohereLabs/cohere-transcribe-2.0-nano"),
    (Task::SpeechToText, "mlx-community/cohere-transcribe-2.0-nano-8bit"),
    (Task::TextToSpeech, "mlx-community/Kokoro-82M-bf16"),
    (Task::TextToSpeech, "hexgrad/Kokoro-82M"),
];

/// One known compatible Hugging Face repository.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SupportedModel {
    /// Speech task served by the repository.
    pub task: &'static str,
    /// Hugging Face repository ID.
    pub repo: &'static str,
    /// Whether automatic downloads choose this model for its task.
    pub download_default: bool,
}

/// Built-in model catalog in preference order. Requires no engine, cache or network.
/// Other checkpoints using the same architectures may work too.
pub fn supported_models() -> Vec<SupportedModel> {
    PREFERRED
        .iter()
        .map(|&(task, repo)| SupportedModel {
            task: task.name(),
            repo,
            download_default: DOWNLOAD_DEFAULTS.contains(&(task, repo)),
        })
        .collect()
}

/// Where to look for models.
///
/// Roots are searched in order: folders added with [`Search::path`] first, in
/// the order they were added, then the default Hugging Face caches.
#[derive(Clone, Debug)]
pub struct Search {
    roots: Vec<PathBuf>,
    /// How many of `roots` were added with [`Search::path`].
    custom: usize,
}

impl Default for Search {
    fn default() -> Self {
        Self::new()
    }
}

impl Search {
    /// The default roots, most specific first: `HF_HUB_CACHE` (or the older
    /// `HUGGINGFACE_HUB_CACHE`), `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`,
    /// then `~/.cache/huggingface/hub`. Duplicates are dropped and `~` is
    /// expanded; folders that do not exist stay listed (they appear in
    /// [`Error::ModelNotFound`]) but are skipped.
    pub fn new() -> Self {
        let home = std::env::home_dir();
        Self::with_environment(|key| std::env::var(key).ok(), home.as_deref())
    }

    /// No roots at all; add them with [`Search::path`].
    pub fn empty() -> Self {
        Self { roots: Vec::new(), custom: 0 }
    }

    fn with_environment(environment: impl Fn(&str) -> Option<String>, home: Option<&Path>) -> Self {
        let named = |key: &str| {
            let value = environment(key)?;
            let value = value.trim();
            (!value.is_empty()).then(|| expand_home(Path::new(value), home))
        };
        let mut search = Self::empty();
        let defaults = [
            named("HF_HUB_CACHE"),
            named("HUGGINGFACE_HUB_CACHE"),
            named("HF_HOME").map(|root| root.join("hub")),
            named("XDG_CACHE_HOME").map(|root| root.join("huggingface/hub")),
            home.map(|home| home.join(".cache/huggingface/hub")),
        ];
        for root in defaults.into_iter().flatten() {
            if !search.contains(&root) {
                search.roots.push(root);
            }
        }
        search
    }

    /// Search `folder` before the default roots (and after folders added
    /// earlier). It may be a hub cache (holding `models--org--name`), an
    /// `HF_HOME` (holding `hub/`), a single model or snapshot folder (holding
    /// `config.json`), or a plain folder of model folders such as
    /// `./models/Kokoro-82M/config.json` or `./models/hexgrad/Kokoro-82M/config.json`.
    #[must_use]
    pub fn path(mut self, folder: impl Into<PathBuf>) -> Self {
        let home = std::env::home_dir();
        let folder = expand_home(&folder.into(), home.as_deref());
        if let Some(index) = self.position(&folder) {
            if index < self.custom {
                return self;
            }
            self.roots.remove(index);
        }
        self.roots.insert(self.custom, folder);
        self.custom += 1;
        self
    }

    /// Every root, in search order, including ones that do not exist.
    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    fn contains(&self, path: &Path) -> bool {
        self.position(path).is_some()
    }

    fn position(&self, path: &Path) -> Option<usize> {
        let key = same_file_key(path);
        self.roots.iter().position(|root| same_file_key(root) == key)
    }

    /// Find one model.
    ///
    /// `model` is a repository id (`"CohereLabs/cohere-transcribe-2.0"`), optionally
    /// with a revision (`"org/name@<commit or ref>"`), a bare repository name
    /// (`"Kokoro-82M"`), or the path of a model folder, snapshot or cache
    /// repository folder.
    ///
    /// Revisions are chosen in this order: the explicit revision (a commit, a
    /// unique commit prefix, or a ref resolved through `refs/<name>`); else the
    /// snapshot `refs/main` points to; else the most recently modified complete
    /// snapshot. The returned path is canonical (symlinks resolved).
    ///
    /// # Errors
    ///
    /// [`Error::ModelNotFound`] when no root holds the model,
    /// [`Error::MissingFile`] when only incomplete snapshots exist, and
    /// [`Error::UnsupportedModel`] when it exists but is not an architecture
    /// this crate runs.
    pub fn resolve(&self, model: &str) -> Result<ModelDir> {
        let (id, revision) = match model.rsplit_once('@') {
            Some((id, revision)) if is_repo_id(id) => (id, Some(revision)),
            Some((path, revision)) if !Path::new(model).exists() && Path::new(path).exists() => (path, Some(revision)),
            _ => (model, None),
        };
        if let Some(revision) = revision {
            if !cache::valid_revision(revision) {
                return Err(Error::Invalid(format!(
                    "invalid revision {revision:?} in {model:?}: expected a commit or a branch or tag name"
                )));
            }
            if is_repo_id(id) && !id.contains('/') {
                return Err(Error::Invalid(format!(
                    "{model:?}: a revision needs the full repository id, such as org/{id}@{revision}"
                )));
            }
        }
        if !is_repo_id(id) || Path::new(id).join("config.json").is_file() {
            return self.resolve_path(model, Path::new(id), revision);
        }
        let mut failure = None;
        for root in &self.roots {
            for entry in cache::entries(root).into_iter().filter(|entry| entry.matches(id)) {
                match open(&entry, revision, &self.roots) {
                    Ok(found) => return Ok(found),
                    Err(error) => {
                        failure.get_or_insert(error);
                    }
                }
            }
        }
        Err(failure.unwrap_or_else(|| Error::ModelNotFound { model: model.to_string(), searched: self.roots.clone() }))
    }

    fn resolve_path(&self, model: &str, path: &Path, revision: Option<&str>) -> Result<ModelDir> {
        let home = std::env::home_dir();
        let path = expand_home(path, home.as_deref());
        let not_found = || Error::ModelNotFound { model: model.to_string(), searched: vec![path.clone()] };
        let entry = cache::entries(&path).into_iter().find(|entry| match entry {
            Entry::Repo { dir, .. } | Entry::Folder { dir, .. } => dir == &path,
        });
        open(&entry.ok_or_else(not_found)?, revision, &self.roots)
    }

    /// Every supported, complete model under the roots: one per repository
    /// (the best revision, from the first root that has one), in search order.
    /// Unsupported and incomplete snapshots are skipped.
    pub fn discover(&self) -> Vec<ModelDir> {
        let mut seen_ids = HashSet::new();
        let mut seen_paths = HashSet::new();
        let mut found = Vec::new();
        for root in &self.roots {
            for entry in cache::entries(root) {
                if entry.id().is_some_and(|id| seen_ids.contains(&id.to_ascii_lowercase())) {
                    continue;
                }
                let Ok(model) = open(&entry, None, &self.roots) else { continue };
                if !seen_paths.insert(model.path.clone()) {
                    continue;
                }
                if let Some(id) = &model.repo {
                    seen_ids.insert(id.to_ascii_lowercase());
                }
                found.push(model);
            }
        }
        found
    }

    /// The preferred installed model for `task`: the first of [`PREFERRED`]
    /// that is installed, else the first discovered model for the task.
    pub fn best(&self, task: Task) -> Option<ModelDir> {
        preferred(&self.discover(), task).cloned()
    }

    /// Download a repository snapshot into the first root (a hub cache, or the
    /// `hub/` folder of an `HF_HOME`) and return it. Only the files needed to
    /// run are fetched: configuration, tokenizer and processor JSON,
    /// weights (including FP32 graphs and sidecars in ONNX builds),
    /// `voices/*` and `alignment_tokenizer/tokenizer.json` (word timings).
    ///
    /// # Errors
    ///
    /// [`Error::Download`] when the hub cannot be reached or refuses, and the
    /// errors of [`Search::resolve`] for what was downloaded.
    #[cfg(feature = "download")]
    pub fn download(&self, repo: &str, revision: Option<&str>) -> Result<ModelDir> {
        let root = self.roots.first().ok_or_else(|| Error::Download("no folder to download into".into()))?;
        let cache = if root.join("hub").is_dir() { root.join("hub") } else { root.clone() };
        download::into(&cache, repo, revision)
    }
}

/// Select the default for a task from an existing discovery result without
/// walking the caches again. Ties retain the discovery order.
pub fn preferred(found: &[ModelDir], task: Task) -> Option<&ModelDir> {
    found
        .iter()
        .filter(|m| m.architecture.task() == task && (!crate::HAS_ONNX || m.path.join("onnx").is_dir()))
        .min_by_key(|model| {
            PREFERRED.iter().position(|(t, id)| *t == task && is_named(model, id)).unwrap_or(usize::MAX)
        })
}

/// Locate companion files even in incomplete copies of a Hub repository.
/// Look up the named repository directly to avoid another full cache walk.
pub(crate) fn snapshots(root: &Path, repo: &str, revision: Option<&str>) -> Vec<PathBuf> {
    let folder = format!("models--{}", repo.replace('/', "--"));
    if cache::snapshot_repo(root).is_some_and(|id| id.eq_ignore_ascii_case(repo)) {
        return if revision.is_none_or(|rev| root.ends_with(rev)) { vec![root.to_owned()] } else { vec![] };
    }
    let mut dirs = vec![root.join(&folder), root.join("hub").join(&folder)];
    if root.ends_with(&folder) {
        dirs.insert(0, root.to_owned());
    }
    dirs.into_iter()
        .filter(|dir| dir.is_dir())
        .flat_map(|dir| cache::candidates(&dir, revision).unwrap_or_default())
        .collect()
}

/// Voice packs can be installed independently. Only combine copies of
/// exactly the same repository and commit, with the chosen snapshot first.
pub(crate) fn voice_dirs(dir: &Path, roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs = vec![dir.to_owned()];
    if let Some(repo) = cache::snapshot_repo(dir)
        && let Some(revision) = dir.file_name().and_then(|name| name.to_str())
        && cache::is_commit(revision)
    {
        for root in roots {
            for snapshot in snapshots(root, &repo, Some(revision)) {
                if snapshot.ends_with(revision) && !dirs.contains(&snapshot) {
                    dirs.push(snapshot);
                }
            }
        }
    }
    dirs
}

/// Voice filenames understood by the English front ends.
pub(crate) fn voice_id(path: &Path) -> Option<&str> {
    matches!(path.extension()?.to_str()?, "safetensors" | "pt").then(|| english_id(path)).flatten()
}

pub(crate) fn english_id(path: &Path) -> Option<&str> {
    let id = path.file_stem()?.to_str()?;
    let valid = id.len() > 3
        && id.starts_with(['a', 'b'])
        && id.as_bytes()[2] == b'_'
        && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    valid.then_some(id)
}

/// Whether `model` is the repository `id`, or a plain folder of the same name.
fn is_named(model: &ModelDir, id: &str) -> bool {
    match &model.repo {
        Some(repo) => repo.eq_ignore_ascii_case(id),
        None => model
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(id.rsplit('/').next().unwrap_or(id))),
    }
}

/// Open the best snapshot of an entry, or the one at `revision`.
fn open(entry: &Entry, revision: Option<&str>, roots: &[PathBuf]) -> Result<ModelDir> {
    match entry {
        Entry::Folder { dir, id } => {
            let name = id.clone().unwrap_or_else(|| folder_name(dir));
            if let Some(revision) = revision {
                return Err(Error::Invalid(format!(
                    "{} is a model folder, not a Hugging Face cache repository: it has no revision {revision:?}",
                    dir.display()
                )));
            }
            let architecture = cache::inspect(dir, &name, roots)?;
            Ok(ModelDir { path: canonical(dir), repo: id.clone(), architecture })
        }
        Entry::Repo { dir, id } => {
            let mut failure = None;
            for snapshot in cache::candidates(dir, revision)? {
                match cache::inspect(&snapshot, id, roots) {
                    Ok(architecture) => {
                        return Ok(ModelDir { path: canonical(&snapshot), repo: Some(id.clone()), architecture });
                    }
                    Err(error) => {
                        failure.get_or_insert(error);
                    }
                }
            }
            let model = match revision {
                Some(revision) => format!("{id}@{revision}"),
                None => id.clone(),
            };
            Err(failure.unwrap_or_else(|| Error::ModelNotFound { model, searched: vec![dir.clone()] }))
        }
    }
}

fn folder_name(dir: &Path) -> String {
    dir.file_name().map_or_else(|| dir.display().to_string(), |n| n.to_string_lossy().into_owned())
}

fn canonical(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

/// Identity of a folder for de-duplication: canonical when it exists.
fn same_file_key(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.components().collect())
}

fn expand_home(path: &Path, home: Option<&Path>) -> PathBuf {
    match (path.strip_prefix("~"), home) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path.to_path_buf(),
    }
}

/// `"org/name"` or `"name"`, as opposed to a filesystem path.
fn is_repo_id(text: &str) -> bool {
    let valid = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && !part.starts_with('~')
            && part.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    };
    match text.split_once('/') {
        Some((org, name)) => valid(org) && valid(name) && !name.contains('/'),
        None => valid(text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_roots_are_ordered_expanded_and_unique() {
        let home = Path::new("/home/me");
        let environment = |key: &str| match key {
            "HF_HUB_CACHE" => Some(" ~/hubcache ".to_string()),
            "HF_HOME" => Some("/data/hf".to_string()),
            "XDG_CACHE_HOME" => Some("/home/me/.cache".to_string()),
            _ => None,
        };
        let search = Search::with_environment(environment, Some(home)).path("/extra").path("/data/hf/hub");
        let expected: Vec<PathBuf> =
            ["/extra", "/data/hf/hub", "/home/me/hubcache", "/home/me/.cache/huggingface/hub"].map(Into::into).into();
        assert_eq!(search.roots(), expected);
        assert!(Search::empty().roots().is_empty());
    }

    #[test]
    fn repo_ids_and_paths_are_told_apart() {
        for id in ["org/name", "name", "CohereLabs/cohere-transcribe-2.0", "a/b.c_d"] {
            assert!(is_repo_id(id), "{id}");
        }
        for path in ["/abs/path", "./models/x", "~/models", "a/b/c", "", "../x", "a/"] {
            assert!(!is_repo_id(path), "{path}");
        }
    }
}
