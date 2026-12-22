//! What a search root contains: Hugging Face cache repositories, snapshots and
//! plain model folders, and which of their snapshots are complete.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde_json::Value;

use crate::error::{Error, Result};
use crate::types::Architecture;

/// Something under a root that may hold a model.
#[derive(Clone, Debug)]
pub(crate) enum Entry {
    /// A hub-cache repository folder, `models--org--name`, with `refs/` and `snapshots/`.
    Repo { dir: PathBuf, id: String },
    /// A folder with `config.json`: a snapshot or a plain model folder.
    Folder { dir: PathBuf, id: Option<String> },
}

impl Entry {
    /// Whether this entry is the repository `query` ("org/name", or a bare "name").
    pub(crate) fn matches(&self, query: &str) -> bool {
        let same = |id: &str| {
            id.eq_ignore_ascii_case(query) || (!query.contains('/') && name_part(id).eq_ignore_ascii_case(query))
        };
        match self {
            Self::Repo { id, .. } | Self::Folder { id: Some(id), .. } => same(id),
            Self::Folder { dir, id: None } => {
                dir.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case(name_part(query)))
            }
        }
    }

    pub(crate) fn id(&self) -> Option<&str> {
        match self {
            Self::Repo { id, .. } | Self::Folder { id: Some(id), .. } => Some(id),
            Self::Folder { id: None, .. } => None,
        }
    }
}

fn name_part(id: &str) -> &str {
    id.rsplit('/').next().unwrap_or(id)
}

/// `"models--org--name"` as `"org/name"`.
pub(crate) fn repo_id(folder: &str) -> Option<String> {
    let rest = folder.strip_prefix("models--")?;
    if rest.is_empty() {
        return None;
    }
    Some(match rest.split_once("--") {
        Some((org, name)) => format!("{org}/{name}"),
        None => rest.to_string(),
    })
}

/// The repository a snapshot folder belongs to, from `…/models--org--name/snapshots/<rev>`.
pub(crate) fn snapshot_repo(dir: &Path) -> Option<String> {
    let snapshots = dir.parent()?;
    if snapshots.file_name()? != "snapshots" {
        return None;
    }
    repo_id(snapshots.parent()?.file_name()?.to_str()?)
}

fn is_dir(path: &Path) -> bool {
    path.is_dir()
}

fn has_config(dir: &Path) -> bool {
    dir.join("config.json").is_file()
}

fn sorted_children(dir: &Path) -> Vec<PathBuf> {
    let Ok(read) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut children: Vec<PathBuf> = read.filter_map(|e| e.ok().map(|e| e.path())).collect();
    children.sort();
    children
}

/// Whether a folder name is cache bookkeeping rather than a possible model.
fn is_noise(name: &str) -> bool {
    name.starts_with('.')
        || name.starts_with("datasets--")
        || name.starts_with("spaces--")
        || name == "blobs"
        || name == "refs"
        || name == "snapshots"
}

/// Everything under `root` that may hold a model, in a stable order.
///
/// `root` may be a hub cache (`models--org--name/`), an `HF_HOME` (`hub/`), a
/// repository folder, a single model folder (`config.json`), or a folder of
/// model folders (`name/config.json` or `org/name/config.json`).
pub(crate) fn entries(root: &Path) -> Vec<Entry> {
    let mut found = Vec::new();
    collect(root, 0, &mut found);
    found
}

fn collect(root: &Path, depth: usize, found: &mut Vec<Entry>) {
    if !is_dir(root) {
        return;
    }
    let root_name = root.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    if has_config(root) {
        found.push(Entry::Folder { dir: root.to_path_buf(), id: snapshot_repo(root) });
        return;
    }
    if let Some(id) = repo_id(root_name).filter(|_| is_dir(&root.join("snapshots"))) {
        found.push(Entry::Repo { dir: root.to_path_buf(), id });
        return;
    }
    for child in sorted_children(root) {
        let Some(name) = child.file_name().and_then(|n| n.to_str()).map(str::to_owned) else { continue };
        if is_noise(&name) || !is_dir(&child) {
            continue;
        }
        if let Some(id) = repo_id(&name) {
            if is_dir(&child.join("snapshots")) {
                found.push(Entry::Repo { dir: child, id });
            }
        } else if has_config(&child) {
            let id = (depth == 1 && root_name != "hub").then(|| format!("{root_name}/{name}"));
            found.push(Entry::Folder { dir: child, id });
        } else if depth == 0 {
            // `hub/` of an HF_HOME, or `org/` of a plain folder of models.
            collect(&child, 1, found);
        }
    }
}

/// Whether `revision` can name a snapshot: a commit (or commit prefix), or a
/// branch or tag name made of plain components (`main`, `v1.0`, `refs/pr/1`).
/// Absolute paths, `.` and `..` components, and empty components are refused.
pub(crate) fn valid_revision(revision: &str) -> bool {
    !revision.is_empty()
        && revision.len() <= 255
        && revision.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && part.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        })
}

/// Whether `text` looks like a commit hash or an abbreviation of one.
pub(super) fn is_commit(text: &str) -> bool {
    (7..=64).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Snapshots of a repository folder worth trying, best first.
///
/// With a `revision`: the snapshot of that commit, of that ref (`refs/<name>`),
/// or of a unique commit prefix. Without: the snapshot `refs/main` points to,
/// then the others, most recently modified first. Every candidate lies inside
/// the repository's `snapshots/` folder.
///
/// # Errors
///
/// [`Error::Invalid`] for a malformed revision, a ref that does not hold a
/// commit hash, or a commit prefix that matches several snapshots.
pub(crate) fn candidates(repo: &Path, revision: Option<&str>) -> Result<Vec<PathBuf>> {
    let snapshots = repo.join("snapshots");
    let root = snapshots.canonicalize().unwrap_or_else(|_| snapshots.clone());
    let inside = |path: &PathBuf| is_dir(path) && path.canonicalize().is_ok_and(|real| real.starts_with(&root));
    // The snapshot a ref points to; `None` when the ref or its snapshot is absent.
    let target = |name: &str| -> Option<Result<PathBuf>> {
        let hash = std::fs::read_to_string(repo.join("refs").join(name)).ok()?;
        let hash = hash.trim();
        if !is_commit(hash) {
            let repo = repo.display();
            return Some(Err(Error::invalid(format!("{repo}/refs/{name} does not hold a commit hash"))));
        }
        let path = snapshots.join(hash);
        inside(&path).then_some(Ok(path))
    };
    let Some(revision) = revision else {
        let main = target("main").and_then(Result::ok);
        let mut others: Vec<(SystemTime, PathBuf)> = sorted_children(&snapshots)
            .into_iter()
            .filter(|p| inside(p) && Some(p) != main.as_ref())
            .map(|p| (modified(&p), p))
            .collect();
        others.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        return Ok(main.into_iter().chain(others.into_iter().map(|(_, p)| p)).collect());
    };
    if !valid_revision(revision) {
        return Err(Error::invalid(format!(
            "invalid revision {revision:?}: expected a commit or a branch or tag name"
        )));
    }
    if !revision.contains('/') {
        let exact = snapshots.join(revision);
        if inside(&exact) {
            return Ok(vec![exact]);
        }
    }
    if let Some(found) = target(revision) {
        return found.map(|path| vec![path]);
    }
    if is_commit(revision) {
        let matching: Vec<PathBuf> = sorted_children(&snapshots)
            .into_iter()
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(revision)) && inside(p))
            .collect();
        if matching.len() > 1 {
            let names: Vec<String> =
                matching.iter().filter_map(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).collect();
            return Err(Error::invalid(format!(
                "revision {revision} is ambiguous in {}: it matches {}",
                repo.display(),
                names.join(", ")
            )));
        }
        return Ok(matching);
    }
    Ok(Vec::new())
}

/// When a snapshot was last written: its newest entry, or the folder itself.
fn modified(dir: &Path) -> SystemTime {
    let time = |p: &Path| std::fs::symlink_metadata(p).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    sorted_children(dir).iter().map(|p| time(p)).fold(time(dir), SystemTime::max)
}

/// Recognize a snapshot and make sure every file needed to run it is present.
pub(crate) fn inspect(dir: &Path, model: &str, roots: &[PathBuf]) -> Result<Architecture> {
    // Epi's installer can leave a weights-only Hub snapshot. Allow the
    // opt-in downloader to complete it like any other missing sidecar.
    if !has_config(dir)
        && super::PREFERRED.iter().chain(super::MLX_REPOS).any(|(_, name)| model.eq_ignore_ascii_case(name))
    {
        return Err(Error::MissingFile { model: model.to_owned(), file: "config.json".into() });
    }
    let architecture = crate::models::detect(dir)?;
    match missing(dir, architecture, roots) {
        Some(file) => Err(Error::MissingFile { model: model.to_string(), file }),
        None => Ok(architecture),
    }
}

/// A regular, non-empty file, following symlinks into `blobs/`.
fn present(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn top_level(dir: &Path, extensions: &[&str]) -> Vec<PathBuf> {
    sorted_children(dir)
        .into_iter()
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| extensions.contains(&e)))
        .collect()
}

/// The first file `architecture` needs that `dir` lacks.
fn missing(dir: &Path, architecture: Architecture, roots: &[PathBuf]) -> Option<String> {
    #[cfg(epichord_onnx)]
    if dir.join("onnx").is_dir() {
        return crate::models::onnx::missing(dir, architecture);
    }
    match architecture {
        Architecture::CohereAsr => missing_safetensors(dir).or_else(|| {
            ["tokenizer.json", "processor_config.json"].into_iter().find(|f| !present(&dir.join(f))).map(str::to_owned)
        }),
        Architecture::Kokoro => {
            if !top_level(dir, &["safetensors", "pth"]).iter().any(|p| present(p)) {
                return Some("kokoro-v1_0.safetensors".into());
            }
            let available = super::voice_dirs(dir, roots).into_iter().any(|snapshot| {
                sorted_children(&snapshot.join("voices"))
                    .iter()
                    .any(|path| super::voice_id(path).is_some() && present(path))
            });
            (!available).then(|| "voices/af_heart.safetensors".into())
        }
        _ => (!top_level(dir, &["safetensors", "pth"]).iter().any(|p| present(p))).then(|| "weights".into()),
    }
}

/// `model.safetensors`, or every shard named by `model.safetensors.index.json`.
fn missing_safetensors(dir: &Path) -> Option<String> {
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let Ok(text) = std::fs::read(&index) else { return Some("model.safetensors.index.json".into()) };
        let Ok(json) = serde_json::from_slice::<Value>(&text) else {
            return Some("model.safetensors.index.json".into());
        };
        let Some(map) = json.get("weight_map").and_then(Value::as_object) else {
            return Some("model.safetensors.index.json".into());
        };
        let mut shards: Vec<&str> = map.values().filter_map(Value::as_str).collect();
        if shards.is_empty() || shards.len() != map.len() {
            return Some("model.safetensors.index.json".into());
        }
        shards.sort_unstable();
        shards.dedup();
        return shards.into_iter().find(|shard| !present(&dir.join(shard))).map(str::to_owned);
    }
    (!present(&dir.join("model.safetensors"))).then(|| "model.safetensors".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_ids_from_folder_names() {
        assert_eq!(repo_id("models--hexgrad--Kokoro-82M").as_deref(), Some("hexgrad/Kokoro-82M"));
        assert_eq!(repo_id("models--gpt2").as_deref(), Some("gpt2"));
        assert_eq!(repo_id("models--"), None);
        assert_eq!(repo_id("datasets--a--b"), None);
    }

    #[test]
    fn entries_match_ids_and_bare_names() {
        let repo = Entry::Repo { dir: "models--a--Model".into(), id: "a/Model".into() };
        assert!(repo.matches("a/model"));
        assert!(repo.matches("Model"));
        assert!(!repo.matches("b/Model"));
        let folder = Entry::Folder { dir: "/x/Model".into(), id: None };
        assert!(folder.matches("anyone/Model"));
        assert!(folder.matches("model"));
        assert!(!folder.matches("a/Other"));
    }
}
