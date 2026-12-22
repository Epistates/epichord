//! Model discovery against fake Hugging Face layouts in temporary folders, and
//! (ignored) against real caches named by `EPICHORD_HF_HUB`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use epichord::hub::{self, PREFERRED, Search};
use epichord::{Architecture, Error, Task};

const COHERE: &str = r#"{"model_type": "cohere_asr_v2"}"#;
const KOKORO: &str = r#"{"istftnet": {}, "plbert": {}}"#;
const WHISPER: &str = r#"{"model_type": "whisper"}"#;

fn write(path: &Path, contents: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

/// A blob under `repo/blobs`, linked from `snapshot/file` the way the hub client does.
fn link(repo: &Path, snapshot: &Path, file: &str, contents: &[u8]) {
    let blob = repo.join("blobs").join(format!("{:x}-{}", contents.len(), file.replace('/', "_")));
    write(&blob, contents);
    let target = snapshot.join(file);
    fs::create_dir_all(target.parent().unwrap()).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&blob, &target).unwrap();
    #[cfg(not(unix))]
    fs::hard_link(&blob, &target).unwrap();
}

/// Files a complete snapshot of each fake architecture needs.
fn files(config: &str) -> Vec<(&'static str, &[u8])> {
    let mut files: Vec<(&str, &[u8])> = vec![("config.json", config.as_bytes())];
    if config == COHERE {
        files.extend([
            ("model.safetensors", &b"weights"[..]),
            ("tokenizer.json", b"{}"),
            ("processor_config.json", b"{}"),
        ]);
    } else if config == KOKORO {
        files.extend([("kokoro-v1_0.safetensors", &b"weights"[..]), ("voices/af_heart.safetensors", b"voice")]);
    } else {
        files.push(("model.safetensors", b"weights"));
    }
    files
}

/// `cache/models--org--name/snapshots/<revision>` with symlinked blobs; `main`
/// sets `refs/main`. Returns the snapshot folder.
fn snapshot(cache: &Path, repo: &str, revision: &str, config: &str, main: bool) -> PathBuf {
    let folder = cache.join(format!("models--{}", repo.replace('/', "--")));
    let snapshot = folder.join("snapshots").join(revision);
    for (file, contents) in files(config) {
        link(&folder, &snapshot, file, contents);
    }
    if main {
        write(&folder.join("refs/main"), revision.as_bytes());
    }
    snapshot
}

/// A plain model folder with real files.
fn folder(path: &Path, config: &str) -> PathBuf {
    for (file, contents) in files(config) {
        write(&path.join(file), contents);
    }
    path.to_path_buf()
}

fn search(roots: &[&Path]) -> Search {
    roots.iter().fold(Search::empty(), |search, root| search.path(*root))
}

fn canonical(path: &Path) -> PathBuf {
    path.canonicalize().unwrap()
}

#[test]
fn resolves_a_hub_cache_snapshot() {
    let cache = tempfile::tempdir().unwrap();
    let snap = snapshot(cache.path(), "CohereLabs/cohere-transcribe-2.0-nano", "abc123", COHERE, true);
    let found = search(&[cache.path()]).resolve("CohereLabs/cohere-transcribe-2.0-nano").unwrap();
    assert_eq!(found.path, canonical(&snap));
    assert_eq!(found.repo.as_deref(), Some("CohereLabs/cohere-transcribe-2.0-nano"));
    assert_eq!(found.architecture, Architecture::CohereAsr);
    // Repository ids are case-insensitive, and a bare name is enough.
    let search = search(&[cache.path()]);
    assert_eq!(search.resolve("coherelabs/COHERE-transcribe-2.0-nano").unwrap().path, found.path);
    assert_eq!(search.resolve("cohere-transcribe-2.0-nano").unwrap().path, found.path);
    // Files are readable through the snapshot's symlinks.
    assert_eq!(fs::read(found.path.join("model.safetensors")).unwrap(), b"weights");
}

#[test]
fn chooses_revisions() {
    let cache = tempfile::tempdir().unwrap();
    let repo = "mlx-community/Kokoro-82M-bf16";
    let old = snapshot(cache.path(), repo, "1111111aaaa", KOKORO, false);
    let new = snapshot(cache.path(), repo, "2222222bbbb", KOKORO, true);
    let tagged = snapshot(cache.path(), repo, "3333333cccc", KOKORO, false);
    let folder = cache.path().join("models--mlx-community--Kokoro-82M-bf16");
    write(&folder.join("refs/v1.0"), b"3333333cccc\n");
    let search = search(&[cache.path()]);
    assert_eq!(search.resolve(repo).unwrap().path, canonical(&new), "refs/main wins");
    assert_eq!(search.resolve(&format!("{repo}@1111111aaaa")).unwrap().path, canonical(&old), "commit");
    assert_eq!(search.resolve(&format!("{repo}@1111111")).unwrap().path, canonical(&old), "commit prefix");
    assert_eq!(search.resolve(&format!("{repo}@v1.0")).unwrap().path, canonical(&tagged), "ref name");
    assert_eq!(search.resolve(&format!("{repo}@main")).unwrap().path, canonical(&new), "main by name");
    match search.resolve(&format!("{repo}@deadbeef")) {
        Err(Error::ModelNotFound { model, .. }) => assert!(model.ends_with("@deadbeef"), "{model}"),
        other => panic!("{other:?}"),
    }
}

/// Set the modification time of a snapshot of real files and of everything in it.
fn touch(snapshot: &Path, age: Duration) {
    let time = SystemTime::now() - age;
    for entry in fs::read_dir(snapshot).unwrap() {
        fs::File::open(entry.unwrap().path()).unwrap().set_modified(time).unwrap();
    }
    fs::File::open(snapshot).unwrap().set_modified(time).unwrap();
}

#[test]
fn without_refs_the_newest_complete_snapshot_wins() {
    let cache = tempfile::tempdir().unwrap();
    let repo = cache.path().join("models--hexgrad--Kokoro-82M");
    let older = folder(&repo.join("snapshots/aaaa"), KOKORO);
    let newer = folder(&repo.join("snapshots/bbbb"), KOKORO);
    let newest_but_broken = repo.join("snapshots/cccc");
    write(&newest_but_broken.join("config.json"), KOKORO.as_bytes());
    touch(&older, Duration::from_secs(3600));
    touch(&newer, Duration::from_secs(60));
    let found = search(&[cache.path()]).resolve("hexgrad/Kokoro-82M").unwrap();
    assert_eq!(found.path, canonical(&newer));
    assert_eq!(found.architecture, Architecture::Kokoro);
}

#[test]
fn incomplete_snapshots_are_skipped_or_reported() {
    let cache = tempfile::tempdir().unwrap();
    // Weights missing entirely.
    let missing = cache.path().join("models--CohereLabs--cohere-transcribe-2.0/snapshots/aaaa");
    write(&missing.join("config.json"), COHERE.as_bytes());
    write(&cache.path().join("models--CohereLabs--cohere-transcribe-2.0/refs/main"), b"aaaa");
    // Weights linked to a blob that never finished downloading.
    let dangling = snapshot(cache.path(), "hexgrad/Kokoro-82M", "bbbb", KOKORO, true);
    fs::remove_file(dangling.join("kokoro-v1_0.safetensors").canonicalize().unwrap()).unwrap();
    let search = search(&[cache.path()]);
    assert!(search.discover().is_empty());
    match search.resolve("CohereLabs/cohere-transcribe-2.0") {
        Err(Error::MissingFile { model, file }) => {
            assert_eq!((model.as_str(), file.as_str()), ("CohereLabs/cohere-transcribe-2.0", "model.safetensors"))
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(search.resolve("hexgrad/Kokoro-82M"), Err(Error::MissingFile { .. })));
    // A complete older snapshot is used when `main` is incomplete.
    let fallback = snapshot(cache.path(), "CohereLabs/cohere-transcribe-2.0", "cccc", COHERE, false);
    assert_eq!(search.resolve("CohereLabs/cohere-transcribe-2.0").unwrap().path, canonical(&fallback));
}

#[test]
fn sharded_weights_must_all_be_present() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("sharded");
    write(&model.join("config.json"), COHERE.as_bytes());
    write(&model.join("tokenizer.json"), b"{}");
    write(&model.join("processor_config.json"), b"{}");
    let index = r#"{"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}"#;
    write(&model.join("model.safetensors.index.json"), index.as_bytes());
    write(&model.join("model-1.safetensors"), b"x");
    let search = Search::empty();
    match search.resolve(model.to_str().unwrap()) {
        Err(Error::MissingFile { file, .. }) => assert_eq!(file, "model-2.safetensors"),
        other => panic!("{other:?}"),
    }
    write(&model.join("model-2.safetensors"), b"x");
    assert_eq!(search.resolve(model.to_str().unwrap()).unwrap().architecture, Architecture::CohereAsr);
}

#[test]
fn unsupported_models_are_skipped_in_discovery_and_rejected_by_name() {
    let cache = tempfile::tempdir().unwrap();
    snapshot(cache.path(), "openai/whisper-large-v3", "aaaa", WHISPER, true);
    let gguf = cache.path().join("models--someone--gguf/snapshots/bbbb");
    write(&gguf.join("model.gguf"), b"x");
    fs::create_dir_all(cache.path().join("datasets--a--b/snapshots/cccc")).unwrap();
    fs::create_dir_all(cache.path().join(".locks")).unwrap();
    let kokoro = snapshot(cache.path(), "hexgrad/Kokoro-82M", "dddd", KOKORO, true);
    let search = search(&[cache.path()]);
    let found = search.discover();
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].path, canonical(&kokoro));
    assert!(matches!(search.resolve("openai/whisper-large-v3"), Err(Error::UnsupportedModel { .. })));
    assert!(matches!(search.resolve("someone/gguf"), Err(Error::UnsupportedModel { .. })));
}

#[test]
fn accepts_every_kind_of_folder() {
    let dir = tempfile::tempdir().unwrap();
    // HF_HOME with hub/ inside.
    let home = dir.path().join("hf-home");
    snapshot(&home.join("hub"), "CohereLabs/cohere-transcribe-2.0-nano", "aaaa", COHERE, true);
    // A plain folder of model folders, flat and org/name.
    let models = dir.path().join("models");
    let flat = folder(&models.join("Kokoro-82M"), KOKORO);
    let nested = folder(&models.join("mlx-community/cohere-transcribe-2.0-nano-8bit"), COHERE);
    folder(&models.join("whisper"), WHISPER);
    // A single model folder.
    let single = folder(&dir.path().join("my-voice"), KOKORO);

    let search = search(&[&home, &models, &single]);
    let found = search.discover();
    let names: Vec<String> = found.iter().map(|m| m.name()).collect();
    assert_eq!(
        names,
        [
            "CohereLabs/cohere-transcribe-2.0-nano",
            "Kokoro-82M",
            "mlx-community/cohere-transcribe-2.0-nano-8bit",
            "my-voice"
        ],
    );
    assert_eq!(found[1].repo, None);
    assert_eq!(search.resolve("hexgrad/Kokoro-82M").unwrap().path, canonical(&flat));
    assert_eq!(search.resolve("mlx-community/cohere-transcribe-2.0-nano-8bit").unwrap().path, canonical(&nested));
    assert_eq!(search.resolve("my-voice").unwrap().path, canonical(&single));
    // Paths resolve directly, with or without a search root.
    let by_path = Search::empty().resolve(flat.to_str().unwrap()).unwrap();
    assert_eq!((by_path.path, by_path.architecture), (canonical(&flat), Architecture::Kokoro));
    let repo_folder = home.join("hub/models--CohereLabs--cohere-transcribe-2.0-nano");
    let by_repo_path = Search::empty().resolve(repo_folder.to_str().unwrap()).unwrap();
    assert_eq!(by_repo_path.repo.as_deref(), Some("CohereLabs/cohere-transcribe-2.0-nano"));
    let at_revision = format!("{}@aaaa", repo_folder.display());
    assert_eq!(Search::empty().resolve(&at_revision).unwrap().path, by_repo_path.path);
    // A snapshot folder knows its repository.
    let snap = repo_folder.join("snapshots/aaaa");
    let by_snapshot = Search::empty().resolve(snap.to_str().unwrap()).unwrap();
    assert_eq!(by_snapshot.repo.as_deref(), Some("CohereLabs/cohere-transcribe-2.0-nano"));
}

#[test]
fn not_found_lists_every_root() {
    let dir = tempfile::tempdir().unwrap();
    let absent = dir.path().join("absent");
    let search = search(&[dir.path(), &absent]);
    assert_eq!(search.roots(), [dir.path().to_path_buf(), absent.clone()]);
    match search.resolve("org/model") {
        Err(Error::ModelNotFound { model, searched }) => {
            assert_eq!(model, "org/model");
            assert_eq!(searched, [dir.path().to_path_buf(), absent]);
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(Search::empty().resolve("/no/such/folder"), Err(Error::ModelNotFound { .. })));
}

#[test]
fn roots_are_ordered_and_deduplicated() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a"), dir.path().join("b"));
    fs::create_dir_all(&a).unwrap();
    let search = Search::empty().path(&a).path(&b).path(dir.path().join("a/../a"));
    assert_eq!(search.roots(), [a.clone(), b.clone()]);
    // Added folders come before the defaults, which stay listed.
    let defaults = Search::new();
    let with = Search::new().path(&a);
    assert_eq!(with.roots()[0], a);
    assert_eq!(&with.roots()[1..], defaults.roots());
}

#[test]
fn earlier_roots_win_and_discovery_is_unique() {
    let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let repo = "mlx-community/Kokoro-82M-bf16";
    let winner = snapshot(first.path(), repo, "aaaa", KOKORO, true);
    snapshot(second.path(), repo, "bbbb", KOKORO, true);
    let search = search(&[first.path(), second.path()]);
    assert_eq!(search.resolve(repo).unwrap().path, canonical(&winner));
    let found = search.discover();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].path, canonical(&winner));
    // An HF_HOME and its own hub/ yield each model once.
    let home = tempfile::tempdir().unwrap();
    snapshot(&home.path().join("hub"), repo, "cccc", KOKORO, true);
    let twice = Search::empty().path(home.path()).path(home.path().join("hub"));
    assert_eq!(twice.roots().len(), 2);
    assert_eq!(twice.discover().len(), 1);
}

#[test]
#[cfg(not(epichord_onnx))]
fn best_follows_the_preference_list() {
    let cache = tempfile::tempdir().unwrap();
    let search = search(&[cache.path()]);
    assert_eq!(search.best(Task::SpeechToText), None);
    snapshot(cache.path(), "someone/fine-tuned-cohere", "aaaa", COHERE, true);
    assert_eq!(search.best(Task::SpeechToText).unwrap().name(), "someone/fine-tuned-cohere", "any model will do");
    snapshot(cache.path(), "mlx-community/cohere-transcribe-2.0-nano-8bit", "bbbb", COHERE, true);
    snapshot(cache.path(), "CohereLabs/cohere-transcribe-2.0-nano", "cccc", COHERE, true);
    assert_eq!(search.best(Task::SpeechToText).unwrap().name(), "CohereLabs/cohere-transcribe-2.0-nano");
    snapshot(cache.path(), "hexgrad/Kokoro-82M", "dddd", KOKORO, true);
    snapshot(cache.path(), "mlx-community/Kokoro-82M-bf16", "eeee", KOKORO, true);
    assert_eq!(search.best(Task::TextToSpeech).unwrap().name(), "mlx-community/Kokoro-82M-bf16");
    for (task, repo) in PREFERRED {
        assert!(repo.contains('/'), "{repo}");
        assert!(matches!(task, Task::SpeechToText | Task::TextToSpeech));
    }
}

#[test]
fn verify_checks_known_revisions() {
    // A known revision from assets/models.json, faked with sparse files of the right size.
    let cache = tempfile::tempdir().unwrap();
    let snap =
        cache.path().join("models--mlx-community--Kokoro-82M-bf16/snapshots/a71e4d38b236d968966a2002c4c895dbd12b1c3c");
    write(&snap.join("config.json"), KOKORO.as_bytes());
    let sized = |file: &str, bytes: u64| {
        write(&snap.join(file), b"");
        fs::File::options().write(true).open(snap.join(file)).unwrap().set_len(bytes).unwrap();
    };
    sized("kokoro-v1_0.safetensors", 327_115_152);
    sized("voices/af_heart.safetensors", 522_320);
    let search = search(&[cache.path()]);
    let model = search.resolve("mlx-community/Kokoro-82M-bf16").unwrap();
    let verified = hub::verify(&model, false).unwrap();
    assert_eq!(verified.len(), 2, "voices the snapshot lacks are skipped: {verified:?}");
    match hub::verify(&model, true) {
        Err(Error::InvalidCheckpoint(message)) => assert!(message.contains("SHA-256"), "{message}"),
        other => panic!("{other:?}"),
    }
    sized("voices/af_heart.safetensors", 7);
    assert!(matches!(hub::verify(&model, false), Err(Error::InvalidCheckpoint(_))));
    fs::remove_file(snap.join("kokoro-v1_0.safetensors")).unwrap();
    assert!(matches!(hub::verify(&model, false), Err(Error::MissingFile { .. })));
    // Unknown revisions and plain folders verify nothing.
    let other = snapshot(cache.path(), "hexgrad/Kokoro-82M", "ffff", KOKORO, true);
    let unknown = search.resolve(other.to_str().unwrap()).unwrap();
    assert!(hub::verify(&unknown, true).unwrap().is_empty());
}

/// Real caches from `EPICHORD_HF_HUB` (folders separated by `:`).
fn real_search() -> Search {
    let roots = std::env::var("EPICHORD_HF_HUB").expect("set EPICHORD_HF_HUB to one or more caches, separated by ':'");
    roots.split(':').filter(|r| !r.is_empty()).fold(Search::empty(), |search, root| search.path(root))
}

#[test]
#[ignore = "needs real caches in EPICHORD_HF_HUB"]
fn real_caches_discover_supported_models() {
    let search = real_search();
    let started = std::time::Instant::now();
    let found = search.discover();
    eprintln!("discovered {} models in {:?}:", found.len(), started.elapsed());
    for model in &found {
        eprintln!("  {:<50} {:<14} {}", model.name(), model.architecture.to_string(), model.path.display());
        assert!(model.path.join("config.json").is_file());
        assert_eq!(search.resolve(&model.name()).unwrap(), *model, "discover and resolve agree");
    }
    assert!(!found.is_empty(), "no supported models found");
    for (task, repo) in PREFERRED {
        match search.resolve(repo) {
            Ok(model) => assert_eq!(model.architecture.task(), *task, "{repo}"),
            Err(error) => eprintln!("  {repo}: {error}"),
        }
    }
    for task in [Task::SpeechToText, Task::TextToSpeech] {
        eprintln!("best {task:?}: {:?}", search.best(task).map(|m| m.name()));
    }
}

#[test]
#[ignore = "needs real caches in EPICHORD_HF_HUB"]
fn real_caches_reject_unsupported_repositories() {
    let search = real_search();
    let mut checked = 0;
    for root in search.roots() {
        let Ok(entries) = fs::read_dir(root) else { continue };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(repo) = name.strip_prefix("models--").map(|r| r.replacen("--", "/", 1)) else { continue };
            if ["parakeet", "whisper", "Qwen"].iter().any(|word| repo.contains(word)) {
                let result = search.resolve(&repo);
                eprintln!("  {repo}: {:?}", result.as_ref().map(|m| m.architecture));
                assert!(result.is_err(), "{repo} should not be supported");
                checked += 1;
            }
        }
    }
    eprintln!("checked {checked} unsupported repositories");
}

#[test]
#[ignore = "needs real caches in EPICHORD_HF_HUB; hashes every known file"]
fn real_caches_verify_known_revisions() {
    for model in real_search().discover() {
        let verified = hub::verify(&model, true).unwrap_or_else(|e| panic!("{}: {e}", model.name()));
        eprintln!("  {}: {} files verified", model.name(), verified.len());
    }
}

#[test]
fn kokoro_needs_an_english_voice() {
    let dir = tempfile::tempdir().unwrap();
    let model = folder(&dir.path().join("Kokoro-82M"), KOKORO);
    fs::rename(model.join("voices/af_heart.safetensors"), model.join("voices/jf_alpha.safetensors")).unwrap();
    match Search::empty().resolve(model.to_str().unwrap()) {
        Err(Error::MissingFile { file, .. }) => assert!(file.starts_with("voices/"), "{file}"),
        other => panic!("{other:?}"),
    }
    write(&model.join("voices/bm_george.pt"), b"voice");
    assert!(Search::empty().resolve(model.to_str().unwrap()).is_ok());
}

#[test]
fn revisions_cannot_escape_the_cache() {
    let cache = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    folder(outside.path(), KOKORO);
    let repo = "hexgrad/Kokoro-82M";
    snapshot(cache.path(), repo, "1111111aaaa", KOKORO, true);
    snapshot(cache.path(), repo, "1111111bbbb", KOKORO, false);
    let search = search(&[cache.path()]);
    let invalid = |model: String| match search.resolve(&model) {
        Err(Error::Invalid(message)) => message,
        other => panic!("{model}: {other:?}"),
    };
    // Absolute paths, traversal and empty revisions are refused outright.
    for revision in [outside.path().display().to_string(), "../../x".into(), "main/../..".into(), String::new()] {
        invalid(format!("{repo}@{revision}"));
    }
    // An abbreviation that fits several snapshots says so.
    let message = invalid(format!("{repo}@1111111"));
    assert!(message.contains("ambiguous") && message.contains("1111111aaaa") && message.contains("1111111bbbb"));
    // A ref must hold a commit hash, not a path.
    let refs = cache.path().join("models--hexgrad--Kokoro-82M/refs");
    write(&refs.join("evil"), outside.path().display().to_string().as_bytes());
    write(&refs.join("up"), b"../../../etc");
    assert!(invalid(format!("{repo}@evil")).contains("commit hash"));
    assert!(invalid(format!("{repo}@up")).contains("commit hash"));
    // A bad refs/main is ignored when no revision is asked for.
    write(&refs.join("main"), b"/etc");
    let found = search.resolve(repo).unwrap();
    assert!(found.path.starts_with(canonical(cache.path())), "{found:?}");
    // Nested refs like refs/pr/1 still work.
    write(&refs.join("refs/pr/1"), b"1111111bbbb");
    assert!(search.resolve(&format!("{repo}@refs/pr/1")).unwrap().path.ends_with("1111111bbbb"));
}

#[test]
fn revisions_need_a_cache_repository() {
    let dir = tempfile::tempdir().unwrap();
    let models = dir.path().join("models");
    let plain = folder(&models.join("Kokoro-82M"), KOKORO);
    let search = search(&[&models]);
    for model in ["hexgrad/Kokoro-82M@main".to_string(), "Kokoro-82M@main".into(), format!("{}@main", plain.display())]
    {
        assert!(matches!(search.resolve(&model), Err(Error::Invalid(_))), "{model}");
    }
    assert!(search.resolve("hexgrad/Kokoro-82M").is_ok());
}

#[test]
fn kokoro_can_use_a_separate_voice_cache_only_at_the_same_revision() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().join("weights");
    let extra = tmp.path().join("styles");
    let repo = "mlx-community/Kokoro-82M-bf16";
    let dir = snapshot(&base, repo, "abcdef012345", KOKORO, true);
    fs::remove_file(dir.join("voices/af_heart.safetensors")).unwrap();
    let other = extra.join("models--mlx-community--Kokoro-82M-bf16/snapshots");
    write(&other.join("abcdef099999/voices/af_heart.safetensors"), b"style");
    let both = search(&[&base, &extra]);
    assert!(both.resolve(repo).is_err());
    write(&other.join("abcdef012345/voices/bogus.pt"), b"bad");
    assert!(both.discover().is_empty());
    write(&other.join("abcdef012345/voices/bf_emma.pt"), b"style");
    assert_eq!(both.resolve(repo).unwrap().path, canonical(&dir));
    assert!(search(&[&base]).resolve(repo).is_err());
}

#[test]
fn epi_config_resolves_the_manifest_revisions_even_when_main_moves() {
    let config = epichord::EngineConfig::from_json(include_str!("../assets/epi.json")).unwrap();
    let files: Vec<serde_json::Value> = serde_json::from_str(include_str!("../assets/models.json")).unwrap();
    let cache = tempfile::tempdir().unwrap();
    for (pin, architecture) in [(config.speech_to_text, COHERE), (config.text_to_speech, KOKORO)] {
        let pin = pin.unwrap();
        let (repo, commit) = pin.split_once('@').unwrap();
        assert!(files.iter().any(|f| f["repo"] == repo && f["revision"] == commit));
        let wanted = snapshot(cache.path(), repo, commit, architecture, false);
        snapshot(cache.path(), repo, "deadcafe", architecture, true);
        let search = search(&[cache.path()]);
        assert_eq!(search.resolve(&pin).unwrap().path, canonical(&wanted));
        fs::remove_file(wanted.join("config.json")).unwrap();
        assert!(matches!(search.resolve(&pin), Err(Error::MissingFile { file, .. }) if file == "config.json"));
    }
}

#[cfg(epichord_onnx)]
#[test]
fn onnx_prefers_complete_graphs_and_matching_voice_packs() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let search = search(&[root]);
    folder(&root.join("other-cohere"), COHERE);
    let nano = root.join("cohere-transcribe-2.0-nano-ONNX");
    write(&nano.join("config.json"), COHERE.as_bytes());
    for file in [
        "tokenizer.json",
        "processor_config.json",
        "onnx/encoder_model.onnx",
        "onnx/decoder_model_merged.onnx",
        "onnx/encoder_model.onnx_data",
        "onnx/decoder_model_merged.onnx_data",
    ] {
        write(&nano.join(file), b"data");
    }
    assert!(search.best(Task::SpeechToText).is_none());
    write(&nano.join("onnx/encoder_model.onnx_data_1"), b"data");
    assert_eq!(search.best(Task::SpeechToText).unwrap().path, canonical(&nano));
    let kokoro = root.join("Kokoro-82M-v1.0-ONNX");
    write(&kokoro.join("config.json"), br#"{"model_type":"style_text_to_speech_2"}"#);
    for file in ["tokenizer.json", "onnx/model.onnx", "voices/af_heart.pt", "voices/jf_alpha.bin"] {
        write(&kokoro.join(file), b"data");
    }
    assert!(search.best(Task::TextToSpeech).is_none());
    write(&kokoro.join("voices/bf_emma.bin"), b"style");
    assert_eq!(search.best(Task::TextToSpeech).unwrap().path, canonical(&kokoro));
}
