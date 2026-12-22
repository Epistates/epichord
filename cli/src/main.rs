//! `epichord`: speech recognition and synthesis from the command line.

mod output;

use std::collections::VecDeque;
use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use epichord::{Engine, EngineBuilder, Error, Samples, SpeakOptions, TranscribeOptions};

#[derive(Parser, Debug)]
#[command(name = "epichord", version, about = "Local speech recognition and synthesis")]
struct Cli {
    /// Look for models in this folder first: a Hugging Face cache, a model folder, or a folder of models. Repeatable
    #[arg(long = "model-path", global = true, value_name = "DIR")]
    model_path: Vec<PathBuf>,
    /// Speech-to-text model: repository id or folder (default: the best installed)
    #[arg(long, global = true, value_name = "REPO|PATH")]
    stt: Option<String>,
    /// Text-to-speech model: repository id or folder (default: the best installed)
    #[arg(long, global = true, value_name = "REPO|PATH")]
    tts: Option<String>,
    /// Quantize linear layers to this many bits (4 or 8) when loading
    #[arg(long, global = true, value_name = "BITS")]
    quantize: Option<u8>,
    /// Unpack quantized encoder weights once for faster CPU inference at higher memory use
    #[arg(long, global = true)]
    cpu_unpack_encoder: bool,
    /// Unpack quantized decoder weights once for faster CPU inference at higher memory use
    #[arg(long, global = true)]
    cpu_unpack_decoder: bool,
    /// Maximum extra threads for CPU Kokoro residual blocks (0, 1 or 2)
    #[arg(long, global = true)]
    cpu_vocoder_helpers: Option<usize>,
    /// Fetch missing models from the Hugging Face Hub
    #[arg(long, global = true, hide = !cfg!(feature = "download"))]
    download: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List the models found on this machine
    Models {
        /// Show known compatible repositories without scanning the local cache
        #[arg(long)]
        supported: bool,
        /// Print JSON
        #[arg(long)]
        json: bool,
    },
    /// List the voices of the text-to-speech model
    Voices {
        /// Print JSON
        #[arg(long)]
        json: bool,
    },
    /// Transcribe WAV files
    Transcribe(TranscribeArgs),
    /// Speak text into a WAV file
    Speak(SpeakArgs),
}

#[derive(Args, Debug)]
struct TranscribeArgs {
    /// WAV files (any sample rate; stereo is mixed down)
    #[arg(required = true, value_name = "FILE.wav")]
    files: Vec<PathBuf>,
    /// ISO 639-1 language code such as `en` (default: detect)
    #[arg(long, short)]
    language: Option<String>,
    /// Remove disfluencies such as "um" and false starts
    #[arg(long)]
    clean: bool,
    /// Print word timings
    #[arg(long)]
    timestamps: bool,
    /// Maximum seconds per recognition pass (default determined by model)
    #[arg(long)]
    window_seconds: Option<f64>,
    /// Replay WAV audio in real time and emit one final transcript per detected turn
    #[arg(long)]
    live: bool,
    /// Keep soft starts and carry speech across cuts (40 ms onset, 750 ms endpoint)
    #[arg(long, requires = "live")]
    dictation: bool,
    /// Minimum speech before onset in ms (conversation default 90)
    #[arg(long, requires = "live")]
    speech_onset_ms: Option<u32>,
    /// Start provisional decoding after this much quiet in ms (240, zero disables)
    #[arg(long, requires = "live")]
    prepare_after_ms: Option<u32>,
    /// Confirm a turn after this much quiet in ms (default 480)
    #[arg(long, requires = "live")]
    endpoint_ms: Option<u32>,
    /// Split a turn after this many seconds (default 24)
    #[arg(long, requires = "live")]
    max_utterance_seconds: Option<u32>,
    /// Fixed microphone threshold in dBFS (default adaptive)
    #[arg(long, requires = "live", allow_negative_numbers = true)]
    threshold_db: Option<f32>,
    /// Print one JSON object per file or live turn
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct SpeakArgs {
    /// Text to speak; read from standard input when omitted or `-`
    text: Option<String>,
    /// Output WAV file
    #[arg(long, short, value_name = "FILE.wav")]
    output: PathBuf,
    /// Voice id, see `epichord voices` (default: the model's default)
    #[arg(long, short)]
    voice: Option<String>,
    /// Speaking rate, 1.0 is natural
    #[arg(long, short, default_value_t = 1.0)]
    speed: f32,
    /// Override silence between sentences, in milliseconds
    #[arg(long)]
    sentence_pause_ms: Option<u32>,
    /// Override silence at blank lines, in milliseconds
    #[arg(long)]
    paragraph_pause_ms: Option<u32>,
    /// Interpret explicit <break time="500ms"/> tags
    #[arg(long)]
    ssml_breaks: bool,
    /// Print a JSON summary
    #[arg(long)]
    json: bool,
}

impl Cli {
    /// The builder for what the command needs: only the models it will use.
    fn builder(&self, speech_to_text: bool, text_to_speech: bool) -> EngineBuilder {
        let mut builder = Engine::builder()
            .download(self.download)
            .cpu_unpack_encoder(self.cpu_unpack_encoder)
            .cpu_unpack_decoder(self.cpu_unpack_decoder);
        if let Some(limit) = self.cpu_vocoder_helpers {
            builder = builder.cpu_vocoder_helpers(limit);
        }
        for folder in &self.model_path {
            builder = builder.search_path(folder);
        }
        if let Some(bits) = self.quantize {
            builder = builder.quantize(bits);
        }
        builder = match (&self.stt, speech_to_text) {
            (Some(model), true) => builder.speech_to_text(model),
            (_, false) => builder.no_speech_to_text(),
            _ => builder,
        };
        match (&self.tts, text_to_speech) {
            (Some(model), true) => builder.text_to_speech(model),
            (_, false) => builder.no_text_to_speech(),
            _ => builder,
        }
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            if let Some(hint) = hint(&error) {
                eprintln!("{hint}");
            }
            ExitCode::FAILURE
        }
    }
}

/// A next step for errors the user can fix.
fn hint(error: &Error) -> Option<String> {
    match error {
        Error::NoModel(_) | Error::ModelNotFound { .. } => {
            let fetch = if cfg!(feature = "download") && (epichord::HAS_MLX || epichord::HAS_ONNX) {
                " or --download"
            } else {
                ""
            };
            Some(format!("Run `epichord models` to see installed models. Use --model-path <dir>{fetch}."))
        }
        Error::UnknownVoice { available, .. } => Some(format!("available voices: {}", available.join(", "))),
        Error::UnsupportedLanguage { .. } => Some("run `epichord models` and check the model's languages".into()),
        _ => None,
    }
}

fn run(cli: Cli) -> epichord::Result<()> {
    if cli.download && !cfg!(feature = "download") {
        return Err(Error::Download("rebuild epichord-cli with --features download to use --download".into()));
    }
    match &cli.command {
        Command::Models { json, supported } => models(&cli, *json, *supported),
        Command::Voices { json } => voices(&cli, *json),
        Command::Transcribe(args) => transcribe(&cli, args),
        Command::Speak(args) => speak(&cli, args),
    }
}

fn models(cli: &Cli, json: bool, supported: bool) -> epichord::Result<()> {
    if supported {
        let catalog = epichord::hub::supported_models();
        if json {
            println!("{}", serde_json::to_string_pretty(&catalog)?);
        } else {
            for model in catalog {
                let note = if model.download_default { " (download default)" } else { "" };
                println!("{}  https://huggingface.co/{}{}", model.task, model.repo, note);
            }
        }
        return Ok(());
    }
    let search = cli.builder(true, true).search();
    let found = search.discover();
    let defaults = output::defaults(&found);
    if json {
        let list: Vec<_> =
            found.iter().map(|model| output::model_json(model, output::is_default(model, &defaults))).collect();
        println!("{}", serde_json::to_string_pretty(&list)?);
    } else {
        println!("{}", output::model_table(&found, &defaults, &search));
    }
    Ok(())
}

fn voices(cli: &Cli, json: bool) -> epichord::Result<()> {
    let engine = cli.builder(false, true).build()?;
    let info = engine.text_to_speech_info().ok_or(Error::NoModel("text-to-speech"))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&info.voices)?);
    } else {
        println!("{}", output::voice_table(&info.voices, &info.default_voice));
    }
    Ok(())
}

fn transcribe(cli: &Cli, args: &TranscribeArgs) -> epichord::Result<()> {
    let engine = cli.builder(true, false).build()?;
    let mut options = TranscribeOptions::new();
    options.window_seconds = args.window_seconds;
    if let Some(language) = &args.language {
        options = options.language(language);
    }
    if args.clean {
        options = options.clean();
    }
    if args.timestamps {
        options = options.timestamps();
    }
    if args.live {
        let mut timing = if args.dictation { epichord::LiveOptions::dictation() } else { epichord::LiveOptions::new() };
        timing.speech_onset_ms = args.speech_onset_ms.unwrap_or(timing.speech_onset_ms);
        timing.prepare_after_ms = args.prepare_after_ms.unwrap_or(timing.prepare_after_ms);
        timing.endpoint_ms = args.endpoint_ms.unwrap_or(timing.endpoint_ms);
        timing.max_utterance_seconds = args.max_utterance_seconds.unwrap_or(timing.max_utterance_seconds);
        for file in &args.files {
            let audio = Samples::read_wav(file)?;
            let mut live = engine.live_transcription_with(audio.rate, options.clone(), timing)?;
            live.set_threshold_db(args.threshold_db)?;
            replay(&mut live, &audio, |turn| print_transcript(args, file, turn))?;
        }
        return Ok(());
    }
    // Keep a small window of files in flight: the model never waits for the next
    // file to be decoded, and the queue never overflows however many files there are.
    let mut in_flight = VecDeque::new();
    let mut failed = None;
    for file in &args.files {
        in_flight.push_back((file, engine.transcribe_wav(file, options.clone())));
        if in_flight.len() > IN_FLIGHT {
            report(args, in_flight.pop_front(), &mut failed);
        }
    }
    while let Some(next) = in_flight.pop_front() {
        report(args, Some(next), &mut failed);
    }
    failed.map_or(Ok(()), Err)
}

fn replay(
    live: &mut epichord::LiveTranscription,
    audio: &Samples,
    emit: impl Fn(&epichord::Transcript),
) -> epichord::Result<()> {
    use std::time::{Duration, Instant};
    let drain = |live: &mut epichord::LiveTranscription| -> epichord::Result<()> {
        while let Some(result) = live.poll() {
            let turn = result?;
            if !turn.preview {
                emit(&turn);
            }
        }
        Ok(())
    };
    let start = Instant::now();
    let mut count = 0;
    for block in audio.values.chunks((audio.rate as usize / 100).min(live.block_samples())) {
        count += block.len();
        let due = Duration::from_secs_f64(count as f64 / f64::from(audio.rate));
        std::thread::sleep(due.saturating_sub(start.elapsed()));
        loop {
            drain(live)?;
            match live.push(block, false) {
                Ok(()) => break,
                Err(Error::Busy) => std::thread::sleep(Duration::from_millis(1)),
                Err(e) => return Err(e),
            }
        }
    }
    live.flush()?;
    while live.pending_finals() != 0 {
        drain(live)?;
        if live.pending_finals() != 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(())
}

fn print_transcript(args: &TranscribeArgs, file: &std::path::Path, transcript: &epichord::Transcript) {
    if args.json {
        println!("{}", output::transcript_json(file, transcript));
    } else {
        let text = output::transcript_text(transcript, args.timestamps);
        if args.files.len() > 1 {
            println!("{}: {text}", file.display());
        } else {
            println!("{text}");
        }
    }
}

/// Files decoded and queued ahead of the one being transcribed.
const IN_FLIGHT: usize = 2;

/// Print the outcome of one file; remember the first failure.
fn report(
    args: &TranscribeArgs,
    next: Option<(&PathBuf, epichord::Pending<epichord::Transcript>)>,
    failed: &mut Option<Error>,
) {
    let Some((file, pending)) = next else { return };
    match pending.wait() {
        Ok(transcript) => print_transcript(args, file, &transcript),
        Err(error) => {
            eprintln!("error: {}: {error}", file.display());
            failed.get_or_insert(error);
        }
    }
}

fn speak(cli: &Cli, args: &SpeakArgs) -> epichord::Result<()> {
    let text = match args.text.as_deref() {
        Some(text) if text != "-" => text.to_string(),
        _ => read_stdin()?,
    };
    let engine = cli.builder(false, true).build()?;
    let mut options = SpeakOptions::new().speed(args.speed).ssml_breaks(args.ssml_breaks);
    options.sentence_pause_ms = args.sentence_pause_ms;
    options.paragraph_pause_ms = args.paragraph_pause_ms;
    if let Some(voice) = &args.voice {
        options = options.voice(voice);
    }
    let clip: Samples = engine.speak(&text, options).wait()?;
    clip.write_wav(&args.output)?;
    if args.json {
        let summary = serde_json::json!({
            "output": args.output.display().to_string(),
            "seconds": clip.duration(),
            "sample_rate": clip.rate,
        });
        println!("{summary}");
    } else {
        eprintln!("wrote {:.1} s of audio to {}", clip.duration(), args.output.display());
    }
    Ok(())
}

fn read_stdin() -> epichord::Result<String> {
    let mut stdin = std::io::stdin();
    if stdin.is_terminal() {
        eprintln!("reading text from standard input; end with Ctrl-D");
    }
    let mut text = String::new();
    stdin.read_to_string(&mut text)?;
    Ok(text.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(arguments: &[&str]) -> Cli {
        Cli::try_parse_from(std::iter::once("epichord").chain(arguments.iter().copied())).unwrap()
    }

    #[test]
    fn the_cli_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    #[test]
    fn downloads_require_the_feature_and_an_explicit_request() {
        let help = Cli::try_parse_from(["epichord", "transcribe", "--help"]).err().unwrap().to_string();
        assert_eq!(help.contains("--download"), cfg!(feature = "download"));
        assert!(!parse(&["transcribe", "x.wav"]).download);
        let cli = parse(&["transcribe", "x.wav", "--download"]);
        assert!(cli.download);
        if !cfg!(feature = "download") {
            assert!(run(cli).unwrap_err().to_string().contains("--features download"));
        }
    }

    #[test]
    fn global_options_work_before_and_after_the_subcommand() {
        let before = parse(&["--model-path", "/a", "--model-path", "/b", "--stt", "org/m", "transcribe", "x.wav"]);
        assert_eq!(before.model_path, [PathBuf::from("/a"), PathBuf::from("/b")]);
        assert_eq!(before.stt.as_deref(), Some("org/m"));
        let after = parse(&["transcribe", "x.wav", "--model-path", "/a", "--model-path", "/b", "--quantize", "8"]);
        assert_eq!(after.model_path, [PathBuf::from("/a"), PathBuf::from("/b")]);
        assert_eq!(after.quantize, Some(8));
        let Command::Transcribe(args) = after.command else { panic!() };
        assert_eq!(args.files, [PathBuf::from("x.wav")]);
    }

    #[test]
    fn transcribe_takes_several_files_and_flags() {
        let cli = parse(&[
            "transcribe",
            "a.wav",
            "b.wav",
            "--language",
            "en",
            "--clean",
            "--timestamps",
            "--json",
            "--window-seconds",
            "18.5",
        ]);
        let Command::Transcribe(args) = cli.command else { panic!() };
        assert_eq!(args.files.len(), 2);
        assert_eq!(args.language.as_deref(), Some("en"));
        assert!(args.clean && args.timestamps && args.json);
        assert_eq!(args.window_seconds, Some(18.5));
        assert!(Cli::try_parse_from(["epichord", "transcribe"]).is_err());
    }

    #[test]
    fn pause_controls_are_opt_in() {
        let Command::Speak(speech) = parse(&[
            "speak",
            "hello",
            "-o",
            "out.wav",
            "--sentence-pause-ms",
            "0",
            "--paragraph-pause-ms",
            "250",
            "--ssml-breaks",
        ])
        .command
        else {
            panic!()
        };
        assert_eq!(
            (speech.sentence_pause_ms, speech.paragraph_pause_ms, speech.ssml_breaks),
            (Some(0), Some(250), true)
        );
        assert!(Cli::try_parse_from(["epichord", "transcribe", "a.wav", "--endpoint-ms", "320"]).is_err());
        let Command::Transcribe(turns) =
            parse(&["transcribe", "a.wav", "--live", "--endpoint-ms", "320", "--prepare-after-ms", "0"]).command
        else {
            panic!()
        };
        assert_eq!((turns.endpoint_ms, turns.prepare_after_ms), (Some(320), Some(0)));
        assert!(matches!(
            parse(&["models", "--supported", "--json"]).command,
            Command::Models { supported: true, json: true }
        ));
    }

    #[test]
    fn speak_needs_an_output_and_defaults_the_rest() {
        let cli = parse(&["speak", "hello", "-o", "out.wav", "--voice", "af_heart", "--speed", "1.1"]);
        let Command::Speak(args) = cli.command else { panic!() };
        assert_eq!((args.text.as_deref(), args.voice.as_deref(), args.speed), (Some("hello"), Some("af_heart"), 1.1));
        let Command::Speak(args) = parse(&["speak", "-o", "out.wav"]).command else { panic!() };
        assert!(args.text.is_none() && args.speed == 1.0);
        assert!(Cli::try_parse_from(["epichord", "speak", "hello"]).is_err());
    }

    #[test]
    fn commands_only_load_the_models_they_use() {
        let cli = parse(&["--stt", "org/m", "--tts", "org/t", "voices"]);
        let text = format!("{:?}", cli.builder(false, true));
        assert!(text.contains("stt: Off") && text.contains("Named(\"org/t\")"), "{text}");
    }

    #[test]
    fn hints_name_a_fix() {
        let unknown = Error::UnknownVoice { voice: "x".into(), available: vec!["a".into(), "b".into()] };
        assert_eq!(hint(&unknown).unwrap(), "available voices: a, b");
        assert!(hint(&Error::NoModel("speech-to-text")).unwrap().contains("--model-path"));
        assert!(hint(&Error::Busy).is_none());
    }
}
