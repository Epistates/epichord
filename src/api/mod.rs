//! The public engine: builder, requests, live sessions and streams.

mod builder;
mod config;
pub(crate) mod engine;
mod pauses;
mod recognize;
mod speech;
#[cfg(test)]
mod testing;
mod transcription;
pub(crate) mod validate;

pub use builder::EngineBuilder;
pub use config::EngineConfig;
pub use engine::Engine;
pub use speech::SpeechStream;
pub use transcription::{ContinuousTranscription, LiveTranscription, PendingSegment, Transcription};
