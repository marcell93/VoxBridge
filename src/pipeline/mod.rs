//! Speech pipeline: VAD → STT → Translator → TTS orchestration.

pub mod echo_gate;
pub mod orchestrator;
pub mod stt;
pub mod streaming;
pub mod subtitles;
pub mod translator;
pub mod tts;
pub mod vad;

pub use echo_gate::EchoGate;
pub use orchestrator::{
    spawn_inbound_pipeline_worker, spawn_pipeline_worker, PipelineDirection, PipelineEvent,
    PipelineOrchestrator,
};
pub use stt::{DummyStt, HttpWhisperStt, SpeechToText};
pub use translator::{DummyTranslator, HttpTranslator, Translator};
pub use tts::{DummyTts, PiperTts, TextToSpeech};
pub use vad::{build_vad, EnergyVad, VadDecision, VoiceActivityDetector};
