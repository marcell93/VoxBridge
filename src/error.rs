//! Domain error types for VoxBridge.

use thiserror::Error;

/// Errors that originate from configuration, audio devices, or pipeline stages.
#[derive(Debug, Error)]
pub enum VoxError {
    #[error("invalid configuration: {0}")]
    Config(String),

    #[error("audio device error: {0}")]
    Device(String),

    #[error("audio bridge error: {0}")]
    Bridge(String),

    #[error("speech-to-text error: {0}")]
    Stt(String),

    #[error("translation error: {0}")]
    Translate(String),

    #[error("text-to-speech error: {0}")]
    Tts(String),

    #[error("pipeline error: {0}")]
    Pipeline(String),
}

impl VoxError {
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }

    pub fn device(msg: impl Into<String>) -> Self {
        Self::Device(msg.into())
    }
}
