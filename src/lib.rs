//! VoxBridge library: audio bridging and speech-to-speech pipelines.

pub mod audio;
pub mod config;
pub mod doctor;
pub mod error;
pub mod pipeline;
pub mod session;

pub use config::Config;
pub use error::VoxError;
pub use session::{BridgeSession, SessionMode};
