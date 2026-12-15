//! VoxBridge library: audio bridging and speech-to-speech pipelines.

pub mod audio;
pub mod bench_translate;
pub mod config;
pub mod controls;
pub mod doctor;
pub mod error;
pub mod notes;
pub mod pipeline;
pub mod session;
pub mod setup_audio;
pub mod setup_local;
pub mod enrollment;
pub mod feedback;
pub mod trace_log;

#[cfg(feature = "gui")]
pub mod gui;

pub use config::Config;
pub use controls::{FeatureControls, FeatureDefaults};
pub use error::VoxError;
pub use session::{BridgeSession, SessionMode};
