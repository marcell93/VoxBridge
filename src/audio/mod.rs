//! Audio device enumeration, capture, playback, mixing, and DSP.

pub mod bridge;
pub mod devices;
pub mod dsp;
pub mod frame_buf;
pub mod mixer;

pub use bridge::{AudioBridge, BridgeHandles, CapturedChunk};
pub use devices::{list_devices, DeviceInfo, DeviceKind};
pub use mixer::{spawn_ducking_mixer, DuckingMixer};
