//! Audio device enumeration, capture, playback, mixing, and DSP.

pub mod bridge;
pub mod devices;
pub mod dsp;
pub mod frame_buf;
pub mod mixer;
pub(crate) mod live_playback;
pub mod windows_routing;

pub use bridge::{play_test_tone, AudioBridge, BridgeHandles, CapturedChunk};
pub use devices::{list_devices, DeviceInfo, DeviceKind};
pub use mixer::{spawn_ducking_mixer, DuckingMixer};
pub use windows_routing::{
    cable_status, disable_call_mic_override, enable_call_mic_override, toggle_call_mic_override,
    CableStatus,
};
