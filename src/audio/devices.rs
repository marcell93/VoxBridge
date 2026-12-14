//! Audio device enumeration and selection helpers built on `cpal`.

use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{Device, Host, SampleFormat, StreamConfig, SupportedStreamConfig};

/// Whether a device is used for capture or playback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Input,
    Output,
}

/// Human-readable device summary for CLI listing.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub kind: DeviceKind,
    pub name: String,
    pub is_default: bool,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: String,
}

/// List all available input and output devices with default configs.
pub fn list_devices() -> Result<Vec<DeviceInfo>> {
    let host = cpal::default_host();
    let mut devices = Vec::new();

    let default_in = host
        .default_input_device()
        .and_then(|d| d.name().ok());
    let default_out = host
        .default_output_device()
        .and_then(|d| d.name().ok());

    for device in host.input_devices().context("enumerate input devices")? {
        let name = device.name().unwrap_or_else(|_| "<unknown>".into());
        let is_default = default_in.as_ref() == Some(&name);
        match device.default_input_config() {
            Ok(cfg) => devices.push(info_from_config(DeviceKind::Input, name, is_default, &cfg)),
            Err(err) => tracing::warn!(device = %name, error = %err, "skipping input device"),
        }
    }

    for device in host.output_devices().context("enumerate output devices")? {
        let name = device.name().unwrap_or_else(|_| "<unknown>".into());
        let is_default = default_out.as_ref() == Some(&name);
        match device.default_output_config() {
            Ok(cfg) => devices.push(info_from_config(DeviceKind::Output, name, is_default, &cfg)),
            Err(err) => tracing::warn!(device = %name, error = %err, "skipping output device"),
        }
    }

    Ok(devices)
}

fn info_from_config(
    kind: DeviceKind,
    name: String,
    is_default: bool,
    cfg: &SupportedStreamConfig,
) -> DeviceInfo {
    DeviceInfo {
        kind,
        name,
        is_default,
        sample_rate: cfg.sample_rate().0,
        channels: cfg.channels(),
        sample_format: format!("{:?}", cfg.sample_format()),
    }
}

/// Resolve an input device by optional name (falls back to host default).
pub fn resolve_input_device(host: &Host, name: Option<&str>) -> Result<(Device, SupportedStreamConfig)> {
    let device = match name {
        Some(n) => find_input_by_name(host, n)?,
        None => host
            .default_input_device()
            .context("no default input device available")?,
    };
    let config = device
        .default_input_config()
        .context("failed to query default input config")?;
    Ok((device, config))
}

/// Resolve an output device by optional name (falls back to host default).
pub fn resolve_output_device(
    host: &Host,
    name: Option<&str>,
) -> Result<(Device, SupportedStreamConfig)> {
    let device = match name {
        Some(n) => find_output_by_name(host, n)?,
        None => host
            .default_output_device()
            .context("no default output device available")?,
    };
    let config = device
        .default_output_config()
        .context("failed to query default output config")?;
    Ok((device, config))
}

fn find_input_by_name(host: &Host, name: &str) -> Result<Device> {
    for device in host.input_devices().context("enumerate input devices")? {
        if device.name().map(|n| n == name).unwrap_or(false) {
            return Ok(device);
        }
    }
    bail!("input device not found: {name}");
}

fn find_output_by_name(host: &Host, name: &str) -> Result<Device> {
    for device in host.output_devices().context("enumerate output devices")? {
        if device.name().map(|n| n == name).unwrap_or(false) {
            return Ok(device);
        }
    }
    bail!("output device not found: {name}");
}

/// Build a stream config from a supported default, optionally forcing channel count.
pub fn stream_config_from_supported(supported: &SupportedStreamConfig) -> StreamConfig {
    StreamConfig {
        channels: supported.channels(),
        sample_rate: supported.sample_rate(),
        buffer_size: cpal::BufferSize::Default,
    }
}

/// Convert interleaved multi-channel samples to mono by averaging channels.
pub fn to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return samples.to_vec();
    }
    samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

/// Describe sample format for logging.
pub fn format_label(fmt: SampleFormat) -> &'static str {
    match fmt {
        SampleFormat::I16 => "i16",
        SampleFormat::U16 => "u16",
        SampleFormat::F32 => "f32",
        SampleFormat::I8 => "i8",
        SampleFormat::I32 => "i32",
        SampleFormat::I64 => "i64",
        SampleFormat::U8 => "u8",
        SampleFormat::U32 => "u32",
        SampleFormat::U64 => "u64",
        SampleFormat::F64 => "f64",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_mono_averages_stereo() {
        let stereo = vec![1.0, -1.0, 0.5, 0.5];
        let mono = to_mono(&stereo, 2);
        assert_eq!(mono, vec![0.0, 0.5]);
    }

    #[test]
    fn to_mono_passthrough() {
        let mono_in = vec![0.1, 0.2, 0.3];
        assert_eq!(to_mono(&mono_in, 1), mono_in);
    }
}
