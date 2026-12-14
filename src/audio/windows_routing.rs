//! Call-app mic override helpers.
//!
//! On Windows this points Slack/Teams at VB-Cable via OS default capture endpoints.
//! Headset / physical speakers stay as the Windows *playback* default so you still
//! hear the call. Only the default *capture* endpoint is switched to `CABLE Output`.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub const CABLE_MIC_MATCH: &str = "CABLE Output";
pub const CABLE_SPEAKER_MATCH: &str = "CABLE Input";

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RoutingBackup {
    pub capture_console: Option<String>,
    pub capture_multimedia: Option<String>,
    pub capture_communications: Option<String>,
    pub active: bool,
    pub cable_capture_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CableStatus {
    pub installed: bool,
    pub capture_name: Option<String>,
    pub render_name: Option<String>,
    pub override_active: bool,
}

#[cfg(windows)]
mod win {
    use super::*;
    use anyhow::Context;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    fn script_path() -> Result<PathBuf> {
        let mut candidates = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("windows_set_default_endpoint.ps1"));
                candidates.push(dir.join("scripts").join("windows_set_default_endpoint.ps1"));
            }
        }
        candidates.push(PathBuf::from("scripts/windows_set_default_endpoint.ps1"));
        if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
            candidates.push(Path::new(&manifest).join("scripts/windows_set_default_endpoint.ps1"));
        }
        // Dev checkout relative to this crate.
        candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/windows_set_default_endpoint.ps1"));
        candidates
            .into_iter()
            .find(|p| p.exists())
            .context("windows_set_default_endpoint.ps1 not found (expected under scripts/)")
    }

    fn backup_path() -> PathBuf {
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        base.join("VoxBridge").join("routing_backup.json")
    }

    fn run_ps(args: &[&str]) -> Result<String> {
        let script = script_path()?;
        let mut cmd = Command::new("powershell");
        cmd.args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            script.to_str().context("script path utf-8")?,
        ]);
        for a in args {
            cmd.arg(a);
        }
        let out = cmd.output().context("failed to run PowerShell audio helper")?;
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if !out.status.success() {
            bail!("audio helper failed: {stderr}{stdout}");
        }
        Ok(stdout)
    }

    fn parse_kv(stdout: &str) -> Vec<(String, String)> {
        stdout
            .lines()
            .filter_map(|line| {
                let (k, v) = line.split_once('=')?;
                Some((k.trim().to_string(), v.trim().to_string()))
            })
            .collect()
    }

    fn load_backup() -> RoutingBackup {
        let path = backup_path();
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    fn save_backup(backup: &RoutingBackup) -> Result<()> {
        let path = backup_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(backup)?)?;
        Ok(())
    }

    pub fn cable_status() -> Result<CableStatus> {
        let devices = crate::audio::devices::list_devices()?;
        let capture_name = devices
            .iter()
            .filter(|d| d.kind == crate::audio::devices::DeviceKind::Input)
            .find(|d| d.name.to_ascii_uppercase().contains("CABLE OUTPUT"))
            .map(|d| d.name.clone());
        let render_name = devices
            .iter()
            .filter(|d| d.kind == crate::audio::devices::DeviceKind::Output)
            .find(|d| {
                let u = d.name.to_ascii_uppercase();
                u.contains("CABLE INPUT") && !u.contains("16")
            })
            .map(|d| d.name.clone());
        let backup = load_backup();
        Ok(CableStatus {
            installed: capture_name.is_some() && render_name.is_some(),
            capture_name,
            render_name,
            override_active: backup.active,
        })
    }

    pub fn enable_call_mic_override() -> Result<CableStatus> {
        let status = cable_status()?;
        if !status.installed {
            bail!("VB-Cable not detected. Run: voxbridge setup-audio");
        }

        let defaults = run_ps(&["-Action", "GetDefaults", "-Flow", "Capture"])?;
        let kv = parse_kv(&defaults);

        let resolve = run_ps(&[
            "-Action",
            "Resolve",
            "-Flow",
            "Capture",
            "-NameMatch",
            CABLE_MIC_MATCH,
        ])?;
        let resolved = parse_kv(&resolve);
        let cable_id = resolved
            .iter()
            .find(|(k, _)| k == "RESOLVED_ID")
            .map(|(_, v)| v.clone())
            .context("could not resolve CABLE Output device id")?;

        let mut backup = load_backup();
        if !backup.active {
            backup.capture_console = kv.iter().find(|(k, _)| k == "CONSOLE").map(|(_, v)| v.clone());
            backup.capture_multimedia = kv
                .iter()
                .find(|(k, _)| k == "MULTIMEDIA")
                .map(|(_, v)| v.clone());
            backup.capture_communications = kv
                .iter()
                .find(|(k, _)| k == "COMMUNICATIONS")
                .map(|(_, v)| v.clone());
        }
        backup.cable_capture_id = Some(cable_id.clone());
        backup.active = true;
        save_backup(&backup)?;

        run_ps(&[
            "-Action",
            "Set",
            "-Flow",
            "Capture",
            "-DeviceId",
            &cable_id,
            "-Roles",
            "All",
        ])?;

        // Keep hearing on the physical headset/speakers — never leave CABLE as default playback.
        if let Ok((_, _, _, Some(speakers))) = suggest_config_devices() {
            let name = speakers;
            // Prefer a short unique substring for the name matcher.
            let match_name = name
                .split('(')
                .next()
                .unwrap_or(&name)
                .trim();
            if let Err(err) = run_ps(&[
                "-Action",
                "Set",
                "-Flow",
                "Render",
                "-NameMatch",
                match_name,
                "-Roles",
                "All",
            ]) {
                tracing::warn!(error = %err, "could not force physical speakers as default playback");
            }
        }

        tracing::info!(%cable_id, "call mic override enabled (Slack/Teams → CABLE Output)");
        cable_status()
    }

    pub fn disable_call_mic_override() -> Result<CableStatus> {
        let backup = load_backup();
        if !backup.active {
            return cable_status();
        }

        for (role, id) in [
            ("Console", backup.capture_console.as_deref()),
            ("Multimedia", backup.capture_multimedia.as_deref()),
            ("Communications", backup.capture_communications.as_deref()),
        ] {
            if let Some(device_id) = id {
                let _ = run_ps(&[
                    "-Action",
                    "Set",
                    "-Flow",
                    "Capture",
                    "-DeviceId",
                    device_id,
                    "-Roles",
                    role,
                ]);
            }
        }

        let mut cleared = backup;
        cleared.active = false;
        save_backup(&cleared)?;
        tracing::info!("call mic override disabled (restored previous defaults)");
        cable_status()
    }

    pub fn toggle_call_mic_override() -> Result<CableStatus> {
        if load_backup().active {
            disable_call_mic_override()
        } else {
            enable_call_mic_override()
        }
    }

    pub fn suggest_config_devices(
    ) -> Result<(Option<String>, Option<String>, Option<String>, Option<String>)> {
        let devices = crate::audio::devices::list_devices()?;
        let physical_mic = devices
            .iter()
            .filter(|d| d.kind == crate::audio::devices::DeviceKind::Input)
            .find(|d| {
                let u = d.name.to_ascii_uppercase();
                !u.contains("CABLE") && !u.contains("VB-AUDIO") && !u.contains("STEREO MIX")
            })
            .map(|d| d.name.clone());
        let physical_out = devices
            .iter()
            .filter(|d| d.kind == crate::audio::devices::DeviceKind::Output)
            .find(|d| {
                let u = d.name.to_ascii_uppercase();
                !u.contains("CABLE") && !u.contains("VB-AUDIO")
            })
            .map(|d| d.name.clone());
        let status = cable_status()?;
        Ok((
            physical_mic,
            status.render_name,
            status.capture_name.clone(),
            physical_out,
        ))
    }
}

#[cfg(not(windows))]
mod win {
    use super::*;

    pub fn cable_status() -> Result<CableStatus> {
        Ok(CableStatus {
            installed: false,
            capture_name: None,
            render_name: None,
            override_active: false,
        })
    }

    pub fn enable_call_mic_override() -> Result<CableStatus> {
        bail!("call mic override is only implemented on Windows")
    }

    pub fn disable_call_mic_override() -> Result<CableStatus> {
        bail!("call mic override is only implemented on Windows")
    }

    pub fn toggle_call_mic_override() -> Result<CableStatus> {
        bail!("call mic override is only implemented on Windows")
    }

    pub fn suggest_config_devices(
    ) -> Result<(Option<String>, Option<String>, Option<String>, Option<String>)> {
        Ok((None, None, None, None))
    }
}

pub use win::{
    cable_status, disable_call_mic_override, enable_call_mic_override, suggest_config_devices,
    toggle_call_mic_override,
};
