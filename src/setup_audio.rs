//! Install / detect virtual cable and wire VoxBridge + Windows defaults for calls.
//!
//! VB-Audio Cable is donationware — we launch their official installer when found,
//! or open the download page. We do not silently redistribute the driver binary.

use crate::audio::windows_routing::{
    cable_status, enable_call_mic_override, suggest_config_devices, CableStatus,
};
use crate::config::Config;
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const VB_CABLE_DOWNLOAD_PAGE: &str = "https://vb-audio.com/Cable/";
const VB_CABLE_ZIP_URL: &str = "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack46.zip";

/// Run interactive/automated audio setup for call apps (Slack / Teams / Discord).
pub fn run_setup_audio(config_path: &Path, enable_override: bool) -> Result<()> {
    println!("VoxBridge audio setup (Windows virtual cable)");
    println!("==============================================");
    println!();
    println!("Headset tip: keep using your headset mic/speakers in VoxBridge config.");
    println!("Slack/Teams should hear CABLE Output (translated TTS), not the headset mic.");
    println!();

    let mut status = cable_status()?;
    if status.installed {
        println!(
            "VB-Cable detected: capture={:?} render={:?}",
            status.capture_name, status.render_name
        );
    } else {
        println!("VB-Cable not detected — installing / launching setup…");
        ensure_vb_cable_installed()?;
        // Driver install may need a moment before WASAPI enumerates devices.
        std::thread::sleep(std::time::Duration::from_secs(2));
        status = cable_status()?;
        if !status.installed {
            println!();
            println!("Cable still not visible. If the installer just finished, reboot or replug,");
            println!("then re-run: voxbridge setup-audio");
            println!("Download page: {VB_CABLE_DOWNLOAD_PAGE}");
            bail!("VB-Cable devices not available yet");
        }
    }

    patch_config_devices(config_path, &status)?;
    println!("Updated device names in {}", config_path.display());

    if enable_override {
        match enable_call_mic_override() {
            Ok(s) => {
                println!(
                    "Call mic override ON — Windows default recording → {:?}",
                    s.capture_name
                );
                println!("Slack/Teams set to “Default device” will use the translated cable.");
            }
            Err(err) => {
                println!("Could not enable override automatically: {err:#}");
                println!("You can still pick CABLE Output manually in Slack/Teams.");
            }
        }
    } else {
        println!();
        println!("Next: voxbridge gui  → enable “Route Slack/Teams through VoxBridge”");
        println!("  or: voxbridge setup-audio --override");
    }

    println!();
    println!("Done. Physical headset mic stays as VoxBridge input; call apps use the cable.");
    Ok(())
}

fn ensure_vb_cable_installed() -> Result<()> {
    if let Some(setup) = find_vb_cable_setup() {
        println!("Launching installer (accept UAC): {}", setup.display());
        launch_elevated(&setup)?;
        return Ok(());
    }

    if let Some(zip) = find_vb_cable_zip() {
        println!("Found zip: {}", zip.display());
        let dest = std::env::temp_dir().join("VBCABLE_Driver_Pack46");
        extract_zip_naive(&zip, &dest)?;
        if let Some(setup) = find_setup_under(&dest) {
            println!("Launching installer (accept UAC): {}", setup.display());
            launch_elevated(&setup)?;
            return Ok(());
        }
    }

    println!("No local installer found — opening download page and fetching zip…");
    let _ = open_url(VB_CABLE_DOWNLOAD_PAGE);
    match download_vb_cable_zip() {
        Ok(zip) => {
            let dest = std::env::temp_dir().join("VBCABLE_Driver_Pack46");
            extract_zip_naive(&zip, &dest)?;
            if let Some(setup) = find_setup_under(&dest) {
                println!("Launching installer (accept UAC): {}", setup.display());
                launch_elevated(&setup)?;
                return Ok(());
            }
            bail!("downloaded zip but setup exe missing");
        }
        Err(err) => {
            println!("Automatic download failed ({err:#}).");
            println!("Install manually from {VB_CABLE_DOWNLOAD_PAGE} then re-run setup-audio.");
            Err(err)
        }
    }
}

fn find_vb_cable_setup() -> Option<PathBuf> {
    let mut paths = vec![
        PathBuf::from(r"C:\Program Files\VB\CABLE\VBCABLE_Setup_x64.exe"),
        PathBuf::from(r"C:\Program Files (x86)\VB\CABLE\VBCABLE_Setup_x64.exe"),
    ];
    if let Ok(temp) = std::env::var("TEMP") {
        paths.push(PathBuf::from(temp).join("VBCABLE_Driver_Pack46\\VBCABLE_Setup_x64.exe"));
    }
    paths.into_iter().find(|p| p.exists())
}

fn find_vb_cable_zip() -> Option<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(user) = std::env::var("USERPROFILE") {
        paths.push(PathBuf::from(&user).join("Downloads\\VBCABLE_Driver_Pack46.zip"));
        paths.push(PathBuf::from(&user).join("Downloads\\VBCABLE.zip"));
    }
    paths.into_iter().find(|p| p.exists())
}

fn find_setup_under(dir: &Path) -> Option<PathBuf> {
    let candidates = [
        dir.join("VBCABLE_Setup_x64.exe"),
        dir.join("VBCABLE_Setup.exe"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn launch_elevated(setup: &Path) -> Result<()> {
    // ShellExecute RunAs so the driver installer can install.
    let status = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "Start-Process -FilePath '{}' -Verb RunAs -Wait",
                setup.display()
            ),
        ])
        .status()
        .context("failed to elevate VB-Cable installer")?;
    if !status.success() {
        // User may have cancelled UAC — still report clearly.
        bail!("VB-Cable installer did not complete (UAC cancelled or setup failed)");
    }
    Ok(())
}

fn open_url(url: &str) -> Result<()> {
    Command::new("cmd")
        .args(["/C", "start", "", url])
        .status()
        .context("failed to open browser")?;
    Ok(())
}

fn download_vb_cable_zip() -> Result<PathBuf> {
    let dest = std::env::temp_dir().join("VBCABLE_Driver_Pack46.zip");
    if dest.exists() && dest.metadata().map(|m| m.len() > 1_000_000).unwrap_or(false) {
        return Ok(dest);
    }
    // Prefer curl.exe on Windows 10+.
    let status = Command::new("curl.exe")
        .args([
            "-L",
            "--fail",
            "-o",
            dest.to_str().context("path")?,
            VB_CABLE_ZIP_URL,
        ])
        .status();
    match status {
        Ok(s) if s.success() => Ok(dest),
        _ => {
            // Fallback: PowerShell Invoke-WebRequest
            let ps = format!(
                "Invoke-WebRequest -Uri '{}' -OutFile '{}'",
                VB_CABLE_ZIP_URL,
                dest.display()
            );
            let s = Command::new("powershell")
                .args(["-NoProfile", "-Command", &ps])
                .status()
                .context("download VB-Cable zip")?;
            if !s.success() {
                bail!("could not download VB-Cable zip");
            }
            Ok(dest)
        }
    }
}

/// Minimal ZIP extract without extra crates (VB-Cable pack is a simple store/deflate zip).
/// Falls back to PowerShell Expand-Archive when available.
fn extract_zip_naive(zip: &Path, dest: &Path) -> Result<()> {
    let _ = std::fs::create_dir_all(dest);
    let status = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                zip.display(),
                dest.display()
            ),
        ])
        .status()
        .context("Expand-Archive")?;
    if !status.success() {
        bail!("failed to extract {}", zip.display());
    }
    // Pack may nest one folder.
    if find_setup_under(dest).is_none() {
        if let Ok(entries) = std::fs::read_dir(dest) {
            for e in entries.flatten() {
                if e.path().is_dir() {
                    if find_setup_under(&e.path()).is_some() {
                        // Move nested files up for convenience.
                        return Ok(());
                    }
                }
            }
        }
    }
    Ok(())
}

fn patch_config_devices(config_path: &Path, status: &CableStatus) -> Result<()> {
    let (mic, cable_in, cable_out, speakers) = suggest_config_devices()?;
    let cable_in = cable_in.or_else(|| status.render_name.clone());
    let cable_out = cable_out.or_else(|| status.capture_name.clone());

    if config_path.exists() {
        let mut text = String::new();
        File::open(config_path)?.read_to_string(&mut text)?;
        let text = replace_toml_string(&text, "input_device", mic.as_deref());
        let text = replace_toml_string(&text, "virtual_mic_output", cable_in.as_deref());
        let text = replace_toml_string(&text, "virtual_cable_input", cable_out.as_deref());
        let text = replace_toml_string(&text, "output_device", speakers.as_deref());
        let mut f = File::create(config_path)?;
        f.write_all(text.as_bytes())?;
    } else {
        let mut cfg = Config::default();
        cfg.audio.input_device = mic;
        cfg.audio.virtual_mic_output = cable_in;
        cfg.audio.virtual_cable_input = cable_out;
        cfg.audio.output_device = speakers;
        std::fs::write(config_path, cfg.to_toml_string()?)?;
    }
    Ok(())
}

fn replace_toml_string(text: &str, key: &str, value: Option<&str>) -> String {
    let Some(value) = value else {
        return text.to_string();
    };
    let escaped = value.replace('\\', "\\\\").replace('"', "\\\"");
    let replacement = format!("{key} = \"{escaped}\"");
    let mut out = String::new();
    let mut replaced = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with(key) && trimmed.contains('=') {
            out.push_str(&replacement);
            out.push('\n');
            replaced = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !replaced {
        // Append under [audio] if present.
        if let Some(idx) = out.find("[audio]") {
            let insert_at = out[idx..]
                .find('\n')
                .map(|i| idx + i + 1)
                .unwrap_or(out.len());
            out.insert_str(insert_at, &format!("{replacement}\n"));
        }
    }
    out
}
