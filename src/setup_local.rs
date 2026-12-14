//! Guided local setup for free/offline-friendly backends.

use crate::doctor::{print_doctor_report, run_doctor};
use anyhow::Result;
use std::path::Path;
use std::process::Command;

/// Print recommended pulls and verify Ollama / Piper / devices.
pub fn run_setup_local(config_path: Option<&Path>) -> Result<()> {
    println!("VoxBridge local setup");
    println!("=====================");
    println!();
    println!("Recommended free stack for typical developer PCs (16 GB RAM):");
    println!("  STT  : Whisper base/small (local HTTP or whisper-local feature)");
    println!("  MT   : translategemma:4b via Ollama  (~3.3 GB)  ← best default");
    println!("  TTS  : Piper ONNX voice              (~15–60 MB)");
    println!();
    println!("About Qwen A3B:");
    println!("  qwen3.5:35b-a3b / qwen3:30b-a3b activate ~3B params per token (fast),");
    println!("  but the download is still ~19–22 GB. Use them only if you have that RAM/VRAM.");
    println!("  For a true ~3.3 GB translator, use translategemma:4b.");
    println!();
    println!("Suggested commands:");
    println!("  ollama pull translategemma:4b");
    println!("  # optional upgrade: ollama pull translategemma:12b");
    println!("  # optional MoE:     ollama pull qwen3.5:35b-a3b");
    println!("  cp configs/local-dev.toml voxbridge.toml");
    println!("  # edit device names, then:");
    println!("  voxbridge doctor --config voxbridge.toml");
    println!("  voxbridge gui --config voxbridge.toml");
    println!();
    println!("Docs: docs/MODELS.md");
    println!();

    let mut checks = run_doctor(config_path)?;
    checks.push(check_ollama());
    checks.extend(check_ollama_model("translategemma:4b"));

    let ok = print_doctor_report(&checks);
    if ok {
        println!();
        println!("setup-local: environment looks ready (or optional tools noted above).");
        Ok(())
    } else {
        anyhow::bail!("setup-local: fix the FAIL items above, then re-run")
    }
}

fn check_ollama() -> crate::doctor::DoctorCheck {
    match Command::new("ollama").arg("--version").output() {
        Ok(out) if out.status.success() || !out.stdout.is_empty() => {
            let ver = String::from_utf8_lossy(&out.stdout);
            crate::doctor::DoctorCheck {
                name: "ollama".into(),
                ok: true,
                detail: ver.lines().next().unwrap_or("ollama present").trim().to_string(),
            }
        }
        _ => crate::doctor::DoctorCheck {
            name: "ollama".into(),
            ok: false,
            detail: "ollama not found in PATH — install from https://ollama.com".into(),
        },
    }
}

fn check_ollama_model(model: &str) -> Vec<crate::doctor::DoctorCheck> {
    let list = Command::new("ollama").arg("list").output();
    match list {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let present = text.lines().any(|l| l.contains(model) || l.starts_with("translategemma"));
            vec![crate::doctor::DoctorCheck {
                name: format!("ollama_model:{model}"),
                ok: present,
                detail: if present {
                    format!("{model} appears installed")
                } else {
                    format!("run: ollama pull {model}")
                },
            }]
        }
        _ => vec![crate::doctor::DoctorCheck {
            name: format!("ollama_model:{model}"),
            ok: false,
            detail: format!("could not list models; after installing ollama run: ollama pull {model}"),
        }],
    }
}
