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
    println!("Budget: translator ≈ 3.5 GB RAM (short context), leaving room for Whisper+Piper.");
    println!("  STT  : Whisper base/small");
    println!("  MT   : bench the shortlist (default pick to try: translategemma:4b @ num_ctx=1024)");
    println!("  TTS  : Piper");
    println!();
    println!("~3.5 GB RAM shortlist:");
    println!("  translategemma:4b   MT-tuned, ~3.5–4.2 GB resident with short ctx");
    println!("  qwen3:4b            ~3.0–3.5 GB, Apache-2.0, strong multilingual");
    println!("  llama3.2:3b         safest under 3.5 GB");
    println!("  qwen3:1.7b          lightest / fastest, lower quality");
    println!("  gemma3:4b           generalist near the budget");
    println!();
    println!("NOT in budget: qwen3.5:35b-a3b (fast MoE but ~22 GB RAM).");
    println!();
    println!("Suggested commands:");
    println!("  ollama pull translategemma:4b && ollama pull qwen3:4b && ollama pull llama3.2:3b");
    println!("  voxbridge bench-translate");
    println!("  cp configs/local-dev.toml voxbridge.toml");
    println!("  voxbridge gui --config voxbridge.toml");
    println!();
    println!("Docs: docs/MODEL_BENCH.md  docs/MODELS.md");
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
