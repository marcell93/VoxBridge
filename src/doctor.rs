//! Environment / configuration diagnostics (`voxbridge doctor`).

use crate::audio::devices::{list_devices, DeviceKind};
use crate::config::Config;
use anyhow::Result;
use std::path::Path;
use std::process::Command;

/// One diagnostic check result.
#[derive(Debug, Clone)]
pub struct DoctorCheck {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

/// Run local diagnostics for devices, config, and optional binaries.
pub fn run_doctor(config_path: Option<&Path>) -> Result<Vec<DoctorCheck>> {
    let mut checks = Vec::new();

    match list_devices() {
        Ok(devices) => {
            let inputs = devices.iter().filter(|d| d.kind == DeviceKind::Input).count();
            let outputs = devices
                .iter()
                .filter(|d| d.kind == DeviceKind::Output)
                .count();
            checks.push(DoctorCheck {
                name: "audio_devices".into(),
                ok: inputs > 0 && outputs > 0,
                detail: format!("{inputs} input(s), {outputs} output(s)"),
            });
        }
        Err(err) => checks.push(DoctorCheck {
            name: "audio_devices".into(),
            ok: false,
            detail: err.to_string(),
        }),
    }

    match config_path {
        Some(path) if path.exists() => match Config::load(path) {
            Ok(cfg) => {
                checks.push(DoctorCheck {
                    name: "config".into(),
                    ok: true,
                    detail: format!(
                        "{} ({}→{}, stt={}, mt={}, tts={})",
                        path.display(),
                        cfg.languages.source,
                        cfg.languages.target,
                        cfg.providers.stt,
                        cfg.providers.translator,
                        cfg.providers.tts
                    ),
                });

                if cfg.providers.tts == "piper" {
                    let bin = cfg
                        .providers
                        .piper_bin
                        .as_deref()
                        .unwrap_or("piper");
                    checks.push(check_binary("piper_bin", bin));
                    let model_ok = cfg
                        .providers
                        .piper_model
                        .as_ref()
                        .map(|p| Path::new(p).exists())
                        .unwrap_or(false);
                    checks.push(DoctorCheck {
                        name: "piper_model".into(),
                        ok: model_ok,
                        detail: cfg
                            .providers
                            .piper_model
                            .clone()
                            .unwrap_or_else(|| "<missing>".into()),
                    });
                }

                if cfg.providers.translator == "ollama" {
                    checks.push(check_binary("ollama", "ollama"));
                    if let Some(model) = &cfg.providers.translator_model {
                        checks.push(DoctorCheck {
                            name: "translator_model".into(),
                            ok: true,
                            detail: format!(
                                "configured `{model}` — ensure it is pulled (`ollama pull …`)"
                            ),
                        });
                    }
                }

                #[cfg(feature = "whisper-local")]
                checks.push(DoctorCheck {
                    name: "feature_whisper_local".into(),
                    ok: true,
                    detail: "enabled at compile time".into(),
                });
                #[cfg(not(feature = "whisper-local"))]
                checks.push(DoctorCheck {
                    name: "feature_whisper_local".into(),
                    ok: cfg.providers.stt != "whisper-local",
                    detail: if cfg.providers.stt == "whisper-local" {
                        "config requests whisper-local but binary was built without the feature"
                            .into()
                    } else {
                        "not enabled (optional)".into()
                    },
                });
            }
            Err(err) => checks.push(DoctorCheck {
                name: "config".into(),
                ok: false,
                detail: err.to_string(),
            }),
        },
        Some(path) => checks.push(DoctorCheck {
            name: "config".into(),
            ok: false,
            detail: format!("file not found: {}", path.display()),
        }),
        None => checks.push(DoctorCheck {
            name: "config".into(),
            ok: true,
            detail: "no --config provided (skipped load)".into(),
        }),
    }

    match crate::audio::windows_routing::cable_status() {
        Ok(cable) => checks.push(DoctorCheck {
            name: "vb_cable".into(),
            ok: cable.installed,
            detail: if cable.installed {
                format!(
                    "detected (override={}, capture={:?})",
                    cable.override_active, cable.capture_name
                )
            } else {
                "not detected — run `voxbridge setup-audio` (Windows) or install a virtual cable"
                    .into()
            },
        }),
        Err(err) => checks.push(DoctorCheck {
            name: "vb_cable".into(),
            ok: false,
            detail: err.to_string(),
        }),
    }

    Ok(checks)
}

fn check_binary(name: &str, bin: &str) -> DoctorCheck {
    let status = Command::new(bin).arg("--help").output();
    match status {
        Ok(out) if out.status.success() || !out.stdout.is_empty() || !out.stderr.is_empty() => {
            DoctorCheck {
                name: name.into(),
                ok: true,
                detail: format!("`{bin}` is runnable"),
            }
        }
        Ok(_) => DoctorCheck {
            name: name.into(),
            ok: false,
            detail: format!("`{bin}` exited without output"),
        },
        Err(err) => DoctorCheck {
            name: name.into(),
            ok: false,
            detail: format!("`{bin}` not runnable: {err}"),
        },
    }
}

/// Print checks in a human-readable form; returns false if any check failed.
pub fn print_doctor_report(checks: &[DoctorCheck]) -> bool {
    let mut all_ok = true;
    for c in checks {
        let mark = if c.ok { "ok" } else { "FAIL" };
        if !c.ok {
            all_ok = false;
        }
        println!("[{mark}] {}: {}", c.name, c.detail);
    }
    all_ok
}
