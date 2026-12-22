//! VoxBridge CLI — real-time bidirectional speech-to-speech translation bridge.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use tracing_subscriber::EnvFilter;
use voxbridge::audio::devices::{list_devices, DeviceInfo, DeviceKind};
use voxbridge::audio::windows_routing::{
    disable_call_mic_override, enable_call_mic_override, toggle_call_mic_override,
};
use voxbridge::bench_translate::run_bench_translate;
use voxbridge::config::Config;
use voxbridge::controls::FeatureControls;
use voxbridge::doctor::{print_doctor_report, run_doctor};
use voxbridge::pipeline::subtitles::format_partial;
use voxbridge::pipeline::PipelineEvent;
use voxbridge::session::{BridgeSession, SessionMode};
use voxbridge::setup_audio::run_setup_audio;
use voxbridge::setup_local::run_setup_local;

#[derive(Debug, Parser)]
#[command(
    name = "voxbridge",
    version,
    about = "Real-time bidirectional speech-to-speech translation bridge",
    long_about = "Bridge physical/virtual audio devices to translate voice live \
                  in Slack, Microsoft Teams, Discord, or Zoom calls."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// List available audio input and output devices.
    Devices,
    /// Write an example `voxbridge.toml` configuration file.
    InitConfig {
        /// Output path for the example config.
        #[arg(long, default_value = "voxbridge.toml")]
        path: PathBuf,
        /// Choose Groq hybrid, experimental streaming/streaming-fluid, local CPU, or dummy routing.
        #[arg(long, value_enum, default_value_t = ConfigProfile::Hybrid)]
        profile: ConfigProfile,
    },
    /// Diagnose audio devices, config, and optional binaries.
    Doctor {
        /// Optional config to validate.
        #[arg(long, default_value = "voxbridge.toml")]
        config: PathBuf,
    },
    /// Print recommended free/local models and check Ollama / devices.
    SetupLocal {
        /// Optional config to validate alongside setup advice.
        #[arg(long, default_value = "voxbridge.toml")]
        config: PathBuf,
    },
    /// Install/detect VB-Cable, patch device names, optionally override Windows mic for Slack/Teams.
    SetupAudio {
        /// Config to patch with physical headset + CABLE device names.
        #[arg(long, default_value = "voxbridge.toml")]
        config: PathBuf,
        /// After setup, set Windows default recording device to CABLE Output.
        #[arg(long)]
        override_mic: bool,
    },
    /// Toggle / set Windows default mic to VB-Cable so Slack/Teams use translated audio.
    CallOverride {
        #[arg(long, value_enum, default_value_t = OverrideAction::Toggle)]
        action: OverrideAction,
    },
    /// Play a loud tone into the virtual cable (CABLE Input) to verify Slack/Teams hear it.
    TestTone {
        #[arg(long, default_value = "voxbridge.toml")]
        config: PathBuf,
        /// Tone duration in seconds.
        #[arg(long, default_value_t = 4.0)]
        seconds: f32,
        /// Frequency in Hz.
        #[arg(long, default_value_t = 880.0)]
        freq: f32,
    },
    /// Benchmark free local translators near the ~3.5 GB RAM budget.
    BenchTranslate {
        /// Comma-separated Ollama model tags.
        #[arg(long)]
        models: Option<String>,
        /// Ollama chat endpoint.
        #[arg(long, default_value = "http://127.0.0.1:11434/api/chat")]
        endpoint: String,
        /// Context tokens (keep small to stay near 3.5 GB RAM).
        #[arg(long, default_value_t = 1024)]
        num_ctx: u32,
    },
    /// Open the desktop control panel (Start/Stop + feature toggles).
    #[cfg(feature = "gui")]
    Gui {
        /// Path to the TOML configuration file.
        #[arg(long, default_value = "voxbridge.toml")]
        config: PathBuf,
    },
    /// Start the bidirectional (or uni-directional) translation bridge (CLI).
    Run {
        /// Path to the TOML configuration file.
        #[arg(long, default_value = "voxbridge.toml")]
        config: PathBuf,
        /// Which pipelines to enable.
        #[arg(long, value_enum, default_value_t = RunMode::Bidirectional)]
        mode: RunMode,
        /// Optional JSONL subtitle log (overrides config.subtitle_log).
        #[arg(long)]
        subtitle_log: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ConfigProfile {
    Hybrid,
    Streaming,
    StreamingFluid,
    Local,
    Dummy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum RunMode {
    Bidirectional,
    #[value(name = "outbound-only")]
    OutboundOnly,
    #[value(name = "inbound-only")]
    InboundOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum OverrideAction {
    Toggle,
    On,
    Off,
}

impl From<RunMode> for SessionMode {
    fn from(value: RunMode) -> Self {
        match value {
            RunMode::Bidirectional => SessionMode::Bidirectional,
            RunMode::OutboundOnly => SessionMode::OutboundOnly,
            RunMode::InboundOnly => SessionMode::InboundOnly,
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();
    let cli = Cli::parse();

    let result = match cli.command {
        Commands::Devices => cmd_devices(),
        Commands::InitConfig { path, profile } => cmd_init_config(path, profile),
        Commands::Doctor { config } => cmd_doctor(config),
        Commands::SetupLocal { config } => cmd_setup_local(config),
        Commands::SetupAudio {
            config,
            override_mic,
        } => run_setup_audio(&config, override_mic),
        Commands::CallOverride { action } => cmd_call_override(action),
        Commands::TestTone {
            config,
            seconds,
            freq,
        } => cmd_test_tone(config, seconds, freq),
        Commands::BenchTranslate {
            models,
            endpoint,
            num_ctx,
        } => {
            let list = models.map(|s| {
                s.split(',')
                    .map(|m| m.trim().to_string())
                    .filter(|m| !m.is_empty())
                    .collect::<Vec<_>>()
            });
            run_bench_translate(&endpoint, list, num_ctx)
                .await
                .map_err(Into::into)
        }
        #[cfg(feature = "gui")]
        Commands::Gui { config } => cmd_gui(config),
        Commands::Run {
            config,
            mode,
            subtitle_log,
        } => cmd_run(config, mode, subtitle_log).await,
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!(error = %err, "command failed");
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,voxbridge=info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
}

fn cmd_devices() -> Result<()> {
    let devices = list_devices().context("failed to list audio devices")?;
    if devices.is_empty() {
        println!("No audio devices found.");
        return Ok(());
    }

    println!("Input devices:");
    for d in devices.iter().filter(|d| d.kind == DeviceKind::Input) {
        print_device(d);
    }
    println!("\nOutput devices:");
    for d in devices.iter().filter(|d| d.kind == DeviceKind::Output) {
        print_device(d);
    }
    Ok(())
}

fn print_device(d: &DeviceInfo) {
    let marker = if d.is_default { " *" } else { "" };
    println!(
        "  - {}{}  ({} Hz, {} ch, {})",
        d.name, marker, d.sample_rate, d.channels, d.sample_format
    );
}

fn cmd_init_config(path: PathBuf, profile: ConfigProfile) -> Result<()> {
    let contents = match profile {
        ConfigProfile::Hybrid => include_str!("../configs/hybrid-cpu.toml").to_owned(),
        ConfigProfile::Streaming => include_str!("../configs/streaming-cpu.toml").to_owned(),
        ConfigProfile::StreamingFluid => include_str!("../configs/streaming-fluid.toml").to_owned(),
        ConfigProfile::Local => include_str!("../configs/local-cpu.toml").to_owned(),
        ConfigProfile::Dummy => Config::default().to_toml_string()?,
    };
    Config::parse_toml(&contents)?;
    // Never overwrite existing device selections or silently migrate users.
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .with_context(|| {
            format!(
                "refusing to overwrite or unable to create {}; choose another --path",
                path.display()
            )
        })?;
    file.write_all(contents.as_bytes())
        .with_context(|| format!("write config {}", path.display()))?;
    println!("Wrote {:?} configuration to {}", profile, path.display());
    if profile == ConfigProfile::Hybrid {
        println!("Cloud speech is opt-in: set GROQ_API_KEY in the gateway terminal and start");
        println!("  python scripts/cloud_http_server.py --allow-cloud --stt groq");
        println!("Start local Piper too. See docs/CLOUD.md. Use --profile local to stay offline.");
    } else if profile == ConfigProfile::StreamingFluid {
        println!("Experimental fluid streaming: start the guarded Soniox and Groq gateways");
        println!("  python scripts/streaming_gateway.py --allow-cloud --fallback-groq --quiet-input --fluid-turns");
        println!("Start modern bilingual Piper. Barge-in stays off until audio isolation is verified. See docs/CONVERSATION_FLUENCY.md.");
    } else if profile == ConfigProfile::Streaming {
        println!("Experimental cloud streaming: set SONIOX_API_KEY in the gateway terminal and start");
        println!("  python scripts/streaming_gateway.py --allow-cloud");
        println!("Start Piper too; use --mode outbound-only unless TTS supports both languages. See docs/STREAMING.md.");
    } else if profile == ConfigProfile::Local {
        println!("Start local Whisper, OPUS-MT and Piper (docs/LOCAL_CPU.md).");
    }
    println!(
        "Edit device names using `voxbridge devices`, then open the panel with `voxbridge gui`."
    );
    Ok(())
}

#[cfg(test)]
mod init_config_tests {
    use super::*;

    #[test]
    fn hybrid_is_default_for_new_config_but_not_existing_files() {
        let cli = Cli::try_parse_from(["voxbridge", "init-config"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::InitConfig {
                profile: ConfigProfile::Hybrid,
                ..
            }
        ));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new.toml");
        cmd_init_config(path.clone(), ConfigProfile::Hybrid).unwrap();
        let cfg = Config::load(&path).unwrap();
        assert_eq!(
            cfg.providers.stt_endpoint.as_deref(),
            Some("http://127.0.0.1:8084/v1/audio/transcriptions")
        );
        assert_eq!(
            cfg.providers.translator_endpoint.as_deref(),
            Some("http://127.0.0.1:8084/v1/chat/completions")
        );
        assert_eq!(
            cfg.providers.tts_endpoint.as_deref(),
            Some("http://127.0.0.1:8081/v1/tts")
        );
        assert!(cfg.providers.stt_api_key.is_none());
        assert!(!cfg.pipeline.partial_transcripts);
        let old = std::fs::read(&path).unwrap();
        assert!(cmd_init_config(path.clone(), ConfigProfile::Local).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), old);
    }

    #[test]
    fn fluid_profile_is_explicit_and_echo_safe() {
        let cli = Cli::try_parse_from(["voxbridge", "init-config", "--profile", "streaming-fluid"]).unwrap();
        assert!(matches!(cli.command, Commands::InitConfig { profile: ConfigProfile::StreamingFluid, .. }));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fluid.toml");
        cmd_init_config(path.clone(), ConfigProfile::StreamingFluid).unwrap();
        let config = Config::load(&path).unwrap();
        assert!(config.pipeline.streaming_live_playback);
        assert_eq!(config.providers.tts, "http-stream");
        assert!(!config.pipeline.streaming_barge_in);
        assert!(config.echo_gate.enabled);
    }

    #[test]
    fn streaming_is_explicit_and_keeps_secrets_out_of_config() {
        let cli = Cli::try_parse_from(["voxbridge", "init-config", "--profile", "streaming"]).unwrap();
        assert!(matches!(cli.command, Commands::InitConfig { profile: ConfigProfile::Streaming, .. }));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("streaming.toml");
        cmd_init_config(path.clone(), ConfigProfile::Streaming).unwrap();
        let cfg = Config::load(&path).unwrap();
        assert_eq!(cfg.providers.stt, "soniox");
        assert_eq!(cfg.providers.translator, "streaming");
        assert!(cfg.providers.stt_api_key.is_none());
        assert!(!cfg.audio.mic_passthrough);
    }

    #[test]
    fn local_and_dummy_are_explicit_options() {
        let dir = tempfile::tempdir().unwrap();
        for (name, profile, port) in [
            ("local", ConfigProfile::Local, ":8080/"),
            ("dummy", ConfigProfile::Dummy, ":8080/"),
        ] {
            let cli = Cli::try_parse_from(["voxbridge", "init-config", "--profile", name]).unwrap();
            assert!(matches!(cli.command, Commands::InitConfig { profile: p, .. } if p == profile));
            let path = dir.path().join(format!("{name}.toml"));
            cmd_init_config(path.clone(), profile).unwrap();
            let cfg = Config::load(&path).unwrap();
            assert!(cfg
                .providers
                .stt_endpoint
                .as_deref()
                .unwrap()
                .contains(port));
            assert_eq!(
                cfg.providers.stt,
                if profile == ConfigProfile::Local {
                    "http"
                } else {
                    "dummy"
                }
            );
        }
    }
}

fn cmd_doctor(config: PathBuf) -> Result<()> {
    let path = if config.exists() {
        Some(config.as_path())
    } else {
        println!(
            "note: {} not found — running device checks only",
            config.display()
        );
        None
    };
    let checks = run_doctor(path)?;
    let ok = print_doctor_report(&checks);
    if ok {
        println!("doctor: all checks passed");
        Ok(())
    } else {
        anyhow::bail!("doctor: one or more checks failed")
    }
}

fn cmd_setup_local(config: PathBuf) -> Result<()> {
    let path = if config.exists() {
        Some(config.as_path())
    } else {
        None
    };
    run_setup_local(path)
}

fn cmd_call_override(action: OverrideAction) -> Result<()> {
    let status = match action {
        OverrideAction::Toggle => toggle_call_mic_override()?,
        OverrideAction::On => enable_call_mic_override()?,
        OverrideAction::Off => disable_call_mic_override()?,
    };
    println!(
        "call override active={} cable_installed={} capture={:?}",
        status.override_active, status.installed, status.capture_name
    );
    if status.override_active {
        println!("Slack/Teams: set microphone to Default device (or CABLE Output).");
        println!("Headset speakers stay as Windows playback — only the call mic is overridden.");
    }
    Ok(())
}

fn cmd_test_tone(config: PathBuf, seconds: f32, freq: f32) -> Result<()> {
    let output = if config.exists() {
        let cfg = Config::load(&config)?;
        cfg.audio.virtual_mic_output
    } else {
        None
    };
    let name = output
        .as_deref()
        .unwrap_or("CABLE Input (VB-Audio Virtual Cable)");
    println!("Playing test tone to: {name}");
    println!("In Slack, keep mic on CABLE Output and watch for speaking waves…");
    voxbridge::audio::play_test_tone(Some(name), seconds, freq)
}

#[cfg(feature = "gui")]
fn cmd_gui(config: PathBuf) -> Result<()> {
    // egui owns the main thread; Tokio runs inside the app for session I/O.
    voxbridge::gui::run_gui(config)
}

async fn cmd_run(config_path: PathBuf, mode: RunMode, subtitle_log: Option<PathBuf>) -> Result<()> {
    let mut config = Config::load(&config_path)?;
    if let Some(path) = subtitle_log {
        config.subtitle_log = Some(path.display().to_string());
    }

    let controls = FeatureControls::new(&config.features);
    controls.set_master(true);

    tracing::info!(
        path = %config_path.display(),
        mode = ?mode,
        source = %config.languages.source,
        target = %config.languages.target,
        "loaded configuration"
    );

    let show_console = config.output.console_subtitles && controls.subtitles();
    let session = BridgeSession::start(config, mode.into(), controls)?;
    let mut events_rx = session.subscribe();

    let printer = tokio::spawn(async move {
        if !show_console {
            while events_rx.recv().await.is_ok() {}
            return;
        }
        while let Ok(ev) = events_rx.recv().await {
            match ev {
                PipelineEvent::Transcript { direction, text } => {
                    println!("[{}] STT: {text}", direction.as_str());
                }
                PipelineEvent::PartialTranscript { direction, text } => {
                    println!("{}", format_partial(direction, &text));
                }
                PipelineEvent::Translation { direction, text } => {
                    println!("[{}] TR : {text}", direction.as_str());
                }
                PipelineEvent::Latency {
                    direction,
                    vad_ms,
                    stt_ms,
                    translate_ms,
                    tts_ms,
                    total_ms,
                } => {
                    println!(
                        "[{}] latency vad={}ms stt={}ms translate={}ms tts={}ms total={}ms",
                        direction.as_str(),
                        vad_ms,
                        stt_ms,
                        translate_ms,
                        tts_ms,
                        total_ms
                    );
                }
                PipelineEvent::Error { direction, message } => {
                    eprintln!("[{}] ERR: {message}", direction.as_str());
                }
                PipelineEvent::Stage {
                    direction,
                    stage,
                    detail,
                    elapsed_ms,
                } => {
                    println!(
                        "[{}] {stage}: {detail} ({elapsed_ms} ms)",
                        direction.as_str()
                    );
                }
            }
        }
    });

    println!("VoxBridge is running. Press Ctrl+C to stop.");
    println!("Tip: use `voxbridge gui` for Start/Stop and feature toggles.");

    tokio::signal::ctrl_c()
        .await
        .context("failed to listen for Ctrl+C")?;

    tracing::info!("shutdown requested");
    session.shutdown().await;
    let _ = printer.await;

    println!("VoxBridge stopped.");
    Ok(())
}
