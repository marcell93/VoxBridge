//! Configuration loading and validation for VoxBridge.

use crate::controls::FeatureDefaults;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Target sample rate used by the speech pipeline (Hz).
pub const PIPELINE_SAMPLE_RATE: u32 = 16_000;

/// Default ring-buffer capacity in samples (about 2 seconds at 16 kHz mono).
pub const DEFAULT_RING_CAPACITY: usize = 32_000;

/// Top-level configuration file (`voxbridge.toml`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Config {
    pub audio: AudioConfig,
    pub languages: LanguageConfig,
    pub providers: ProviderConfig,
    pub vad: VadConfig,
    pub ducking: DuckingConfig,
    #[serde(default)]
    pub pipeline: PipelineLimits,
    #[serde(default)]
    pub echo_gate: EchoGateConfig,
    #[serde(default)]
    pub output: OutputConfig,
    /// Optional JSONL path for live subtitle / latency events.
    #[serde(default)]
    pub subtitle_log: Option<String>,
    /// Optional SRT path for translated captions.
    #[serde(default)]
    pub subtitle_srt: Option<String>,
    /// Optional Markdown path for call notes.
    #[serde(default)]
    pub notes_path: Option<String>,
    /// Append-only JSONL with every pipeline stage (STT/MT/TTS timings + text).
    #[serde(default)]
    pub trace_log: Option<String>,
    /// Default on/off state for GUI / runtime feature toggles.
    #[serde(default)]
    pub features: FeatureDefaults,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioConfig {
    /// Physical microphone used for outbound capture.
    pub input_device: Option<String>,
    /// Virtual microphone output selected by Slack/Teams as the call mic.
    pub virtual_mic_output: Option<String>,
    /// Virtual cable / loopback input used for inbound capture.
    pub virtual_cable_input: Option<String>,
    /// Physical headphones / speakers for inbound playback.
    pub output_device: Option<String>,
    /// Pipeline sample rate (always 16000 for STT/TTS).
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    /// Ring buffer capacity in mono samples.
    #[serde(default = "default_ring_capacity")]
    pub ring_capacity: usize,
    /// Linear gain applied to synthesized TTS before playback.
    #[serde(default = "default_output_gain")]
    pub output_gain: f32,
    /// Soft-limit TTS peaks with tanh when true.
    #[serde(default = "default_true")]
    pub soft_limiter: bool,
    /// Live-wire physical mic → virtual cable (Slack hears your voice while testing).
    /// Turn off when using real TTS translation output.
    #[serde(default)]
    pub mic_passthrough: bool,
}

fn default_output_gain() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_sample_rate() -> u32 {
    PIPELINE_SAMPLE_RATE
}

fn default_ring_capacity() -> usize {
    DEFAULT_RING_CAPACITY
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LanguageConfig {
    /// Source language (BCP-47 / ISO 639-1 style, e.g. "en", "es").
    pub source: String,
    /// Target language for translation.
    pub target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProviderConfig {
    /// STT backend: "dummy" | "http" | "whisper-local" | "soniox".
    pub stt: String,
    /// Optional HTTP endpoint for STT (OpenAI-compatible Whisper API).
    pub stt_endpoint: Option<String>,
    /// Optional API key for STT HTTP provider.
    pub stt_api_key: Option<String>,

    /// Translator backend: "dummy" | "http" | "ollama" | "streaming".
    pub translator: String,
    /// Optional HTTP endpoint for translation.
    pub translator_endpoint: Option<String>,
    /// Optional API key for translation HTTP provider.
    pub translator_api_key: Option<String>,
    /// Model name for Ollama / OpenAI-compatible chat translation.
    pub translator_model: Option<String>,

    /// TTS backend: "dummy" | "piper" | "http" | "http-stream".
    pub tts: String,
    /// Piper binary path (used when tts = "piper").
    pub piper_bin: Option<String>,
    /// Piper voice model path (.onnx).
    pub piper_model: Option<String>,
    /// Optional HTTP endpoint for TTS.
    pub tts_endpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VadConfig {
    /// Energy RMS threshold (0.0–1.0 scale on float samples).
    #[serde(default = "default_vad_threshold")]
    pub energy_threshold: f32,
    /// Hangover time in milliseconds after last speech frame.
    #[serde(default = "default_vad_hangover_ms")]
    pub hangover_ms: u32,
    /// Frame length in milliseconds for RMS analysis.
    #[serde(default = "default_vad_frame_ms")]
    pub frame_ms: u32,
    /// Audio kept before speech onset and prepended to the utterance (ms).
    #[serde(default = "default_vad_preroll_ms")]
    pub preroll_ms: u32,
    /// Track noise floor and raise threshold automatically.
    #[serde(default = "default_true")]
    pub adaptive: bool,
    /// Speech threshold = max(energy_threshold, noise_floor * adaptive_ratio).
    #[serde(default = "default_adaptive_ratio")]
    pub adaptive_ratio: f32,
    /// EMA smoothing for noise floor (0.01–0.5).
    #[serde(default = "default_noise_alpha")]
    pub noise_alpha: f32,
}

fn default_adaptive_ratio() -> f32 {
    2.5
}

fn default_noise_alpha() -> f32 {
    0.05
}

fn default_vad_threshold() -> f32 {
    0.02
}

fn default_vad_hangover_ms() -> u32 {
    300
}

fn default_vad_frame_ms() -> u32 {
    30
}

fn default_vad_preroll_ms() -> u32 {
    200
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DuckingConfig {
    /// Multiply original inbound audio by this factor while TTS plays (0.0 = mute).
    #[serde(default = "default_ducking_factor")]
    pub factor: f32,
    /// When true, mute the original call audio while translated TTS is playing.
    #[serde(default)]
    pub mute_original: bool,
    /// When true, play original call audio on headphones (ducked during TTS).
    /// When false, headphones only play translated TTS (full dubbing mode).
    #[serde(default = "default_pass_through_original")]
    pub pass_through_original: bool,
}

fn default_ducking_factor() -> f32 {
    0.2
}

fn default_pass_through_original() -> bool {
    true
}

/// Utterance length limits for the speech pipeline.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PipelineLimits {
    /// Minimum speech duration before STT is invoked (ms).
    #[serde(default = "default_min_utterance_ms")]
    pub min_utterance_ms: u32,
    /// Maximum speech duration before a forced flush (ms).
    #[serde(default = "default_max_utterance_ms")]
    pub max_utterance_ms: u32,
    /// Emit interim STT results while the user is still speaking.
    #[serde(default = "default_true")]
    pub partial_transcripts: bool,
    /// Minimum spacing between partial STT calls (ms).
    #[serde(default = "default_partial_interval_ms")]
    pub partial_interval_ms: u32,
    /// Maximum predicted age of unstarted streaming speech; 0 keeps all speech.
    #[serde(default)]
    pub streaming_max_playout_ms: u32,
    /// Experimental separate original/translated device playback.
    #[serde(default)]
    pub streaming_live_playback: bool,
    /// Experimental interrupt-on-voice with independently isolated audio routes.
    #[serde(default)]
    pub streaming_barge_in: bool,
}

fn default_min_utterance_ms() -> u32 {
    400
}

fn default_max_utterance_ms() -> u32 {
    8_000
}

fn default_partial_interval_ms() -> u32 {
    1_200
}

impl Default for PipelineLimits {
    fn default() -> Self {
        Self {
            min_utterance_ms: default_min_utterance_ms(),
            max_utterance_ms: default_max_utterance_ms(),
            partial_transcripts: true,
            partial_interval_ms: default_partial_interval_ms(),
            streaming_max_playout_ms: 0,
            streaming_live_playback: false,
            streaming_barge_in: false,
        }
    }
}

/// Half-duplex gate to reduce translating the bridge's own TTS.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EchoGateConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Extra hold after TTS ends before the opposite capture accepts speech (ms).
    #[serde(default = "default_echo_hold_ms")]
    pub hold_ms: u32,
}

fn default_echo_hold_ms() -> u32 {
    250
}

impl Default for EchoGateConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            hold_ms: default_echo_hold_ms(),
        }
    }
}

/// Session-level output / logging options.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OutputConfig {
    /// Mirror console events; reserved for future GUI / websocket sinks.
    #[serde(default = "default_true")]
    pub console_subtitles: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            console_subtitles: true,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            audio: AudioConfig {
                input_device: None,
                virtual_mic_output: None,
                virtual_cable_input: None,
                output_device: None,
                sample_rate: PIPELINE_SAMPLE_RATE,
                ring_capacity: DEFAULT_RING_CAPACITY,
                output_gain: default_output_gain(),
                soft_limiter: true,
                mic_passthrough: false,
            },
            languages: LanguageConfig {
                // Default product UX: you speak Spanish; the call hears English
                // (inbound swaps automatically: they speak English → you hear Spanish).
                source: "es".into(),
                target: "en".into(),
            },
            providers: ProviderConfig {
                stt: "dummy".into(),
                stt_endpoint: Some("http://127.0.0.1:8080/v1/audio/transcriptions".into()),
                stt_api_key: None,
                translator: "dummy".into(),
                translator_endpoint: Some("http://127.0.0.1:11434/api/chat".into()),
                translator_api_key: None,
                translator_model: Some("translategemma:4b".into()),
                tts: "dummy".into(),
                piper_bin: Some("piper".into()),
                piper_model: None,
                tts_endpoint: None,
            },
            vad: VadConfig {
                energy_threshold: default_vad_threshold(),
                hangover_ms: default_vad_hangover_ms(),
                frame_ms: default_vad_frame_ms(),
                preroll_ms: default_vad_preroll_ms(),
                adaptive: true,
                adaptive_ratio: default_adaptive_ratio(),
                noise_alpha: default_noise_alpha(),
            },
            ducking: DuckingConfig {
                factor: default_ducking_factor(),
                mute_original: false,
                pass_through_original: default_pass_through_original(),
            },
            pipeline: PipelineLimits::default(),
            echo_gate: EchoGateConfig::default(),
            output: OutputConfig::default(),
            subtitle_log: Some("voxbridge-subtitles.jsonl".into()),
            subtitle_srt: Some("voxbridge-subtitles.srt".into()),
            notes_path: Some("voxbridge-notes.md".into()),
            trace_log: Some("voxbridge-trace.jsonl".into()),
            features: FeatureDefaults::default(),
        }
    }
}

impl Config {
    /// Load configuration from a TOML file and validate it.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        let config = Self::parse_toml(&raw)?;
        config.validate_local_runtime()?;
        Ok(config)
    }

    /// Parse a TOML string into a validated [`Config`].
    pub fn parse_toml(raw: &str) -> Result<Self> {
        let config: Config =
            toml::from_str(raw).context("failed to parse voxbridge.toml")?;
        config.validate()?;
        Ok(config)
    }

    /// Validate provider names, ranges, and required fields.
    pub fn validate(&self) -> Result<()> {
        if self.languages.source.trim().is_empty() {
            bail!("languages.source must not be empty");
        }
        if self.languages.target.trim().is_empty() {
            bail!("languages.target must not be empty");
        }
        if self.audio.sample_rate == 0 {
            bail!("audio.sample_rate must be > 0");
        }
        if self.audio.ring_capacity < 1024 {
            bail!("audio.ring_capacity must be at least 1024 samples");
        }

        validate_provider(
            "stt",
            &self.providers.stt,
            &["dummy", "http", "whisper-local", "soniox"],
        )?;
        validate_provider(
            "translator",
            &self.providers.translator,
            &["dummy", "http", "ollama", "streaming"],
        )?;
        validate_provider("tts", &self.providers.tts, &["dummy", "piper", "http", "http-stream"])?;

        if !(0.0..=1.0).contains(&self.vad.energy_threshold) {
            bail!("vad.energy_threshold must be in [0.0, 1.0]");
        }
        if self.vad.frame_ms == 0 {
            bail!("vad.frame_ms must be > 0");
        }
        if !(0.0..=1.0).contains(&self.ducking.factor) {
            bail!("ducking.factor must be in [0.0, 1.0]");
        }
        if self.pipeline.min_utterance_ms == 0 {
            bail!("pipeline.min_utterance_ms must be > 0");
        }
        if self.pipeline.max_utterance_ms < self.pipeline.min_utterance_ms {
            bail!("pipeline.max_utterance_ms must be >= min_utterance_ms");
        }
        if self.pipeline.streaming_max_playout_ms != 0
            && !(800..=10_000).contains(&self.pipeline.streaming_max_playout_ms)
        {
            bail!("pipeline.streaming_max_playout_ms must be zero or 800..=10000");
        }
        if self.pipeline.partial_interval_ms == 0 {
            bail!("pipeline.partial_interval_ms must be > 0");
        }
        if self.vad.adaptive_ratio < 1.0 {
            bail!("vad.adaptive_ratio must be >= 1.0");
        }
        if !(0.01..=0.5).contains(&self.vad.noise_alpha) {
            bail!("vad.noise_alpha must be in [0.01, 0.5]");
        }
        if self.audio.output_gain < 0.0 {
            bail!("audio.output_gain must be >= 0");
        }

        if (self.providers.stt == "soniox") != (self.providers.translator == "streaming") {
            bail!("soniox STT and streaming translation must be configured together");
        }
        if self.pipeline.streaming_live_playback && self.providers.stt != "soniox" {
            bail!("streaming_live_playback requires the streaming provider");
        }
        if self.pipeline.streaming_barge_in && (!self.pipeline.streaming_live_playback || self.echo_gate.enabled) {
            bail!("streaming_barge_in requires streaming_live_playback and echo_gate.enabled=false; use isolated audio routes");
        }
        if self.providers.stt == "soniox" {
            let pair = (self.languages.source.as_str(), self.languages.target.as_str());
            if !matches!(pair, ("es", "en") | ("en", "es")) {
                bail!("soniox streaming currently supports es/en only");
            }
            if self.audio.mic_passthrough {
                bail!("disable mic_passthrough when using soniox streaming");
            }
        }

        if self.providers.stt == "http" && self.providers.stt_endpoint.is_none() {
            bail!("providers.stt_endpoint is required when stt = \"http\"");
        }
        if (self.providers.translator == "http" || self.providers.translator == "ollama")
            && self.providers.translator_endpoint.is_none()
        {
            bail!(
                "providers.translator_endpoint is required when translator = \"{}\"",
                self.providers.translator
            );
        }
        if self.providers.tts == "piper" && self.providers.piper_model.is_none() {
            bail!("providers.piper_model is required when tts = \"piper\"");
        }
        if matches!(self.providers.tts.as_str(), "http" | "http-stream") && self.providers.tts_endpoint.is_none() {
            bail!("providers.tts_endpoint is required for HTTP TTS");
        }

        #[cfg(not(feature = "whisper-local"))]
        if self.providers.stt == "whisper-local" {
            bail!(
                "providers.stt = \"whisper-local\" requires building with `--features whisper-local`"
            );
        }

        Ok(())
    }

    /// Production speech must remain local. Historical paid profiles may be
    /// parsed by benchmark tests, but cannot start a live bridge.
    pub fn validate_local_runtime(&self) -> Result<()> {
        self.validate()?;
        if self.providers.stt == "soniox" || self.providers.translator == "streaming" {
            bail!("Paid streaming profiles are benchmark-only; generate a local config with init-config --profile local --path voxbridge-local.toml");
        }
        if self.providers.stt_api_key.is_some() || self.providers.translator_api_key.is_some() {
            bail!("Live speech does not accept API keys; paid references are benchmark-only");
        }
        for (active, endpoint) in [
            (self.providers.stt == "http", self.providers.stt_endpoint.as_deref()),
            (matches!(self.providers.translator.as_str(), "http" | "ollama"), self.providers.translator_endpoint.as_deref()),
            (matches!(self.providers.tts.as_str(), "http" | "http-stream"), self.providers.tts_endpoint.as_deref()),
        ] {
            if !active { continue; }
            let url = reqwest::Url::parse(endpoint.context("Missing local endpoint")?)
                .context("Invalid local speech endpoint")?;
            if !matches!(url.scheme(), "http" | "https")
                || !matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))
                || !url.username().is_empty() || url.password().is_some()
                || matches!(url.port_or_known_default(), Some(8084 | 8085 | 8086))
            {
                bail!("Speech services must use local loopback endpoints; ports 8084–8086 are reserved for paid reference gateways");
            }
        }
        Ok(())
    }

    /// Serialize this config as pretty TOML.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).context("failed to serialize config to TOML")
    }

    /// Write an example configuration file.
    pub fn write_example(path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let contents = Self::default().to_toml_string()?;
        fs::write(path, contents)
            .with_context(|| format!("failed to write example config to {}", path.display()))?;
        Ok(())
    }
}

fn validate_provider(name: &str, value: &str, allowed: &[&str]) -> Result<()> {
    if !allowed.contains(&value) {
        bail!(
            "providers.{} = {:?} is invalid; expected one of {:?}",
            name,
            value,
            allowed
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_cpu_profile_uses_final_only_local_services() {
        let cfg = Config::parse_toml(include_str!("../configs/local-cpu.toml")).unwrap();
        assert_eq!(cfg.providers.stt, "http");
        assert_eq!(cfg.providers.translator, "http");
        assert_eq!(cfg.providers.tts, "http");
        assert!(!cfg.pipeline.partial_transcripts);
        assert!(cfg.features.subtitles);
        assert!(!cfg.audio.mic_passthrough);
    }

    #[test]
    fn live_runtime_refuses_paid_profiles_and_remote_endpoints() {
        for profile in [
            include_str!("../configs/hybrid-cpu.toml"),
            include_str!("../configs/streaming-cpu.toml"),
            include_str!("../configs/streaming-fluid.toml"),
        ] {
            assert!(Config::parse_toml(profile).unwrap().validate_local_runtime().is_err());
        }
        let local = Config::parse_toml(include_str!("../configs/local-cpu.toml")).unwrap();
        assert!(local.validate_local_runtime().is_ok());
        for endpoint in ["https://api.groq.com/v1/audio/transcriptions", "http://127.0.0.1:8084/v1/audio/transcriptions", "http://localhost.evil.com:8080", "http://user:token@localhost:8080"] {
            let mut invalid = local.clone();
            invalid.providers.stt_endpoint = Some(endpoint.into());
            assert!(invalid.validate_local_runtime().is_err());
        }
        let mut keyed = local;
        keyed.providers.stt_api_key = Some("test-only".into());
        assert!(keyed.validate_local_runtime().is_err());
    }

    #[test]
    fn validate_streaming_pair_and_capture_privacy_configuration() {
        let config = Config::parse_toml(include_str!("../configs/streaming-cpu.toml")).unwrap();
        let mut invalid = config.clone();
        invalid.providers.translator = "http".into();
        assert!(invalid.validate().is_err());
        let mut invalid = config.clone();
        invalid.audio.mic_passthrough = true;
        assert!(invalid.validate().is_err());
        let mut invalid = config;
        invalid.languages.target = "fr".into();
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn interrupt_mode_requires_separate_playback_and_isolated_routes() {
        let mut config = Config::parse_toml(include_str!("../configs/streaming-cpu.toml")).unwrap();
        assert!(!config.pipeline.streaming_live_playback);
        assert!(!config.pipeline.streaming_barge_in);
        config.pipeline.streaming_barge_in = true;
        assert!(config.validate().is_err());
        config.pipeline.streaming_live_playback = true;
        assert!(config.validate().is_err());
        config.echo_gate.enabled = false;
        assert!(config.validate().is_ok());
    }

    #[test]
    fn streaming_playout_budget_is_opt_in_and_validated() {
        let mut config = Config::default();
        assert_eq!(config.pipeline.streaming_max_playout_ms, 0);
        config.pipeline.streaming_max_playout_ms = 2000;
        assert!(config.validate().is_ok());
        config.pipeline.streaming_max_playout_ms = 1;
        assert!(config.validate().is_err());
        config.pipeline.streaming_max_playout_ms = 10_001;
        assert!(config.validate().is_err());
    }

    #[test]
    fn parse_default_example_toml() {
        let toml = Config::default()
            .to_toml_string()
            .expect("serialize default");
        let parsed = Config::parse_toml(&toml).expect("parse default");
        assert_eq!(parsed.languages.source, "es");
        assert_eq!(parsed.languages.target, "en");
        assert_eq!(parsed.providers.stt, "dummy");
        assert_eq!(parsed.audio.sample_rate, PIPELINE_SAMPLE_RATE);
    }

    #[test]
    fn reject_invalid_provider() {
        let mut cfg = Config::default();
        cfg.providers.stt = "unknown".into();
        let err = cfg.validate().expect_err("should fail");
        assert!(err.to_string().contains("stt"));
    }

    #[test]
    fn reject_out_of_range_vad() {
        let mut cfg = Config::default();
        cfg.vad.energy_threshold = 1.5;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn http_stt_requires_endpoint() {
        let mut cfg = Config::default();
        cfg.providers.stt = "http".into();
        cfg.providers.stt_endpoint = None;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn write_and_load_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("voxbridge.toml");
        Config::write_example(&path).expect("write");
        let loaded = Config::load(&path).expect("load");
        assert_eq!(loaded, Config::default());
    }
}
