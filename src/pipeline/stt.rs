//! Speech-to-text backends.

use crate::config::ProviderConfig;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;

/// Result of a transcription request.
#[derive(Debug, Clone)]
pub struct Transcript {
    pub text: String,
    pub language: Option<String>,
}

/// Pluggable STT engine.
#[async_trait]
pub trait SpeechToText: Send + Sync {
    async fn transcribe(&self, pcm_f32_16k_mono: &[f32], language: &str) -> Result<Transcript>;
}

/// Dummy STT used for audio-path latency testing without models.
pub struct DummyStt;

#[async_trait]
impl SpeechToText for DummyStt {
    async fn transcribe(&self, pcm_f32_16k_mono: &[f32], language: &str) -> Result<Transcript> {
        let duration_ms = (pcm_f32_16k_mono.len() as f64 / 16.0).round() as u64;
        Ok(Transcript {
            text: format!("[dummy transcription ~{duration_ms}ms audio]"),
            language: Some(language.to_string()),
        })
    }
}

/// HTTP STT compatible with OpenAI Whisper `/v1/audio/transcriptions`.
pub struct HttpWhisperStt {
    client: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
}

impl HttpWhisperStt {
    pub fn from_config(providers: &ProviderConfig) -> Result<Self> {
        let endpoint = providers
            .stt_endpoint
            .clone()
            .context("stt_endpoint is required for http STT")?;
        Ok(Self {
            client: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .context("build STT HTTP client")?,
            endpoint,
            api_key: providers.stt_api_key.clone(),
        })
    }
}

#[derive(Debug, Deserialize)]
struct WhisperResponse {
    text: String,
}

#[async_trait]
impl SpeechToText for HttpWhisperStt {
    async fn transcribe(&self, pcm_f32_16k_mono: &[f32], language: &str) -> Result<Transcript> {
        // Encode as 16-bit PCM WAV for maximum API compatibility.
        let wav = pcm_f32_to_wav(pcm_f32_16k_mono, 16_000)?;

        let part = reqwest::multipart::Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .context("invalid mime for wav part")?;

        let form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("model", "whisper-1")
            .text("language", language.to_string())
            .text("response_format", "json");

        let mut req = self.client.post(&self.endpoint).multipart(form);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .context("STT HTTP request failed")?
            .error_for_status()
            .context("STT HTTP non-success status")?;

        let body: WhisperResponse = resp.json().await.context("decode STT response")?;
        Ok(Transcript {
            text: body.text,
            language: Some(language.to_string()),
        })
    }
}

/// Optional local whisper-rs backend (feature `whisper-local`).
#[cfg(feature = "whisper-local")]
pub struct LocalWhisperStt {
    // Placeholder wiring — real model loading belongs behind the feature flag.
    _marker: (),
}

#[cfg(feature = "whisper-local")]
impl LocalWhisperStt {
    pub fn new(_model_path: &str) -> Result<Self> {
        // Keep the feature gate compiling; full whisper-rs integration is roadmap work.
        Ok(Self { _marker: () })
    }
}

#[cfg(feature = "whisper-local")]
#[async_trait]
impl SpeechToText for LocalWhisperStt {
    async fn transcribe(&self, _pcm_f32_16k_mono: &[f32], language: &str) -> Result<Transcript> {
        bail!(
            "whisper-local backend is feature-gated scaffolding; provide a model integration or use http/dummy (lang={language})"
        )
    }
}

/// Build an STT backend from configuration.
pub fn build_stt(providers: &ProviderConfig) -> Result<Box<dyn SpeechToText>> {
    match providers.stt.as_str() {
        "dummy" => Ok(Box::new(DummyStt)),
        "http" => Ok(Box::new(HttpWhisperStt::from_config(providers)?)),
        #[cfg(feature = "whisper-local")]
        "whisper-local" => Ok(Box::new(LocalWhisperStt::new(
            providers
                .stt_endpoint
                .as_deref()
                .unwrap_or("models/ggml-base.bin"),
        )?)),
        #[cfg(not(feature = "whisper-local"))]
        "whisper-local" => bail!("rebuild with `--features whisper-local`"),
        other => bail!("unknown STT provider: {other}"),
    }
}

fn pcm_f32_to_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * u32::from(channels) * u32::from(bits_per_sample) / 8;
    let block_align = channels * bits_per_sample / 8;
    let data_len = u32::try_from(samples.len())
        .ok()
        .and_then(|n| n.checked_mul(2))
        .filter(|&n| n <= u32::MAX - 36)
        .context("audio exceeds the WAV size limit")?;
    let riff_len = 36 + data_len;

    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dummy_stt_returns_text() {
        let stt = DummyStt;
        let pcm = vec![0.0f32; 1600];
        let t = stt.transcribe(&pcm, "en").await.expect("dummy");
        assert!(t.text.contains("dummy"));
    }

    #[test]
    fn wav_samples_are_clipped_signed_little_endian() {
        let wav = pcm_f32_to_wav(&[-2.0, -0.5, 0.0, 0.5, 2.0], 16_000).unwrap();
        assert_eq!(&wav[40..44], &10u32.to_le_bytes());
        let values: Vec<_> = wav[44..]
            .chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect();
        assert_eq!(values, [-32767, -16383, 0, 16383, 32767]);
    }

    #[test]
    fn wav_header_is_valid_size() {
        let pcm = vec![0.1f32; 100];
        let wav = pcm_f32_to_wav(&pcm, 16_000).expect("wav");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 200);
    }
}
