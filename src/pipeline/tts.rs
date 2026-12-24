//! Text-to-speech backends (Piper CLI, HTTP, dummy).

use crate::config::ProviderConfig;
use crate::config::PIPELINE_SAMPLE_RATE;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use std::process::Stdio;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

/// Synthesized speech as mono f32 PCM at the pipeline sample rate.
#[derive(Debug, Clone)]
pub struct SynthesizedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Pluggable TTS engine.
#[async_trait]
pub trait TextToSpeech: Send + Sync {
    async fn synthesize(&self, text: &str, language: &str) -> Result<SynthesizedAudio>;

    /// Produce complete PCM chunks in order. Non-streaming engines retain their
    /// original behavior and deliver one chunk. A streaming error never retries.
    async fn synthesize_chunks(
        &self,
        text: &str,
        language: &str,
        sink: &mut (dyn FnMut(SynthesizedAudio) -> Result<()> + Send),
    ) -> Result<()> {
        sink(self.synthesize(text, language).await?)
    }
}

/// Generates a short beep / silence so virtual routing can be tested without models.
pub struct DummyTts {
    sample_rate: u32,
}

impl DummyTts {
    pub fn new() -> Self {
        Self {
            sample_rate: PIPELINE_SAMPLE_RATE,
        }
    }
}

impl Default for DummyTts {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl TextToSpeech for DummyTts {
    async fn synthesize(&self, text: &str, _language: &str) -> Result<SynthesizedAudio> {
        // ~300 ms tone whose length grows slightly with text size.
        let base_ms = 300u64;
        let extra_ms = (text.len() as u64).saturating_mul(15).min(700);
        let total_ms = base_ms + extra_ms;
        let n = (self.sample_rate as u64 * total_ms / 1000) as usize;
        let freq = 440.0f32;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / self.sample_rate as f32;
            let envelope = if i < 200 || i + 200 > n { 0.2 } else { 1.0 };
            // Loud enough for Slack/Teams speaking indicators on virtual cables.
            samples.push((2.0 * std::f32::consts::PI * freq * t).sin() * 0.55 * envelope);
        }
        Ok(SynthesizedAudio {
            samples,
            sample_rate: self.sample_rate,
        })
    }
}

/// Invokes the `piper` CLI and reads raw 16-bit PCM from stdout.
pub struct PiperTts {
    bin: String,
    model: String,
    sample_rate: u32,
    native_sample_rate: u32,
}

impl PiperTts {
    pub fn from_config(providers: &ProviderConfig) -> Result<Self> {
        let bin = providers
            .piper_bin
            .clone()
            .unwrap_or_else(|| "piper".into());
        let model = providers
            .piper_model
            .clone()
            .context("piper_model is required for piper TTS")?;
        let native_sample_rate = read_piper_sample_rate(&model).unwrap_or(22_050);
        Ok(Self {
            bin,
            model,
            sample_rate: PIPELINE_SAMPLE_RATE,
            native_sample_rate,
        })
    }
}

fn read_piper_sample_rate(model_path: &str) -> Option<u32> {
    let json_path = format!("{model_path}.json");
    let raw = std::fs::read_to_string(json_path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    v.get("audio")
        .and_then(|a| a.get("sample_rate"))
        .and_then(|s| s.as_u64())
        .map(|n| n as u32)
}

#[async_trait]
impl TextToSpeech for PiperTts {
    async fn synthesize(&self, text: &str, _language: &str) -> Result<SynthesizedAudio> {
        let mut child = Command::new(&self.bin)
            .arg("--model")
            .arg(&self.model)
            .arg("--output_raw")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed to spawn piper binary `{}`", self.bin))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(text.as_bytes())
                .await
                .context("write text to piper stdin")?;
            stdin.shutdown().await.ok();
        }

        let output = child
            .wait_with_output()
            .await
            .context("waiting for piper")?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            bail!("piper exited with {}: {err}", output.status);
        }

        let native = i16_le_bytes_to_f32(&output.stdout);
        // Piper voices are typically 22050 Hz; pipeline playback expects 16 kHz mono.
        let piper_hz = self.native_sample_rate;
        let samples = if piper_hz == self.sample_rate {
            native
        } else {
            crate::audio::bridge::downmix_and_resample(&native, 1, piper_hz, self.sample_rate)
                .context("resample piper output to pipeline rate")?
        };
        Ok(SynthesizedAudio {
            samples,
            sample_rate: self.sample_rate,
        })
    }
}

/// HTTP TTS that expects a JSON body `{ "text": "..." }` and raw PCM or WAV bytes.
pub struct HttpTts {
    client: reqwest::Client,
    endpoint: String,
    streaming: bool,
}

impl HttpTts {
    pub fn from_config(providers: &ProviderConfig) -> Result<Self> {
        let endpoint = providers
            .tts_endpoint
            .clone()
            .context("tts_endpoint is required for http TTS")?;
        Ok(Self {
            client: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                // XTTS clone on CPU can exceed 30s on the first utterances.
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .context("build TTS HTTP client")?,
            endpoint,
            streaming: providers.tts == "http-stream",
        })
    }
}

#[async_trait]
impl TextToSpeech for HttpTts {
    async fn synthesize(&self, text: &str, language: &str) -> Result<SynthesizedAudio> {
        if self.streaming {
            let mut samples = Vec::new();
            self.synthesize_chunks(text, language, &mut |audio| {
                samples.extend(audio.samples);
                Ok(())
            })
            .await?;
            return Ok(SynthesizedAudio {
                samples,
                sample_rate: PIPELINE_SAMPLE_RATE,
            });
        }
        // If calibration built a speaker reference, pass it so a clone TTS can use it.
        let speaker = std::path::Path::new("voxbridge-voice-ref.wav");
        let mut body = serde_json::json!({ "text": text, "language": language });
        if speaker.is_file() {
            if let Some(obj) = body.as_object_mut() {
                obj.insert(
                    "speaker_wav".into(),
                    serde_json::Value::String(
                        std::fs::canonicalize(speaker)
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|_| speaker.display().to_string()),
                    ),
                );
            }
        }
        let resp = self
            .client
            .post(&self.endpoint)
            .json(&body)
            .send()
            .await
            .context("TTS HTTP request failed")?
            .error_for_status()
            .context("TTS HTTP non-success")?;

        let bytes = resp.bytes().await.context("read TTS body")?;
        let (native, native_hz) = if bytes.starts_with(b"RIFF") {
            decode_wav_pcm_f32_with_rate(&bytes)?
        } else {
            // Assume Piper-native 22050 when raw PCM is returned.
            (i16_le_bytes_to_f32(&bytes), 22_050)
        };
        let samples = if native_hz == PIPELINE_SAMPLE_RATE {
            native
        } else {
            crate::audio::bridge::downmix_and_resample(&native, 1, native_hz, PIPELINE_SAMPLE_RATE)
                .context("resample HTTP TTS to pipeline rate")?
        };
        Ok(SynthesizedAudio {
            samples,
            sample_rate: PIPELINE_SAMPLE_RATE,
        })
    }
    async fn synthesize_chunks(
        &self,
        text: &str,
        language: &str,
        sink: &mut (dyn FnMut(SynthesizedAudio) -> Result<()> + Send),
    ) -> Result<()> {
        if !self.streaming {
            return sink(self.synthesize(text, language).await?);
        }
        let mut response = self
            .client
            .post(&self.endpoint)
            .json(&serde_json::json!({"text": text, "language": language}))
            .send()
            .await
            .context("streaming TTS HTTP request failed")?
            .error_for_status()?;
        if response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            != Some("application/x-voxbridge-pcm")
        {
            bail!("unexpected TTS stream content type");
        }
        let rate: u32 = response
            .headers()
            .get("x-voxbridge-sample-rate")
            .context("missing TTS stream sample rate")?
            .to_str()?
            .parse()?;
        let mut frames = PcmFrames::new(rate)?;
        while let Some(bytes) = response.chunk().await? {
            for pcm in frames.ingest(&bytes)? {
                let native = i16_le_bytes_to_f32(&pcm);
                let samples = if rate == PIPELINE_SAMPLE_RATE {
                    native
                } else {
                    crate::audio::bridge::downmix_and_resample(
                        &native,
                        1,
                        rate,
                        PIPELINE_SAMPLE_RATE,
                    )?
                };
                sink(SynthesizedAudio {
                    samples,
                    sample_rate: PIPELINE_SAMPLE_RATE,
                })?;
            }
        }
        frames.finish()
    }
}

/// Bounded, fragmentation-safe parser for the explicit Piper PCM protocol.
struct PcmFrames {
    bytes: Vec<u8>,
    limit: usize,
    total: usize,
    total_limit: usize,
    ended: bool,
}

impl PcmFrames {
    fn new(rate: u32) -> Result<Self> {
        if !(8000..=48000).contains(&rate) {
            bail!("invalid PCM stream rate");
        }
        Ok(Self {
            bytes: Vec::new(),
            limit: rate as usize * 2 * 30,
            total: 0,
            total_limit: rate as usize * 2 * 120,
            ended: false,
        })
    }

    fn ingest(&mut self, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        if (self.ended && !data.is_empty())
            || self.bytes.len() + data.len() > self.total_limit + 4096
        {
            bail!("invalid or oversized PCM stream");
        }
        self.bytes.extend_from_slice(data);
        let mut ready = Vec::new();
        while self.bytes.len() >= 4 {
            let size = u32::from_le_bytes(self.bytes[..4].try_into()?) as usize;
            if size == 0 {
                self.bytes.drain(..4);
                self.ended = true;
                if !self.bytes.is_empty() {
                    bail!("trailing data after PCM stream EOF");
                }
                break;
            }
            if size % 2 != 0 || size > self.limit || self.total + size > self.total_limit {
                bail!("invalid PCM stream frame length");
            }
            if self.bytes.len() < 4 + size {
                break;
            }
            ready.push(self.bytes.drain(..4 + size).skip(4).collect());
            self.total += size;
        }
        Ok(ready)
    }

    fn finish(self) -> Result<()> {
        if !self.ended || self.total == 0 || !self.bytes.is_empty() {
            bail!("truncated or empty PCM stream");
        }
        Ok(())
    }
}

/// Build a TTS backend from configuration.
pub fn build_tts(providers: &ProviderConfig) -> Result<Box<dyn TextToSpeech>> {
    match providers.tts.as_str() {
        "dummy" => Ok(Box::new(DummyTts::new())),
        "piper" => Ok(Box::new(PiperTts::from_config(providers)?)),
        "http" | "http-stream" => Ok(Box::new(HttpTts::from_config(providers)?)),
        other => bail!("unknown TTS provider: {other}"),
    }
}

fn i16_le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| {
            let v = i16::from_le_bytes([c[0], c[1]]);
            v as f32 / i16::MAX as f32
        })
        .collect()
}

fn decode_wav_pcm_f32_with_rate(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 44 {
        bail!("WAV too short");
    }
    let mut sample_rate = 22_050u32;
    let mut i = 12usize;
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let size = u32::from_le_bytes(bytes[i + 4..i + 8].try_into()?) as usize;
        i += 8;
        if id == b"fmt " && size >= 16 && i + 16 <= bytes.len() {
            sample_rate = u32::from_le_bytes(bytes[i + 4..i + 8].try_into()?);
        }
        if id == b"data" {
            let end = (i + size).min(bytes.len());
            return Ok((i16_le_bytes_to_f32(&bytes[i..end]), sample_rate.max(1)));
        }
        i += size;
    }
    bail!("WAV data chunk not found");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dummy_tts_produces_pcm() {
        let tts = DummyTts::new();
        let audio = tts.synthesize("hi", "en").await.expect("synth");
        assert!(!audio.samples.is_empty());
        assert_eq!(audio.sample_rate, PIPELINE_SAMPLE_RATE);
    }

    #[test]
    fn i16_roundtrip_scale() {
        let bytes = (i16::MAX / 2).to_le_bytes();
        let v = i16_le_bytes_to_f32(&bytes);
        assert!((v[0] - 0.5).abs() < 0.01);
    }
    #[test]
    fn pcm_stream_accepts_fragmented_header_data_and_eof() {
        let mut frames = PcmFrames::new(16000).unwrap();
        assert!(frames.ingest(&[4, 0]).unwrap().is_empty());
        assert!(frames.ingest(&[0, 0, 1]).unwrap().is_empty());
        assert_eq!(
            frames.ingest(&[0, 2, 0, 0, 0]).unwrap(),
            vec![vec![1, 0, 2, 0]]
        );
        assert!(frames.ingest(&[0, 0]).unwrap().is_empty());
        frames.finish().unwrap();
    }

    #[test]
    fn pcm_stream_rejects_truncation_and_invalid_sizes() {
        let mut frames = PcmFrames::new(16000).unwrap();
        assert!(frames.ingest(&[3, 0, 0, 0]).is_err());
        let mut frames = PcmFrames::new(16000).unwrap();
        frames.ingest(&[4, 0, 0, 0, 1, 0]).unwrap();
        assert!(frames.finish().is_err());
        let mut frames = PcmFrames::new(16000).unwrap();
        assert!(frames.ingest(&[0, 0, 0, 0, 1]).is_err());
    }

    #[test]
    fn pcm_stream_survives_200_deterministic_network_fragmentations() {
        let expected: Vec<Vec<u8>> = (1..=32)
            .map(|n| (0..n * 2).map(|i| (i * 17 + n) as u8).collect())
            .collect();
        let mut wire = Vec::new();
        for frame in &expected {
            wire.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            wire.extend_from_slice(frame);
        }
        wire.extend_from_slice(&0u32.to_le_bytes());
        for seed in 1..=200u32 {
            let mut state = seed;
            let mut offset = 0;
            let mut parser = PcmFrames::new(16000).unwrap();
            let mut decoded = Vec::new();
            while offset < wire.len() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let end = (offset + 1 + (state % 97) as usize).min(wire.len());
                decoded.extend(parser.ingest(&wire[offset..end]).unwrap());
                offset = end;
            }
            parser.finish().unwrap();
            assert_eq!(decoded, expected, "fragmentation seed {seed}");
        }
    }

    #[test]
    fn pcm_stream_rejects_oversized_frames_invalid_rates_and_post_eof_data() {
        assert!(PcmFrames::new(7999).is_err());
        assert!(PcmFrames::new(48001).is_err());
        let mut parser = PcmFrames::new(8000).unwrap();
        assert!(parser.ingest(&480002u32.to_le_bytes()).is_err());
        let mut parser = PcmFrames::new(16000).unwrap();
        parser.ingest(&[2, 0, 0, 0, 1, 0, 0, 0, 0, 0]).unwrap();
        assert!(parser.ingest(&[1]).is_err());
        let mut parser = PcmFrames::new(16000).unwrap();
        parser.ingest(&[0, 0, 0, 0]).unwrap();
        assert!(parser.finish().is_err());
    }

    #[tokio::test]
    async fn chunk_reaches_sink_before_http_response_ends() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (delivered, mut delivery) = tokio::sync::mpsc::channel(2);
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 4096];
            socket.read(&mut request).await.unwrap();
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-voxbridge-pcm\r\nX-VoxBridge-Sample-Rate: 16000\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n\x04\0\0\0\x01\0\x02\0\r\n").await.unwrap();
            assert_eq!(
                tokio::time::timeout(std::time::Duration::from_secs(2), delivery.recv())
                    .await
                    .unwrap(),
                Some(2)
            );
            socket
                .write_all(b"4\r\n\0\0\0\0\r\n0\r\n\r\n")
                .await
                .unwrap();
        });
        let tts = HttpTts {
            client: reqwest::Client::new(),
            endpoint: format!("http://{addr}/v1/tts-stream"),
            streaming: true,
        };
        tts.synthesize_chunks("hello", "en", &mut |audio| {
            delivered.try_send(audio.samples.len())?;
            Ok(())
        })
        .await
        .unwrap();
        server.await.unwrap();
    }
}
