//! Connects AudioChunk → VAD → STT → Translator → TTS → OutputPcm.
//!
//! Measures and logs per-stage latency (`vad_ms`, `stt_ms`, `translate_ms`,
//! `tts_ms`, `total_ms`) via `tracing`. Supports partial transcripts and an
//! optional cross-pipeline echo gate.

use crate::audio::dsp::apply_gain_and_limit;
use crate::audio::frame_buf::{FrameBuffer, PrerollBuffer};
use crate::audio::CapturedChunk;
use crate::config::{Config, PIPELINE_SAMPLE_RATE};
use crate::controls::FeatureControls;
use crate::pipeline::echo_gate::EchoGate;
use crate::pipeline::stt::{build_stt, SpeechToText};
use crate::pipeline::translator::{build_translator, Translator};
use crate::pipeline::tts::{build_tts, TextToSpeech};
use crate::pipeline::vad::{build_vad, EnergyVad, VadDecision, VoiceActivityDetector};
use anyhow::Result;
use std::time::{Duration, Instant};
use tokio::sync::broadcast;
use tokio::sync::mpsc;

/// Which half of the bidirectional bridge this orchestrator serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineDirection {
    Outbound,
    Inbound,
}

impl PipelineDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Outbound => "outbound",
            Self::Inbound => "inbound",
        }
    }
}

/// Live events for console subtitles / monitoring.
#[derive(Debug, Clone)]
pub enum PipelineEvent {
    Transcript {
        direction: PipelineDirection,
        text: String,
    },
    /// Interim STT result while the utterance is still open.
    PartialTranscript {
        direction: PipelineDirection,
        text: String,
    },
    Translation {
        direction: PipelineDirection,
        text: String,
    },
    Latency {
        direction: PipelineDirection,
        vad_ms: u128,
        stt_ms: u128,
        translate_ms: u128,
        tts_ms: u128,
        total_ms: u128,
    },
    /// Surface pipeline failures in the GUI live feed.
    Error {
        direction: PipelineDirection,
        message: String,
    },
    /// Timed stage marker for Live feed / console (speech → STT → MT → TTS → sent).
    Stage {
        direction: PipelineDirection,
        stage: String,
        detail: String,
        elapsed_ms: u128,
    },
}

/// Runs one independent speech pipeline (outbound or inbound).
pub struct PipelineOrchestrator {
    direction: PipelineDirection,
    source_lang: String,
    target_lang: String,
    vad: EnergyVad,
    frames: FrameBuffer,
    preroll: PrerollBuffer,
    stt: Box<dyn SpeechToText>,
    translator: Box<dyn Translator>,
    tts: Box<dyn TextToSpeech>,
    utterance: Vec<f32>,
    max_utterance_samples: usize,
    min_utterance_samples: usize,
    was_active: bool,
    utterance_started: Option<Instant>,
    partial_transcripts: bool,
    partial_interval: Duration,
    last_partial_at: Option<Instant>,
    last_partial_text: String,
    echo_gate: EchoGate,
    controls: FeatureControls,
    output_gain: f32,
    soft_limiter: bool,
    /// When true, outbound mic audio is forwarded live to the virtual cable.
    mic_passthrough: bool,
}

impl PipelineOrchestrator {
    pub fn new(
        direction: PipelineDirection,
        config: &Config,
        echo_gate: EchoGate,
        controls: FeatureControls,
    ) -> Result<Self> {
        let (source_lang, target_lang) = match direction {
            PipelineDirection::Outbound => (
                config.languages.source.clone(),
                config.languages.target.clone(),
            ),
            PipelineDirection::Inbound => (
                config.languages.target.clone(),
                config.languages.source.clone(),
            ),
        };

        let vad = build_vad(&config.vad);
        let frame_len = vad.frame_len();
        let preroll_samples =
            ((PIPELINE_SAMPLE_RATE as u64 * u64::from(config.vad.preroll_ms)) / 1000) as usize;

        let min_utterance_samples = ((PIPELINE_SAMPLE_RATE as u64
            * u64::from(config.pipeline.min_utterance_ms))
            / 1000) as usize;
        let max_utterance_samples = ((PIPELINE_SAMPLE_RATE as u64
            * u64::from(config.pipeline.max_utterance_ms))
            / 1000) as usize;

        Ok(Self {
            direction,
            source_lang,
            target_lang,
            frames: FrameBuffer::new(frame_len),
            preroll: PrerollBuffer::new(preroll_samples.max(1)),
            vad,
            stt: build_stt(&config.providers)?,
            translator: build_translator(&config.providers)?,
            tts: build_tts(&config.providers)?,
            utterance: Vec::with_capacity(max_utterance_samples.min(16_000 * 4)),
            max_utterance_samples: max_utterance_samples.max(min_utterance_samples),
            min_utterance_samples: min_utterance_samples.max(1),
            was_active: false,
            utterance_started: None,
            partial_transcripts: config.pipeline.partial_transcripts,
            partial_interval: Duration::from_millis(u64::from(
                config.pipeline.partial_interval_ms.max(1),
            )),
            last_partial_at: None,
            last_partial_text: String::new(),
            echo_gate,
            controls,
            output_gain: config.audio.output_gain,
            soft_limiter: config.audio.soft_limiter,
            mic_passthrough: config.audio.mic_passthrough,
        })
    }

    fn capture_blocked(&self) -> bool {
        match self.direction {
            PipelineDirection::Outbound => self.echo_gate.block_outbound_capture(),
            PipelineDirection::Inbound => self.echo_gate.block_inbound_capture(),
        }
    }

    /// Process a captured audio chunk; may emit synthesized PCM when an utterance ends.
    pub async fn push_chunk(
        &mut self,
        chunk: CapturedChunk,
        events: &broadcast::Sender<PipelineEvent>,
    ) -> Result<Option<Vec<f32>>> {
        let mut finished_pcm = None;

        // Master off (or no consumer features): drain frames into preroll only.
        if !self.controls.processing_enabled() {
            for frame in self.frames.push(&chunk.samples) {
                self.preroll.push(&frame);
            }
            if self.was_active {
                self.utterance.clear();
                self.vad.reset();
                self.was_active = false;
                self.utterance_started = None;
                self.set_speaking(false);
            }
            return Ok(None);
        }

        let blocked = self.capture_blocked();

        // Live mic → virtual cable (used while TTS is dummy / mic_passthrough).
        // This is what makes Slack hear *your voice* through CABLE during routing tests.
        let mut passthrough_pcm = None;
        if self.mic_passthrough
            && self.direction == PipelineDirection::Outbound
            && self.controls.audio_translation()
            && !blocked
            && !chunk.samples.is_empty()
        {
            let mut samples = chunk.samples.clone();
            let rms = {
                let sum: f32 = samples.iter().map(|s| s * s).sum();
                (sum / samples.len() as f32).sqrt()
            };
            if rms > 0.004 {
                apply_gain_and_limit(&mut samples, self.output_gain * 1.8, self.soft_limiter);
                passthrough_pcm = Some(samples);
            }
        }

        for frame in self.frames.push(&chunk.samples) {
            if blocked {
                // Swallow speech while the opposite side's TTS is playing.
                if self.was_active && !self.utterance.is_empty() {
                    // Soft-cancel the open utterance to avoid partial echo text.
                    self.utterance.clear();
                    self.vad.reset();
                    self.was_active = false;
                    self.utterance_started = None;
                    self.set_speaking(false);
                } else {
                    self.preroll.push(&frame);
                }
                continue;
            }

            let decision = self.vad.process_frame(&frame);
            match decision {
                VadDecision::Speech => {
                    if !self.was_active {
                        let head = self.preroll.take();
                        self.utterance.extend_from_slice(&head);
                        self.utterance_started = Some(Instant::now());
                        self.set_speaking(true);
                        tracing::info!(
                            direction = self.direction.as_str(),
                            "1/4 speaking detected (listening…)"
                        );
                        let _ = events.send(PipelineEvent::Stage {
                            direction: self.direction,
                            stage: "1 speaking".into(),
                            detail: "listening…".into(),
                            elapsed_ms: 0,
                        });
                    }
                    self.utterance.extend_from_slice(&frame);
                    self.was_active = true;
                    self.maybe_emit_partial(events).await?;

                    if self.utterance.len() >= self.max_utterance_samples {
                        if let Some(pcm) = self.flush_utterance(events).await? {
                            finished_pcm = Some(pcm);
                        }
                    }
                }
                VadDecision::Silence => {
                    if self.was_active && !self.utterance.is_empty() {
                        let spoke_ms = self
                            .utterance_started
                            .map(|t| t.elapsed().as_millis())
                            .unwrap_or(0);
                        // Ignore twitchy VAD (spoke_ms≈0) and require a real pause after speech.
                        const MIN_SPEECH_MS: u128 = 550;
                        if spoke_ms < MIN_SPEECH_MS {
                            self.vad.bump_hangover();
                            self.utterance.extend_from_slice(&frame);
                            continue;
                        }
                        tracing::info!(
                            direction = self.direction.as_str(),
                            spoke_ms,
                            "1/4 speech ended → starting STT/MT/TTS"
                        );
                        let _ = events.send(PipelineEvent::Stage {
                            direction: self.direction,
                            stage: "1 speech ended".into(),
                            detail: format!("spoke {spoke_ms} ms, processing…"),
                            elapsed_ms: spoke_ms,
                        });
                        if let Some(pcm) = self.flush_utterance(events).await? {
                            finished_pcm = Some(pcm);
                        }
                        self.was_active = false;
                        self.set_speaking(false);
                    } else {
                        self.preroll.push(&frame);
                        self.was_active = false;
                        self.set_speaking(false);
                    }
                }
            }
        }

        // Prefer live voice on the cable; skip stacking the dummy beep on top.
        if let Some(live) = passthrough_pcm {
            return Ok(Some(live));
        }
        Ok(finished_pcm)
    }

    fn set_speaking(&self, speaking: bool) {
        match self.direction {
            PipelineDirection::Outbound => self.echo_gate.set_outbound_speaking(speaking),
            PipelineDirection::Inbound => self.echo_gate.set_inbound_speaking(speaking),
        }
    }

    async fn maybe_emit_partial(
        &mut self,
        events: &broadcast::Sender<PipelineEvent>,
    ) -> Result<()> {
        if !self.partial_transcripts || !self.controls.subtitles() {
            return Ok(());
        }
        if self.utterance.len() < self.min_utterance_samples {
            return Ok(());
        }
        let due = self
            .last_partial_at
            .map(|t| t.elapsed() >= self.partial_interval)
            .unwrap_or(true);
        if !due {
            return Ok(());
        }

        self.last_partial_at = Some(Instant::now());
        let transcript = self
            .stt
            .transcribe(&self.utterance, &self.source_lang)
            .await?;
        let text = transcript.text.trim().to_string();
        if text.is_empty() || text == self.last_partial_text {
            return Ok(());
        }
        self.last_partial_text = text.clone();
        let _ = events.send(PipelineEvent::PartialTranscript {
            direction: self.direction,
            text,
        });
        Ok(())
    }

    async fn flush_utterance(
        &mut self,
        events: &broadcast::Sender<PipelineEvent>,
    ) -> Result<Option<Vec<f32>>> {
        if self.utterance.len() < self.min_utterance_samples {
            self.utterance.clear();
            self.vad.reset();
            self.utterance_started = None;
            self.last_partial_text.clear();
            return Ok(None);
        }

        let pcm = std::mem::take(&mut self.utterance);
        self.vad.reset();
        self.was_active = false;
        self.preroll.clear();
        self.last_partial_at = None;
        self.last_partial_text.clear();
        self.set_speaking(false);

        let vad_ms = self
            .utterance_started
            .take()
            .map(|t| t.elapsed().as_millis())
            .unwrap_or(0);

        let total_start = Instant::now();

        let stt_start = Instant::now();
        let transcript = match self.stt.transcribe(&pcm, &self.source_lang).await {
            Ok(t) => t,
            Err(err) => {
                let message = format!("STT failed: {err:#}");
                tracing::error!(direction = self.direction.as_str(), %message);
                let _ = events.send(PipelineEvent::Error {
                    direction: self.direction,
                    message,
                });
                return Ok(None);
            }
        };
        let stt_ms = stt_start.elapsed().as_millis();

        let text = transcript.text.trim().to_string();
        if text.is_empty() {
            let message = format!(
                "STT empty ({} ms audio) — speak louder/longer, then pause",
                (pcm.len() as f32 / 16.0).round() as u32
            );
            tracing::warn!(direction = self.direction.as_str(), %message);
            let _ = events.send(PipelineEvent::Error {
                direction: self.direction,
                message,
            });
            return Ok(None);
        }

        tracing::info!(
            direction = self.direction.as_str(),
            stt_ms,
            transcript = %text,
            "2/4 STT heard"
        );
        let _ = events.send(PipelineEvent::Stage {
            direction: self.direction,
            stage: "2 STT".into(),
            detail: format!("\"{text}\" ({stt_ms} ms)"),
            elapsed_ms: stt_ms,
        });

        let want_notes = self.controls.notes();
        let want_notes_tr = want_notes && self.controls.notes_translation();
        let want_subs = self.controls.subtitles();
        let want_audio = self.controls.audio_translation();
        let need_translate = want_audio || want_notes_tr || want_subs;

        if want_notes || want_subs || want_audio {
            let _ = events.send(PipelineEvent::Transcript {
                direction: self.direction,
                text: text.clone(),
            });
        }

        let mut translate_ms = 0u128;
        let mut translated = String::new();
        if need_translate {
            let tr_start = Instant::now();
            translated = match self
                .translator
                .translate(&text, &self.source_lang, &self.target_lang)
                .await
            {
                Ok(t) => t.trim().to_string(),
                Err(err) => {
                    let message = format!("Translation failed: {err:#}");
                    tracing::error!(direction = self.direction.as_str(), %message);
                    let _ = events.send(PipelineEvent::Error {
                        direction: self.direction,
                        message,
                    });
                    String::new()
                }
            };
            translate_ms = tr_start.elapsed().as_millis();

            if translated.is_empty() {
                tracing::debug!(
                    direction = self.direction.as_str(),
                    "skipping empty translation"
                );
                if !want_audio && !want_subs && !want_notes_tr {
                    return Ok(None);
                }
            } else {
                tracing::info!(
                    direction = self.direction.as_str(),
                    translate_ms,
                    transcript = %text,
                    translation = %translated,
                    "3/4 translated"
                );
                let _ = events.send(PipelineEvent::Stage {
                    direction: self.direction,
                    stage: "3 translate".into(),
                    detail: format!("\"{text}\" → \"{translated}\" ({translate_ms} ms)"),
                    elapsed_ms: translate_ms,
                });
                if want_notes_tr || want_subs || want_audio {
                    let _ = events.send(PipelineEvent::Translation {
                        direction: self.direction,
                        text: translated.clone(),
                    });
                }
            }
        }

        let mut tts_ms = 0u128;
        let mut out_pcm = None;
        // Live passthrough already feeds the cable; skip dummy/TTS beep to avoid double audio.
        if want_audio && !translated.is_empty() && !self.mic_passthrough {
            let tts_start = Instant::now();
            let mut audio = match self.tts.synthesize(&translated, &self.target_lang).await {
                Ok(a) => a,
                Err(err) => {
                    let message = format!("TTS failed: {err:#}");
                    tracing::error!(direction = self.direction.as_str(), %message);
                    let _ = events.send(PipelineEvent::Error {
                        direction: self.direction,
                        message,
                    });
                    return Ok(None);
                }
            };
            tts_ms = tts_start.elapsed().as_millis();

            apply_gain_and_limit(&mut audio.samples, self.output_gain, self.soft_limiter);

            let tts_duration = Duration::from_secs_f64(
                audio.samples.len() as f64 / f64::from(PIPELINE_SAMPLE_RATE),
            );
            match self.direction {
                PipelineDirection::Outbound => self.echo_gate.notify_outbound_tts(tts_duration),
                PipelineDirection::Inbound => self.echo_gate.notify_inbound_tts(tts_duration),
            }
            out_pcm = Some(audio.samples);

            tracing::info!(
                direction = self.direction.as_str(),
                tts_ms,
                translation = %translated,
                "4/4 TTS sent to virtual mic (Slack)"
            );
            let _ = events.send(PipelineEvent::Stage {
                direction: self.direction,
                stage: "4 sent".into(),
                detail: format!("TTS \"{translated}\" → cable ({tts_ms} ms)"),
                elapsed_ms: tts_ms,
            });
        }

        let total_ms = total_start.elapsed().as_millis();

        tracing::info!(
            direction = self.direction.as_str(),
            vad_ms,
            stt_ms,
            translate_ms,
            tts_ms,
            total_ms,
            transcript = %text,
            translation = %translated,
            "done — speak={vad_ms}ms | stt={stt_ms}ms | mt={translate_ms}ms | tts={tts_ms}ms | after-pause={total_ms}ms"
        );

        let _ = events.send(PipelineEvent::Latency {
            direction: self.direction,
            vad_ms,
            stt_ms,
            translate_ms,
            tts_ms,
            total_ms,
        });

        Ok(out_pcm)
    }
}

/// Spawn a pipeline worker that reads capture chunks and writes TTS PCM.
pub fn spawn_pipeline_worker(
    direction: PipelineDirection,
    config: Config,
    mut chunk_rx: mpsc::Receiver<CapturedChunk>,
    pcm_tx: mpsc::Sender<Vec<f32>>,
    events: broadcast::Sender<PipelineEvent>,
    echo_gate: EchoGate,
    controls: FeatureControls,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut orch = match PipelineOrchestrator::new(direction, &config, echo_gate, controls) {
            Ok(o) => o,
            Err(err) => {
                tracing::error!(
                    error = %err,
                    direction = direction.as_str(),
                    "failed to build orchestrator"
                );
                return;
            }
        };

        while let Some(chunk) = chunk_rx.recv().await {
            match orch.push_chunk(chunk, &events).await {
                Ok(Some(pcm)) => {
                    if pcm_tx.send(pcm).await.is_err() {
                        break;
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    tracing::error!(
                        error = %err,
                        direction = direction.as_str(),
                        "pipeline utterance failed"
                    );
                }
            }
        }

        tracing::info!(direction = direction.as_str(), "pipeline worker stopped");
    })
}

/// Tee capture chunks to the speech pipeline and to the inbound ducking mixer.
pub fn spawn_inbound_pipeline_worker(
    config: Config,
    mut chunk_rx: mpsc::Receiver<CapturedChunk>,
    original_tx: mpsc::Sender<Vec<f32>>,
    tts_tx: mpsc::Sender<Vec<f32>>,
    events: broadcast::Sender<PipelineEvent>,
    echo_gate: EchoGate,
    controls: FeatureControls,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut orch = match PipelineOrchestrator::new(
            PipelineDirection::Inbound,
            &config,
            echo_gate,
            controls,
        ) {
            Ok(o) => o,
            Err(err) => {
                tracing::error!(error = %err, "failed to build inbound orchestrator");
                return;
            }
        };

        while let Some(chunk) = chunk_rx.recv().await {
            if original_tx.send(chunk.samples.clone()).await.is_err() {
                break;
            }

            match orch.push_chunk(chunk, &events).await {
                Ok(Some(pcm)) => {
                    if tts_tx.send(pcm).await.is_err() {
                        break;
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    tracing::error!(error = %err, "inbound pipeline utterance failed");
                }
            }
        }

        tracing::info!("inbound pipeline worker stopped");
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::controls::FeatureControls;

    #[tokio::test]
    async fn silent_chunks_produce_no_tts() {
        let config = Config::default();
        let controls = FeatureControls::from_defaults();
        controls.set_master(true);
        let mut orch = PipelineOrchestrator::new(
            PipelineDirection::Outbound,
            &config,
            EchoGate::disabled(),
            controls,
        )
        .expect("orch");
        let (tx, _rx) = broadcast::channel(8);
        let silence = CapturedChunk {
            samples: vec![0.0; 1_600],
            sample_rate: PIPELINE_SAMPLE_RATE,
            sequence: 1,
        };
        let out = orch.push_chunk(silence, &tx).await.expect("push");
        assert!(out.is_none());
    }
}
