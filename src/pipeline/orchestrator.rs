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
use crate::trace_log;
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
    partial_interval_samples: u64,
    samples_since_partial: u64,
    last_partial_text: String,
    echo_gate: EchoGate,
    controls: FeatureControls,
    output_gain: f32,
    soft_limiter: bool,
    /// When true, outbound mic audio is forwarded live to the virtual cable.
    mic_passthrough: bool,
    /// Correlates speech → STT → MT → TTS rows in `voxbridge-trace.jsonl`.
    current_utt_id: Option<u64>,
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
            partial_interval_samples: u64::from(config.pipeline.partial_interval_ms.max(1))
                * u64::from(PIPELINE_SAMPLE_RATE)
                / 1000,
            samples_since_partial: 0,
            last_partial_text: String::new(),
            echo_gate,
            controls,
            output_gain: config.audio.output_gain,
            soft_limiter: config.audio.soft_limiter,
            mic_passthrough: config.audio.mic_passthrough,
            current_utt_id: None,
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
        let mut finished_pcm: Option<Vec<f32>> = None;

        // Muted or echo-gated samples must never leak into the next turn
        // through either the partial frame or the preroll.
        if !self.controls.processing_enabled() || self.capture_blocked() {
            self.frames.clear();
            self.preroll.clear();
            self.utterance.clear();
            self.current_utt_id = None;
            self.vad.reset();
            if self.was_active {
                self.set_speaking(false);
            }
            self.was_active = false;
            self.utterance_started = None;
            return Ok(None);
        }

        // Live mic → virtual cable (used while TTS is dummy / mic_passthrough).
        // This is what makes Slack hear *your voice* through CABLE during routing tests.
        let mut passthrough_pcm = None;
        if self.mic_passthrough
            && self.direction == PipelineDirection::Outbound
            && self.controls.audio_translation()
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
            let decision = self.vad.process_frame(&frame);
            match decision {
                VadDecision::Speech => {
                    if !self.was_active {
                        self.samples_since_partial = 0;
                        self.last_partial_text.clear();
                        let head = self.preroll.take();
                        self.utterance.extend_from_slice(&head);
                        self.utterance_started = Some(Instant::now());
                        self.set_speaking(true);
                        let utt_id = trace_log::next_utt_id();
                        self.current_utt_id = Some(utt_id);
                        let rms = frame_rms(&frame);
                        trace_log::stage_speech_start(utt_id, self.direction.as_str(), rms);
                        tracing::info!(
                            direction = self.direction.as_str(),
                            utt_id,
                            "1/4 SPEAKING (listening…)"
                        );
                        eprintln!(">>> [1] HABLANDO… (utt={utt_id})");
                        let _ = events.send(PipelineEvent::Stage {
                            direction: self.direction,
                            stage: "1 HABLANDO".into(),
                            detail: "te estoy escuchando…".into(),
                            elapsed_ms: 0,
                        });
                    }
                    self.utterance.extend_from_slice(&frame);
                    self.was_active = true;
                    self.samples_since_partial += frame.len() as u64;

                    if self.utterance.len() >= self.max_utterance_samples {
                        if let Some(pcm) = self.flush_utterance(events).await? {
                            append_audio(&mut finished_pcm, pcm);
                        }
                    } else if let Err(err) = self.maybe_emit_partial(events).await {
                        // A failed preview must not drop the remaining frames of this chunk.
                        tracing::warn!(error = %err, "partial STT failed");
                    }
                }
                VadDecision::Silence => {
                    if self.was_active && !self.utterance.is_empty() {
                        let spoke_ms = self
                            .utterance_started
                            .map(|t| t.elapsed().as_millis())
                            .unwrap_or(0);
                        // The VAD has already waited for hangover_ms. Wall time can
                        // include slow inference or approach zero for queued audio.
                        // Pad a short reply only up to the configured audio minimum.
                        if self.utterance.len() < self.min_utterance_samples {
                            self.utterance.extend_from_slice(&frame);
                            if self.utterance.len() < self.min_utterance_samples {
                                continue;
                            }
                        }
                        let audio_ms = ((self.utterance.len() as f32 / 16.0).round() as u32).max(1);
                        let rms = frame_rms(&self.utterance);
                        if let Some(utt_id) = self.current_utt_id {
                            trace_log::stage_speech_end(
                                utt_id,
                                self.direction.as_str(),
                                spoke_ms,
                                audio_ms,
                                rms,
                            );
                        }
                        tracing::info!(
                            direction = self.direction.as_str(),
                            spoke_ms,
                            "1/4 speech ended → STT"
                        );
                        eprintln!(">>> [1] PAUSA → transcribiendo… (spoke {spoke_ms} ms)");
                        let _ = events.send(PipelineEvent::Stage {
                            direction: self.direction,
                            stage: "1 PAUSA".into(),
                            detail: format!("hablaste {spoke_ms} ms → transcribiendo…"),
                            elapsed_ms: spoke_ms,
                        });
                        if let Some(pcm) = self.flush_utterance(events).await? {
                            append_audio(&mut finished_pcm, pcm);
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
        // Wait for new audio even if the previous request took longer than
        // the interval. Preroll does not count towards the first preview.
        if self.samples_since_partial < self.partial_interval_samples {
            return Ok(());
        }
        self.samples_since_partial = 0;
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
        let utt_id = self
            .current_utt_id
            .take()
            .unwrap_or_else(trace_log::next_utt_id);
        let dir = self.direction.as_str();

        if self.utterance.len() < self.min_utterance_samples {
            self.utterance.clear();
            self.vad.reset();
            self.utterance_started = None;
            self.last_partial_text.clear();
            return Ok(None);
        }

        self.vad.reset();
        self.was_active = false;
        self.preroll.clear();
        self.samples_since_partial = 0;
        self.last_partial_text.clear();
        self.set_speaking(false);

        let vad_ms = self
            .utterance_started
            .take()
            .map(|t| t.elapsed().as_millis())
            .unwrap_or(0);
        let audio_ms = ((self.utterance.len() as f32 / 16.0).round() as u32).max(1);

        let total_start = Instant::now();

        let stt_start = Instant::now();
        let result = self
            .stt
            .transcribe(&self.utterance, &self.source_lang)
            .await;
        self.utterance.clear(); // Keep the allocation for the next turn, even on error.
        let transcript = match result {
            Ok(t) => t,
            Err(err) => {
                let message = format!("STT failed: {err:#}");
                tracing::error!(direction = dir, %message);
                trace_log::stage_error(utt_id, dir, &message);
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
                "STT empty ({audio_ms} ms audio) — ignored (silence/noise or filtered hallucination)"
            );
            tracing::warn!(direction = dir, %message);
            trace_log::stage_error(utt_id, dir, &message);
            let _ = events.send(PipelineEvent::Error {
                direction: self.direction,
                message,
            });
            return Ok(None);
        }
        if looks_like_stt_hallucination(&text) {
            let message = format!("STT hallucination filtered: \"{text}\"");
            tracing::warn!(direction = dir, utt_id, %message);
            trace_log::stage_error(utt_id, dir, &message);
            let _ = events.send(PipelineEvent::Error {
                direction: self.direction,
                message,
            });
            return Ok(None);
        }

        trace_log::stage_stt(utt_id, dir, stt_ms, &text, audio_ms);
        tracing::info!(
            direction = dir,
            utt_id,
            stt_ms,
            transcript = %text,
            "2/4 STT heard"
        );
        eprintln!(">>> [2] STT ({stt_ms} ms): {text}");
        let _ = events.send(PipelineEvent::Stage {
            direction: self.direction,
            stage: "2 STT (español)".into(),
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
                    tracing::error!(direction = dir, %message);
                    trace_log::stage_error(utt_id, dir, &message);
                    let _ = events.send(PipelineEvent::Error {
                        direction: self.direction,
                        message,
                    });
                    String::new()
                }
            };
            translate_ms = tr_start.elapsed().as_millis();

            if translated.is_empty() {
                tracing::debug!(direction = dir, "skipping empty translation");
                if !want_audio && !want_subs && !want_notes_tr {
                    return Ok(None);
                }
            } else {
                trace_log::stage_translate(utt_id, dir, translate_ms, &text, &translated);
                tracing::info!(
                    direction = dir,
                    utt_id,
                    translate_ms,
                    transcript = %text,
                    translation = %translated,
                    "3/4 translated"
                );
                eprintln!(">>> [3] EN ({translate_ms} ms): {translated}");
                let _ = events.send(PipelineEvent::Stage {
                    direction: self.direction,
                    stage: "3 EN (traducción)".into(),
                    detail: format!("\"{translated}\" ({translate_ms} ms)"),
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
                    tracing::error!(direction = dir, %message);
                    trace_log::stage_error(utt_id, dir, &message);
                    let _ = events.send(PipelineEvent::Error {
                        direction: self.direction,
                        message,
                    });
                    return Ok(None);
                }
            };
            tts_ms = tts_start.elapsed().as_millis();

            apply_gain_and_limit(&mut audio.samples, self.output_gain, self.soft_limiter);
            let pcm_len = audio.samples.len();

            let tts_duration =
                Duration::from_secs_f64(pcm_len as f64 / f64::from(PIPELINE_SAMPLE_RATE));
            match self.direction {
                PipelineDirection::Outbound => self.echo_gate.notify_outbound_tts(tts_duration),
                PipelineDirection::Inbound => self.echo_gate.notify_inbound_tts(tts_duration),
            }
            out_pcm = Some(audio.samples);

            trace_log::stage_tts_sent(utt_id, dir, tts_ms, &translated, pcm_len);
            tracing::info!(
                direction = dir,
                utt_id,
                tts_ms,
                translation = %translated,
                "4/4 TTS audio ready for playback"
            );
            eprintln!(">>> [4] AUDIO LISTO ({tts_ms} ms): {translated}");
            let _ = events.send(PipelineEvent::Stage {
                direction: self.direction,
                stage: "4 AUDIO LISTO".into(),
                detail: format!("\"{translated}\" ({tts_ms} ms)"),
                elapsed_ms: tts_ms,
            });
        }

        let total_ms = total_start.elapsed().as_millis();
        trace_log::stage_done(
            utt_id,
            dir,
            vad_ms,
            stt_ms,
            translate_ms,
            tts_ms,
            total_ms,
            &text,
            &translated,
        );

        tracing::info!(
            direction = dir,
            utt_id,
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

// A single capture backlog may contain several complete turns.
fn append_audio(output: &mut Option<Vec<f32>>, next: Vec<f32>) {
    match output {
        Some(samples) => samples.extend(next),
        None => *output = Some(next),
    }
}

fn frame_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f32 = samples.iter().map(|s| s * s).sum();
    (sum / samples.len() as f32).sqrt()
}

/// Drop classic Whisper noise hallucinations and stutter loops
/// (e.g. "fantasía," repeated 50× for 1s of audio → "fantasy" on Slack).
/// Never drop real short greetings like "hola"/"gracias".
fn looks_like_stt_hallucination(text: &str) -> bool {
    let n = text
        .trim()
        .trim_matches(|c: char| matches!(c, '¡' | '!' | '¿' | '?' | '.' | ',' | '"' | '\''))
        .to_lowercase();
    let n = n
        .replace('á', "a")
        .replace('é', "e")
        .replace('í', "i")
        .replace('ó', "o")
        .replace('ú', "u");
    if matches!(
        n.as_str(),
        "thanks for watching"
            | "subtitles by"
            | "subtitulos"
            | "subtitulos por la comunidad"
            | "amen"
            | "mm"
            | "mmm"
            | "uh"
            | "um"
            | "graco"
            | "un otro"
    ) || n.is_empty()
        || (n.chars().count() == 1 && !n.chars().all(|c| c.is_numeric()))
    {
        return true;
    }
    is_repetition_loop(&n) || is_repetition_loop(text)
}

fn is_repetition_loop(text: &str) -> bool {
    let tokens: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| {
            t.to_lowercase()
                .replace('á', "a")
                .replace('é', "e")
                .replace('í', "i")
                .replace('ó', "o")
                .replace('ú', "u")
        })
        .collect();
    if tokens.len() < 4 {
        return false;
    }
    let mut run = 1usize;
    let mut max_run = 1usize;
    for i in 1..tokens.len() {
        if tokens[i] == tokens[i - 1] {
            run += 1;
            max_run = max_run.max(run);
        } else {
            run = 1;
        }
    }
    if max_run >= 4 {
        return true;
    }
    let mut counts = std::collections::HashMap::<&str, usize>::new();
    for t in &tokens {
        *counts.entry(t.as_str()).or_default() += 1;
    }
    if let Some((_, &cnt)) = counts.iter().max_by_key(|(_, c)| *c) {
        if cnt >= 4 && (cnt as f32) / (tokens.len() as f32) >= 0.45 {
            return true;
        }
    }
    false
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
    if config.providers.stt == "soniox" {
        return super::streaming::spawn_streaming_worker(direction, config, chunk_rx, None, pcm_tx, events, echo_gate, controls);
    }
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
    if config.providers.stt == "soniox" {
        return super::streaming::spawn_streaming_worker(PipelineDirection::Inbound, config, chunk_rx, Some(original_tx), tts_tx, events, echo_gate, controls);
    }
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

    #[test]
    fn filters_whisper_stutter_loops() {
        let looped = "fantasía, ".repeat(40);
        assert!(looks_like_stt_hallucination(&looped));
        assert!(looks_like_stt_hallucination("ay ay ay ay ay ay ay"));
        assert!(!looks_like_stt_hallucination("falta velocidad"));
        assert!(!looks_like_stt_hallucination("hola"));
        assert!(!looks_like_stt_hallucination("No puse nada."));
        assert!(!looks_like_stt_hallucination("5"));
        assert!(looks_like_stt_hallucination("!"));
    }

    #[tokio::test]
    async fn queued_audio_closes_on_a_real_pause_without_waiting_for_the_clock() {
        let mut config = Config::default();
        config.vad.frame_ms = 20;
        config.vad.hangover_ms = 100;
        config.pipeline.min_utterance_ms = 200;
        config.pipeline.partial_interval_ms = 400;
        config.pipeline.partial_transcripts = true;
        let controls = FeatureControls::from_defaults();
        controls.set_master(true);
        controls.set_audio_translation(false);
        let mut orch = PipelineOrchestrator::new(
            PipelineDirection::Outbound,
            &config,
            EchoGate::disabled(),
            controls,
        )
        .expect("orch");
        let (tx, mut rx) = broadcast::channel(64);
        // Two short turns in a single backlog. The second includes preroll.
        let mut samples = Vec::new();
        for _ in 0..2 {
            samples.extend(vec![0.2; 3200]);
            samples.extend(vec![0.0; 4800]);
        }
        let chunk = CapturedChunk {
            samples,
            sample_rate: PIPELINE_SAMPLE_RATE,
            sequence: 1,
        };
        orch.push_chunk(chunk, &tx).await.expect("queued turns");
        let mut finals = 0;
        while let Ok(event) = rx.try_recv() {
            match event {
                PipelineEvent::Transcript { .. } => finals += 1,
                PipelineEvent::PartialTranscript { .. } => panic!("early preview"),
                _ => {}
            }
        }
        assert_eq!(finals, 2);
        assert!(!orch.was_active);
    }

    #[tokio::test]
    async fn forced_final_does_not_repeat_a_preview_at_the_same_boundary() {
        let mut config = Config::default();
        config.vad.frame_ms = 20;
        config.pipeline.min_utterance_ms = 100;
        config.pipeline.max_utterance_ms = 800;
        config.pipeline.partial_interval_ms = 400;
        config.pipeline.partial_transcripts = true;
        let controls = FeatureControls::from_defaults();
        controls.set_master(true);
        controls.set_audio_translation(false);
        let mut orch = PipelineOrchestrator::new(
            PipelineDirection::Outbound,
            &config,
            EchoGate::disabled(),
            controls,
        )
        .expect("orch");
        let (tx, mut rx) = broadcast::channel(64);
        let chunk = CapturedChunk {
            samples: vec![0.2; 12_800],
            sample_rate: PIPELINE_SAMPLE_RATE,
            sequence: 1,
        };
        orch.push_chunk(chunk, &tx).await.expect("forced final");
        let mut transcripts = Vec::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                PipelineEvent::PartialTranscript { text, .. }
                | PipelineEvent::Transcript { text, .. } => transcripts.push(text),
                _ => {}
            }
        }
        assert_eq!(transcripts.len(), 2);
        assert!(transcripts[0].contains("400ms"));
        assert!(transcripts[1].contains("800ms"));
    }

    #[tokio::test]
    async fn local_cpu_finishes_once_after_the_configured_pause() {
        use crate::audio::bridge::CAPTURE_CHUNK_MS;
        let mut config = Config::parse_toml(include_str!("../../configs/local-cpu.toml")).unwrap();
        config.providers = Config::default().providers;
        let controls = FeatureControls::from_defaults();
        controls.set_master(true);
        controls.set_audio_translation(true);
        let mut orch = PipelineOrchestrator::new(
            PipelineDirection::Outbound,
            &config,
            EchoGate::disabled(),
            controls,
        )
        .unwrap();
        let (tx, mut rx) = broadcast::channel(64);
        let mut ready = Vec::new();
        // Two seconds of speech followed by 500 ms of silence, no wall-clock sleeps.
        for ms in (0..2500).step_by(CAPTURE_CHUNK_MS) {
            let chunk = CapturedChunk {
                samples: vec![if ms < 2000 { 0.2 } else { 0.0 }; CAPTURE_CHUNK_MS * 16],
                sample_rate: PIPELINE_SAMPLE_RATE,
                sequence: (ms / CAPTURE_CHUNK_MS) as u64,
            };
            if orch.push_chunk(chunk, &tx).await.unwrap().is_some() {
                ready.push(ms + CAPTURE_CHUNK_MS - 2000);
            }
        }
        // One 20 ms decision frame after the 300 ms hangover.
        assert_eq!(ready, [320]);
        let mut finals = 0;
        while let Ok(event) = rx.try_recv() {
            match event {
                PipelineEvent::PartialTranscript { .. } => panic!("unexpected extra STT"),
                PipelineEvent::Latency { .. } => finals += 1,
                PipelineEvent::Error { message, .. } => panic!("{message}"),
                _ => {}
            }
        }
        assert_eq!(finals, 1);
    }

    #[tokio::test]
    async fn muted_audio_never_reaches_the_next_turn() {
        let config = Config::default();
        let controls = FeatureControls::from_defaults();
        controls.set_master(true);
        let mut orch = PipelineOrchestrator::new(
            PipelineDirection::Outbound,
            &config,
            EchoGate::disabled(),
            controls.clone(),
        )
        .unwrap();
        let (tx, _rx) = broadcast::channel(8);
        for (sequence, active) in [(1, true), (2, false)] {
            controls.set_master(active);
            let chunk = CapturedChunk {
                samples: vec![0.2; 1601],
                sample_rate: PIPELINE_SAMPLE_RATE,
                sequence,
            };
            orch.push_chunk(chunk, &tx).await.unwrap();
        }
        assert_eq!(orch.frames.pending(), 0);
        assert!(orch.utterance.is_empty() && orch.preroll.is_empty());
        assert!(!orch.was_active);
    }

    #[tokio::test]
    async fn backlogged_turns_keep_all_synthesized_audio_in_order() {
        let mut config = Config::default();
        config.vad.hangover_ms = 100;
        config.pipeline.min_utterance_ms = 100;
        config.pipeline.partial_transcripts = false;
        let mut turns = vec![0.2; 6400];
        turns.extend(vec![0.0; 6400]);
        let (tx, _rx) = broadcast::channel(64);
        let mut results = Vec::new();
        for chunk_size in [320, turns.len() * 2] {
            let controls = FeatureControls::from_defaults();
            controls.set_master(true);
            let mut orch = PipelineOrchestrator::new(
                PipelineDirection::Outbound,
                &config,
                EchoGate::disabled(),
                controls,
            )
            .unwrap();
            let mut output = vec![];
            for (i, samples) in turns.repeat(2).chunks(chunk_size).enumerate() {
                let chunk = CapturedChunk {
                    samples: samples.to_vec(),
                    sample_rate: PIPELINE_SAMPLE_RATE,
                    sequence: i as u64,
                };
                if let Some(pcm) = orch.push_chunk(chunk, &tx).await.unwrap() {
                    output.extend(pcm);
                }
            }
            assert!(!output.is_empty());
            results.push(output);
        }
        assert_eq!(results[0].len(), results[1].len());
        assert!(results[0] == results[1]);
    }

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
