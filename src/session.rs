//! Bidirectional bridge session: wires audio devices to isolated pipelines.

use crate::audio::bridge::CAPTURE_QUEUE_LEN;
use crate::audio::live_playback::{start_live_playback, PlaybackControl, SpeechPacket};
use crate::audio::mixer::spawn_ducking_mixer;
use crate::audio::{AudioBridge, CapturedChunk};
use crate::config::Config;
use crate::controls::FeatureControls;
use crate::notes::{spawn_notes_worker, NotesJournal};
use crate::pipeline::echo_gate::EchoGate;
use crate::pipeline::subtitles::spawn_subtitle_logger;
use crate::pipeline::{
    spawn_inbound_pipeline_worker, spawn_pipeline_worker, PipelineDirection, PipelineEvent,
};
use crate::trace_log;
use anyhow::{Context, Result};
use cpal::Stream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinHandle;

/// Which pipelines a session should start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMode {
    Bidirectional,
    OutboundOnly,
    InboundOnly,
}

impl SessionMode {
    pub fn outbound(self) -> bool {
        matches!(self, Self::Bidirectional | Self::OutboundOnly)
    }

    pub fn inbound(self) -> bool {
        matches!(self, Self::Bidirectional | Self::InboundOnly)
    }
}

// Stop already-started device feeders if a later initialization step fails.
struct StartupGuard(Option<Arc<AtomicBool>>);
impl Drop for StartupGuard {
    fn drop(&mut self) {
        if let Some(running) = self.0.take() {
            running.store(false, Ordering::Release);
        }
    }
}

/// Running bridge: holds streams/workers until dropped or stopped.
pub struct BridgeSession {
    running: Arc<AtomicBool>,
    _streams: Vec<Stream>,
    workers: Vec<JoinHandle<()>>,
    events_tx: Option<broadcast::Sender<PipelineEvent>>,
    controls: FeatureControls,
    notes: Arc<Mutex<NotesJournal>>,
}

impl BridgeSession {
    pub fn controls(&self) -> &FeatureControls {
        &self.controls
    }

    pub fn notes(&self) -> Arc<Mutex<NotesJournal>> {
        Arc::clone(&self.notes)
    }

    /// Subscribe to live transcript / translation / latency events.
    pub fn subscribe(&self) -> broadcast::Receiver<PipelineEvent> {
        self.events_tx.as_ref().expect("events channel").subscribe()
    }

    /// Start outbound and/or inbound pipelines according to `mode`.
    pub fn start(config: Config, mode: SessionMode, controls: FeatureControls) -> Result<Self> {
        config.validate_local_runtime()?;
        let running = Arc::new(AtomicBool::new(true));
        let mut startup = StartupGuard(Some(running.clone()));
        let (events_tx, _) = broadcast::channel::<PipelineEvent>(128);
        let notes = Arc::new(Mutex::new(NotesJournal::default()));

        let echo_gate = EchoGate::new(
            config.echo_gate.enabled,
            u64::from(config.echo_gate.hold_ms),
        );

        let mut streams = Vec::new();
        let mut workers = Vec::new();

        let trace_path = config
            .trace_log
            .clone()
            .unwrap_or_else(|| "voxbridge-trace.jsonl".into());
        match trace_log::init_trace(&trace_path) {
            Ok(path) => tracing::info!(path = %path.display(), "utterance trace enabled"),
            Err(err) => {
                tracing::warn!(error = %err, path = %trace_path, "failed to open trace log")
            }
        }

        let jsonl = config.subtitle_log.as_ref().map(PathBuf::from);
        let srt = config.subtitle_srt.as_ref().map(PathBuf::from);
        if jsonl.is_some() || srt.is_some() {
            workers.push(spawn_subtitle_logger(
                jsonl,
                srt,
                controls.clone(),
                events_tx.subscribe(),
            ));
        }

        if let Some(path) = config.notes_path.as_ref() {
            workers.push(spawn_notes_worker(
                PathBuf::from(path),
                controls.clone(),
                events_tx.subscribe(),
                Arc::clone(&notes),
            ));
        }

        let live = config.pipeline.streaming_live_playback && config.providers.stt == "soniox";
        let outbound_playback = PlaybackControl::new(controls.clone());
        let inbound_playback = PlaybackControl::new(controls.clone());

        if mode.outbound() {
            let (chunk_tx, chunk_rx) = mpsc::channel::<CapturedChunk>(CAPTURE_QUEUE_LEN);

            let cap = AudioBridge::start_capture(
                config.audio.input_device.as_deref(),
                config.audio.ring_capacity,
                chunk_tx,
                Arc::clone(&running),
            )
            .context("failed to start outbound capture (physical mic)")?;
            streams.push(cap);

            if live {
                let (tx, rx) = mpsc::channel::<SpeechPacket>(8);
                let play = start_live_playback(
                    config.audio.virtual_mic_output.as_deref(),
                    None,
                    rx,
                    Arc::clone(&running),
                    outbound_playback.clone(),
                    config.ducking.clone(),
                )
                .context("failed to start live outbound playback")?;
                streams.push(play);
                workers.push(crate::pipeline::streaming::spawn_live_streaming_worker(
                    PipelineDirection::Outbound,
                    config.clone(),
                    chunk_rx,
                    None,
                    tx,
                    outbound_playback.clone(),
                    mode.inbound().then(|| inbound_playback.clone()),
                    events_tx.clone(),
                    echo_gate.clone(),
                    controls.clone(),
                ));
            } else {
                let (pcm_tx, pcm_rx) = mpsc::channel::<Vec<f32>>(8);
                let play = AudioBridge::playback(
                    config.audio.virtual_mic_output.as_deref(),
                    config.audio.ring_capacity,
                    pcm_rx,
                    Arc::clone(&running),
                    config.audio.mic_passthrough,
                )
                .context("failed to start outbound playback (virtual mic)")?;
                streams.push(play);

                workers.push(spawn_pipeline_worker(
                    PipelineDirection::Outbound,
                    config.clone(),
                    chunk_rx,
                    pcm_tx,
                    events_tx.clone(),
                    echo_gate.clone(),
                    controls.clone(),
                ));
            }
            tracing::info!("outbound pipeline started (physical mic → virtual mic)");
        }

        if mode.inbound() {
            let (chunk_tx, chunk_rx) = mpsc::channel::<CapturedChunk>(CAPTURE_QUEUE_LEN);
            let (original_tx, original_rx) = mpsc::channel::<Vec<f32>>(CAPTURE_QUEUE_LEN);

            let cap = AudioBridge::start_capture(
                config.audio.virtual_cable_input.as_deref(),
                config.audio.ring_capacity,
                chunk_tx,
                Arc::clone(&running),
            )
            .context("failed to start inbound capture (virtual cable)")?;
            streams.push(cap);

            if live {
                let (tx, rx) = mpsc::channel::<SpeechPacket>(8);
                let play = start_live_playback(
                    config.audio.output_device.as_deref(),
                    Some(original_rx),
                    rx,
                    Arc::clone(&running),
                    inbound_playback.clone(),
                    config.ducking.clone(),
                )
                .context("failed to start live inbound playback")?;
                streams.push(play);
                workers.push(crate::pipeline::streaming::spawn_live_streaming_worker(
                    PipelineDirection::Inbound,
                    config.clone(),
                    chunk_rx,
                    Some(original_tx),
                    tx,
                    inbound_playback.clone(),
                    mode.outbound().then(|| outbound_playback.clone()),
                    events_tx.clone(),
                    echo_gate.clone(),
                    controls.clone(),
                ));
            } else {
                let (tts_tx, tts_rx) = mpsc::channel::<Vec<f32>>(8);
                let (mixed_tx, mixed_rx) = mpsc::channel::<Vec<f32>>(16);
                let play = AudioBridge::playback(
                    config.audio.output_device.as_deref(),
                    config.audio.ring_capacity,
                    mixed_rx,
                    Arc::clone(&running),
                    true,
                )
                .context("failed to start inbound playback (headphones)")?;
                streams.push(play);

                workers.push(spawn_ducking_mixer(
                    config.ducking.clone(),
                    original_rx,
                    tts_rx,
                    mixed_tx,
                ));

                workers.push(spawn_inbound_pipeline_worker(
                    config.clone(),
                    chunk_rx,
                    original_tx,
                    tts_tx,
                    events_tx.clone(),
                    echo_gate.clone(),
                    controls.clone(),
                ));
            }
            tracing::info!("inbound pipeline started (virtual cable → ducking mixer → headphones)");
        }

        // Engine starts armed; GUI/CLI may flip master on immediately.
        startup.0.take();
        Ok(Self {
            running,
            _streams: streams,
            workers,
            events_tx: Some(events_tx),
            controls,
            notes,
        })
    }

    /// Stop audio on the calling thread (cpal `Stream` is `!Send` on Windows),
    /// then return a handle that can wait for Tokio workers on a background thread.
    pub fn prepare_shutdown(mut self) -> ShutdownPending {
        self.controls.set_master(false);
        self.running.store(false, Ordering::SeqCst);
        self.events_tx.take();
        // Must drop streams on the thread that created them.
        self._streams.clear();
        trace_log::close_trace();
        ShutdownPending {
            workers: std::mem::take(&mut self.workers),
        }
    }

    /// Full shutdown for CLI paths (same thread / async context).
    pub async fn shutdown(self) {
        self.prepare_shutdown().wait().await;
    }
}

/// Tokio worker cleanup that is `Send` (no cpal streams).
pub struct ShutdownPending {
    workers: Vec<JoinHandle<()>>,
}

impl ShutdownPending {
    pub async fn wait(mut self) {
        for w in self.workers.drain(..) {
            let abort = w.abort_handle();
            tokio::select! {
                _ = w => {}
                _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {
                    tracing::warn!("pipeline worker did not exit in time; aborting");
                    abort.abort();
                }
            }
        }
    }
}
