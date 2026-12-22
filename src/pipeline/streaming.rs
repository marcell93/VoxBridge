//! Full-duplex loopback protocol for the opt-in streaming STT/MT gateway.
//! The capture, event reader and serial TTS futures run concurrently. Dropping
//! the connection cancels every future and discards pending speech text.
use super::{
    echo_gate::EchoGate,
    orchestrator::{PipelineDirection, PipelineEvent},
    tts::build_tts,
};
use crate::{
    audio::{
        dsp::apply_gain_and_limit,
        live_playback::{PlaybackControl, SpeechPacket, Ticket},
        CapturedChunk,
    },
    config::{Config, PIPELINE_SAMPLE_RATE},
    controls::FeatureControls,
};
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::{
    collections::VecDeque,
    net::SocketAddr,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::TcpStream,
    sync::{broadcast, mpsc},
};

const DEFAULT_GATEWAY_PORT: u16 = 8085;
const MAX_CAPTURE_BACKLOG: usize = 25; // 500 ms
const MAX_FRAME: usize = 3200; // 200 ms
const SPEECH_QUEUE: usize = 4;

#[derive(Deserialize)]
struct Event {
    kind: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    turn_id: Option<u64>,
    #[serde(default)]
    turn_tracking: bool,
}

#[derive(Default)]
struct TurnRegistry {
    recent: VecDeque<(u64, Option<Ticket>, Option<Instant>)>,
}
impl TurnRegistry {
    fn start(&mut self, id: u64, ticket: Option<Ticket>) {
        if self.recent.iter().any(|entry| entry.0 == id) {
            return;
        }
        if self.recent.len() >= 64 {
            self.recent.pop_front();
        }
        self.recent.push_back((id, ticket, None));
    }
    fn seal(&mut self, id: u64) {
        if let Some(entry) = self.recent.iter_mut().find(|entry| entry.0 == id) {
            entry.2.get_or_insert_with(Instant::now);
        }
    }
    fn get(&self, id: u64) -> Option<(Option<Ticket>, Option<Instant>)> {
        self.recent
            .iter()
            .find(|entry| entry.0 == id)
            .map(|entry| (entry.1, entry.2))
    }
}
struct SpeechJob {
    text: String,
    received_at: Instant,
    ticket: Option<Ticket>,
    sealed_at: Option<Instant>,
}

fn gateway_port(specific: Option<&str>, shared: Option<&str>) -> u16 {
    [specific, shared]
        .into_iter()
        .flatten()
        .find_map(|value| value.parse::<u16>().ok().filter(|port| *port != 0))
        .unwrap_or(DEFAULT_GATEWAY_PORT)
}

fn gateway_addr(direction: PipelineDirection) -> std::net::SocketAddr {
    let specific = std::env::var(match direction {
        PipelineDirection::Outbound => "VOXBRIDGE_STREAMING_GATEWAY_PORT_OUTBOUND",
        PipelineDirection::Inbound => "VOXBRIDGE_STREAMING_GATEWAY_PORT_INBOUND",
    })
    .ok();
    let shared = std::env::var("VOXBRIDGE_STREAMING_GATEWAY_PORT").ok();
    let port = gateway_port(specific.as_deref(), shared.as_deref());
    std::net::SocketAddr::from(([127, 0, 0, 1], port))
}

fn expired_speech(limit_ms: u32, predicted_ms: u128) -> bool {
    limit_ms != 0 && predicted_ms > u128::from(limit_ms)
}

fn report_error(
    events: &broadcast::Sender<PipelineEvent>,
    direction: PipelineDirection,
    err: &anyhow::Error,
) {
    tracing::warn!(direction = direction.as_str(), error = %err, "streaming pipeline stopped");
    let _ = events.send(PipelineEvent::Error {
        direction,
        message: format!("Streaming: {err}. Toggle the engine off/on to reconnect."),
    });
}

fn forward_original(original: Option<&mpsc::Sender<Vec<f32>>>, chunk: &CapturedChunk) {
    if let Some(tx) = original {
        let _ = tx.try_send(chunk.samples.clone());
    }
}

fn encode(chunk: &CapturedChunk, blocked: bool) -> Result<Vec<u8>> {
    if chunk.sample_rate != PIPELINE_SAMPLE_RATE
        || chunk.samples.is_empty()
        || chunk.samples.len() > MAX_FRAME
    {
        bail!("invalid streaming PCM format");
    }
    let mut frame = Vec::with_capacity(4 + chunk.samples.len() * 2);
    frame.extend_from_slice(&((chunk.samples.len() * 2) as u32).to_le_bytes());
    for &sample in &chunk.samples {
        let s = if blocked || !sample.is_finite() {
            0
        } else {
            (sample.clamp(-1.0, 1.0) * 32767.0) as i16
        };
        frame.extend_from_slice(&s.to_le_bytes());
    }
    Ok(frame)
}

/// Hysteresis on actual capture samples, not packet count. We require a sustained
/// 120 ms speech onset and 300 ms quiet release. This is not acoustic echo cancellation.
#[derive(Default)]
struct BargeDetector {
    voice_samples: usize,
    quiet_samples: usize,
    speaking: bool,
}
impl BargeDetector {
    fn update(&mut self, chunk: &[f32], threshold: f32) -> Option<bool> {
        if chunk.is_empty() {
            return None;
        }
        let rms = (chunk
            .iter()
            .map(|s| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0).powi(2)
                } else {
                    0.0
                }
            })
            .sum::<f32>()
            / chunk.len() as f32)
            .sqrt();
        if rms >= threshold {
            self.quiet_samples = 0;
            self.voice_samples = self.voice_samples.saturating_add(chunk.len());
            if !self.speaking && self.voice_samples >= 1920 {
                self.speaking = true;
                return Some(true);
            }
        } else {
            self.voice_samples = 0;
            self.quiet_samples = self.quiet_samples.saturating_add(chunk.len());
            if self.speaking && self.quiet_samples >= 4800 {
                self.speaking = false;
                return Some(false);
            }
        }
        None
    }
}

enum SpeechOutput {
    Legacy(mpsc::Sender<Vec<f32>>),
    Live {
        tx: mpsc::Sender<SpeechPacket>,
        control: PlaybackControl,
        opposite: Option<PlaybackControl>,
    },
}
impl SpeechOutput {
    fn ticket(&self) -> Option<Ticket> {
        match self {
            Self::Legacy(_) => None,
            Self::Live { control, .. } => Some(control.ticket()),
        }
    }
    fn valid(&self, ticket: Option<Ticket>) -> bool {
        match self {
            Self::Legacy(_) => true,
            Self::Live { control, .. } => ticket.is_some_and(|t| control.is_valid(t)),
        }
    }
    fn send(
        &self,
        samples: Vec<f32>,
        ticket: Option<Ticket>,
        event_at: Instant,
        sealed_at: Option<Instant>,
        first: bool,
    ) -> Result<()> {
        match self {
            Self::Legacy(tx) => tx
                .try_send(samples)
                .context("playback fell behind the live stream")?,
            Self::Live { tx, .. } => {
                if self.valid(ticket) {
                    tx.try_send(SpeechPacket {
                        samples,
                        ticket: ticket.expect("live ticket"),
                        event_at,
                        sealed_at,
                        first,
                    })
                    .map_err(|_| anyhow::anyhow!("live playback fell behind the stream"))?;
                }
            }
        }
        Ok(())
    }
    fn reset(&self) {
        if let Self::Live {
            control, opposite, ..
        } = self
        {
            control.invalidate();
            if let Some(other) = opposite {
                other.set_blocked(false);
            }
        }
    }
}

pub(crate) fn spawn_live_streaming_worker(
    direction: PipelineDirection,
    config: Config,
    chunks: mpsc::Receiver<CapturedChunk>,
    original: Option<mpsc::Sender<Vec<f32>>>,
    pcm: mpsc::Sender<SpeechPacket>,
    playback: PlaybackControl,
    opposite: Option<PlaybackControl>,
    events: broadcast::Sender<PipelineEvent>,
    echo: EchoGate,
    controls: FeatureControls,
) -> tokio::task::JoinHandle<()> {
    spawn_worker(
        direction,
        config,
        chunks,
        original,
        SpeechOutput::Live {
            tx: pcm,
            control: playback,
            opposite,
        },
        events,
        echo,
        controls,
    )
}

pub fn spawn_streaming_worker(
    direction: PipelineDirection,
    config: Config,
    chunks: mpsc::Receiver<CapturedChunk>,
    original: Option<mpsc::Sender<Vec<f32>>>,
    pcm: mpsc::Sender<Vec<f32>>,
    events: broadcast::Sender<PipelineEvent>,
    echo: EchoGate,
    controls: FeatureControls,
) -> tokio::task::JoinHandle<()> {
    spawn_worker(
        direction,
        config,
        chunks,
        original,
        SpeechOutput::Legacy(pcm),
        events,
        echo,
        controls,
    )
}

fn spawn_worker(
    direction: PipelineDirection,
    config: Config,
    mut chunks: mpsc::Receiver<CapturedChunk>,
    original: Option<mpsc::Sender<Vec<f32>>>,
    pcm: SpeechOutput,
    events: broadcast::Sender<PipelineEvent>,
    echo: EchoGate,
    controls: FeatureControls,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut failed = false;
        loop {
            // Keep draining capture even when off or disconnected. Do not
            // replay pre-activation / failed-session samples on a fresh stream.
            let Some(chunk) = chunks.recv().await else {
                break;
            };
            if !controls.processing_enabled() {
                failed = false;
                forward_original(original.as_ref(), &chunk);
                continue;
            }
            if failed {
                forward_original(original.as_ref(), &chunk);
                continue;
            }
            forward_original(original.as_ref(), &chunk);
            // The first frame arms the connection and is uploaded too.
            // Original audio was already forwarded above. Connect once per enabled interval.
            let stream = run_stream(
                gateway_addr(direction),
                direction,
                &config,
                &mut chunks,
                Some(chunk),
                original.as_ref(),
                &pcm,
                &events,
                &echo,
                &controls,
            );
            tokio::pin!(stream);
            let result = tokio::select! {
                result = &mut stream => Some(result),
                _ = async {
                    while controls.processing_enabled() {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                } => None,
            };
            pcm.reset();
            if let Some(Err(err)) = result {
                report_error(&events, direction, &err);
                failed = true; // no hidden retries or charges
            }
        }
        pcm.reset();
    })
}

async fn run_stream(
    addr: SocketAddr,
    direction: PipelineDirection,
    config: &Config,
    chunks: &mut mpsc::Receiver<CapturedChunk>,
    first_chunk: Option<CapturedChunk>,
    original: Option<&mpsc::Sender<Vec<f32>>>,
    pcm: &SpeechOutput,
    events: &broadcast::Sender<PipelineEvent>,
    echo: &EchoGate,
    controls: &FeatureControls,
) -> Result<()> {
    let (source, target) = match direction {
        PipelineDirection::Outbound => (&config.languages.source, &config.languages.target),
        PipelineDirection::Inbound => (&config.languages.target, &config.languages.source),
    };
    let tts = build_tts(&config.providers)?;
    let stream = tokio::time::timeout(Duration::from_secs(2), TcpStream::connect(addr))
        .await
        .context("streaming gateway connection timed out")?
        .context("start a streaming gateway on loopback (Soniox :8085 or AssemblyAI POC :8086)")?;
    stream.set_nodelay(true)?;
    let (read, mut write) = stream.into_split();
    let mut hello = serde_json::to_vec(&serde_json::json!({"source":source, "target":target}))?;
    hello.push(b'\n');
    write.write_all(&hello).await?;
    let (speech_tx, mut speech_rx) = mpsc::channel::<SpeechJob>(SPEECH_QUEUE);
    let began = Instant::now();

    let upload = async {
        let mut first = first_chunk;
        let mut detector = BargeDetector::default();
        let mut last_rendered = match pcm {
            SpeechOutput::Live { control, .. } => control.rendered().0,
            _ => 0,
        };
        loop {
            let chunk = if let Some(chunk) = first.take() {
                chunk
            } else if let Some(chunk) = chunks.recv().await {
                forward_original(original, &chunk);
                chunk
            } else {
                break;
            };
            if !controls.processing_enabled() {
                return Ok(());
            }
            if chunks.len() > MAX_CAPTURE_BACKLOG {
                bail!("capture backlog exceeded 500 ms");
            }
            let blocked = match direction {
                PipelineDirection::Outbound => echo.block_outbound_capture(),
                PipelineDirection::Inbound => echo.block_inbound_capture(),
            };
            if let SpeechOutput::Live {
                control, opposite, ..
            } = pcm
            {
                if config.pipeline.streaming_barge_in {
                    if let Some(other) = opposite {
                        if let Some(speaking) =
                            detector.update(&chunk.samples, config.vad.energy_threshold.max(0.005))
                        {
                            other.set_blocked(speaking);
                            if speaking {
                                let _ = events.send(PipelineEvent::Stage {
                                    direction, stage: "STREAM BARGE IN".into(),
                                    detail: "Sustained capture speech; opposing translated audio invalidated".into(),
                                    elapsed_ms: 120,
                                });
                            }
                        }
                    }
                }
                let (rendered, age, seal_age) = control.rendered();
                if rendered != last_rendered {
                    last_rendered = rendered;
                    let _ = events.send(PipelineEvent::Stage {
                        direction,
                        stage: "STREAM DEVICE FIRST PCM".into(),
                        detail: "Speech event to device callback; excludes hardware/remote delay"
                            .into(),
                        elapsed_ms: u128::from(age),
                    });
                    if let Some(seal_age) = seal_age {
                        let _ = events.send(PipelineEvent::Stage {
                            direction, stage: "STREAM SEAL TO DEVICE".into(),
                            detail: "Local turn-seal event to device callback; excludes hardware/remote delay".into(),
                            elapsed_ms: u128::from(seal_age),
                        });
                    }
                }
            }
            let frame = encode(&chunk, blocked)?;
            tokio::time::timeout(Duration::from_millis(500), write.write_all(&frame))
                .await
                .context("streaming gateway backpressure")??;
        }
        Ok::<(), anyhow::Error>(())
    };
    let receive = async {
        let mut reader = BufReader::new(read);
        let mut line = String::new();
        let mut turns = TurnRegistry::default();
        loop {
            line.clear();
            // Gateway is trusted loopback code, with bounded token buffers.
            if reader.read_line(&mut line).await? == 0 {
                bail!("streaming gateway disconnected");
            }
            if line.len() > 256 * 1024 {
                bail!("oversized gateway response");
            }
            if !controls.processing_enabled() {
                return Ok(());
            }
            let event: Event = serde_json::from_str(&line)?;
            let text = event.text;
            match event.kind.as_str() {
                "ready" => {
                    if config.pipeline.streaming_barge_in && !event.turn_tracking {
                        bail!("barge-in needs a gateway advertising turn tracking; use Soniox --fluid-turns");
                    }
                    let _ = events.send(PipelineEvent::Stage {
                        direction,
                        stage: "STREAM READY".into(),
                        detail: "streaming gateway".into(),
                        elapsed_ms: began.elapsed().as_millis(),
                    });
                }
                "turn_start" => {
                    if let Some(id) = event.turn_id {
                        turns.start(id, pcm.ticket());
                        let _ = events.send(PipelineEvent::Stage {
                            direction,
                            stage: "STREAM TURN START".into(),
                            detail: format!("Turn {id}"),
                            elapsed_ms: began.elapsed().as_millis(),
                        });
                    }
                }
                "turn_sealed" => {
                    if let Some(id) = event.turn_id {
                        turns.seal(id);
                    }
                }
                "partial" if config.pipeline.partial_transcripts && controls.subtitles() => {
                    let _ = events.send(PipelineEvent::PartialTranscript { direction, text });
                }
                "transcript" if controls.notes() || controls.subtitles() => {
                    let _ = events.send(PipelineEvent::Transcript { direction, text });
                }
                "translation"
                    if controls.subtitles()
                        || (controls.notes() && controls.notes_translation()) =>
                {
                    let _ = events.send(PipelineEvent::Translation { direction, text });
                }
                "speech" if controls.audio_translation() => {
                    let tracked = event.turn_id.and_then(|id| turns.get(id));
                    let (ticket, sealed_at) = tracked.unwrap_or((pcm.ticket(), None));
                    if (config.pipeline.streaming_barge_in && tracked.is_none())
                        || !pcm.valid(ticket)
                    {
                        let _ = events.send(PipelineEvent::Stage {
                            direction, stage: "STREAM WARNING".into(),
                            detail: "Interrupted, blocked or untracked turn; translated audio skipped, captions retained when enabled".into(),
                            elapsed_ms: began.elapsed().as_millis(),
                        });
                        continue;
                    }
                    if let Err(error) = speech_tx.try_send(SpeechJob {
                        text,
                        received_at: Instant::now(),
                        ticket,
                        sealed_at,
                    }) {
                        if config.pipeline.streaming_max_playout_ms != 0
                            && matches!(error, mpsc::error::TrySendError::Full(_))
                        {
                            let _ = events.send(PipelineEvent::Stage {
                                direction,
                                stage: "STREAM WARNING".into(),
                                detail: "Speech queue full; skipped unstarted audio".into(),
                                elapsed_ms: began.elapsed().as_millis(),
                            });
                        } else {
                            bail!("TTS fell behind the live stream");
                        }
                    }
                }
                "fallback" | "warning" | "speculation" => {
                    let _ = events.send(PipelineEvent::Stage {
                        direction,
                        stage: if event.kind == "fallback" {
                            "STREAM FALLBACK"
                        } else if event.kind == "speculation" {
                            "STREAM SPECULATION"
                        } else {
                            "STREAM WARNING"
                        }
                        .into(),
                        detail: text,
                        elapsed_ms: began.elapsed().as_millis(),
                    });
                }
                "error" => bail!("provider stream failed (check Soniox key, quota or gateway)"),
                "finished" => bail!("provider stream ended unexpectedly"),
                _ => {}
            }
        }
    };
    let synthesize = async {
        // Keep the predicted serial playback horizon, including previously
        // queued chunks. Otherwise a later short chunk can shorten echo hold
        // while earlier audio is still playing.
        let mut playout_end = Instant::now();
        let mut playout_ticket = pcm.ticket();
        while let Some(SpeechJob {
            text,
            received_at,
            ticket,
            sealed_at,
        }) = speech_rx.recv().await
        {
            if !controls.processing_enabled() || !controls.audio_translation() || !pcm.valid(ticket)
            {
                continue;
            }
            if ticket != playout_ticket {
                playout_end = Instant::now();
                playout_ticket = ticket;
            }
            let start = Instant::now();
            let queue_ms = playout_end
                .max(start)
                .saturating_duration_since(received_at)
                .as_millis();
            if expired_speech(config.pipeline.streaming_max_playout_ms, queue_ms) {
                let _ = events.send(PipelineEvent::Stage {
                    direction,
                    stage: "STREAM WARNING".into(),
                    detail: "Skipped stale unstarted audio; captions retained when enabled".into(),
                    elapsed_ms: queue_ms,
                });
                continue;
            }
            let _ = events.send(PipelineEvent::Stage {
                direction,
                stage: "STREAM TTS QUEUE".into(),
                detail: "Predicted delay from speech event to playout".into(),
                elapsed_ms: queue_ms,
            });
            let mut first = true;
            let mut sink = |mut audio: super::tts::SynthesizedAudio| {
                if !controls.processing_enabled()
                    || !controls.audio_translation()
                    || !pcm.valid(ticket)
                {
                    return Ok(());
                }
                apply_gain_and_limit(
                    &mut audio.samples,
                    config.audio.output_gain,
                    config.audio.soft_limiter,
                );
                let duration = Duration::from_secs_f64(
                    audio.samples.len() as f64 / f64::from(PIPELINE_SAMPLE_RATE),
                );
                pcm.send(audio.samples, ticket, received_at, sealed_at, first)?;
                let now = Instant::now();
                playout_end = playout_end.max(now) + duration;
                let remaining = playout_end.saturating_duration_since(now);
                match direction {
                    PipelineDirection::Outbound => echo.notify_outbound_tts(remaining),
                    PipelineDirection::Inbound => echo.notify_inbound_tts(remaining),
                }
                if first {
                    first = false;
                    let _ = events.send(PipelineEvent::Stage {
                        direction,
                        stage: "STREAM AUDIO READY".into(),
                        detail: text.clone(),
                        elapsed_ms: start.elapsed().as_millis(),
                    });
                }
                Ok(())
            };
            if ticket.is_some() {
                // Dropping the request future stops local delivery; a server may
                // still finish computation. Invalidated buffered PCM is rejected
                // again at the device callback.
                tokio::select! {
                    result = tts.synthesize_chunks(&text, target, &mut sink) => result?,
                    _ = async {
                        while pcm.valid(ticket) {
                            tokio::time::sleep(Duration::from_millis(10)).await;
                        }
                    } => {},
                }
            } else {
                tts.synthesize_chunks(&text, target, &mut sink).await?;
            }
        }
        Ok::<(), anyhow::Error>(())
    };
    tokio::select! {
        r = upload => r,
        r = receive => r,
        r = synthesize => r,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pcm_frames_are_little_endian_and_echo_gate_sends_only_silence() {
        let chunk = CapturedChunk {
            samples: vec![1.0, -1.0, f32::NAN],
            sample_rate: 16000,
            sequence: 0,
        };
        assert_eq!(
            encode(&chunk, false).unwrap(),
            vec![6, 0, 0, 0, 255, 127, 1, 128, 0, 0]
        );
        assert_eq!(
            encode(&chunk, true).unwrap(),
            vec![6, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn per_direction_ports_fall_back_and_stale_audio_is_opt_in() {
        assert_eq!(gateway_port(Some("8086"), Some("8085")), 8086);
        assert_eq!(gateway_port(Some("0"), Some("8087")), 8087);
        assert_eq!(gateway_port(None, None), DEFAULT_GATEWAY_PORT);
        assert!(!expired_speech(0, 50_000));
        assert!(!expired_speech(1800, 1800));
        assert!(expired_speech(1800, 1801));
    }

    #[test]
    fn barge_hysteresis_requires_sustained_voice_and_quiet_release() {
        let mut d = BargeDetector::default();
        let tone = [0.1; 320];
        let silence = [0.0; 320];
        for _ in 0..200 {
            // Short speech-like noise bursts never interrupt.
            for _ in 0..5 {
                assert_eq!(d.update(&tone, 0.012), None);
            }
            assert_eq!(d.update(&silence, 0.012), None);
            // Confirmed speech then quiet release.
            for _ in 0..5 {
                assert_eq!(d.update(&tone, 0.012), None);
            }
            assert_eq!(d.update(&tone, 0.012), Some(true));
            for _ in 0..14 {
                assert_eq!(d.update(&silence, 0.012), None);
            }
            assert_eq!(d.update(&silence, 0.012), Some(false));
        }
    }

    #[test]
    fn registry_never_rebinds_old_turn_to_new_generation() {
        let flags = FeatureControls::from_defaults();
        flags.set_master(true);
        let control = PlaybackControl::new(flags);
        let mut turns = TurnRegistry::default();
        turns.start(7, Some(control.ticket()));
        turns.seal(7);
        control.set_blocked(true);
        control.set_blocked(false);
        turns.start(7, Some(control.ticket()));
        let (old, seal) = turns.get(7).unwrap();
        assert!(seal.is_some());
        assert!(!control.is_valid(old.unwrap()));
        turns.start(8, Some(control.ticket()));
        assert!(control.is_valid(turns.get(8).unwrap().0.unwrap()));
        for id in 9..100 {
            turns.start(id, Some(control.ticket()));
        }
        assert!(turns.get(7).is_none());
        assert_eq!(turns.recent.len(), 64);
    }

    #[tokio::test]
    async fn late_speech_for_interrupted_turn_is_never_synthesized() {
        use tokio::io::AsyncReadExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (read, mut write) = stream.into_split();
            let mut read = BufReader::new(read);
            let mut hello = String::new();
            read.read_line(&mut hello).await.unwrap();
            let mut frame = [0u8; 644];
            read.read_exact(&mut frame).await.unwrap();
            write
                .write_all(
                    br#"{"kind":"ready","turn_tracking":true}
{"kind":"turn_start","turn_id":1}
"#,
                )
                .await
                .unwrap();
            release_rx.await.unwrap();
            write
                .write_all(
                    br#"{"kind":"speech","turn_id":1,"text":"obsolete"}
{"kind":"turn_start","turn_id":2}
{"kind":"turn_sealed","turn_id":2}
{"kind":"speech","turn_id":2,"text":"fresh"}
"#,
                )
                .await
                .unwrap();
            read.read_exact(&mut frame).await.unwrap();
        });
        let (capture_tx, mut capture_rx) = mpsc::channel(8);
        let (pcm_tx, mut pcm_rx) = mpsc::channel(8);
        let (events, mut event_rx) = broadcast::channel(32);
        let flags = FeatureControls::from_defaults();
        flags.set_master(true);
        let control = PlaybackControl::new(flags.clone());
        let pcm = SpeechOutput::Live {
            tx: pcm_tx,
            control: control.clone(),
            opposite: None,
        };
        let mut config = Config::default();
        config.pipeline.streaming_barge_in = true;
        let echo = EchoGate::disabled();
        let frame = CapturedChunk {
            samples: vec![0.1; 320],
            sample_rate: 16000,
            sequence: 0,
        };
        let client = run_stream(
            addr,
            PipelineDirection::Outbound,
            &config,
            &mut capture_rx,
            Some(frame.clone()),
            None,
            &pcm,
            &events,
            &echo,
            &flags,
        );
        let driver = async {
            loop {
                let event = tokio::time::timeout(Duration::from_secs(2), event_rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
                if let PipelineEvent::Stage { stage, detail, .. } = event {
                    if stage == "STREAM TURN START" && detail == "Turn 1" {
                        break;
                    }
                }
            }
            control.set_blocked(true);
            control.set_blocked(false);
            release_tx.send(()).unwrap();
            let packet = tokio::time::timeout(Duration::from_secs(2), pcm_rx.recv())
                .await
                .unwrap()
                .unwrap();
            assert!(control.is_valid(packet.ticket));
            assert!(packet.sealed_at.is_some());
            // DummyTts: 300 + 5 * 15 = 375 ms for "fresh".
            assert_eq!(packet.samples.len(), 6000);
            assert!(pcm_rx.try_recv().is_err());
            capture_tx.send(frame).await.unwrap();
        };
        let (_, _) = tokio::join!(client, driver);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn audio_ready_before_capture_closes() {
        use tokio::io::AsyncReadExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (read, mut write) = stream.into_split();
            let mut read = BufReader::new(read);
            let mut hello = String::new();
            read.read_line(&mut hello).await.unwrap();
            assert!(hello.contains("es"));
            let mut frame = [0u8; 644];
            read.read_exact(&mut frame).await.unwrap();
            assert_eq!(&frame[..6], &[128, 2, 0, 0, 255, 63]);
            write
                .write_all(b"{\"kind\":\"speech\",\"text\":\"Hello.\"}\n")
                .await
                .unwrap();
            read.read_exact(&mut frame).await.unwrap();
        });
        let (tx, mut rx) = mpsc::channel(8);
        let (pcm, mut playback) = mpsc::channel(8);
        let (events, _) = broadcast::channel(8);
        let controls = FeatureControls::from_defaults();
        controls.set_master(true);
        let config = Config::default();
        let echo = EchoGate::disabled();
        let pcm = SpeechOutput::Legacy(pcm);
        let client = run_stream(
            addr,
            PipelineDirection::Outbound,
            &config,
            &mut rx,
            Some(CapturedChunk {
                samples: vec![0.5; 320],
                sample_rate: 16000,
                sequence: 0,
            }),
            None,
            &pcm,
            &events,
            &echo,
            &controls,
        );
        let driver = async {
            let frame = CapturedChunk {
                samples: vec![0.1; 320],
                sample_rate: 16000,
                sequence: 1,
            };
            assert!(
                !tokio::time::timeout(Duration::from_secs(2), playback.recv())
                    .await
                    .unwrap()
                    .unwrap()
                    .is_empty()
            );
            tx.send(frame).await.unwrap();
            drop(tx);
        };
        let (_, _) = tokio::join!(client, driver);
        server.await.unwrap();
    }
}
