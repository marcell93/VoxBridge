//! Experimental streaming playback: keep original and translated PCM separate
//! until the device callback, so a canceled translation cannot mute the call.
//! No locks, allocation, resampling or IO in the callback.
use super::bridge::{build_resampler, resample_mono};
use super::devices::{resolve_output_device, stream_config_from_supported};
use crate::{
    config::{DuckingConfig, PIPELINE_SAMPLE_RATE},
    controls::FeatureControls,
};
use anyhow::{bail, Context, Result};
use cpal::{
    traits::{DeviceTrait, StreamTrait},
    SampleFormat, Stream,
};
use ringbuf::{
    traits::{Consumer, Producer, Split},
    HeapRb,
};
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

const SPEECH_RING_MS: usize = 160;
const ORIGINAL_RING_MS: usize = 100;

#[derive(Clone, Debug)]
pub(crate) struct PlaybackControl {
    shared: Arc<PlaybackState>,
    controls: FeatureControls,
}
#[derive(Debug)]
struct PlaybackState {
    generation: AtomicU64,
    blocked: AtomicBool,
    first_frames: AtomicU64,
    last_first_ms: AtomicU64,
    last_seal_ms: AtomicU64,
    invalidated_samples: AtomicU64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ticket {
    generation: u64,
    audio_generation: u64,
}
impl PlaybackControl {
    pub(crate) fn new(controls: FeatureControls) -> Self {
        Self {
            shared: Arc::new(PlaybackState {
                generation: AtomicU64::new(0),
                blocked: AtomicBool::new(false),
                first_frames: AtomicU64::new(0),
                last_first_ms: AtomicU64::new(0),
                last_seal_ms: AtomicU64::new(u64::MAX),
                invalidated_samples: AtomicU64::new(0),
            }),
            controls,
        }
    }
    pub(crate) fn ticket(&self) -> Ticket {
        Ticket {
            generation: self.shared.generation.load(Ordering::Acquire),
            audio_generation: self.controls.audio_generation(),
        }
    }
    pub(crate) fn is_valid(&self, ticket: Ticket) -> bool {
        self.controls.master()
            && self.controls.audio_translation()
            && !self.shared.blocked.load(Ordering::Acquire)
            && self.ticket() == ticket
    }
    pub(crate) fn invalidate(&self) {
        self.shared.generation.fetch_add(1, Ordering::AcqRel);
    }
    /// Called by the opposite capture worker when an interruption is confirmed.
    pub(crate) fn set_blocked(&self, blocked: bool) {
        if blocked {
            if !self.shared.blocked.swap(true, Ordering::AcqRel) {
                self.invalidate();
            }
        } else {
            self.shared.blocked.store(false, Ordering::Release);
        }
    }
    pub(crate) fn rendered(&self) -> (u64, u64, Option<u64>) {
        (
            self.shared.first_frames.load(Ordering::Acquire),
            self.shared.last_first_ms.load(Ordering::Relaxed),
            match self.shared.last_seal_ms.load(Ordering::Relaxed) {
                u64::MAX => None,
                value => Some(value),
            },
        )
    }
}

pub(crate) struct SpeechPacket {
    pub samples: Vec<f32>,
    pub ticket: Ticket,
    pub event_at: Instant,
    pub sealed_at: Option<Instant>,
    pub first: bool,
}
#[derive(Clone, Copy)]
struct SpeechSample {
    value: f32,
    ticket: Ticket,
    event_at: Instant,
    sealed_at: Option<Instant>,
    first: bool,
}

fn mixed_sample(original: f32, speech: Option<f32>, cfg: &DuckingConfig) -> f32 {
    let original = if original.is_finite() { original } else { 0.0 };
    let value = match speech {
        Some(sample) => original * if cfg.mute_original { 0.0 } else { cfg.factor } + sample,
        None if cfg.pass_through_original => original,
        None => 0.0,
    };
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Pull exactly one original frame per device frame. Discard invalid speech
/// efficiently, with a fixed bound (the entire small speech ring at most once
/// per callback); never let old translated PCM reappear after reactivation.
fn render<C, S, T: Copy>(
    original: &mut C,
    speech: &mut S,
    output: &mut [T],
    channels: usize,
    cfg: &DuckingConfig,
    control: &PlaybackControl,
    mut discard_budget: usize,
    convert: impl Fn(f32) -> T,
) where
    C: Consumer<Item = f32>,
    S: Consumer<Item = SpeechSample>,
{
    if channels == 0 {
        output.fill(convert(0.0));
        return;
    }
    let mut frames = output.chunks_exact_mut(channels);
    let mut discarded = 0u64;
    for frame in &mut frames {
        let original_value = original.try_pop().unwrap_or(0.0);
        let mut translated = None;
        loop {
            if discard_budget == 0 {
                break;
            }
            let Some(item) = speech.try_pop() else {
                break;
            };
            if !control.is_valid(item.ticket) {
                discarded += 1;
                discard_budget -= 1;
                continue;
            }
            if item.first {
                let age = item.event_at.elapsed().as_millis() as u64;
                control.shared.last_first_ms.store(age, Ordering::Relaxed);
                control.shared.last_seal_ms.store(
                    item.sealed_at
                        .map_or(u64::MAX, |t| t.elapsed().as_millis() as u64),
                    Ordering::Relaxed,
                );
                control.shared.first_frames.fetch_add(1, Ordering::Release);
            }
            translated = Some(item.value);
            break;
        }
        frame.fill(convert(mixed_sample(original_value, translated, cfg)));
    }
    frames.into_remainder().fill(convert(0.0));
    if discarded > 0 {
        control
            .shared
            .invalidated_samples
            .fetch_add(discarded, Ordering::Relaxed);
    }
}

/// Separate device-rate buffers for the original and translated streams.
/// A translation feeder waits on the short ring only while its ticket remains
/// valid; the original feeder never waits behind translated audio.
pub(crate) fn start_live_playback(
    output_name: Option<&str>,
    mut original_rx: Option<mpsc::Receiver<Vec<f32>>>,
    mut speech_rx: mpsc::Receiver<SpeechPacket>,
    running: Arc<AtomicBool>,
    control: PlaybackControl,
    ducking: DuckingConfig,
) -> Result<Stream> {
    let host = cpal::default_host();
    let (device, supported) = resolve_output_device(&host, output_name)?;
    let config = stream_config_from_supported(&supported);
    let channels = config.channels as usize;
    let rate = config.sample_rate.0;
    let speech_capacity = (rate as usize * SPEECH_RING_MS / 1000).max(1);
    let original_capacity = (rate as usize * ORIGINAL_RING_MS / 1000).max(1);
    let (mut original_tx, mut original) = HeapRb::<f32>::new(original_capacity).split();
    let (mut speech_tx, mut speech) = HeapRb::<SpeechSample>::new(speech_capacity).split();
    let callback_control = control.clone();
    let err = |e| tracing::error!(error=%e, "live playback stream error");
    let stream = match supported.sample_format() {
        SampleFormat::F32 => device.build_output_stream(
            &config,
            move |out: &mut [f32], _| {
                render(
                    &mut original,
                    &mut speech,
                    out,
                    channels,
                    &ducking,
                    &callback_control,
                    speech_capacity,
                    |s| s,
                );
            },
            err,
            None,
        )?,
        SampleFormat::I16 => device.build_output_stream(
            &config,
            move |out: &mut [i16], _| {
                render(
                    &mut original,
                    &mut speech,
                    out,
                    channels,
                    &ducking,
                    &callback_control,
                    speech_capacity,
                    |s| (s * i16::MAX as f32) as i16,
                );
            },
            err,
            None,
        )?,
        other => bail!("unsupported live playback sample format: {other:?}"),
    };
    stream.play().context("start live playback")?;
    if let Some(mut rx) = original_rx.take() {
        let original_running = running.clone();
        thread::Builder::new()
            .name("voxbridge-live-original".into())
            .spawn(move || {
                let Ok(mut resampler) = build_resampler(PIPELINE_SAMPLE_RATE, rate) else {
                    return;
                };
                let mut dropped = 0u64;
                while original_running.load(Ordering::Relaxed) {
                    let chunk = match rx.try_recv() {
                        Ok(chunk) => chunk,
                        Err(mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(2));
                            continue;
                        }
                        Err(mpsc::error::TryRecvError::Disconnected) => break,
                    };
                    // Don't replay a deep capture backlog through the headphones.
                    if rx.len() > 5 {
                        dropped += chunk.len() as u64;
                        continue;
                    }
                    match resample_mono(&mut resampler, &chunk, PIPELINE_SAMPLE_RATE, rate, false) {
                        Ok(samples) => {
                            dropped += (samples.len() - original_tx.push_slice(&samples)) as u64;
                        }
                        Err(e) => tracing::warn!(error=%e, "live original resampling failed"),
                    }
                }
                if dropped > 0 {
                    tracing::warn!(dropped, "live original audio backlog dropped");
                }
            })
            .context("start live original feed")?;
    }
    thread::Builder::new()
        .name("voxbridge-live-speech".into())
        .spawn(move || {
            let Ok(mut resampler) = build_resampler(PIPELINE_SAMPLE_RATE, rate) else {
                return;
            };
            while running.load(Ordering::Relaxed) {
                let packet = match speech_rx.try_recv() {
                    Ok(packet) => packet,
                    Err(mpsc::error::TryRecvError::Empty) => {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => break,
                };
                if !control.is_valid(packet.ticket) {
                    continue;
                }
                match resample_mono(
                    &mut resampler,
                    &packet.samples,
                    PIPELINE_SAMPLE_RATE,
                    rate,
                    true,
                ) {
                    Ok(samples) => {
                        for (i, value) in samples.into_iter().enumerate() {
                            let item = SpeechSample {
                                value,
                                ticket: packet.ticket,
                                event_at: packet.event_at,
                                sealed_at: packet.sealed_at,
                                first: packet.first && i == 0,
                            };
                            loop {
                                if !running.load(Ordering::Relaxed)
                                    || !control.is_valid(packet.ticket)
                                {
                                    break;
                                }
                                if speech_tx.try_push(item).is_ok() {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(2));
                            }
                            if !running.load(Ordering::Relaxed) || !control.is_valid(packet.ticket)
                            {
                                break;
                            }
                        }
                    }
                    Err(e) => tracing::warn!(error=%e, "live speech resampling failed"),
                }
            }
        })
        .context("start live speech feed")?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> DuckingConfig {
        DuckingConfig {
            factor: 0.2,
            mute_original: false,
            pass_through_original: true,
        }
    }
    #[test]
    fn canceled_speech_never_mutes_original_and_new_generation_plays() {
        let flags = FeatureControls::from_defaults();
        flags.set_master(true);
        let control = PlaybackControl::new(flags);
        let (mut ot, mut or) = HeapRb::<f32>::new(8).split();
        let (mut st, mut sr) = HeapRb::<SpeechSample>::new(8).split();
        let old = control.ticket();
        ot.push_slice(&[0.5, 0.5, 0.5]);
        st.try_push(SpeechSample {
            value: 0.8,
            ticket: old,
            event_at: Instant::now(),
            sealed_at: None,
            first: true,
        })
        .unwrap_or_else(|_| panic!("ring full"));
        control.set_blocked(true);
        assert!(!control.is_valid(old));
        control.set_blocked(false);
        let new = control.ticket();
        st.try_push(SpeechSample {
            value: 0.2,
            ticket: new,
            event_at: Instant::now(),
            sealed_at: None,
            first: true,
        })
        .unwrap_or_else(|_| panic!("ring full"));
        let mut out = [0.0; 3];
        render(&mut or, &mut sr, &mut out, 1, &config(), &control, 8, |s| s);
        assert!((out[0] - 0.3).abs() < 1e-6);
        assert_eq!(&out[1..], &[0.5, 0.5]);
        assert_eq!(control.rendered().0, 1);
        assert_eq!(
            control.shared.invalidated_samples.load(Ordering::Relaxed),
            1
        );
    }
    #[test]
    fn repeated_interruptions_preserve_stereo_original_and_never_replay_old_pcm() {
        let flags = FeatureControls::from_defaults();
        flags.set_master(true);
        let control = PlaybackControl::new(flags);
        let (mut ot, mut or) = HeapRb::<f32>::new(7).split();
        let (mut st, mut sr) = HeapRb::<SpeechSample>::new(7).split();
        for turn in 0..200 {
            let frames = turn % 5 + 1;
            let old = control.ticket();
            let item = |ticket, value, first| SpeechSample {
                value,
                ticket,
                event_at: Instant::now(),
                sealed_at: Some(Instant::now()),
                first,
            };
            for _ in 0..3 {
                assert!(st.try_push(item(old, -0.9, true)).is_ok());
            }
            control.set_blocked(true);
            control.set_blocked(false);
            assert!(st.try_push(item(control.ticket(), 0.4, true)).is_ok());
            assert_eq!(ot.push_slice(&vec![0.5; frames]), frames);
            let mut out = vec![99.0; frames * 2 + 1];
            render(&mut or, &mut sr, &mut out, 2, &config(), &control, 7, |s| s);
            assert_eq!(&out[..2], &[0.5, 0.5]);
            assert!(out[2..frames * 2].iter().all(|&sample| sample == 0.5));
            assert_eq!(out[frames * 2], 0.0);
            assert_eq!(control.rendered().0, (turn + 1) as u64);
        }
        assert_eq!(
            control.shared.invalidated_samples.load(Ordering::Relaxed),
            600
        );
    }

    #[test]
    fn discard_budget_never_starves_original_and_invalid_floats_are_silenced() {
        let flags = FeatureControls::from_defaults();
        flags.set_master(true);
        let control = PlaybackControl::new(flags);
        let (mut ot, mut or) = HeapRb::<f32>::new(8).split();
        let (mut st, mut sr) = HeapRb::<SpeechSample>::new(8).split();
        let old = control.ticket();
        for _ in 0..4 {
            assert!(st
                .try_push(SpeechSample {
                    value: 0.9,
                    ticket: old,
                    event_at: Instant::now(),
                    sealed_at: None,
                    first: true,
                })
                .is_ok());
        }
        control.invalidate();
        assert_eq!(ot.push_slice(&[0.25, f32::NAN, 2.0, -2.0]), 4);
        let mut out = [99.0; 4];
        render(&mut or, &mut sr, &mut out, 1, &config(), &control, 2, |s| s);
        assert_eq!(out, [0.25, 0.0, 1.0, -1.0]);
        assert_eq!(control.rendered().0, 0);
        assert_eq!(
            control.shared.invalidated_samples.load(Ordering::Relaxed),
            2
        );
        render(&mut or, &mut sr, &mut out, 1, &config(), &control, 2, |s| s);
        assert_eq!(out, [0.0; 4]);
        assert_eq!(
            control.shared.invalidated_samples.load(Ordering::Relaxed),
            4
        );
    }

    #[test]
    fn fast_off_on_never_resurrects_a_speech_ticket() {
        let flags = FeatureControls::from_defaults();
        flags.set_master(true);
        let control = PlaybackControl::new(flags.clone());
        let ticket = control.ticket();
        flags.set_audio_translation(false);
        flags.set_audio_translation(true);
        assert!(!control.is_valid(ticket));
        let ticket = control.ticket();
        flags.set_master(false);
        flags.set_master(true);
        assert!(!control.is_valid(ticket));
        assert!(control.is_valid(control.ticket()));
    }
}
