//! Non-blocking audio capture/playback bridges using lock-free ring buffers.
//!
//! Critical rule: `cpal` callbacks must never allocate heavily, lock mutexes,
//! perform HTTP/disk I/O, or block. Samples are pushed/popped via `ringbuf`
//! (SPSC) and processed on Tokio worker tasks.

use crate::audio::devices::{
    resolve_input_device, resolve_output_device, stream_config_from_supported, to_mono,
};
use crate::config::PIPELINE_SAMPLE_RATE;
use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::HeapRb;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tokio::sync::mpsc;

/// Match the local VAD cadence and keep the existing 3.2 s backlog budget.
pub const CAPTURE_CHUNK_MS: usize = 20;
pub const CAPTURE_QUEUE_LEN: usize = 3_200 / CAPTURE_CHUNK_MS;
const CHUNK_SAMPLES: usize = PIPELINE_SAMPLE_RATE as usize * CAPTURE_CHUNK_MS / 1000;

/// A mono PCM chunk at the pipeline sample rate (16 kHz).
#[derive(Debug, Clone)]
pub struct CapturedChunk {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub sequence: u64,
}

/// Handles returned by an active audio bridge (streams stay alive while held).
pub struct BridgeHandles {
    _input_stream: Option<Stream>,
    _output_stream: Option<Stream>,
    pub running: Arc<AtomicBool>,
}

impl BridgeHandles {
    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
    }
}

/// Bidirectional (or uni) audio bridge between physical/virtual devices and
/// the speech pipeline.
pub struct AudioBridge;

/// Play a loud sine tone to an output device (e.g. CABLE Input) for routing checks.
///
/// Slack/Teams should show speaking indicators if their mic is the matching cable output.
pub fn play_test_tone(output_name: Option<&str>, seconds: f32, freq_hz: f32) -> Result<()> {
    let host = cpal::default_host();
    let (device, supported) = resolve_output_device(&host, output_name)?;
    let sample_format = supported.sample_format();
    let config = stream_config_from_supported(&supported);
    let channels = config.channels as usize;
    let sample_rate = config.sample_rate.0;
    let device_label = device.name().unwrap_or_else(|_| "<unknown>".into());

    tracing::info!(
        device = %device_label,
        sample_rate,
        channels,
        seconds,
        freq_hz,
        "playing cable test tone"
    );

    let total_frames = (sample_rate as f32 * seconds.max(0.1)) as usize;
    let mut frame: usize = 0;
    let err_fn = |err| tracing::error!(error = %err, "test tone stream error");

    let stream = match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            &config,
            move |data: &mut [f32], _| {
                for frame_samples in data.chunks_mut(channels) {
                    let t = frame as f32 / sample_rate as f32;
                    let sample = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * 0.7;
                    for s in frame_samples.iter_mut() {
                        *s = sample;
                    }
                    frame += 1;
                }
            },
            err_fn,
            None,
        )?,
        SampleFormat::I16 => device.build_output_stream(
            &config,
            move |data: &mut [i16], _| {
                for frame_samples in data.chunks_mut(channels) {
                    let t = frame as f32 / sample_rate as f32;
                    let sample = ((2.0 * std::f32::consts::PI * freq_hz * t).sin()
                        * 0.7
                        * i16::MAX as f32) as i16;
                    for s in frame_samples.iter_mut() {
                        *s = sample;
                    }
                    frame += 1;
                }
            },
            err_fn,
            None,
        )?,
        other => bail!("unsupported test-tone format: {other:?}"),
    };

    stream.play()?;
    let sleep_ms = ((total_frames as f32 / sample_rate as f32) * 1000.0) as u64 + 200;
    thread::sleep(Duration::from_millis(sleep_ms));
    drop(stream);
    println!(
        "Played {seconds:.1}s @ {freq_hz} Hz → {device_label}. If Slack mic is CABLE Output, speaking waves should appear."
    );
    Ok(())
}

impl AudioBridge {
    /// Start capture from an input device into a Tokio `mpsc` of 16 kHz mono chunks.
    pub fn start_capture(
        input_name: Option<&str>,
        ring_capacity: usize,
        chunk_tx: mpsc::Sender<CapturedChunk>,
        running: Arc<AtomicBool>,
    ) -> Result<Stream> {
        let host = cpal::default_host();
        let (device, supported) = resolve_input_device(&host, input_name)?;
        let sample_format = supported.sample_format();
        let config = stream_config_from_supported(&supported);
        let channels = config.channels as usize;
        let device_rate = config.sample_rate.0;

        tracing::info!(
            device = %device.name().unwrap_or_else(|_| "<unknown>".into()),
            sample_rate = device_rate,
            channels,
            format = ?sample_format,
            "starting capture stream"
        );

        let rb = HeapRb::<f32>::new(ring_capacity.max(device_rate as usize));
        let (mut producer, consumer) = rb.split();
        let overrun = Arc::new(AtomicU64::new(0));
        let overrun_cb = Arc::clone(&overrun);

        // Real-time callback: push interleaved samples as mono floats only.
        let err_fn = |err| tracing::error!(error = %err, "capture stream error");

        let stream = match sample_format {
            SampleFormat::F32 => device.build_input_stream(
                &config,
                move |data: &[f32], _| {
                    push_mono_frames(&mut producer, data, channels, &overrun_cb, |s| s);
                },
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    push_mono_frames(&mut producer, data, channels, &overrun_cb, |s| {
                        s as f32 / i16::MAX as f32
                    });
                },
                err_fn,
                None,
            )?,
            SampleFormat::U16 => device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    push_mono_frames(&mut producer, data, channels, &overrun_cb, |s| {
                        (s as f32 / u16::MAX as f32) * 2.0 - 1.0
                    });
                },
                err_fn,
                None,
            )?,
            other => bail!("unsupported capture sample format: {other:?}"),
        };

        stream.play().context("failed to start capture stream")?;

        // Dedicated OS thread drains the ring, resamples to 16 kHz, and forwards
        // chunks to Tokio without touching the audio callback.
        let running_worker = Arc::clone(&running);
        thread::Builder::new()
            .name("voxbridge-capture-drain".into())
            .spawn(move || {
                if let Err(err) =
                    drain_and_resample(consumer, device_rate, chunk_tx, running_worker, overrun)
                {
                    tracing::error!(error = %err, "capture drain worker exited with error");
                }
            })
            .context("failed to spawn capture drain thread")?;

        Ok(stream)
    }

    /// Start playback that pulls PCM from a Tokio channel into an output device.
    ///
    /// Incoming chunks are expected at [`PIPELINE_SAMPLE_RATE`] mono f32 and are
    /// resampled to the device rate on a drain thread (never inside the callback).
    pub fn start_playback(
        output_name: Option<&str>,
        ring_capacity: usize,
        pcm_rx: mpsc::Receiver<Vec<f32>>,
        running: Arc<AtomicBool>,
    ) -> Result<Stream> {
        Self::playback(output_name, ring_capacity, pcm_rx, running, false)
    }

    pub(crate) fn playback(
        output_name: Option<&str>,
        ring_capacity: usize,
        mut pcm_rx: mpsc::Receiver<Vec<f32>>,
        running: Arc<AtomicBool>,
        continuous: bool,
    ) -> Result<Stream> {
        let host = cpal::default_host();
        let (device, supported) = resolve_output_device(&host, output_name)?;
        let sample_format = supported.sample_format();
        let config = stream_config_from_supported(&supported);
        let channels = config.channels as usize;
        let device_rate = config.sample_rate.0;

        tracing::info!(
            device = %device.name().unwrap_or_else(|_| "<unknown>".into()),
            sample_rate = device_rate,
            channels,
            format = ?sample_format,
            "starting playback stream"
        );

        let rb = HeapRb::<f32>::new(ring_capacity.max(device_rate as usize * 2));
        let (mut producer, mut consumer) = rb.split();
        let underrun = Arc::new(AtomicU64::new(0));
        let underrun_cb = Arc::clone(&underrun);

        let err_fn = |err| tracing::error!(error = %err, "playback stream error");

        let stream = match sample_format {
            SampleFormat::F32 => device.build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    fill_interleaved(&mut consumer, data, channels, &underrun_cb, |s| s);
                },
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_output_stream(
                &config,
                move |data: &mut [i16], _| {
                    fill_interleaved(&mut consumer, data, channels, &underrun_cb, |s| {
                        (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
                    });
                },
                err_fn,
                None,
            )?,
            other => bail!("unsupported playback sample format: {other:?}"),
        };

        stream.play().context("failed to start playback stream")?;

        let running_worker = Arc::clone(&running);
        thread::Builder::new()
            .name("voxbridge-playback-feed".into())
            .spawn(move || {
                let mut resampler = match build_resampler(PIPELINE_SAMPLE_RATE, device_rate) {
                    Ok(r) => r,
                    Err(err) => {
                        tracing::error!(error = %err, "failed to build playback resampler");
                        return;
                    }
                };

                while running_worker.load(Ordering::Relaxed) {
                    match pcm_rx.blocking_recv() {
                        Some(chunk) => {
                            if chunk.is_empty() {
                                continue;
                            }
                            // Mic passthrough and the mixer send continuous 20 ms frames.
                            // An arbitrary-length TTS clip needs its filter tail flushed.
                            let finite = !continuous || chunk.len() % CHUNK_SAMPLES != 0;
                            match resample_mono(
                                &mut resampler,
                                &chunk,
                                PIPELINE_SAMPLE_RATE,
                                device_rate,
                                finite,
                            ) {
                                Ok(resampled) => {
                                    let mut written = 0;
                                    while written < resampled.len()
                                        && running_worker.load(Ordering::Relaxed)
                                    {
                                        written += producer.push_slice(&resampled[written..]);
                                        if written < resampled.len() {
                                            thread::sleep(Duration::from_millis(2));
                                        }
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(error = %err, "playback resample failed");
                                }
                            }
                        }
                        None => break,
                    }
                }

                let count = underrun.load(Ordering::Relaxed);
                if count > 0 {
                    tracing::warn!(underruns = count, "playback underruns detected");
                }
            })
            .context("failed to spawn playback feed thread")?;

        Ok(stream)
    }
}

// Convert directly in the callback. A fixed-size scratch buffer used to drop
// everything beyond 4096 interleaved samples on integer devices.
fn push_mono_frames<P, T: Copy>(
    producer: &mut P,
    interleaved: &[T],
    channels: usize,
    overrun: &AtomicU64,
    convert: impl Fn(T) -> f32,
) where
    P: Producer<Item = f32>,
{
    if channels == 0 {
        return;
    }
    let mut lost = 0;
    for frame in interleaved.chunks_exact(channels) {
        let mono = frame.iter().copied().map(&convert).sum::<f32>() / channels as f32;
        if producer.try_push(mono).is_err() {
            lost += 1;
        }
    }
    if lost > 0 {
        overrun.fetch_add(lost, Ordering::Relaxed);
    }
}

fn fill_interleaved<C, T: Copy>(
    consumer: &mut C,
    out: &mut [T],
    channels: usize,
    underrun: &AtomicU64,
    convert: impl Fn(f32) -> T,
) where
    C: Consumer<Item = f32>,
{
    if channels == 0 {
        out.fill(convert(0.0));
        return;
    }
    let mut empty = 0;
    let mut frames = out.chunks_exact_mut(channels);
    for frame in &mut frames {
        let sample = consumer.try_pop().unwrap_or_else(|| {
            empty += 1;
            0.0
        });
        frame.fill(convert(sample));
    }
    frames.into_remainder().fill(convert(0.0));
    if empty > 0 {
        underrun.fetch_add(empty, Ordering::Relaxed);
    }
}

fn drain_and_resample(
    mut consumer: impl Consumer<Item = f32>,
    device_rate: u32,
    chunk_tx: mpsc::Sender<CapturedChunk>,
    running: Arc<AtomicBool>,
    overrun: Arc<AtomicU64>,
) -> Result<()> {
    let mut resampler = build_resampler(device_rate, PIPELINE_SAMPLE_RATE)?;
    let mut gather = vec![0.0; resampler.input_frames_next()];
    let mut filled = 0;
    let mut output = resampler.output_buffer_allocate(true);
    let mut pending = Vec::with_capacity(CHUNK_SAMPLES);
    let mut sequence = 0u64;

    while running.load(Ordering::Relaxed) {
        let read = consumer.pop_slice(&mut gather[filled..]);
        filled += read;
        if filled < gather.len() {
            if read == 0 {
                thread::sleep(Duration::from_millis(2));
            }
            continue;
        }
        filled = 0;
        let (_, produced) = resampler.process_into_buffer(&[&gather], &mut output, None)?;
        let mut samples = &output[0][..produced];
        while !samples.is_empty() {
            let n = samples.len().min(CHUNK_SAMPLES - pending.len());
            pending.extend_from_slice(&samples[..n]);
            samples = &samples[n..];
            if pending.len() == CHUNK_SAMPLES {
                sequence = sequence.wrapping_add(1);
                let msg = CapturedChunk {
                    samples: std::mem::replace(&mut pending, Vec::with_capacity(CHUNK_SAMPLES)),
                    sample_rate: PIPELINE_SAMPLE_RATE,
                    sequence,
                };
                if chunk_tx.blocking_send(msg).is_err() {
                    return Ok(());
                }
            }
        }
    }

    let count = overrun.load(Ordering::Relaxed);
    if count > 0 {
        tracing::warn!(overruns = count, "capture overruns detected");
    }
    Ok(())
}

pub(crate) fn build_resampler(from_hz: u32, to_hz: u32) -> Result<SincFixedIn<f32>> {
    if from_hz == 0 || to_hz == 0 {
        bail!("invalid sample rates: {from_hz} -> {to_hz}");
    }
    let params = SincInterpolationParameters {
        sinc_len: 64,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 16,
        window: WindowFunction::BlackmanHarris2,
    };
    // Process ~20 ms of input per call for low latency.
    let chunk_size = (from_hz as usize / 50).max(64);
    SincFixedIn::<f32>::new(
        f64::from(to_hz) / f64::from(from_hz),
        2.0,
        params,
        chunk_size,
        1,
    )
    .context("failed to create rubato resampler")
}

pub(crate) fn resample_mono(
    resampler: &mut SincFixedIn<f32>,
    input: &[f32],
    from_hz: u32,
    to_hz: u32,
    finite: bool,
) -> Result<Vec<f32>> {
    let expected = (input.len() as u64 * u64::from(to_hz)).div_ceil(u64::from(from_hz)) as usize;
    let mut scratch = resampler.output_buffer_allocate(true);
    let mut output = Vec::with_capacity(expected);
    let window_size = resampler.input_frames_next();
    for window in input.chunks(window_size) {
        let (_, n) = if window.len() == window_size {
            resampler.process_into_buffer(&[window], &mut scratch, None)?
        } else {
            resampler.process_partial_into_buffer(Some(&[window]), &mut scratch, None)?
        };
        let take = if finite {
            n.min(expected - output.len())
        } else {
            n
        };
        output.extend_from_slice(&scratch[0][..take]);
    }
    if finite {
        // The sinc filter holds back input near the boundary. Feed silence only
        // at the end of a clip, then remove padding before playback.
        while output.len() < expected {
            let (_, n) =
                resampler.process_partial_into_buffer::<&[f32], _>(None, &mut scratch, None)?;
            if n == 0 {
                bail!("resampler produced no output while flushing");
            }
            output.extend_from_slice(&scratch[0][..n.min(expected - output.len())]);
        }
        resampler.reset();
    }
    Ok(output)
}

/// Public helper used by unit tests and framing utilities.
pub fn frame_mono(samples: &[f32], frame_len: usize) -> Vec<Vec<f32>> {
    if frame_len == 0 {
        return Vec::new();
    }
    samples
        .chunks(frame_len)
        .filter(|c| c.len() == frame_len)
        .map(|c| c.to_vec())
        .collect()
}

/// Downmix then resample a buffer (utility for tests / offline tooling).
pub fn downmix_and_resample(
    interleaved: &[f32],
    channels: usize,
    from_hz: u32,
    to_hz: u32,
) -> Result<Vec<f32>> {
    if from_hz == to_hz {
        return Ok(to_mono(interleaved, channels));
    }
    let mut resampler = build_resampler(from_hz, to_hz)?;
    let mono;
    let input = if channels <= 1 {
        interleaved
    } else {
        mono = to_mono(interleaved, channels);
        &mono
    };
    resample_mono(&mut resampler, input, from_hz, to_hz, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_callbacks_cover_large_multichannel_buffers_and_count_missing_frames() {
        let (mut tx, mut rx) = HeapRb::<f32>::new(2000).split();
        let lost = AtomicU64::new(0);
        let empty = AtomicU64::new(0);
        let input = [3i16, 6, 9].repeat(2002);
        push_mono_frames(&mut tx, &input, 3, &lost, |s| s as f32);
        assert_eq!(lost.load(Ordering::Relaxed), 2);
        let mut output = vec![-1i16; 6004];
        fill_interleaved(&mut rx, &mut output, 3, &empty, |s| s as i16);
        assert!(output[..6000].iter().all(|&s| s == 6));
        assert_eq!(output[6000..], [0; 4]);
        assert_eq!(empty.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn capture_releases_one_vad_frame_at_a_time() {
        // Include the filter startup window. 60 ms of input cannot fill a
        // 100 ms batch, but must release the first two frames immediately.
        let (mut producer, consumer) = HeapRb::<f32>::new(2880).split();
        producer.push_slice(&[0.25; 2880]);
        let running = Arc::new(AtomicBool::new(true));
        let flag = running.clone();
        let (tx, mut rx) = mpsc::channel(CAPTURE_QUEUE_LEN);
        let worker = thread::spawn(move || {
            drain_and_resample(consumer, 48_000, tx, flag, Arc::new(AtomicU64::new(0)))
        });
        let result = tokio::time::timeout(Duration::from_secs(3), async {
            (rx.recv().await, rx.recv().await)
        })
        .await;
        running.store(false, Ordering::Relaxed);
        drop(rx);
        worker.join().unwrap().unwrap();
        let (first, second) = result.unwrap();
        let (first, second) = (first.unwrap(), second.unwrap());
        assert_eq!((first.sequence, second.sequence), (1, 2));
        assert_eq!((first.samples.len(), second.samples.len()), (320, 320));
        assert_eq!(CAPTURE_QUEUE_LEN * CHUNK_SAMPLES, 51_200);
        assert!(second.samples.iter().all(|x| (x - 0.25).abs() < 0.001));
    }

    #[test]
    fn short_and_unaligned_clips_keep_the_end_of_the_signal() {
        for (from, to) in [(22050, 16000), (16000, 48000), (48000, 16000)] {
            let block = (from / 50) as usize;
            for size in [0, 10, block, block + 100, block * 3 - 1] {
                let mut input = vec![0.0; size];
                input[size.saturating_sub(20)..].fill(0.5);
                let pcm = downmix_and_resample(&input, 1, from, to).unwrap();
                assert_eq!(pcm.len(), (size * to as usize).div_ceil(from as usize));
                if size > 0 {
                    assert!(pcm.iter().rev().take(64).any(|s| *s > 0.25));
                }
            }
        }
    }

    #[test]
    fn frame_mono_splits_exact_frames() {
        let samples: Vec<f32> = (0..25).map(|i| i as f32).collect();
        let frames = frame_mono(&samples, 10);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].len(), 10);
        assert_eq!(frames[1][0], 10.0);
    }

    #[test]
    fn resample_48k_to_16k_reduces_length() {
        // ~100 ms of 48 kHz mono sine-ish noise.
        let input: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.01).sin() * 0.2).collect();
        let out = downmix_and_resample(&input, 1, 48_000, 16_000).expect("resample");
        // Expect roughly 1600 samples (+/- resampler latency padding).
        assert!(out.len() > 1000, "got {} samples", out.len());
        assert!(out.len() < 2200, "got {} samples", out.len());
    }

    #[test]
    fn same_rate_passthrough() {
        let input = vec![0.1, -0.2, 0.3];
        let out = downmix_and_resample(&input, 1, 16_000, 16_000).expect("passthrough");
        assert_eq!(out, input);
    }
}
