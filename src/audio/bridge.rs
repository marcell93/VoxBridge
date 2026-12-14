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
                    let sample =
                        ((2.0 * std::f32::consts::PI * freq_hz * t).sin() * 0.7 * i16::MAX as f32)
                            as i16;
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
                    push_mono_frames(&mut producer, data, channels, &overrun_cb);
                },
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    // Convert on stack-sized chunks without heap alloc in callback:
                    // write into a fixed local buffer then push.
                    const MAX: usize = 4096;
                    let mut buf = [0.0f32; MAX];
                    let n = data.len().min(MAX);
                    for (i, s) in data.iter().take(n).enumerate() {
                        buf[i] = *s as f32 / i16::MAX as f32;
                    }
                    push_mono_frames(&mut producer, &buf[..n], channels, &overrun_cb);
                },
                err_fn,
                None,
            )?,
            SampleFormat::U16 => device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    const MAX: usize = 4096;
                    let mut buf = [0.0f32; MAX];
                    let n = data.len().min(MAX);
                    for (i, s) in data.iter().take(n).enumerate() {
                        buf[i] = (*s as f32 / u16::MAX as f32) * 2.0 - 1.0;
                    }
                    push_mono_frames(&mut producer, &buf[..n], channels, &overrun_cb);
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
        mut pcm_rx: mpsc::Receiver<Vec<f32>>,
        running: Arc<AtomicBool>,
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
                    fill_interleaved(&mut consumer, data, channels, &underrun_cb);
                },
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_output_stream(
                &config,
                move |data: &mut [i16], _| {
                    const MAX: usize = 4096;
                    let mut tmp = [0.0f32; MAX];
                    let n = data.len().min(MAX);
                    fill_interleaved(&mut consumer, &mut tmp[..n], channels, &underrun_cb);
                    for (i, s) in tmp[..n].iter().enumerate() {
                        data[i] = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                    }
                    for s in data.iter_mut().skip(n) {
                        *s = 0;
                    }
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
                            match resample_mono(&mut resampler, &chunk) {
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

fn push_mono_frames<P>(
    producer: &mut P,
    interleaved: &[f32],
    channels: usize,
    overrun: &AtomicU64,
) where
    P: Producer<Item = f32>,
{
    if channels == 0 {
        return;
    }
    // Average channels without allocating: process frame-by-frame.
    let frames = interleaved.len() / channels;
    for frame_idx in 0..frames {
        let base = frame_idx * channels;
        let mut sum = 0.0f32;
        for c in 0..channels {
            sum += interleaved[base + c];
        }
        let mono = sum / channels as f32;
        if producer.try_push(mono).is_err() {
            overrun.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn fill_interleaved<C>(
    consumer: &mut C,
    out: &mut [f32],
    channels: usize,
    underrun: &AtomicU64,
) where
    C: Consumer<Item = f32>,
{
    if channels == 0 {
        out.fill(0.0);
        return;
    }
    let frames = out.len() / channels;
    for frame_idx in 0..frames {
        let sample = match consumer.try_pop() {
            Some(s) => s,
            None => {
                underrun.fetch_add(1, Ordering::Relaxed);
                0.0
            }
        };
        let base = frame_idx * channels;
        for c in 0..channels {
            out[base + c] = sample;
        }
    }
    // Clear any remainder samples.
    let used = frames * channels;
    for s in out.iter_mut().skip(used) {
        *s = 0.0;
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
    let chunk_frames = (PIPELINE_SAMPLE_RATE as usize) / 10; // 100 ms at 16 kHz
    let input_needed = resampler.input_frames_next();
    let mut gather = Vec::with_capacity(input_needed);
    let mut pending_out = Vec::new();
    let mut sequence = 0u64;

    while running.load(Ordering::Relaxed) {
        let mut got_any = false;
        while gather.len() < input_needed {
            match consumer.try_pop() {
                Some(s) => {
                    gather.push(s);
                    got_any = true;
                }
                None => break,
            }
        }

        if gather.len() >= input_needed {
            let to_process: Vec<f32> = gather.drain(..input_needed).collect();
            let resampled = resample_mono(&mut resampler, &to_process)?;
            pending_out.extend(resampled);

            while pending_out.len() >= chunk_frames {
                let chunk: Vec<f32> = pending_out.drain(..chunk_frames).collect();
                sequence = sequence.wrapping_add(1);
                let msg = CapturedChunk {
                    samples: chunk,
                    sample_rate: PIPELINE_SAMPLE_RATE,
                    sequence,
                };
                if chunk_tx.blocking_send(msg).is_err() {
                    return Ok(());
                }
            }
            // Update for next iteration (variable for some resamplers).
            let _ = resampler.input_frames_next();
        } else if !got_any {
            thread::sleep(Duration::from_millis(5));
        }
    }

    let count = overrun.load(Ordering::Relaxed);
    if count > 0 {
        tracing::warn!(overruns = count, "capture overruns detected");
    }
    Ok(())
}

fn build_resampler(from_hz: u32, to_hz: u32) -> Result<SincFixedIn<f32>> {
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

fn resample_mono(resampler: &mut SincFixedIn<f32>, input: &[f32]) -> Result<Vec<f32>> {
    let needed = resampler.input_frames_next();
    if needed == 0 {
        return Ok(Vec::new());
    }
    if input.len() < needed {
        // Pad with silence only for offline/test helpers. Streaming capture
        // always feeds exact `input_frames_next()` windows via the drain loop.
        let mut padded = input.to_vec();
        padded.resize(needed, 0.0);
        let waves = [padded.as_slice()];
        let out = resampler
            .process(&waves, None)
            .context("rubato process (padded)")?;
        return Ok(out.into_iter().next().unwrap_or_default());
    }

    // Process exact windows; any trailing remainder is the caller's responsibility.
    let mut output = Vec::new();
    let mut offset = 0;
    while offset + needed <= input.len() {
        let window = &input[offset..offset + needed];
        let waves = [window];
        let out = resampler
            .process(&waves, None)
            .context("rubato process")?;
        if let Some(ch) = out.into_iter().next() {
            output.extend(ch);
        }
        offset += needed;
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
    let mono = to_mono(interleaved, channels);
    if from_hz == to_hz {
        return Ok(mono);
    }
    let mut resampler = build_resampler(from_hz, to_hz)?;
    resample_mono(&mut resampler, &mono)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let input: Vec<f32> = (0..4800)
            .map(|i| (i as f32 * 0.01).sin() * 0.2)
            .collect();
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
