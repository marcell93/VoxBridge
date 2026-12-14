//! Inbound audio mixer with ducking / mute of the original call while TTS plays.
//!
//! Runs on a Tokio task (never inside a `cpal` callback). Original call audio and
//! translated TTS share the headphone output with configurable attenuation.

use crate::config::DuckingConfig;
use std::collections::VecDeque;
use tokio::sync::mpsc;

/// Mix original inbound PCM with TTS PCM using ducking rules.
#[derive(Debug, Clone)]
pub struct DuckingMixer {
    /// Gain applied to original audio while TTS samples remain (0.0–1.0).
    duck_factor: f32,
    /// If true, original is fully muted whenever TTS is playing.
    mute_original: bool,
    /// If true, pass original call audio to headphones when TTS is idle.
    pass_through_original: bool,
    /// Pending TTS samples at pipeline sample rate.
    tts_queue: VecDeque<f32>,
}

impl DuckingMixer {
    pub fn new(config: &DuckingConfig) -> Self {
        let duck_factor = if config.mute_original {
            0.0
        } else {
            config.factor.clamp(0.0, 1.0)
        };
        Self {
            duck_factor,
            mute_original: config.mute_original,
            pass_through_original: config.pass_through_original,
            tts_queue: VecDeque::with_capacity(16_000),
        }
    }

    /// Queue synthesized speech for playback (mixed ahead of / over original).
    pub fn push_tts(&mut self, samples: &[f32]) {
        self.tts_queue.extend(samples.iter().copied());
    }

    pub fn tts_pending(&self) -> usize {
        self.tts_queue.len()
    }

    pub fn is_tts_playing(&self) -> bool {
        !self.tts_queue.is_empty()
    }

    /// Mix one mono chunk of original call audio with any queued TTS.
    ///
    /// Returns the samples that should go to the headphone output device.
    pub fn mix_original_chunk(&mut self, original: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(original.len());
        for &sample in original {
            let tts = self.tts_queue.pop_front();
            let mixed = match tts {
                Some(tts_sample) => {
                    let gain = if self.mute_original {
                        0.0
                    } else {
                        self.duck_factor
                    };
                    (sample * gain) + tts_sample
                }
                None => {
                    if self.pass_through_original {
                        sample
                    } else {
                        0.0
                    }
                }
            };
            out.push(mixed.clamp(-1.0, 1.0));
        }

        // If TTS remains after original chunk ended, flush remaining TTS alone
        // so translations are not stuck behind silence gaps in capture.
        // (Caller may also drain via `drain_tts_only`.)
        out
    }

    /// Drain up to `max_samples` of remaining TTS when original is quiet/idle.
    pub fn drain_tts_only(&mut self, max_samples: usize) -> Vec<f32> {
        let n = self.tts_queue.len().min(max_samples);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(s) = self.tts_queue.pop_front() {
                out.push(s.clamp(-1.0, 1.0));
            }
        }
        out
    }
}

/// Spawn a mixer task: original chunks + TTS chunks → mixed headphone PCM.
pub fn spawn_ducking_mixer(
    config: DuckingConfig,
    mut original_rx: mpsc::Receiver<Vec<f32>>,
    mut tts_rx: mpsc::Receiver<Vec<f32>>,
    mixed_tx: mpsc::Sender<Vec<f32>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut mixer = DuckingMixer::new(&config);
        loop {
            tokio::select! {
                biased;
                tts = tts_rx.recv() => {
                    match tts {
                        Some(samples) => mixer.push_tts(&samples),
                        None if original_rx.is_closed() => break,
                        None => {}
                    }
                }
                original = original_rx.recv() => {
                    match original {
                        Some(chunk) => {
                            let mixed = mixer.mix_original_chunk(&chunk);
                            if mixed_tx.send(mixed).await.is_err() {
                                break;
                            }
                            // Flush leftover TTS so dubbing continues after speech pauses.
                            while mixer.is_tts_playing() {
                                // Opportunistically check for more TTS without blocking long.
                                while let Ok(more) = tts_rx.try_recv() {
                                    mixer.push_tts(&more);
                                }
                                // Only drain TTS-only when we are not about to get more original soon.
                                // Drain a 100 ms block at a time.
                                let block = mixer.drain_tts_only(1_600);
                                if block.is_empty() {
                                    break;
                                }
                                if mixed_tx.send(block).await.is_err() {
                                    return;
                                }
                            }
                        }
                        None => {
                            // Capture ended: flush remaining TTS then exit.
                            while let Ok(more) = tts_rx.try_recv() {
                                mixer.push_tts(&more);
                            }
                            let rest = mixer.drain_tts_only(usize::MAX);
                            if !rest.is_empty() {
                                let _ = mixed_tx.send(rest).await;
                            }
                            break;
                        }
                    }
                }
            }
        }
        tracing::info!("ducking mixer stopped");
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DuckingConfig;

    fn cfg(factor: f32, mute: bool, pass: bool) -> DuckingConfig {
        DuckingConfig {
            factor,
            mute_original: mute,
            pass_through_original: pass,
        }
    }

    #[test]
    fn pass_through_when_no_tts() {
        let mut m = DuckingMixer::new(&cfg(0.2, false, true));
        let out = m.mix_original_chunk(&[0.5, -0.5]);
        assert_eq!(out, vec![0.5, -0.5]);
    }

    #[test]
    fn silence_original_when_pass_through_disabled() {
        let mut m = DuckingMixer::new(&cfg(0.2, false, false));
        let out = m.mix_original_chunk(&[0.5, -0.5]);
        assert_eq!(out, vec![0.0, 0.0]);
    }

    #[test]
    fn ducks_original_while_tts_plays() {
        let mut m = DuckingMixer::new(&cfg(0.5, false, true));
        m.push_tts(&[0.2, 0.2]);
        let out = m.mix_original_chunk(&[1.0, 1.0, 1.0]);
        assert!((out[0] - 0.7).abs() < 1e-5); // 1.0*0.5 + 0.2
        assert!((out[1] - 0.7).abs() < 1e-5);
        assert!((out[2] - 1.0).abs() < 1e-5); // TTS exhausted → full original
    }

    #[test]
    fn mute_original_during_tts() {
        let mut m = DuckingMixer::new(&cfg(0.5, true, true));
        m.push_tts(&[0.3]);
        let out = m.mix_original_chunk(&[1.0, 0.8]);
        assert!((out[0] - 0.3).abs() < 1e-5);
        assert!((out[1] - 0.8).abs() < 1e-5);
    }
}
