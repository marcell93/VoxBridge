//! Voice Activity Detection.
//!
//! Energy RMS detector with optional adaptive noise-floor tracking. The trait is
//! ready to be swapped for Silero VAD (ONNX) without changing the orchestrator.

use crate::config::VadConfig;
use crate::config::PIPELINE_SAMPLE_RATE;

/// Decision returned by a VAD implementation for one frame or utterance window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadDecision {
    Speech,
    Silence,
}

/// Pluggable voice-activity detector.
pub trait VoiceActivityDetector: Send {
    /// Process a mono PCM frame at the pipeline sample rate and return activity.
    fn process_frame(&mut self, samples: &[f32]) -> VadDecision;

    /// Reset internal hangover / state (keeps adaptive noise estimate).
    fn reset(&mut self);

    /// True while hangover keeps the gate open after the last speech frame.
    fn is_active(&self) -> bool;
}

/// RMS energy VAD with configurable threshold, hangover, and optional adaptation.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    /// Static floor from config (used when adaptive is off, or as a minimum).
    base_threshold: f32,
    hangover_frames: u32,
    hangover_remaining: u32,
    frame_len: usize,
    active: bool,
    adaptive: bool,
    /// Exponential moving average of noise RMS.
    noise_floor: f32,
    /// Multiplier over noise floor when adaptive (e.g. 2.5×).
    adaptive_ratio: f32,
    /// EMA coefficient for noise updates (smaller = slower).
    noise_alpha: f32,
}

impl EnergyVad {
    pub fn new(config: &VadConfig) -> Self {
        let frame_len = frames_for_ms(config.frame_ms, PIPELINE_SAMPLE_RATE);
        let hangover_frames = if config.frame_ms == 0 {
            0
        } else {
            config.hangover_ms.div_ceil(config.frame_ms)
        };
        Self {
            base_threshold: config.energy_threshold,
            hangover_frames,
            hangover_remaining: 0,
            frame_len: frame_len.max(1),
            active: false,
            adaptive: config.adaptive,
            noise_floor: config.energy_threshold,
            adaptive_ratio: config.adaptive_ratio.max(1.1),
            noise_alpha: config.noise_alpha.clamp(0.01, 0.5),
        }
    }

    /// Preferred analysis frame length in samples.
    pub fn frame_len(&self) -> usize {
        self.frame_len
    }

    /// Current effective threshold (static or adaptive).
    pub fn effective_threshold(&self) -> f32 {
        if self.adaptive {
            (self.noise_floor * self.adaptive_ratio).max(self.base_threshold)
        } else {
            self.base_threshold
        }
    }

    pub fn noise_floor(&self) -> f32 {
        self.noise_floor
    }

    /// Re-arm hangover so a brief energy dip does not end the utterance early.
    pub fn bump_hangover(&mut self) {
        self.hangover_remaining = self.hangover_frames;
        self.active = true;
    }

    /// Compute RMS energy of a frame.
    pub fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
        (sum_sq / samples.len() as f32).sqrt()
    }
}

impl VoiceActivityDetector for EnergyVad {
    fn process_frame(&mut self, samples: &[f32]) -> VadDecision {
        let energy = Self::rms(samples);
        let threshold = self.effective_threshold();

        if energy >= threshold {
            self.hangover_remaining = self.hangover_frames;
            self.active = true;
            VadDecision::Speech
        } else if self.hangover_remaining > 0 {
            self.hangover_remaining -= 1;
            self.active = true;
            VadDecision::Speech
        } else {
            // Update noise estimate only on confident silence.
            if self.adaptive {
                self.noise_floor =
                    (1.0 - self.noise_alpha) * self.noise_floor + self.noise_alpha * energy;
            }
            self.active = false;
            VadDecision::Silence
        }
    }

    fn reset(&mut self) {
        self.hangover_remaining = 0;
        self.active = false;
    }

    fn is_active(&self) -> bool {
        self.active
    }
}

/// Build the configured VAD implementation.
pub fn build_vad(config: &VadConfig) -> EnergyVad {
    // Silero ONNX will plug in here behind a feature flag later.
    EnergyVad::new(config)
}

fn frames_for_ms(ms: u32, sample_rate: u32) -> usize {
    ((sample_rate as u64 * ms as u64) / 1000) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(threshold: f32, hangover_ms: u32, frame_ms: u32) -> VadConfig {
        VadConfig {
            energy_threshold: threshold,
            hangover_ms,
            frame_ms,
            preroll_ms: 200,
            adaptive: false,
            adaptive_ratio: 2.5,
            noise_alpha: 0.05,
        }
    }

    fn cfg_adaptive(threshold: f32) -> VadConfig {
        VadConfig {
            energy_threshold: threshold,
            hangover_ms: 60,
            frame_ms: 30,
            preroll_ms: 200,
            adaptive: true,
            adaptive_ratio: 2.0,
            noise_alpha: 0.2,
        }
    }

    #[test]
    fn silence_stays_silent() {
        let mut vad = EnergyVad::new(&cfg(0.05, 90, 30));
        let frame = vec![0.001f32; vad.frame_len()];
        assert_eq!(vad.process_frame(&frame), VadDecision::Silence);
        assert!(!vad.is_active());
    }

    #[test]
    fn loud_frame_triggers_speech() {
        let mut vad = EnergyVad::new(&cfg(0.05, 90, 30));
        let frame = vec![0.5f32; vad.frame_len()];
        assert_eq!(vad.process_frame(&frame), VadDecision::Speech);
        assert!(vad.is_active());
    }

    #[test]
    fn hangover_keeps_gate_open() {
        let mut vad = EnergyVad::new(&cfg(0.2, 90, 30));
        let loud = vec![0.9f32; vad.frame_len()];
        let quiet = vec![0.0f32; vad.frame_len()];

        assert_eq!(vad.process_frame(&loud), VadDecision::Speech);
        assert_eq!(vad.process_frame(&quiet), VadDecision::Speech);
        assert_eq!(vad.process_frame(&quiet), VadDecision::Speech);
        assert_eq!(vad.process_frame(&quiet), VadDecision::Speech);
        assert_eq!(vad.process_frame(&quiet), VadDecision::Silence);
        assert!(!vad.is_active());
    }

    #[test]
    fn adaptive_raises_threshold_above_noise() {
        // Base threshold 0.05; train on quieter noise so the adaptive floor rises.
        let mut vad = EnergyVad::new(&cfg_adaptive(0.05));
        let noise = vec![0.03f32; vad.frame_len()];
        for _ in 0..40 {
            assert_eq!(vad.process_frame(&noise), VadDecision::Silence);
        }
        // noise_floor ≈ 0.03 → threshold ≈ max(0.05, 0.06) = 0.06 with ratio 2.0
        assert!(vad.effective_threshold() >= 0.055);
        let mild = vec![0.055f32; vad.frame_len()];
        assert_eq!(vad.process_frame(&mild), VadDecision::Silence);
        let speech = vec![0.2f32; vad.frame_len()];
        assert_eq!(vad.process_frame(&speech), VadDecision::Speech);
    }

    #[test]
    fn rms_of_zeros_is_zero() {
        assert_eq!(EnergyVad::rms(&[0.0, 0.0, 0.0]), 0.0);
    }

    #[test]
    fn rms_of_constant() {
        let rms = EnergyVad::rms(&[0.5, 0.5, 0.5, 0.5]);
        assert!((rms - 0.5).abs() < 1e-6);
    }
}
