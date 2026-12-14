//! Lightweight DSP helpers applied outside real-time audio callbacks.

/// Apply linear gain and a soft tanh limiter to keep peaks in [-1, 1].
pub fn apply_gain_and_limit(samples: &mut [f32], gain: f32, limiter: bool) {
    let g = gain.max(0.0);
    if (g - 1.0).abs() < f32::EPSILON && !limiter {
        return;
    }
    for s in samples.iter_mut() {
        let mut v = *s * g;
        if limiter {
            // Soft clip: tanh keeps harmonics milder than hard clip.
            v = v.tanh();
        } else {
            v = v.clamp(-1.0, 1.0);
        }
        *s = v;
    }
}

/// Peak absolute amplitude of a buffer.
pub fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()))
}

/// Normalize so peak matches `target_peak` (no-op if silent or already quieter).
pub fn normalize_peak(samples: &mut [f32], target_peak: f32) {
    let p = peak(samples);
    if p < 1e-6 || target_peak <= 0.0 {
        return;
    }
    let scale = target_peak / p;
    if scale >= 1.0 {
        return;
    }
    for s in samples.iter_mut() {
        *s *= scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gain_scales_samples() {
        let mut s = vec![0.1, -0.2];
        apply_gain_and_limit(&mut s, 2.0, false);
        assert!((s[0] - 0.2).abs() < 1e-6);
        assert!((s[1] + 0.4).abs() < 1e-6);
    }

    #[test]
    fn limiter_bounds_hot_signal() {
        let mut s = vec![5.0, -5.0];
        apply_gain_and_limit(&mut s, 1.0, true);
        assert!(s[0] < 1.0);
        assert!(s[1] > -1.0);
    }

    #[test]
    fn normalize_reduces_peak() {
        let mut s = vec![0.0, 0.8, -0.8];
        normalize_peak(&mut s, 0.4);
        assert!((peak(&s) - 0.4).abs() < 1e-5);
    }
}
