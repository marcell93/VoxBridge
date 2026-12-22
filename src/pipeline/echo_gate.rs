//! Half-duplex echo gate shared between outbound and inbound pipelines.
//!
//! When one side is actively playing TTS into a virtual/physical device, the
//! opposite capture path can ignore speech frames for a short hold time so the
//! bridge does not translate its own output (feedback / echo loops in Slack
//! Huddles and Teams).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Shared cross-pipeline gate state (lock-free atomics).
#[derive(Debug, Clone)]
pub struct EchoGate {
    enabled: bool,
    hold_ms: u64,
    origin: Instant,
    outbound_tts_until_ms: Arc<AtomicU64>,
    inbound_tts_until_ms: Arc<AtomicU64>,
    outbound_speaking: Arc<AtomicBool>,
    inbound_speaking: Arc<AtomicBool>,
}

impl EchoGate {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            hold_ms: 0,
            origin: Instant::now(),
            outbound_tts_until_ms: Arc::new(AtomicU64::new(0)),
            inbound_tts_until_ms: Arc::new(AtomicU64::new(0)),
            outbound_speaking: Arc::new(AtomicBool::new(false)),
            inbound_speaking: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn new(enabled: bool, hold_ms: u64) -> Self {
        Self {
            enabled,
            hold_ms,
            origin: Instant::now(),
            outbound_tts_until_ms: Arc::new(AtomicU64::new(0)),
            inbound_tts_until_ms: Arc::new(AtomicU64::new(0)),
            outbound_speaking: Arc::new(AtomicBool::new(false)),
            inbound_speaking: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Mark that outbound TTS started; blocks inbound capture for hold + duration.
    pub fn notify_outbound_tts(&self, tts_duration: Duration) {
        if !self.enabled {
            return;
        }
        let until = millis(self.origin.elapsed())
            .saturating_add(self.hold_ms.saturating_add(millis(tts_duration)));
        self.outbound_tts_until_ms
            .fetch_max(until, Ordering::Relaxed);
    }

    /// Mark that inbound TTS started; blocks outbound capture for hold + duration.
    pub fn notify_inbound_tts(&self, tts_duration: Duration) {
        if !self.enabled {
            return;
        }
        let until = millis(self.origin.elapsed())
            .saturating_add(self.hold_ms.saturating_add(millis(tts_duration)));
        self.inbound_tts_until_ms
            .fetch_max(until, Ordering::Relaxed);
    }

    pub fn set_outbound_speaking(&self, speaking: bool) {
        self.outbound_speaking.store(speaking, Ordering::Relaxed);
    }

    pub fn set_inbound_speaking(&self, speaking: bool) {
        self.inbound_speaking.store(speaking, Ordering::Relaxed);
    }

    /// True when inbound capture should ignore speech (outbound TTS / hold active).
    pub fn block_inbound_capture(&self) -> bool {
        if !self.enabled {
            return false;
        }
        millis(self.origin.elapsed()) < self.outbound_tts_until_ms.load(Ordering::Relaxed)
    }

    /// True when outbound capture should ignore speech (inbound TTS / hold active).
    pub fn block_outbound_capture(&self) -> bool {
        if !self.enabled {
            return false;
        }
        millis(self.origin.elapsed()) < self.inbound_tts_until_ms.load(Ordering::Relaxed)
    }
}

fn millis(d: Duration) -> u64 {
    d.as_millis() as u64
}

/// Helper for tests with a frozen clock substitute via Instant-based hold.
#[derive(Debug)]
pub struct HoldTimer {
    until: Option<Instant>,
    hold: Duration,
}

impl HoldTimer {
    pub fn new(hold: Duration) -> Self {
        Self { until: None, hold }
    }

    pub fn trip(&mut self, extra: Duration) {
        self.until = Some(Instant::now() + self.hold + extra);
    }

    pub fn blocked(&self) -> bool {
        self.until.map(|t| Instant::now() < t).unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_never_blocks() {
        let g = EchoGate::disabled();
        g.notify_outbound_tts(Duration::from_secs(5));
        assert!(!g.block_inbound_capture());
        assert!(!g.block_outbound_capture());
    }

    #[test]
    fn outbound_tts_blocks_inbound() {
        let g = EchoGate::new(true, 50);
        g.notify_outbound_tts(Duration::from_millis(100));
        assert!(g.block_inbound_capture());
        assert!(!g.block_outbound_capture());
    }

    #[test]
    fn shorter_notification_never_shortens_existing_hold() {
        let g = EchoGate::new(true, 0);
        g.notify_inbound_tts(Duration::from_secs(5));
        let until = g.inbound_tts_until_ms.load(Ordering::Relaxed);
        g.clone().notify_inbound_tts(Duration::from_millis(1));
        assert_eq!(g.inbound_tts_until_ms.load(Ordering::Relaxed), until);
        assert!(g.block_outbound_capture());
    }

    #[test]
    fn hold_timer_blocks_then_releases() {
        let mut t = HoldTimer::new(Duration::from_millis(30));
        assert!(!t.blocked());
        t.trip(Duration::from_millis(0));
        assert!(t.blocked());
        std::thread::sleep(Duration::from_millis(40));
        assert!(!t.blocked());
    }
}
