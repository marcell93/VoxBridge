//! Runtime feature toggles shared between the GUI / CLI and audio pipelines.
//!
//! All flags are lock-free atomics so audio workers can read them without
//! blocking. The GUI (or future tray menu) flips these while the bridge runs.

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// Snapshot of user-facing feature switches (also used in `voxbridge.toml`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FeatureDefaults {
    /// Speak translated audio into the call / headphones.
    #[serde(default = "default_true")]
    pub audio_translation: bool,
    /// Append call transcripts into a notes file.
    #[serde(default = "default_true")]
    pub notes: bool,
    /// Also store a translated version of each note entry.
    #[serde(default = "default_true")]
    pub notes_translation: bool,
    /// Emit translated subtitles (console / JSONL / SRT).
    #[serde(default = "default_true")]
    pub subtitles: bool,
}

fn default_true() -> bool {
    true
}

impl Default for FeatureDefaults {
    fn default() -> Self {
        Self {
            audio_translation: true,
            notes: true,
            notes_translation: true,
            subtitles: true,
        }
    }
}

/// Live, shareable feature switches.
#[derive(Debug, Clone)]
pub struct FeatureControls {
    inner: Arc<FeatureControlsInner>,
}

#[derive(Debug)]
struct FeatureControlsInner {
    /// Master power: when false, pipelines skip speech processing.
    master: AtomicBool,
    audio_generation: AtomicU64,
    audio_translation: AtomicBool,
    notes: AtomicBool,
    notes_translation: AtomicBool,
    subtitles: AtomicBool,
}

impl FeatureControls {
    pub fn new(defaults: &FeatureDefaults) -> Self {
        Self {
            inner: Arc::new(FeatureControlsInner {
                master: AtomicBool::new(false),
                audio_generation: AtomicU64::new(0),
                audio_translation: AtomicBool::new(defaults.audio_translation),
                notes: AtomicBool::new(defaults.notes),
                notes_translation: AtomicBool::new(defaults.notes_translation),
                subtitles: AtomicBool::new(defaults.subtitles),
            }),
        }
    }

    pub fn from_defaults() -> Self {
        Self::new(&FeatureDefaults::default())
    }

    // --- master ---
    pub fn master(&self) -> bool {
        self.inner.master.load(Ordering::Relaxed)
    }

    pub fn set_master(&self, on: bool) {
        if self.inner.master.load(Ordering::Acquire) != on {
            self.inner.audio_generation.fetch_add(1, Ordering::AcqRel);
            self.inner.master.store(on, Ordering::Release);
        }
    }

    /// True when the engine is on and at least one consumer feature is enabled.
    pub fn processing_enabled(&self) -> bool {
        self.master()
            && (self.audio_translation() || self.notes() || self.subtitles())
    }

    // --- audio translation ---
    pub fn audio_translation(&self) -> bool {
        self.inner.audio_translation.load(Ordering::Relaxed)
    }

    pub fn set_audio_translation(&self, on: bool) {
        if self.inner.audio_translation.load(Ordering::Acquire) != on {
            self.inner.audio_generation.fetch_add(1, Ordering::AcqRel);
            self.inner.audio_translation.store(on, Ordering::Release);
        }
    }

    pub(crate) fn audio_generation(&self) -> u64 {
        self.inner.audio_generation.load(Ordering::Acquire)
    }

    // --- notes ---
    pub fn notes(&self) -> bool {
        self.inner.notes.load(Ordering::Relaxed)
    }

    pub fn set_notes(&self, on: bool) {
        self.inner.notes.store(on, Ordering::Relaxed);
    }

    pub fn notes_translation(&self) -> bool {
        self.inner.notes_translation.load(Ordering::Relaxed)
    }

    pub fn set_notes_translation(&self, on: bool) {
        self.inner.notes_translation.store(on, Ordering::Relaxed);
    }

    // --- subtitles ---
    pub fn subtitles(&self) -> bool {
        self.inner.subtitles.load(Ordering::Relaxed)
    }

    pub fn set_subtitles(&self, on: bool) {
        self.inner.subtitles.store(on, Ordering::Relaxed);
    }

    /// Snapshot for GUI display / logging.
    pub fn snapshot(&self) -> FeatureSnapshot {
        FeatureSnapshot {
            master: self.master(),
            audio_translation: self.audio_translation(),
            notes: self.notes(),
            notes_translation: self.notes_translation(),
            subtitles: self.subtitles(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureSnapshot {
    pub master: bool,
    pub audio_translation: bool,
    pub notes: bool,
    pub notes_translation: bool,
    pub subtitles: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn processing_requires_master_and_consumer() {
        let c = FeatureControls::from_defaults();
        assert!(!c.processing_enabled());
        c.set_master(true);
        assert!(c.processing_enabled());
        c.set_audio_translation(false);
        c.set_notes(false);
        c.set_subtitles(false);
        assert!(!c.processing_enabled());
        c.set_subtitles(true);
        assert!(c.processing_enabled());
    }
}
