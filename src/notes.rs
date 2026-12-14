//! Meeting notes: capture transcripts (and optional translations) to Markdown.

use crate::controls::FeatureControls;
use crate::pipeline::{PipelineDirection, PipelineEvent};
use anyhow::{Context, Result};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

/// In-memory + on-disk notes journal for a call session.
#[derive(Debug, Default)]
pub struct NotesJournal {
    entries: Vec<NoteEntry>,
    path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct NoteEntry {
    pub ts_ms: u64,
    pub direction: String,
    pub original: String,
    pub translated: Option<String>,
}

impl NotesJournal {
    pub fn with_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("create notes dir {}", parent.display()))?;
            }
        }
        if !path.exists() {
            let mut f = File::create(&path)
                .with_context(|| format!("create notes file {}", path.display()))?;
            writeln!(f, "# VoxBridge call notes\n").ok();
        }
        Ok(Self {
            entries: Vec::new(),
            path: Some(path),
        })
    }

    pub fn entries(&self) -> &[NoteEntry] {
        &self.entries
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn add(&mut self, direction: PipelineDirection, original: &str, translated: Option<&str>) -> Result<()> {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let entry = NoteEntry {
            ts_ms,
            direction: direction.as_str().to_string(),
            original: original.to_string(),
            translated: translated.map(str::to_string),
        };

        if let Some(path) = &self.path {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .with_context(|| format!("append notes {}", path.display()))?;
            writeln!(f, "## [{}] {}", entry.direction, format_clock(ts_ms))?;
            writeln!(f, "- **Original:** {}", entry.original)?;
            if let Some(tr) = &entry.translated {
                writeln!(f, "- **Translated:** {tr}")?;
            }
            writeln!(f)?;
        }

        self.entries.push(entry);
        Ok(())
    }
}

fn format_clock(ts_ms: u64) -> String {
    let secs = ts_ms / 1000;
    let h = (secs / 3600) % 24;
    let m = (secs / 60) % 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Pending original text waiting for its matching translation event.
#[derive(Debug, Default)]
struct PendingNote {
    direction: Option<PipelineDirection>,
    original: Option<String>,
}

/// Spawn a worker that builds notes from pipeline events according to toggles.
pub fn spawn_notes_worker(
    path: PathBuf,
    controls: FeatureControls,
    mut events: broadcast::Receiver<PipelineEvent>,
    journal: Arc<Mutex<NotesJournal>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        {
            match NotesJournal::with_path(&path) {
                Ok(j) => {
                    if let Ok(mut guard) = journal.lock() {
                        *guard = j;
                    }
                    tracing::info!(path = %path.display(), "notes journal ready");
                }
                Err(err) => {
                    tracing::error!(error = %err, "failed to open notes journal");
                    return;
                }
            }
        }

        let mut pending = PendingNote::default();

        while let Ok(ev) = events.recv().await {
            if !controls.master() || !controls.notes() {
                continue;
            }

            match ev {
                PipelineEvent::Transcript { direction, text } => {
                    if controls.notes_translation() {
                        pending.direction = Some(direction);
                        pending.original = Some(text);
                    } else if let Ok(mut j) = journal.lock() {
                        if let Err(err) = j.add(direction, &text, None) {
                            tracing::warn!(error = %err, "notes append failed");
                        }
                    }
                }
                PipelineEvent::Translation { direction, text } => {
                    if !controls.notes_translation() {
                        continue;
                    }
                    let original = pending
                        .original
                        .take()
                        .filter(|_| pending.direction == Some(direction))
                        .unwrap_or_default();
                    pending.direction = None;
                    if let Ok(mut j) = journal.lock() {
                        let translated = if text.is_empty() { None } else { Some(text.as_str()) };
                        let orig = if original.is_empty() { text.as_str() } else { original.as_str() };
                        if let Err(err) = j.add(direction, orig, translated) {
                            tracing::warn!(error = %err, "notes append failed");
                        }
                    }
                }
                _ => {}
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_markdown_entry() {
        let dir = tempfile::tempdir().expect("tmp");
        let path = dir.path().join("notes.md");
        let mut j = NotesJournal::with_path(&path).expect("create");
        j.add(PipelineDirection::Outbound, "hello", Some("hola"))
            .expect("add");
        let raw = std::fs::read_to_string(&path).expect("read");
        assert!(raw.contains("hello"));
        assert!(raw.contains("hola"));
    }
}
