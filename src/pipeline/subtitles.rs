//! JSONL subtitle / event log writer for live call transcripts.

use crate::pipeline::orchestrator::{PipelineDirection, PipelineEvent};
use anyhow::{Context, Result};
use serde::Serialize;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

#[derive(Debug, Serialize)]
struct SubtitleRecord<'a> {
    ts_ms: u64,
    kind: &'a str,
    direction: &'a str,
    text: Option<&'a str>,
    vad_ms: Option<u128>,
    stt_ms: Option<u128>,
    translate_ms: Option<u128>,
    tts_ms: Option<u128>,
    total_ms: Option<u128>,
    partial: bool,
}

/// Append-only JSONL logger for pipeline events.
pub struct SubtitleLog {
    path: PathBuf,
    file: File,
}

impl SubtitleLog {
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("create subtitle log dir {}", parent.display()))?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("open subtitle log {}", path.display()))?;
        Ok(Self { path, file })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write_event(&mut self, event: &PipelineEvent) -> Result<()> {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let record = match event {
            PipelineEvent::Transcript { direction, text } => SubtitleRecord {
                ts_ms,
                kind: "transcript",
                direction: direction.as_str(),
                text: Some(text),
                vad_ms: None,
                stt_ms: None,
                translate_ms: None,
                tts_ms: None,
                total_ms: None,
                partial: false,
            },
            PipelineEvent::PartialTranscript { direction, text } => SubtitleRecord {
                ts_ms,
                kind: "partial_transcript",
                direction: direction.as_str(),
                text: Some(text),
                vad_ms: None,
                stt_ms: None,
                translate_ms: None,
                tts_ms: None,
                total_ms: None,
                partial: true,
            },
            PipelineEvent::Translation { direction, text } => SubtitleRecord {
                ts_ms,
                kind: "translation",
                direction: direction.as_str(),
                text: Some(text),
                vad_ms: None,
                stt_ms: None,
                translate_ms: None,
                tts_ms: None,
                total_ms: None,
                partial: false,
            },
            PipelineEvent::Latency {
                direction,
                vad_ms,
                stt_ms,
                translate_ms,
                tts_ms,
                total_ms,
            } => SubtitleRecord {
                ts_ms,
                kind: "latency",
                direction: direction.as_str(),
                text: None,
                vad_ms: Some(*vad_ms),
                stt_ms: Some(*stt_ms),
                translate_ms: Some(*translate_ms),
                tts_ms: Some(*tts_ms),
                total_ms: Some(*total_ms),
                partial: false,
            },
        };

        serde_json::to_writer(&mut self.file, &record).context("serialize subtitle record")?;
        self.file.write_all(b"\n").context("write subtitle newline")?;
        Ok(())
    }
}

/// Spawn a task that mirrors pipeline events into a JSONL file.
pub fn spawn_subtitle_logger(
    path: PathBuf,
    mut events: broadcast::Receiver<PipelineEvent>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut log = match SubtitleLog::create(&path) {
            Ok(l) => l,
            Err(err) => {
                tracing::error!(error = %err, path = %path.display(), "subtitle log open failed");
                return;
            }
        };
        tracing::info!(path = %log.path().display(), "subtitle JSONL log enabled");
        while let Ok(ev) = events.recv().await {
            if let Err(err) = log.write_event(&ev) {
                tracing::warn!(error = %err, "subtitle log write failed");
            }
        }
    })
}

/// Format a console line for a partial transcript.
pub fn format_partial(direction: PipelineDirection, text: &str) -> String {
    format!("[{}] STT~ {text}", direction.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_jsonl_line() {
        let dir = tempfile::tempdir().expect("tmp");
        let path = dir.path().join("subs.jsonl");
        let mut log = SubtitleLog::create(&path).expect("create");
        log.write_event(&PipelineEvent::Transcript {
            direction: PipelineDirection::Outbound,
            text: "hello".into(),
        })
        .expect("write");
        let raw = std::fs::read_to_string(&path).expect("read");
        assert!(raw.contains("\"hello\""));
        assert!(raw.contains("transcript"));
    }
}
