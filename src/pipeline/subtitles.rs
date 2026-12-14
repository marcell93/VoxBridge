//! JSONL + SRT subtitle writers for live translated captions.

use crate::controls::FeatureControls;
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
            PipelineEvent::Error { direction, message } => SubtitleRecord {
                ts_ms,
                kind: "error",
                direction: direction.as_str(),
                text: Some(message.as_str()),
                vad_ms: None,
                stt_ms: None,
                translate_ms: None,
                tts_ms: None,
                total_ms: None,
                partial: false,
            },
            PipelineEvent::Stage {
                direction,
                detail,
                elapsed_ms,
                ..
            } => SubtitleRecord {
                ts_ms,
                kind: "stage",
                direction: direction.as_str(),
                text: Some(detail.as_str()),
                vad_ms: None,
                stt_ms: None,
                translate_ms: None,
                tts_ms: None,
                total_ms: Some(*elapsed_ms),
                partial: false,
            },
        };

        serde_json::to_writer(&mut self.file, &record).context("serialize subtitle record")?;
        self.file.write_all(b"\n").context("write subtitle newline")?;
        Ok(())
    }
}

/// Simple SRT writer for translated captions (approx timestamps from wall clock).
pub struct SrtWriter {
    path: PathBuf,
    file: File,
    index: u32,
    session_start_ms: u64,
}

impl SrtWriter {
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("create srt dir {}", parent.display()))?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("open srt {}", path.display()))?;
        let session_start_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        Ok(Self {
            path,
            file,
            index: 0,
            session_start_ms,
        })
    }

    pub fn write_cue(&mut self, text: &str, hold_ms: u64) -> Result<()> {
        if text.trim().is_empty() {
            return Ok(());
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let start = now.saturating_sub(self.session_start_ms);
        let end = start + hold_ms.max(1_500);
        self.index += 1;
        writeln!(self.file, "{}", self.index)?;
        writeln!(
            self.file,
            "{} --> {}",
            format_srt_time(start),
            format_srt_time(end)
        )?;
        writeln!(self.file, "{text}")?;
        writeln!(self.file)?;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn format_srt_time(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let minutes = (ms / 60_000) % 60;
    let seconds = (ms / 1_000) % 60;
    let millis = ms % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}")
}

/// Spawn a task that mirrors pipeline events into JSONL (and optional SRT) when enabled.
pub fn spawn_subtitle_logger(
    jsonl_path: Option<PathBuf>,
    srt_path: Option<PathBuf>,
    controls: FeatureControls,
    mut events: broadcast::Receiver<PipelineEvent>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut jsonl = match jsonl_path {
            Some(path) => match SubtitleLog::create(&path) {
                Ok(l) => {
                    tracing::info!(path = %l.path().display(), "subtitle JSONL log enabled");
                    Some(l)
                }
                Err(err) => {
                    tracing::error!(error = %err, "subtitle JSONL open failed");
                    None
                }
            },
            None => None,
        };

        let mut srt = match srt_path {
            Some(path) => match SrtWriter::create(&path) {
                Ok(s) => {
                    tracing::info!(path = %s.path().display(), "subtitle SRT log enabled");
                    Some(s)
                }
                Err(err) => {
                    tracing::error!(error = %err, "subtitle SRT open failed");
                    None
                }
            },
            None => None,
        };

        while let Ok(ev) = events.recv().await {
            if !controls.master() || !controls.subtitles() {
                continue;
            }

            if let Some(log) = jsonl.as_mut() {
                if let Err(err) = log.write_event(&ev) {
                    tracing::warn!(error = %err, "subtitle JSONL write failed");
                }
            }

            if let (Some(writer), PipelineEvent::Translation { text, .. }) = (srt.as_mut(), &ev) {
                if let Err(err) = writer.write_cue(text, 2_500) {
                    tracing::warn!(error = %err, "subtitle SRT write failed");
                }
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

    #[test]
    fn srt_time_format() {
        assert_eq!(format_srt_time(3_661_234), "01:01:01,234");
    }
}
