//! Append-only JSONL trace for live call timing / debugging.
//!
//! One object per line. Safe to open in an editor while the engine runs.

use serde::Serialize;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static UTTERANCE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Process-wide trace sink (optional).
static TRACE: Mutex<Option<TraceLog>> = Mutex::new(None);

#[derive(Debug)]
pub struct TraceLog {
    file: File,
    path: PathBuf,
}

#[derive(Debug, Serialize)]
struct TraceEvent<'a> {
    ts_unix_ms: u128,
    utt_id: u64,
    direction: &'a str,
    stage: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    translation: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ms: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rms: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    extra: Option<&'a str>,
}

impl TraceLog {
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self { file, path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn write_event(&mut self, ev: &TraceEvent<'_>) {
        if let Ok(line) = serde_json::to_string(ev) {
            let _ = writeln!(self.file, "{line}");
            let _ = self.file.flush();
        }
    }
}

/// Install the global trace file (call once at session start).
pub fn init_trace(path: impl AsRef<Path>) -> std::io::Result<PathBuf> {
    let log = TraceLog::open(path)?;
    let path = log.path().to_path_buf();
    *TRACE.lock().unwrap_or_else(|e| e.into_inner()) = Some(log);
    tracing::info!(path = %path.display(), "trace log opened");
    Ok(path)
}

pub fn close_trace() {
    *TRACE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub fn next_utt_id() -> u64 {
    UTTERANCE_SEQ.fetch_add(1, Ordering::Relaxed)
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn emit(
    utt_id: u64,
    direction: &str,
    stage: &str,
    detail: Option<&str>,
    text: Option<&str>,
    translation: Option<&str>,
    ms: Option<u128>,
    audio_ms: Option<u32>,
    rms: Option<f32>,
    extra: Option<&str>,
) {
    let mut guard = match TRACE.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if let Some(log) = guard.as_mut() {
        log.write_event(&TraceEvent {
            ts_unix_ms: now_ms(),
            utt_id,
            direction,
            stage,
            detail,
            text,
            translation,
            ms,
            audio_ms,
            rms,
            extra,
        });
    }
}

pub fn stage_speech_start(utt_id: u64, direction: &str, rms: f32) {
    emit(
        utt_id,
        direction,
        "1_speech_start",
        Some("listening"),
        None,
        None,
        None,
        None,
        Some(rms),
        None,
    );
}

pub fn stage_speech_end(utt_id: u64, direction: &str, spoke_ms: u128, audio_ms: u32, rms: f32) {
    emit(
        utt_id,
        direction,
        "1_speech_end",
        Some("pause detected → STT"),
        None,
        None,
        Some(spoke_ms),
        Some(audio_ms),
        Some(rms),
        None,
    );
}

pub fn stage_stt(utt_id: u64, direction: &str, ms: u128, text: &str, audio_ms: u32) {
    emit(
        utt_id,
        direction,
        "2_stt",
        None,
        Some(text),
        None,
        Some(ms),
        Some(audio_ms),
        None,
        None,
    );
}

pub fn stage_translate(utt_id: u64, direction: &str, ms: u128, src: &str, dst: &str) {
    emit(
        utt_id,
        direction,
        "3_translate",
        None,
        Some(src),
        Some(dst),
        Some(ms),
        None,
        None,
        None,
    );
}

pub fn stage_tts_sent(utt_id: u64, direction: &str, ms: u128, text: &str, pcm_samples: usize) {
    let extra = format!("pcm_samples={pcm_samples}");
    emit(
        utt_id,
        direction,
        "4_tts_sent",
        Some("TTS audio ready for playback"),
        Some(text),
        None,
        Some(ms),
        None,
        None,
        Some(extra.as_str()),
    );
}

pub fn stage_done(
    utt_id: u64,
    direction: &str,
    speak_ms: u128,
    stt_ms: u128,
    mt_ms: u128,
    tts_ms: u128,
    after_pause_ms: u128,
    transcript: &str,
    translation: &str,
) {
    let summary = format!(
        "speak={speak_ms}ms stt={stt_ms}ms mt={mt_ms}ms tts={tts_ms}ms after_pause={after_pause_ms}ms"
    );
    emit(
        utt_id,
        direction,
        "5_done",
        Some(summary.as_str()),
        Some(transcript),
        Some(translation),
        Some(after_pause_ms),
        None,
        None,
        None,
    );
}

pub fn stage_error(utt_id: u64, direction: &str, message: &str) {
    emit(
        utt_id,
        direction,
        "error",
        Some(message),
        None,
        None,
        None,
        None,
        None,
        None,
    );
}
