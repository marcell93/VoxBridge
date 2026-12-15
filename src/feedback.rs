//! User corrections for STT (thumbs up / edit) → shared JSONL Whisper reads as vocab.
//!
//! IMPORTANT: never call `reqwest::blocking` on the egui / Tokio thread — it panics
//! ("Cannot drop a runtime…") and closes the GUI. Label files locally; HTTP notify
//! goes on a plain OS thread.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_PATH: &str = "voxbridge-corrections.jsonl";
const CLIPS_DIR: &str = "voxbridge-clips";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrectionEvent {
    pub ts_unix_ms: u128,
    pub heard: String,
    pub correct: String,
    /// true = user confirmed the STT was right (also useful as vocab seed).
    #[serde(default)]
    pub ok: bool,
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

pub fn corrections_path(config_hint: Option<&str>) -> PathBuf {
    PathBuf::from(config_hint.unwrap_or(DEFAULT_PATH))
}

pub fn append_correction(
    path: impl AsRef<Path>,
    heard: &str,
    correct: &str,
    ok: bool,
) -> std::io::Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    let ev = CorrectionEvent {
        ts_unix_ms: now_ms(),
        heard: heard.trim().to_string(),
        correct: correct.trim().to_string(),
        ok,
    };
    writeln!(file, "{}", serde_json::to_string(&ev).unwrap_or_default())?;
    file.flush()?;
    Ok(())
}

/// Last N corrected phrases for Whisper prompt / GUI.
pub fn load_recent_corrections(path: impl AsRef<Path>, limit: usize) -> Vec<CorrectionEvent> {
    let Ok(file) = File::open(path.as_ref()) else {
        return Vec::new();
    };
    let mut rows: Vec<CorrectionEvent> = BufReader::new(file)
        .lines()
        .filter_map(|l| l.ok())
        .filter_map(|l| serde_json::from_str(&l).ok())
        .collect();
    if rows.len() > limit {
        rows = rows.split_off(rows.len() - limit);
    }
    rows
}

fn last_clip_id() -> Option<String> {
    let path = Path::new(CLIPS_DIR).join("last_clip.txt");
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Update the latest clip JSON on disk (safe on the UI thread).
pub fn label_last_clip_file(correct: &str, ok: bool) -> Result<String, String> {
    let clip_id = last_clip_id().ok_or_else(|| "no clip".to_string())?;
    let json_path = Path::new(CLIPS_DIR).join(format!("{clip_id}.json"));
    let raw = std::fs::read_to_string(&json_path).map_err(|e| e.to_string())?;
    let mut row: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    if let Some(obj) = row.as_object_mut() {
        obj.insert("correct".into(), Value::String(correct.trim().to_string()));
        obj.insert("labeled".into(), Value::Bool(true));
        obj.insert("ok".into(), Value::Bool(ok));
        obj.insert(
            "labeled_ts".into(),
            Value::Number(serde_json::Number::from(now_ms() as u64)),
        );
    }
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&row).unwrap_or(raw),
    )
    .map_err(|e| e.to_string())?;
    Ok(clip_id)
}

/// Label clip on disk + notify Whisper from a **plain** OS thread (never panics the GUI).
pub fn label_whisper_clip(correct: &str, ok: bool) -> Result<(), String> {
    let clip_id = label_last_clip_file(correct, ok).unwrap_or_default();
    let correct = correct.to_string();
    std::thread::Builder::new()
        .name("vox-label".into())
        .spawn(move || {
            // Must not run on the egui/Tokio thread.
            let body = serde_json::json!({
                "correct": correct,
                "ok": ok,
                "clip_id": if clip_id.is_empty() { Value::Null } else { Value::String(clip_id) },
            });
            let client = match reqwest::blocking::Client::builder()
                .timeout(std::time::Duration::from_secs(3))
                .build()
            {
                Ok(c) => c,
                Err(_) => return,
            };
            let _ = client
                .post("http://127.0.0.1:8080/v1/label")
                .json(&body)
                .send();
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}
