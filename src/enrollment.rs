//! Voice enrollment / calibration: user reads known phrases so we learn their speech.
//!
//! This does **not** fine-tune Whisper weights live. It:
//! - Collects gold-labeled audio (expected text) into `voxbridge-clips` via corrections
//! - Builds a personal prompt vocabulary file Whisper already reloads
//! - Suggests a VAD energy threshold from measured speech levels
//! - Tracks a readiness score so the UI can say "ya te entiendo lo suficiente"
//!
//! Heavy weight training (if enabled) runs only in `voice_trainer_worker.py`, never
//! inside the call path.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Phrases covering common call vocabulary + phonetics (Spanish).
pub const ENROLLMENT_PHRASES: &[&str] = &[
    "Hola, ¿todo bien?",
    "Hace tremendo calor hoy",
    "Te parece si deployamos esto hoy",
    "No funciona, hay que revisarlo",
    "Uno, dos, tres, cuatro, cinco",
    "Tengo una reunión por Slack",
    "Voy a mandar el pull request",
    "Me parece que hay que hacerlo más rápido",
    "¿Podés repetir eso por favor?",
    "Gracias, hablamos mañana",
    "El servicio está en producción",
    "Necesito más tiempo para terminarlo",
];

/// How many good matches before we consider the voice "calibrated enough".
pub const READY_AFTER_GOOD: usize = 8;
/// Similarity threshold (0–1) to count a phrase as matched.
pub const MATCH_THRESHOLD: f32 = 0.72;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VoiceProfile {
    pub good_matches: usize,
    pub attempts: usize,
    /// Index into the next *unmastered* search cursor (not used for wrap-around).
    #[serde(default)]
    pub phrase_index: usize,
    pub calibrated: bool,
    /// Suggested VAD threshold from enrollment RMS samples.
    pub suggested_vad_threshold: Option<f32>,
    /// Phrases already matched well — never auto-repeat unless review_mode.
    pub personal_phrases: Vec<String>,
    pub rms_samples: Vec<f32>,
    /// User explicitly asked to re-practice already mastered phrases.
    #[serde(default)]
    pub review_mode: bool,
}

impl VoiceProfile {
    pub fn path() -> PathBuf {
        PathBuf::from("voxbridge-voice-profile.json")
    }

    pub fn load() -> Self {
        let path = Self::path();
        fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> std::io::Result<()> {
        let raw = serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into());
        fs::write(Self::path(), raw)
    }

    fn is_mastered(&self, phrase: &str) -> bool {
        self.personal_phrases.iter().any(|p| p == phrase)
    }

    /// Next phrase the user should read. Skips mastered ones unless `review_mode`.
    pub fn current_phrase(&self) -> Option<&'static str> {
        if ENROLLMENT_PHRASES.is_empty() {
            return None;
        }
        if self.review_mode {
            return Some(ENROLLMENT_PHRASES[self.phrase_index % ENROLLMENT_PHRASES.len()]);
        }
        ENROLLMENT_PHRASES
            .iter()
            .copied()
            .find(|p| !self.is_mastered(p))
    }

    pub fn remaining_new(&self) -> usize {
        ENROLLMENT_PHRASES
            .iter()
            .filter(|p| !self.is_mastered(p))
            .count()
    }

    pub fn all_mastered(&self) -> bool {
        self.remaining_new() == 0
    }

    /// Advance after a good match.
    pub fn advance_after_success(&mut self, expected: &str) {
        if !self.is_mastered(expected) {
            self.personal_phrases.push(expected.to_string());
        }
        if self.review_mode {
            self.phrase_index = self.phrase_index.wrapping_add(1);
        }
    }

    /// Skip current phrase without counting it as mastered (review) or
    /// park it at the end by mastering-without-credit via `deferred_skips`.
    pub fn skip_current(&mut self) {
        if self.review_mode {
            self.phrase_index = self.phrase_index.wrapping_add(1);
            return;
        }
        // Move this phrase to mastered so we don't loop forever; user can review later.
        if let Some(cur) = self.current_phrase() {
            if !self.is_mastered(cur) {
                self.personal_phrases.push(cur.to_string());
            }
        }
    }

    pub fn progress_label(&self) -> String {
        format!(
            "{}/{} frases nuevas · {} aciertos (meta {}){}",
            self.personal_phrases.len(),
            ENROLLMENT_PHRASES.len(),
            self.good_matches,
            READY_AFTER_GOOD,
            if self.review_mode { " · REPASO" } else { "" }
        )
    }

    pub fn readiness_pct(&self) -> f32 {
        (self.good_matches as f32 / READY_AFTER_GOOD as f32).min(1.0)
    }
}

/// Normalized Levenshtein similarity in [0, 1].
pub fn text_similarity(a: &str, b: &str) -> f32 {
    let a = normalize(a);
    let b = normalize(b);
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let dist = levenshtein(&a, &b);
    let max_len = a.chars().count().max(b.chars().count()) as f32;
    (1.0 - dist as f32 / max_len).clamp(0.0, 1.0)
}

fn normalize(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Apply suggested VAD threshold into an existing toml file (best-effort line rewrite).
pub fn persist_vad_threshold(config_path: &Path, threshold: f32) -> std::io::Result<()> {
    let raw = fs::read_to_string(config_path)?;
    let mut out = String::new();
    let mut done = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("energy_threshold") && !done {
            out.push_str(&format!("energy_threshold = {threshold:.4}\n"));
            done = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !done {
        out.push_str(&format!("\n[vad]\nenergy_threshold = {threshold:.4}\n"));
    }
    fs::write(config_path, out)
}

/// Write personal phrases for Whisper prompt reload (same file as GUI corrections).
pub fn append_enrollment_gold(heard: &str, expected: &str) -> std::io::Result<()> {
    crate::feedback::append_correction("voxbridge-corrections.jsonl", heard, expected, false)
}

/// Rebuild `voxbridge-voice-ref.wav` from labeled clips (for voice-clone TTS).
/// Runs on a plain OS thread so the GUI never blocks / panics.
pub fn rebuild_voice_reference_async() {
    std::thread::Builder::new()
        .name("vox-voice-ref".into())
        .spawn(|| {
            let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("scripts/build_voice_reference.py");
            let py = std::env::var("VOXBRIDGE_PYTHON").unwrap_or_else(|_| {
                r"C:\Users\PC\AppData\Local\Python\pythoncore-3.14-64\python.exe".into()
            });
            let _ = std::process::Command::new(py)
                .arg(script)
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .status();
        })
        .ok();
}

/// Whether a usable voice-reference WAV exists (for GUI status).
pub fn voice_reference_status() -> (bool, f32) {
    let path = PathBuf::from("voxbridge-voice-ref.wav");
    if !path.is_file() {
        return (false, 0.0);
    }
    // Duration from meta JSON if present.
    if let Ok(raw) = fs::read_to_string("voxbridge-voice-ref.json") {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            let sec = v
                .get("duration_sec")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0) as f32;
            return (sec >= 3.0, sec);
        }
    }
    (true, 0.0)
}

/// Snapshot for the GUI "cuánto se entrenó" panel.
#[derive(Debug, Clone, Default)]
pub struct TrainingSnapshot {
    pub wav_clips: usize,
    pub labeled_clips: usize,
    pub corrections: usize,
    pub pack_phrases: usize,
    pub good_matches: usize,
    pub attempts: usize,
    pub personal_phrases: usize,
    pub phrase_bank: usize,
    pub calibrated: bool,
    pub finetune_queued: bool,
    pub trainer_state_labeled: usize,
}

impl TrainingSnapshot {
    /// 0–1 composite for a single overall bar (calibration + dataset + pack).
    pub fn overall_pct(&self) -> f32 {
        let calib = (self.good_matches as f32 / READY_AFTER_GOOD as f32).min(1.0);
        let dataset = (self.labeled_clips as f32 / 50.0).min(1.0);
        let pack = (self.pack_phrases as f32 / 20.0).min(1.0);
        (0.45 * calib + 0.40 * dataset + 0.15 * pack).clamp(0.0, 1.0)
    }

    pub fn level_label(&self) -> &'static str {
        let p = self.overall_pct();
        if p < 0.15 {
            "Sin entrenar / recién empieza"
        } else if p < 0.4 {
            "Básico (prompt + pocas frases)"
        } else if p < 0.7 {
            "Intermedio (buen dataset local)"
        } else if !self.finetune_queued {
            "Avanzado (listo para fine-tune de pesos)"
        } else {
            "Avanzado + fine-tune encolado"
        }
    }
}

/// Read clips / pack / corrections from disk (cheap; call from UI tick).
pub fn collect_training_snapshot(profile: &VoiceProfile) -> TrainingSnapshot {
    let clips = PathBuf::from("voxbridge-clips");
    let mut wav_clips = 0usize;
    let mut labeled_clips = 0usize;
    if clips.is_dir() {
        if let Ok(entries) = fs::read_dir(&clips) {
            for ent in entries.flatten() {
                let name = ent.file_name();
                let name = name.to_string_lossy();
                if name.ends_with(".wav") {
                    wav_clips += 1;
                } else if name.ends_with(".json") {
                    if let Ok(raw) = fs::read_to_string(ent.path()) {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                            if v.get("labeled").and_then(|x| x.as_bool()) == Some(true) {
                                labeled_clips += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    let corrections = fs::read_to_string("voxbridge-corrections.jsonl")
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0);

    let pack_phrases = fs::read_to_string("voxbridge-voice-pack.json")
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("phrases").and_then(|p| p.as_array()).map(|a| a.len()))
        .unwrap_or(0);

    let finetune_queued = clips.join("FINETUNE_REQUESTED").is_file();
    let trainer_state_labeled = fs::read_to_string("voxbridge-trainer-state.json")
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("last_labeled").and_then(|x| x.as_u64()).map(|n| n as usize))
        .unwrap_or(0);

    TrainingSnapshot {
        wav_clips,
        labeled_clips,
        corrections,
        pack_phrases,
        good_matches: profile.good_matches,
        attempts: profile.attempts,
        personal_phrases: profile.personal_phrases.len(),
        phrase_bank: ENROLLMENT_PHRASES.len(),
        calibrated: profile.calibrated,
        finetune_queued,
        trainer_state_labeled,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_phrases_score_high() {
        let s = text_similarity("Hace tremendo calor hoy", "hace tremendo calor hoy");
        assert!(s > 0.95);
    }

    #[test]
    fn different_phrases_score_low() {
        let s = text_similarity("Hace tremendo calor", "Acceder el tremendo valor");
        assert!(s < 0.7);
    }

    #[test]
    fn does_not_repeat_mastered_without_review() {
        let mut p = VoiceProfile::default();
        for phrase in ENROLLMENT_PHRASES {
            p.personal_phrases.push((*phrase).to_string());
        }
        assert!(p.all_mastered());
        assert!(p.current_phrase().is_none());
        p.review_mode = true;
        assert!(p.current_phrase().is_some());
    }
}
