//! Cross-platform control panel: power button + feature toggles + system tray.
//!
//! Built with `egui` so the same UI runs on Windows, macOS, and Linux.
//! Closing the window hides to the tray; Quit from the tray exits the app.
//! Stop only pauses the engine — it must never tear down the window.

use crate::audio::windows_routing::{
    cable_status, disable_call_mic_override, enable_call_mic_override, CableStatus,
};
use crate::config::Config;
use crate::controls::FeatureControls;
use crate::enrollment::{
    append_enrollment_gold, collect_training_snapshot, persist_vad_threshold,
    rebuild_voice_reference_async, text_similarity, voice_reference_status, TrainingSnapshot,
    VoiceProfile, MATCH_THRESHOLD, READY_AFTER_GOOD,
};
use crate::feedback::{self, corrections_path};
use crate::pipeline::PipelineEvent;
use crate::session::{BridgeSession, SessionMode};
use crate::setup_audio::run_setup_audio;
use eframe::egui::{self, Color32, RichText, Ui, ViewportCommand};
use std::path::PathBuf;
use std::sync::mpsc as std_mpsc;
use tokio::runtime::Runtime;
use tokio::sync::broadcast;
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder, TrayIconEvent};

enum SessionSlot {
    Idle,
    Running(BridgeSession),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrayAction {
    Show,
    Start,
    Stop,
    Quit,
}

struct GuiApp {
    config_path: PathBuf,
    config: Config,
    controls: FeatureControls,
    mode: SessionMode,
    runtime: Runtime,
    session: SessionSlot,
    status: String,
    last_lines: Vec<String>,
    events: Option<broadcast::Receiver<PipelineEvent>>,
    error: Option<String>,
    /// Kept alive for the process lifetime (Windows tray icon).
    _tray: Option<TrayIcon>,
    tray_rx: std_mpsc::Receiver<TrayAction>,
    show_item: MenuItem,
    start_item: MenuItem,
    stop_item: MenuItem,
    quit_item: MenuItem,
    /// When true, the next close request really exits.
    force_quit: bool,
    cable: CableStatus,
    routing_note: String,
    /// Last outbound STT text (for confirm / correct UI).
    last_stt: Option<String>,
    /// Last outbound English translation.
    last_en: Option<String>,
    /// Editable correction when the user marks STT as wrong.
    correction_draft: String,
    feedback_note: String,
    /// Voice enrollment: read phrases until the system "knows" your speech.
    enrollment_active: bool,
    voice_profile: VoiceProfile,
    enrollment_note: String,
    /// Remember audio_translation state to restore after enrollment.
    enrollment_saved_audio_tx: Option<bool>,
    /// Side-process trainer (does not touch the live audio path).
    trainer_child: Option<std::process::Child>,
    trainer_note: String,
    training_snap: TrainingSnapshot,
    training_snap_at: std::time::Instant,
    /// Import audio/video + SRT/VTT as labeled training clips.
    import_media_path: String,
    import_subs_path: String,
    import_note: String,
    import_rx: Option<std_mpsc::Receiver<String>>,
    /// YouTube search → download audio+subs → import (domain vocab, not your voice).
    yt_query: String,
    yt_note: String,
    yt_rx: Option<std_mpsc::Receiver<String>>,
}

impl GuiApp {
    fn new(config_path: PathBuf, config: Config) -> anyhow::Result<Self> {
        let controls = FeatureControls::new(&config.features);
        let runtime = Runtime::new()?;

        let show_item = MenuItem::new("Show VoxBridge", true, None);
        let start_item = MenuItem::new("Start", true, None);
        let stop_item = MenuItem::new("Stop", true, None);
        let quit_item = MenuItem::new("Quit", true, None);

        let menu = Menu::new();
        menu.append(&show_item)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&start_item)?;
        menu.append(&stop_item)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&quit_item)?;

        let (tray_tx, tray_rx) = std_mpsc::channel::<TrayAction>();
        let show_id = show_item.id().clone();
        let start_id = start_item.id().clone();
        let stop_id = stop_item.id().clone();
        let quit_id = quit_item.id().clone();

        // Bridge tray-icon menu clicks onto a channel polled from egui.
        std::thread::spawn(move || {
            let menu_rx = MenuEvent::receiver();
            let tray_icon_rx = TrayIconEvent::receiver();
            loop {
                if let Ok(event) = menu_rx.try_recv() {
                    let action = if event.id == show_id {
                        Some(TrayAction::Show)
                    } else if event.id == start_id {
                        Some(TrayAction::Start)
                    } else if event.id == stop_id {
                        Some(TrayAction::Stop)
                    } else if event.id == quit_id {
                        Some(TrayAction::Quit)
                    } else {
                        None
                    };
                    if let Some(action) = action {
                        let _ = tray_tx.send(action);
                    }
                }
                // Left-click tray icon → show window.
                if let Ok(TrayIconEvent::Click {
                    button: tray_icon::MouseButton::Left,
                    button_state: tray_icon::MouseButtonState::Up,
                    ..
                }) = tray_icon_rx.try_recv()
                {
                    let _ = tray_tx.send(TrayAction::Show);
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        });

        let tray = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("VoxBridge")
            .with_icon(make_tray_icon())
            .build()
            .ok();

        Ok(Self {
            config_path,
            config,
            controls,
            // Outbound-only by default: Slack must own CABLE Output as its mic.
            // Bidirectional would also capture CABLE Output and lock Slack out.
            mode: SessionMode::OutboundOnly,
            runtime,
            session: SessionSlot::Idle,
            status: "Stopped — press Start to begin.".into(),
            last_lines: Vec::new(),
            events: None,
            error: None,
            _tray: tray,
            tray_rx,
            show_item,
            start_item,
            stop_item,
            quit_item,
            force_quit: false,
            cable: cable_status().unwrap_or(CableStatus {
                installed: false,
                capture_name: None,
                render_name: None,
                override_active: false,
            }),
            routing_note: String::new(),
            last_stt: None,
            last_en: None,
            correction_draft: String::new(),
            feedback_note: String::new(),
            enrollment_active: false,
            voice_profile: VoiceProfile::load(),
            enrollment_note: String::new(),
            enrollment_saved_audio_tx: None,
            trainer_child: None,
            trainer_note: String::new(),
            training_snap: collect_training_snapshot(&VoiceProfile::load()),
            training_snap_at: std::time::Instant::now(),
            import_media_path: String::new(),
            import_subs_path: String::new(),
            import_note: String::new(),
            import_rx: None,
            yt_query: "español slack deploy pull request reunión".into(),
            yt_note: String::new(),
            yt_rx: None,
        })
    }

    fn poll_subtitle_import(&mut self) {
        let done = self
            .import_rx
            .as_ref()
            .and_then(|rx| rx.try_recv().ok());
        if let Some(msg) = done {
            self.import_note = msg;
            self.import_rx = None;
            self.training_snap = collect_training_snapshot(&self.voice_profile);
            self.training_snap_at = std::time::Instant::now();
        }
        let yt_done = self.yt_rx.as_ref().and_then(|rx| rx.try_recv().ok());
        if let Some(msg) = yt_done {
            self.yt_note = msg;
            self.yt_rx = None;
            self.training_snap = collect_training_snapshot(&self.voice_profile);
            self.training_snap_at = std::time::Instant::now();
        }
    }

    fn run_youtube_fetch(&mut self) {
        let query = self.yt_query.trim().to_string();
        if query.is_empty() {
            self.yt_note = "Escribí una búsqueda (mejor en español, temas de tu día a día).".into();
            return;
        }
        if self.yt_rx.is_some() {
            self.yt_note = "Ya hay una descarga YouTube en curso…".into();
            return;
        }
        let script =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/fetch_youtube_training.py");
        if !script.is_file() {
            self.yt_note = format!("No encuentro {}", script.display());
            return;
        }
        let py = std::env::var("VOXBRIDGE_PYTHON").unwrap_or_else(|_| {
            r"C:\Users\PC\AppData\Local\Python\pythoncore-3.14-64\python.exe".into()
        });
        self.yt_note = format!("Buscando en YouTube: «{query}» (máx. 2 videos)…");
        let (tx, rx) = std_mpsc::channel::<String>();
        self.yt_rx = Some(rx);
        std::thread::spawn(move || {
            let mut cmd = std::process::Command::new(&py);
            cmd.arg(&script)
                .arg(&query)
                .arg("--max")
                .arg("2")
                .arg("--max-min")
                .arg("10")
                .arg("--max-cues")
                .arg("80")
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .env("PYTHONPATH", r"D:\Dev\voxbridge-yt-pkgs");
            let out = cmd.output();
            let msg = match out {
                Ok(o) => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    let stderr = String::from_utf8_lossy(&o.stderr);
                    let tail = stdout
                        .lines()
                        .chain(stderr.lines())
                        .rev()
                        .take(5)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join(" | ");
                    if o.status.success() {
                        format!("YouTube OK — {tail}")
                    } else {
                        format!("YouTube falló ({}) — {tail}", o.status)
                    }
                }
                Err(err) => format!("No se pudo lanzar fetch YouTube: {err}"),
            };
            let _ = tx.send(msg);
        });
    }

    fn run_subtitle_import(&mut self) {
        let media = self.import_media_path.trim().to_string();
        let subs = self.import_subs_path.trim().to_string();
        if media.is_empty() || subs.is_empty() {
            self.import_note =
                "Indicá la ruta del audio/video y del .srt/.vtt (podés pegarlas).".into();
            return;
        }
        if self.import_rx.is_some() {
            self.import_note = "Ya hay un import en curso…".into();
            return;
        }
        let script =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/import_subtitled_audio.py");
        if !script.is_file() {
            self.import_note = format!("No encuentro {}", script.display());
            return;
        }
        let py = std::env::var("VOXBRIDGE_PYTHON").unwrap_or_else(|_| {
            r"C:\Users\PC\AppData\Local\Python\pythoncore-3.14-64\python.exe".into()
        });
        self.import_note = format!("Importando «{media}» + «{subs}»…");
        let (tx, rx) = std_mpsc::channel::<String>();
        self.import_rx = Some(rx);
        std::thread::spawn(move || {
            let out = std::process::Command::new(&py)
                .arg(&script)
                .arg(&media)
                .arg(&subs)
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .output();
            let msg = match out {
                Ok(o) => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    let stderr = String::from_utf8_lossy(&o.stderr);
                    let tail = stdout
                        .lines()
                        .chain(stderr.lines())
                        .rev()
                        .take(4)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join(" | ");
                    if o.status.success() {
                        format!("Import OK — {tail}")
                    } else {
                        format!("Import falló ({}) — {tail}", o.status)
                    }
                }
                Err(err) => format!("No se pudo lanzar import: {err}"),
            };
            let _ = tx.send(msg);
        });
    }

    fn refresh_training_snap_if_due(&mut self) {
        self.poll_subtitle_import();
        if self.training_snap_at.elapsed() < std::time::Duration::from_secs(2) {
            return;
        }
        // Keep profile numbers fresh too.
        self.voice_profile = VoiceProfile::load();
        self.training_snap = collect_training_snapshot(&self.voice_profile);
        self.training_snap_at = std::time::Instant::now();
    }

    fn ensure_background_trainer(&mut self) {
        if let Some(child) = self.trainer_child.as_mut() {
            match child.try_wait() {
                Ok(None) => return, // still running
                Ok(Some(status)) => {
                    self.trainer_note = format!("Trainer salió ({status}) — reiniciando…");
                    self.trainer_child = None;
                }
                Err(_) => self.trainer_child = None,
            }
        }
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/voice_trainer_worker.py");
        let py = std::env::var("VOXBRIDGE_PYTHON").unwrap_or_else(|_| {
            r"C:\Users\PC\AppData\Local\Python\pythoncore-3.14-64\python.exe".into()
        });
        match std::process::Command::new(&py)
            .arg(&script)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            Ok(child) => {
                self.trainer_note =
                    "Entrenamiento en 2º plano activo (no interfiere con la llamada).".into();
                self.trainer_child = Some(child);
            }
            Err(err) => {
                self.trainer_note = format!("No se pudo iniciar trainer: {err}");
            }
        }
    }

    fn stop_background_trainer(&mut self) {
        if let Some(mut child) = self.trainer_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.trainer_note = "Trainer detenido.".into();
    }

    fn start_enrollment(&mut self) {
        if !matches!(self.session, SessionSlot::Running(_)) {
            self.start_engine();
        }
        self.ensure_background_trainer();
        if self.enrollment_saved_audio_tx.is_none() {
            self.enrollment_saved_audio_tx = Some(self.controls.audio_translation());
            // Don't send calibration phrases into Slack.
            self.controls.set_audio_translation(false);
        }
        self.enrollment_active = true;
        // Fresh calibration: new phrases only. Explicit "repaso" enables review_mode.
        if self.voice_profile.all_mastered() && !self.voice_profile.review_mode {
            self.enrollment_note =
                "Ya completaste todas las frases. Usá «Repaso opcional» si querés repetir.".into();
            self.status = "Calibración completa — repaso opcional.".into();
        } else if let Some(phrase) = self.voice_profile.current_phrase() {
            self.enrollment_note = format!("Leé en voz clara: «{phrase}»");
            self.status = "Calibración de voz — leé la frase en pantalla.".into();
        } else {
            self.enrollment_note = "No hay frases pendientes.".into();
        }
    }

    fn stop_enrollment(&mut self) {
        self.enrollment_active = false;
        if let Some(prev) = self.enrollment_saved_audio_tx.take() {
            self.controls.set_audio_translation(prev);
        }
        let _ = self.voice_profile.save();
        self.enrollment_note = if self.voice_profile.calibrated {
            "Calibración pausada — perfil guardado.".into()
        } else {
            "Calibración pausada. Podés seguir cuando quieras.".into()
        };
    }

    fn on_enrollment_transcript(&mut self, heard: &str) {
        if !self.enrollment_active || heard.trim().is_empty() {
            return;
        }
        // Never let enrollment IO crash the window (was: blocking HTTP on UI thread).
        if let Err(err) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.on_enrollment_transcript_inner(heard);
        })) {
            self.enrollment_note = format!("Error en calibración (recuperado): {err:?}");
            tracing::error!(?err, "enrollment panic caught");
        }
    }

    fn on_enrollment_transcript_inner(&mut self, heard: &str) {
        let Some(expected) = self.voice_profile.current_phrase().map(|s| s.to_string()) else {
            self.enrollment_note =
                "No hay más frases nuevas. Activá «Repaso opcional» solo si querés repetir.".into();
            self.enrollment_active = false;
            return;
        };
        let score = text_similarity(heard, &expected);
        self.voice_profile.attempts += 1;

        if score >= MATCH_THRESHOLD {
            self.voice_profile.good_matches += 1;
            self.voice_profile.advance_after_success(&expected);
            let _ = append_enrollment_gold(heard, &expected);
            let _ = feedback::label_whisper_clip(&expected, true);
            // Background trainer consolidates clips → voice pack (not weight retrain).
            self.ensure_background_trainer();
            rebuild_voice_reference_async();
            self.training_snap_at = std::time::Instant::now()
                .checked_sub(std::time::Duration::from_secs(3))
                .unwrap_or_else(std::time::Instant::now);

            if self.voice_profile.good_matches >= READY_AFTER_GOOD {
                self.voice_profile.calibrated = true;
                if let Some(thr) = self.compute_suggested_vad() {
                    self.voice_profile.suggested_vad_threshold = Some(thr);
                    if let Err(err) = persist_vad_threshold(&self.config_path, thr) {
                        self.enrollment_note = format!("Perfil listo, pero VAD no se guardó: {err}");
                    } else if let Ok(cfg) = Config::load(&self.config_path) {
                        self.config = cfg;
                    }
                }
            }

            let _ = self.voice_profile.save();
            let pct = (score * 100.0).round() as i32;
            if self.voice_profile.all_mastered() && !self.voice_profile.review_mode {
                self.enrollment_note = format!(
                    "Bien ({pct}%). Completaste todas las frases nuevas ({}). El trainer en 2º plano actualiza el pack; no reentrena pesos en vivo.",
                    self.voice_profile.progress_label()
                );
                self.enrollment_active = false;
                if let Some(prev) = self.enrollment_saved_audio_tx.take() {
                    self.controls.set_audio_translation(prev);
                }
            } else if let Some(next) = self.voice_profile.current_phrase() {
                self.enrollment_note = format!(
                    "Bien ({pct}%). Siguiente: «{next}» — {}",
                    self.voice_profile.progress_label()
                );
            } else {
                self.enrollment_note = format!("Bien ({pct}%). {}", self.voice_profile.progress_label());
            }
        } else {
            let _ = self.voice_profile.save();
            let pct = (score * 100.0).round() as i32;
            self.enrollment_note =
                format!("Te oí «{heard}» ({pct}%). Repetí: «{expected}»");
        }
    }

    fn compute_suggested_vad(&self) -> Option<f32> {
        let samples = &self.voice_profile.rms_samples;
        if samples.len() < 3 {
            return Some(0.012);
        }
        let mut v = samples.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = v[v.len() / 2];
        // Threshold ~45% of median speech RMS, clamped.
        Some((median * 0.45).clamp(0.008, 0.03))
    }

    fn corrections_file(&self) -> PathBuf {
        corrections_path(None)
    }

    fn save_feedback(&mut self, ok: bool, correct: &str) {
        let heard = self.last_stt.clone().unwrap_or_default();
        if heard.is_empty() && correct.trim().is_empty() {
            self.feedback_note = "Nada que confirmar todavía.".into();
            return;
        }
        let correct = if correct.trim().is_empty() {
            heard.as_str()
        } else {
            correct.trim()
        };
        match feedback::append_correction(self.corrections_file(), &heard, correct, ok) {
            Ok(()) => {
                // Also label the WAV clip saved in parallel during the call.
                let _ = feedback::label_whisper_clip(correct, ok);
                self.feedback_note = if ok {
                    format!("OK → dataset + prompt: \"{correct}\"")
                } else {
                    format!(
                        "Corregido → dataset (voxbridge-clips) + prompt: \"{heard}\" → \"{correct}\""
                    )
                };
                if !ok {
                    self.last_stt = Some(correct.to_string());
                    self.correction_draft.clear();
                }
            }
            Err(err) => self.feedback_note = format!("No se pudo guardar feedback: {err}"),
        }
    }

    fn refresh_cable_status(&mut self) {
        match cable_status() {
            Ok(s) => self.cable = s,
            Err(err) => self.routing_note = format!("cable status: {err:#}"),
        }
    }

    fn set_call_override(&mut self, enable: bool) {
        let result = if enable {
            enable_call_mic_override()
        } else {
            disable_call_mic_override()
        };
        match result {
            Ok(s) => {
                self.cable = s;
                self.routing_note = if enable {
                    "Windows default mic → CABLE Output (Slack/Teams). Headset speakers unchanged."
                        .into()
                } else {
                    "Restored previous Windows default microphone.".into()
                };
                self.error = None;
            }
            Err(err) => {
                self.error = Some(format!("{err:#}"));
                self.refresh_cable_status();
            }
        }
    }

    fn run_audio_setup(&mut self) {
        match run_setup_audio(&self.config_path, true) {
            Ok(()) => {
                if let Ok(cfg) = Config::load(&self.config_path) {
                    self.config = cfg;
                }
                self.refresh_cable_status();
                self.routing_note =
                    "Audio setup finished — VB-Cable + config devices + call override.".into();
                self.error = None;
            }
            Err(err) => {
                self.error = Some(format!("{err:#}"));
                self.refresh_cable_status();
            }
        }
    }

    fn start_engine(&mut self) {
        if matches!(self.session, SessionSlot::Running(_)) {
            return;
        }
        // Reload TOML so device / passthrough / provider edits apply without restarting the GUI.
        match Config::load(&self.config_path) {
            Ok(cfg) => self.config = cfg,
            Err(err) => {
                self.error = Some(format!("config reload failed: {err:#}"));
                self.status = "Failed to start".into();
                return;
            }
        }
        // Pipeline workers use tokio::spawn; they must see this runtime.
        let _enter = self.runtime.enter();
        match BridgeSession::start(self.config.clone(), self.mode, self.controls.clone()) {
            Ok(session) => {
                self.events = Some(session.subscribe());
                self.controls.set_master(true);
                self.session = SessionSlot::Running(session);
                self.status = "Running".into();
                self.error = None;
            }
            Err(err) => {
                self.error = Some(format!("{err:#}"));
                self.status = "Failed to start".into();
            }
        }
        self.refresh_tray_menu_state();
    }

    fn stop_engine(&mut self) {
        if let SessionSlot::Running(session) =
            std::mem::replace(&mut self.session, SessionSlot::Idle)
        {
            self.controls.set_master(false);
            self.events = None;
            self.status = "Stopped".into();
            // Drop cpal streams here (UI thread). Wait for workers off-thread so
            // Stop never freezes or tears down the window.
            let pending = session.prepare_shutdown();
            let handle = self.runtime.handle().clone();
            std::thread::spawn(move || {
                handle.block_on(pending.wait());
            });
        }
        self.refresh_tray_menu_state();
    }

    fn refresh_tray_menu_state(&self) {
        let running = matches!(self.session, SessionSlot::Running(_));
        self.start_item.set_enabled(!running);
        self.stop_item.set_enabled(running);
        let _ = &self.show_item;
        let _ = &self.quit_item;
    }

    fn poll_events(&mut self) {
        let mut batch = Vec::new();
        if let Some(rx) = self.events.as_mut() {
            while let Ok(ev) = rx.try_recv() {
                batch.push(ev);
            }
        }
        for ev in batch {
            match &ev {
                PipelineEvent::Transcript { direction, text }
                    if *direction == crate::pipeline::PipelineDirection::Outbound =>
                {
                    self.last_stt = Some(text.clone());
                    self.correction_draft = text.clone();
                    self.feedback_note.clear();
                    if self.enrollment_active {
                        self.on_enrollment_transcript(text);
                    }
                }
                PipelineEvent::Translation { direction, text }
                    if *direction == crate::pipeline::PipelineDirection::Outbound =>
                {
                    self.last_en = Some(text.clone());
                }
                _ => {}
            }
            let line = match ev {
                PipelineEvent::Transcript { direction, text } => {
                    format!("[{}] STT (ES): {text}", direction.as_str())
                }
                PipelineEvent::PartialTranscript { direction, text } => {
                    format!("[{}] STT~ {text}", direction.as_str())
                }
                PipelineEvent::Translation { direction, text } => {
                    format!("[{}] ENVIADO (EN): {text}", direction.as_str())
                }
                PipelineEvent::Latency {
                    direction,
                    total_ms,
                    ..
                } => format!("[{}] total {total_ms} ms", direction.as_str()),
                PipelineEvent::Error { direction, message } => {
                    format!("[{}] ERR: {message}", direction.as_str())
                }
                PipelineEvent::Stage {
                    direction,
                    stage,
                    detail,
                    elapsed_ms,
                } => format!(
                    "[{}] {stage}: {detail} ({elapsed_ms} ms)",
                    direction.as_str()
                ),
            };
            self.last_lines.push(line);
            if self.last_lines.len() > 40 {
                let skip = self.last_lines.len() - 40;
                self.last_lines.drain(..skip);
            }
        }
    }

    fn poll_tray(&mut self, ctx: &egui::Context) {
        while let Ok(action) = self.tray_rx.try_recv() {
            match action {
                TrayAction::Show => {
                    ctx.send_viewport_cmd(ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(ViewportCommand::Focus);
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                }
                TrayAction::Start => self.start_engine(),
                TrayAction::Stop => self.stop_engine(),
                TrayAction::Quit => {
                    self.force_quit = true;
                    self.stop_engine();
                    ctx.send_viewport_cmd(ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
            }
        }
    }

    fn toggle_row(
        &self,
        ui: &mut Ui,
        label: &str,
        hint: &str,
        get: impl Fn() -> bool,
        set: impl Fn(bool),
    ) {
        ui.horizontal(|ui| {
            let mut on = get();
            if ui
                .add_sized([28.0, 28.0], egui::Checkbox::without_text(&mut on))
                .changed()
            {
                set(on);
            }
            ui.vertical(|ui| {
                ui.label(RichText::new(label).strong().size(15.0));
                ui.label(RichText::new(hint).size(12.0).color(Color32::from_gray(140)));
            });
        });
        ui.add_space(8.0);
    }
}

impl eframe::App for GuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_tray(ctx);
        self.poll_events();
        ctx.request_repaint_after(std::time::Duration::from_millis(200));

        // Window X → hide to tray (keep engine state). Tray Quit → real exit.
        if ctx.input(|i| i.viewport().close_requested()) {
            if !self.force_quit {
                ctx.send_viewport_cmd(ViewportCommand::CancelClose);
                ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                self.status = if matches!(self.session, SessionSlot::Running(_)) {
                    "Running (in tray)".into()
                } else {
                    "Stopped (in tray)".into()
                };
            }
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false; 2])
                .id_salt("main_scroll")
                .show(ui, |ui| {
            ui.add_space(12.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new("VoxBridge")
                        .size(28.0)
                        .strong()
                        .color(Color32::from_rgb(20, 90, 120)),
                );
                ui.label(
                    RichText::new("Live call translation control")
                        .size(13.0)
                        .color(Color32::from_gray(120)),
                );
            });
            ui.add_space(16.0);

            ui.vertical_centered(|ui| {
                let running = matches!(self.session, SessionSlot::Running(_));
                let (label, fill) = if running {
                    ("STOP", Color32::from_rgb(180, 60, 60))
                } else {
                    ("START", Color32::from_rgb(40, 140, 90))
                };
                let btn = egui::Button::new(
                    RichText::new(label)
                        .size(22.0)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(fill)
                .min_size(egui::vec2(180.0, 56.0));
                if ui.add(btn).clicked() {
                    if running {
                        self.stop_engine();
                    } else {
                        self.start_engine();
                    }
                }
                ui.add_space(6.0);
                ui.label(RichText::new(&self.status).size(13.0));
                ui.label(
                    RichText::new("Close window → stays in the system tray. Quit from the tray icon.")
                        .size(11.0)
                        .color(Color32::from_gray(130)),
                );
            });

            ui.add_space(12.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new("Mode (restart engine after change)")
                        .size(12.0)
                        .color(Color32::from_gray(130)),
                );
                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut self.mode,
                        SessionMode::OutboundOnly,
                        "To call (Slack hears you)",
                    );
                    ui.selectable_value(
                        &mut self.mode,
                        SessionMode::Bidirectional,
                        "Both ways",
                    );
                    ui.selectable_value(
                        &mut self.mode,
                        SessionMode::InboundOnly,
                        "From call",
                    );
                });
                if self.mode == SessionMode::Bidirectional {
                    ui.colored_label(
                        Color32::from_rgb(180, 100, 40),
                        "Both-ways needs a 2nd cable — otherwise Slack loses CABLE Output.",
                    );
                }
            });

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(10.0);
            ui.label(RichText::new("Languages").size(16.0).strong());
            ui.add_space(4.0);
            ui.label(
                RichText::new("Default: you speak Spanish → call hears English (and the reverse inbound).")
                    .size(12.0)
                    .color(Color32::from_gray(140)),
            );
            ui.label(
                RichText::new(
                    "Voice: Piper = synthetic. Calibration builds your voice sample (voxbridge-voice-ref.wav) for clone TTS when enabled.",
                )
                .size(11.0)
                .color(Color32::from_gray(130)),
            );
            ui.add_space(6.0);
            let mut lang_changed = false;
            ui.horizontal(|ui| {
                ui.label("You speak");
                lang_changed |= language_combo(ui, "you_speak", &mut self.config.languages.source);
                ui.label("→ call hears");
                lang_changed |= language_combo(ui, "call_hears", &mut self.config.languages.target);
            });
            ui.label(
                RichText::new(format!(
                    "Inbound: they speak {} → you hear {}",
                    lang_label(&self.config.languages.target),
                    lang_label(&self.config.languages.source)
                ))
                .size(12.0)
                .color(Color32::from_gray(130)),
            );
            if lang_changed {
                if let Err(err) = persist_languages(&self.config_path, &self.config) {
                    self.error = Some(format!("could not save languages: {err:#}"));
                } else {
                    self.routing_note =
                        "Languages saved. STOP → START if the engine is running.".into();
                }
            }

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(10.0);
            ui.label(RichText::new("Features").size(16.0).strong());
            ui.add_space(8.0);

            let controls = self.controls.clone();
            self.toggle_row(
                ui,
                "Audio translation",
                "Speak translated voice into the call / headphones",
                || controls.audio_translation(),
                |v| controls.set_audio_translation(v),
            );
            {
                let mut passthrough = self.config.audio.mic_passthrough;
                ui.horizontal(|ui| {
                    if ui
                        .add_sized(
                            [28.0, 28.0],
                            egui::Checkbox::without_text(&mut passthrough),
                        )
                        .changed()
                    {
                        self.config.audio.mic_passthrough = passthrough;
                        let _ = persist_toml_bool(
                            &self.config_path,
                            "mic_passthrough",
                            passthrough,
                        );
                        self.routing_note = if passthrough {
                            "Passthrough ON — Slack hears your raw mic (no translation). STOP→START."
                                .into()
                        } else {
                            "Passthrough OFF — Slack hears translated TTS. STOP→START.".into()
                        };
                    }
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("Mic passthrough (no translation)")
                                .strong()
                                .size(15.0),
                        );
                        ui.label(
                            RichText::new(
                                "Off = translate with Whisper + Ollama + Piper (recommended)",
                            )
                            .size(12.0)
                            .color(Color32::from_gray(140)),
                        );
                    });
                });
                ui.add_space(8.0);
            }
            self.toggle_row(
                ui,
                "Notes",
                "Save transcripts to the notes Markdown file",
                || controls.notes(),
                |v| controls.set_notes(v),
            );
            ui.add_enabled_ui(controls.notes(), |ui| {
                self.toggle_row(
                    ui,
                    "Notes translation",
                    "Also store a translated line for each note",
                    || controls.notes_translation(),
                    |v| controls.set_notes_translation(v),
                );
            });
            self.toggle_row(
                ui,
                "Translated subtitles",
                "Write JSONL / SRT captions while the engine runs",
                || controls.subtitles(),
                |v| controls.set_subtitles(v),
            );

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(10.0);
            ui.label(RichText::new("Call apps (Slack / Teams)").size(16.0).strong());
            ui.add_space(4.0);
            ui.label(
                RichText::new(
                    "Headset OK: VoxBridge uses your headset mic/speakers; call apps use CABLE.",
                )
                .size(12.0)
                .color(Color32::from_gray(140)),
            );
            ui.add_space(8.0);

            let cable_ok = self.cable.installed;
            let mut override_on = self.cable.override_active;
            let mut pending_override: Option<bool> = None;
            let mut pending_setup = false;
            ui.add_enabled_ui(cable_ok, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add_sized(
                            [28.0, 28.0],
                            egui::Checkbox::without_text(&mut override_on),
                        )
                        .changed()
                    {
                        pending_override = Some(override_on);
                    }
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("Route Slack/Teams through VoxBridge")
                                .strong()
                                .size(15.0),
                        );
                        ui.label(
                            RichText::new(
                                "Overrides Windows default mic → CABLE Output (restores on off)",
                            )
                            .size(12.0)
                            .color(Color32::from_gray(140)),
                        );
                    });
                });
            });
            ui.add_space(8.0);

            ui.horizontal(|ui| {
                if ui
                    .button(if cable_ok {
                        "Repair audio setup"
                    } else {
                        "Install VB-Cable + configure"
                    })
                    .clicked()
                {
                    pending_setup = true;
                }
                let cable_label = if cable_ok {
                    format!(
                        "Cable OK · override {}",
                        if self.cable.override_active {
                            "ON"
                        } else {
                            "OFF"
                        }
                    )
                } else {
                    "Cable missing".into()
                };
                ui.label(
                    RichText::new(cable_label)
                        .size(12.0)
                        .color(if cable_ok {
                            Color32::from_rgb(40, 120, 70)
                        } else {
                            Color32::from_rgb(180, 90, 40)
                        }),
                );
            });
            if !self.routing_note.is_empty() {
                ui.label(
                    RichText::new(&self.routing_note)
                        .size(11.0)
                        .color(Color32::from_gray(120)),
                );
            }
            // Apply after UI borrow ends.
            if let Some(enable) = pending_override {
                self.set_call_override(enable);
            }
            if pending_setup {
                self.run_audio_setup();
            }

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(
                RichText::new(format!("Config: {}", self.config_path.display()))
                    .size(11.0)
                    .color(Color32::from_gray(130)),
            );
            if let Some(notes) = &self.config.notes_path {
                ui.label(
                    RichText::new(format!("Notes → {notes}"))
                        .size(11.0)
                        .color(Color32::from_gray(130)),
                );
            }
            if let Some(srt) = &self.config.subtitle_srt {
                ui.label(
                    RichText::new(format!("Subtitles → {srt}"))
                        .size(11.0)
                        .color(Color32::from_gray(130)),
                );
            }

            if let Some(err) = &self.error {
                ui.add_space(8.0);
                ui.colored_label(Color32::from_rgb(180, 50, 50), err);
            }

            ui.add_space(10.0);
            self.refresh_training_snap_if_due();
            let snap = &self.training_snap;
            ui.label(RichText::new("Entrenamiento del modelo").strong().size(14.0));
            ui.label(
                RichText::new(format!(
                    "Nivel: {} — {:.0}% (calibración + dataset + pack; pesos Whisper aparte)",
                    snap.level_label(),
                    snap.overall_pct() * 100.0
                ))
                .size(12.0)
                .color(Color32::from_rgb(30, 100, 70)),
            );
            let overall = snap.overall_pct();
            ui.add(
                egui::ProgressBar::new(overall)
                    .text(format!("Avance general {:.0}%", overall * 100.0)),
            );
            let calib = (snap.good_matches as f32 / READY_AFTER_GOOD as f32).min(1.0);
            ui.add(
                egui::ProgressBar::new(calib).text(format!(
                    "Calibración voz {}/{} aciertos",
                    snap.good_matches, READY_AFTER_GOOD
                )),
            );
            let data = (snap.labeled_clips as f32 / 50.0).min(1.0);
            ui.add(egui::ProgressBar::new(data).text(format!(
                "Dataset etiquetado {}/50 (meta fine-tune)",
                snap.labeled_clips
            )));
            ui.label(
                RichText::new(format!(
                    "Audios guardados: {} · Correcciones: {} · Frases en pack: {} · Banco calibración: {}/{}{}",
                    snap.wav_clips,
                    snap.corrections,
                    snap.pack_phrases,
                    snap.personal_phrases,
                    snap.phrase_bank,
                    if snap.finetune_queued {
                        " · Fine-tune de pesos: ENCOLADO"
                    } else {
                        " · Fine-tune de pesos: no (solo pack ligero)"
                    }
                ))
                .size(11.0)
                .color(Color32::from_gray(110)),
            );
            if self.trainer_child.is_some() {
                ui.colored_label(
                    Color32::from_rgb(40, 110, 160),
                    "Trainer 2º plano: activo",
                );
            }

            ui.add_space(6.0);
            let (ref_ok, ref_sec) = voice_reference_status();
            if ref_ok {
                ui.colored_label(
                    Color32::from_rgb(40, 120, 60),
                    format!(
                        "Muestra de tu voz lista ({ref_sec:.1}s) → voxbridge-voice-ref.wav (para clonar al hablar inglés)"
                    ),
                );
            } else {
                ui.label(
                    RichText::new(
                        "Muestra de voz: incompleta — calibrá más frases para clonar tu timbre (Piper sigue siendo sintético hasta activar clone TTS).",
                    )
                    .size(11.0)
                    .color(Color32::from_gray(110)),
                );
            }
            if ui
                .button("Actualizar muestra de voz")
                .on_hover_text("Junta clips etiquetados en una referencia para TTS con clonado")
                .clicked()
            {
                rebuild_voice_reference_async();
                self.enrollment_note =
                    "Actualizando voxbridge-voice-ref.wav en segundo plano…".into();
            }

            ui.add_space(8.0);
            ui.label(RichText::new("Importar audio + subtítulos").strong().size(14.0));
            ui.label(
                RichText::new(
                    "Pegá un audio/video tuyo y un .srt/.vtt alineado. Cada subtítulo vira clip etiquetado (palabras exactas) → léxico ya; pesos Whisper con fine-tune después.",
                )
                .size(11.0)
                .color(Color32::from_gray(120)),
            );
            ui.horizontal(|ui| {
                ui.label("Audio/video:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.import_media_path)
                        .desired_width(280.0)
                        .hint_text(r"C:\ruta\mi_voz.wav"),
                );
            });
            ui.horizontal(|ui| {
                ui.label("Subtítulos:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.import_subs_path)
                        .desired_width(280.0)
                        .hint_text(r"C:\ruta\subs.srt"),
                );
            });
            if ui
                .button("Importar al dataset")
                .on_hover_text("scripts/import_subtitled_audio.py (usa ffmpeg)")
                .clicked()
            {
                self.run_subtitle_import();
            }
            if !self.import_note.is_empty() {
                ui.label(
                    RichText::new(&self.import_note)
                        .size(11.0)
                        .color(Color32::from_gray(100)),
                );
            }

            ui.add_space(6.0);
            ui.label(RichText::new("Buscar ejemplos en YouTube").strong().size(14.0));
            ui.label(
                RichText::new(
                    "Descarga 1–2 videos con subtítulos y los mete al dataset. Sirve para vocabulario de dominio; NO es tu voz (para eso, calibración o tus audios).",
                )
                .size(11.0)
                .color(Color32::from_gray(120)),
            );
            ui.horizontal(|ui| {
                ui.label("Búsqueda:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.yt_query)
                        .desired_width(280.0)
                        .hint_text("español reunión slack deploy"),
                );
            });
            if ui
                .button("Buscar e importar (YouTube)")
                .on_hover_text("scripts/fetch_youtube_training.py — yt-dlp + ffmpeg")
                .clicked()
            {
                self.run_youtube_fetch();
            }
            if !self.yt_note.is_empty() {
                ui.label(
                    RichText::new(&self.yt_note)
                        .size(11.0)
                        .color(Color32::from_gray(100)),
                );
            }

            ui.add_space(8.0);
            ui.label(RichText::new("Calibrar mi voz").strong().size(14.0));
            ui.label(
                RichText::new(
                    "Guarda audio+texto y ajusta prompt/VAD. El trainer en 2º plano consolida el pack. No reentrena pesos de Whisper en vivo (eso sería un fine-tune offline).",
                )
                .size(11.0)
                .color(Color32::from_gray(120)),
            );
            if self.voice_profile.calibrated {
                ui.colored_label(
                    Color32::from_rgb(40, 120, 60),
                    format!(
                        "Perfil listo — {}",
                        self.voice_profile.progress_label()
                    ),
                );
            } else {
                ui.label(format!(
                    "Progreso: {} ({:.0}%)",
                    self.voice_profile.progress_label(),
                    self.voice_profile.readiness_pct() * 100.0
                ));
            }
            if self.enrollment_active {
                if let Some(phrase) = self.voice_profile.current_phrase() {
                    ui.label(
                        RichText::new(format!("Leé ahora: «{phrase}»"))
                            .size(15.0)
                            .color(Color32::from_rgb(20, 80, 140)),
                    );
                }
            }
            ui.horizontal(|ui| {
                if self.enrollment_active {
                    if ui.button("Pausar calibración").clicked() {
                        self.stop_enrollment();
                    }
                    if ui
                        .button("Saltar frase")
                        .on_hover_text("Pasá a la siguiente sin forzar acierto")
                        .clicked()
                    {
                        self.voice_profile.skip_current();
                        let _ = self.voice_profile.save();
                        self.enrollment_note = match self.voice_profile.current_phrase() {
                            Some(p) => format!("Siguiente: «{p}»"),
                            None => "No hay más frases nuevas.".into(),
                        };
                    }
                } else {
                    if !self.voice_profile.all_mastered()
                        && ui
                            .button(if self.voice_profile.calibrated {
                                "Seguir con frases nuevas"
                            } else {
                                "Empezar calibración (leer frases)"
                            })
                            .on_hover_text("No repite frases ya acertadas")
                            .clicked()
                    {
                        self.voice_profile.review_mode = false;
                        let _ = self.voice_profile.save();
                        self.start_enrollment();
                    }
                    if self.voice_profile.all_mastered()
                        && ui
                            .button("Repaso opcional (mismas frases)")
                            .on_hover_text(
                                "Solo si querés más samples: vuelve a pedir frases ya hechas (no es un bug)",
                            )
                            .clicked()
                    {
                        self.voice_profile.review_mode = true;
                        self.voice_profile.phrase_index = 0;
                        let _ = self.voice_profile.save();
                        self.start_enrollment();
                    }
                }
            });
            if !self.enrollment_note.is_empty() {
                ui.label(
                    RichText::new(&self.enrollment_note)
                        .size(12.0)
                        .color(Color32::from_gray(100)),
                );
            }
            ui.horizontal(|ui| {
                let trainer_on = self.trainer_child.is_some();
                if trainer_on {
                    if ui.button("Detener trainer 2º plano").clicked() {
                        self.stop_background_trainer();
                    }
                } else if ui
                    .button("Entrenamiento en 2º plano")
                    .on_hover_text(
                        "Proceso aparte: pack ligero (~segundos) siempre; fine-tune de pesos solo tras ~5 min sin hablar (y si está habilitado)",
                    )
                    .clicked()
                {
                    self.ensure_background_trainer();
                }
            });
            if !self.trainer_note.is_empty() {
                ui.label(
                    RichText::new(&self.trainer_note)
                        .size(11.0)
                        .color(Color32::from_gray(110)),
                );
            }

            ui.add_space(10.0);
            ui.label(RichText::new("Última frase").strong().size(14.0));
            ui.label(
                RichText::new(
                    "Cada frase se guarda en voxbridge-clips/ (dataset en paralelo). ✓/✗ etiqueta el audio; el fine-tune real es después.",
                )
                .size(11.0)
                .color(Color32::from_gray(120)),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("ES:");
                ui.label(
                    RichText::new(self.last_stt.as_deref().unwrap_or("—"))
                        .color(Color32::from_rgb(40, 90, 160)),
                );
            });
            ui.horizontal(|ui| {
                ui.label("EN:");
                ui.label(
                    RichText::new(self.last_en.as_deref().unwrap_or("—"))
                        .color(Color32::from_rgb(40, 130, 70)),
                );
            });
            ui.add(
                egui::TextEdit::singleline(&mut self.correction_draft)
                    .hint_text("Si estuvo mal, escribí lo que dijiste…")
                    .desired_width(f32::INFINITY),
            );
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        self.last_stt.is_some(),
                        egui::Button::new(RichText::new("Bien ✓").color(Color32::from_rgb(30, 120, 50))),
                    )
                    .on_hover_text("La transcripción estaba bien")
                    .clicked()
                {
                    let text = self.last_stt.clone().unwrap_or_default();
                    self.save_feedback(true, &text);
                }
                if ui
                    .add_enabled(
                        !self.correction_draft.trim().is_empty(),
                        egui::Button::new(RichText::new("Corregir ✗").color(Color32::from_rgb(160, 50, 40))),
                    )
                    .on_hover_text("Guardar tu corrección para mejorar Whisper")
                    .clicked()
                {
                    let draft = self.correction_draft.clone();
                    self.save_feedback(false, &draft);
                }
            });
            if !self.feedback_note.is_empty() {
                ui.label(
                    RichText::new(&self.feedback_note)
                        .size(11.0)
                        .color(Color32::from_gray(110)),
                );
            }

            ui.add_space(8.0);
            ui.collapsing("Live feed", |ui| {
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .stick_to_bottom(true)
                    .id_salt("live_feed_scroll")
                    .show(ui, |ui| {
                        for line in &self.last_lines {
                            ui.monospace(line);
                        }
                    });
            });
            ui.add_space(16.0);
                }); // main ScrollArea
        });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_background_trainer();
        self.stop_engine();
    }
}

const LANGUAGE_OPTIONS: &[(&str, &str)] = &[
    ("es", "Spanish"),
    ("en", "English"),
    ("pt", "Portuguese"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("zh", "Chinese"),
];

fn lang_label(code: &str) -> &'static str {
    LANGUAGE_OPTIONS
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, label)| *label)
        .unwrap_or("Custom")
}

fn language_combo(ui: &mut Ui, id: &str, value: &mut String) -> bool {
    let mut changed = false;
    let current = lang_label(value);
    egui::ComboBox::from_id_salt(id)
        .selected_text(format!("{current} ({value})"))
        .show_ui(ui, |ui| {
            for (code, label) in LANGUAGE_OPTIONS {
                if ui
                    .selectable_label(value == *code, format!("{label} ({code})"))
                    .clicked()
                {
                    if value != code {
                        *value = (*code).to_string();
                        changed = true;
                    }
                }
            }
        });
    changed
}

fn persist_toml_bool(path: &std::path::Path, key: &str, value: bool) -> anyhow::Result<()> {
    let raw = std::fs::read_to_string(path)?;
    let mut out = String::new();
    let mut done = false;
    for line in raw.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with(key) && trimmed.contains('=') && !done {
            out.push_str(&format!("{key} = {value}\n"));
            done = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !done {
        if let Some(idx) = out.find("[audio]") {
            let insert_at = out[idx..]
                .find('\n')
                .map(|i| idx + i + 1)
                .unwrap_or(out.len());
            out.insert_str(insert_at, &format!("{key} = {value}\n"));
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn persist_languages(path: &std::path::Path, config: &Config) -> anyhow::Result<()> {
    // Patch only the language keys so we don't rewrite the whole hand-tuned TOML.
    let raw = std::fs::read_to_string(path)?;
    let mut out = String::new();
    let mut source_done = false;
    let mut target_done = false;
    for line in raw.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("source") && trimmed.contains('=') && !source_done {
            out.push_str(&format!("source = \"{}\"\n", config.languages.source));
            source_done = true;
        } else if trimmed.starts_with("target") && trimmed.contains('=') && !target_done {
            out.push_str(&format!("target = \"{}\"\n", config.languages.target));
            target_done = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// Simple teal square used as the Windows tray glyph.
fn make_tray_icon() -> Icon {
    let size = 32u32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let i = ((y * size + x) * 4) as usize;
            // Soft circle-ish mark so it is recognizable next to Slack / Ollama.
            let cx = x as i32 - 16;
            let cy = y as i32 - 16;
            let inside = cx * cx + cy * cy <= 14 * 14;
            if inside {
                rgba[i] = 20;
                rgba[i + 1] = 90;
                rgba[i + 2] = 120;
                rgba[i + 3] = 255;
            } else {
                rgba[i + 3] = 0;
            }
        }
    }
    Icon::from_rgba(rgba, size, size).expect("valid tray icon rgba")
}

/// Launch the desktop control panel (blocks until Quit from tray / forced close).
pub fn run_gui(config_path: PathBuf) -> anyhow::Result<()> {
    let config = Config::load(&config_path)?;
    let app = GuiApp::new(config_path, config)?;

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([440.0, 720.0])
            .with_min_inner_size([360.0, 480.0])
            .with_title("VoxBridge"),
        ..Default::default()
    };

    eframe::run_native(
        "VoxBridge",
        options,
        Box::new(move |_cc| Ok(Box::new(app))),
    )
    .map_err(|err| anyhow::anyhow!("GUI exited with error: {err}"))?;

    Ok(())
}
