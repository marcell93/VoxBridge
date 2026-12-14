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
        })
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
        let Some(rx) = self.events.as_mut() else {
            return;
        };
        while let Ok(ev) = rx.try_recv() {
            let line = match ev {
                PipelineEvent::Transcript { direction, text } => {
                    format!("[{}] STT: {text}", direction.as_str())
                }
                PipelineEvent::PartialTranscript { direction, text } => {
                    format!("[{}] STT~ {text}", direction.as_str())
                }
                PipelineEvent::Translation { direction, text } => {
                    format!("[{}] TR : {text}", direction.as_str())
                }
                PipelineEvent::Latency {
                    direction,
                    total_ms,
                    ..
                } => format!("[{}] {} ms", direction.as_str(), total_ms),
                PipelineEvent::Error { direction, message } => {
                    format!("[{}] ERR: {message}", direction.as_str())
                }
                PipelineEvent::Stage {
                    direction,
                    stage,
                    detail,
                    elapsed_ms,
                } => format!("[{}] {stage}: {detail} ({elapsed_ms} ms)", direction.as_str()),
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
                    "Voice: Piper is a synthetic English voice (not a clone of yours yet). Voice cloning is next.",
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
            ui.collapsing("Live feed", |ui| {
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &self.last_lines {
                            ui.monospace(line);
                        }
                    });
            });
        });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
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
            .with_inner_size([420.0, 640.0])
            .with_min_inner_size([360.0, 520.0])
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
