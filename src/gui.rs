//! Cross-platform control panel: power button + feature toggles.
//!
//! Built with `egui` so the same UI runs on Windows, macOS, and Linux.

use crate::config::Config;
use crate::controls::FeatureControls;
use crate::pipeline::PipelineEvent;
use crate::session::{BridgeSession, SessionMode};
use eframe::egui::{self, Color32, RichText, Ui};
use std::path::PathBuf;
use tokio::runtime::Runtime;
use tokio::sync::broadcast;

enum SessionSlot {
    Idle,
    Running(BridgeSession),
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
}

impl GuiApp {
    fn new(config_path: PathBuf, config: Config) -> anyhow::Result<Self> {
        let controls = FeatureControls::new(&config.features);
        let runtime = Runtime::new()?;
        Ok(Self {
            config_path,
            config,
            controls,
            mode: SessionMode::Bidirectional,
            runtime,
            session: SessionSlot::Idle,
            status: "Stopped — press Start to begin.".into(),
            last_lines: Vec::new(),
            events: None,
            error: None,
        })
    }

    fn start_engine(&mut self) {
        if matches!(self.session, SessionSlot::Running(_)) {
            return;
        }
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
    }

    fn stop_engine(&mut self) {
        if let SessionSlot::Running(session) =
            std::mem::replace(&mut self.session, SessionSlot::Idle)
        {
            self.controls.set_master(false);
            self.runtime.block_on(session.shutdown());
            self.events = None;
            self.status = "Stopped".into();
        }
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
            };
            self.last_lines.push(line);
            if self.last_lines.len() > 40 {
                let skip = self.last_lines.len() - 40;
                self.last_lines.drain(..skip);
            }
        }
    }

    fn toggle_row(&self, ui: &mut Ui, label: &str, hint: &str, get: impl Fn() -> bool, set: impl Fn(bool)) {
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
        self.poll_events();
        ctx.request_repaint_after(std::time::Duration::from_millis(200));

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
                let btn = egui::Button::new(RichText::new(label).size(22.0).strong().color(Color32::WHITE))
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
            });

            ui.add_space(18.0);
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

/// Launch the desktop control panel (blocks until the window closes).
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
