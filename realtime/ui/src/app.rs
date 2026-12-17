//! Application state and message handling.

use std::collections::{HashMap, HashSet};

use cosmic::app::{Core, Task};
use cosmic::dialog::file_chooser;
use cosmic::iced::Subscription;
use cosmic::prelude::*;
use cosmic::widget::{self, nav_bar, toaster};
use serde_json::{Value, json};

use crate::drop::DroppedFiles;
use crate::engine::{self, ErrorInfo, Handle, Meters, Settings, State};
use crate::fl;
use crate::pages;

pub const APP_ID: &str = "io.github.causalvc.Realtime";
const MAX_LOG_CHARS: usize = 40_000;
/// Clicking away from a typed value applies it after this long, unless the
/// unfocus came from Escape (whose key event arrives just after).
const BLUR_APPLY_DELAY: std::time::Duration = std::time::Duration::from_millis(40);

/// The one inline field used to type a slider value.
pub static VALUE_INPUT_ID: std::sync::LazyLock<widget::Id> =
    std::sync::LazyLock::new(|| widget::Id::new("slider-value-input"));
/// The name field of the rename dialog.
pub static RENAME_INPUT_ID: std::sync::LazyLock<widget::Id> =
    std::sync::LazyLock::new(|| widget::Id::new("rename-model-input"));

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Page {
    Model,
    Library,
    Merge,
    Audio,
    Performance,
    Recording,
    Log,
    About,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Function {
    Convert,
    Passthrough,
}

impl Function {
    pub fn id(self) -> &'static str {
        match self {
            Function::Convert => "vc",
            Function::Passthrough => "passthrough",
        }
    }
}

/// Numeric settings edited with sliders.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Num {
    InputGain,
    OutputGain,
    MonitorGain,
    NoiseGate,
    Pitch,
    FormantShift,
    PitchOffset,
    PitchFloor,
    PitchFloorKeep,
    PitchCeiling,
    PitchCeilingKeep,
    PitchBaseline,
    PitchCurveStrength,
    IndexRate,
    BlockTime,
    FileVolume,
}

impl Num {
    pub fn key(self) -> &'static str {
        match self {
            Num::InputGain => "input_gain_db",
            Num::OutputGain => "output_gain_db",
            Num::MonitorGain => "monitor_gain_db",
            Num::NoiseGate => "noise_gate_db",
            Num::Pitch => "pitch",
            Num::FormantShift => "formant_shift",
            Num::PitchOffset => "pitch_offset_hz",
            Num::PitchFloor => "pitch_floor_hz",
            Num::PitchFloorKeep => "pitch_floor_keep",
            Num::PitchCeiling => "pitch_ceiling_hz",
            Num::PitchCeilingKeep => "pitch_ceiling_keep",
            Num::PitchBaseline => "pitch_baseline_hz",
            Num::PitchCurveStrength => "pitch_curve_strength",
            Num::IndexRate => "index_rate",
            Num::BlockTime => "block_time",
            Num::FileVolume => "file_input_volume",
        }
    }

    /// Slider range and step, matching the Tk build's controls.
    pub fn range(self) -> (f32, f32, f32) {
        match self {
            Num::InputGain | Num::OutputGain | Num::MonitorGain => (-24.0, 24.0, 0.5),
            Num::NoiseGate => (-60.0, 0.0, 1.0),
            // 0.1-semitone steps allow fine tuning such as +11.5.
            Num::Pitch => (-24.0, 24.0, 0.1),
            // Output formant shift in semitones (settings.py FORMANT_SHIFT_LIMIT).
            Num::FormantShift => (-4.0, 4.0, 0.1),
            // Hz either way, as far as the engine allows (settings.py PITCH_OFFSET_LIMIT).
            Num::PitchOffset => (-300.0, 300.0, 1.0),
            // 0 is no floor/ceiling (settings.py PITCH_FLOOR_LIMIT / PITCH_CEILING_LIMIT).
            Num::PitchFloor => (0.0, 500.0, 5.0),
            Num::PitchFloorKeep => (0.0, 1.0, 0.01),
            Num::PitchCeiling => (0.0, 1000.0, 5.0),
            Num::PitchCeilingKeep => (0.0, 1.0, 0.01),
            Num::PitchBaseline => (50.0, 500.0, 1.0),
            Num::PitchCurveStrength => (0.0, 1.0, 0.05),
            Num::IndexRate => (0.0, 1.0, 0.05),
            // Whole 10 ms frames; delay is the model's 50 ms plus one block. Stored in seconds, shown in ms.
            Num::BlockTime => (0.01, 0.5, 0.01),
            Num::FileVolume => (0.0, 1.0, 0.01),
        }
    }

    /// Shown and typed in percent, stored as 0-1.
    fn is_percent(self) -> bool {
        matches!(
            self,
            Num::FileVolume
                | Num::PitchFloorKeep
                | Num::PitchCeilingKeep
                | Num::PitchCurveStrength
                | Num::IndexRate
        )
    }

    /// Shown and typed in milliseconds, stored in seconds.
    fn is_millis(self) -> bool {
        matches!(self, Num::BlockTime)
    }

    /// The value as plain text for the edit field (no unit or sign padding).
    pub fn edit_text(self, value: f32) -> String {
        let shown = if self.is_percent() {
            value * 100.0
        } else if self.is_millis() {
            value * 1000.0
        } else {
            value
        };
        let text = format!("{shown:.3}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }

    /// Parse a typed value: units, a leading `+`, and a decimal comma are
    /// accepted, `off` means -60 dB for the noise gate, and the file volume is
    /// typed in percent.  The result is clamped to the slider's range.
    pub fn parse(self, text: &str) -> Option<f32> {
        let (min, max, _) = self.range();
        let text = text.trim().to_lowercase();
        let off = text == "off" || text == fl!("off").to_lowercase();
        if matches!(self, Num::NoiseGate | Num::PitchFloor | Num::PitchCeiling | Num::IndexRate) && off {
            return Some(min);
        }
        // A block size is typed in ms; "0.02s" (seconds, as it used to be shown) still works.
        let typed_seconds = self.is_millis() && text.ends_with('s') && !text.ends_with("ms");
        let number = text
            .trim_end_matches("ms")
            .trim_end_matches(['%', 's'])
            .trim_end_matches("db")
            .trim_end_matches("hz")
            .trim()
            .trim_start_matches('+')
            .replace(',', ".");
        let mut value: f32 = number.parse().ok().filter(|v: &f32| v.is_finite())?;
        if self.is_percent() {
            value /= 100.0;
        } else if self.is_millis() && !typed_seconds {
            value /= 1000.0;
        }
        Some(value.clamp(min, max))
    }

    /// Changing these stops a running stream, so they are sent on release.
    pub fn needs_restart(self) -> bool {
        matches!(self, Num::BlockTime)
    }

    pub fn get(self, settings: &Settings) -> f32 {
        match self {
            Num::InputGain => settings.input_gain_db,
            Num::OutputGain => settings.output_gain_db,
            Num::MonitorGain => settings.monitor_gain_db,
            Num::NoiseGate => settings.noise_gate_db,
            Num::Pitch => settings.pitch,
            Num::FormantShift => settings.formant_shift,
            Num::PitchOffset => settings.pitch_offset_hz,
            Num::PitchFloor => settings.pitch_floor_hz,
            Num::PitchFloorKeep => settings.pitch_floor_keep,
            Num::PitchCeiling => settings.pitch_ceiling_hz,
            Num::PitchCeilingKeep => settings.pitch_ceiling_keep,
            Num::PitchBaseline => settings.pitch_baseline_hz,
            Num::PitchCurveStrength => settings.pitch_curve_strength,
            Num::IndexRate => settings.index_rate,
            Num::BlockTime => settings.block_time,
            Num::FileVolume => settings.file_input_volume,
        }
    }

    fn set(self, settings: &mut Settings, value: f32) {
        let field = match self {
            Num::InputGain => &mut settings.input_gain_db,
            Num::OutputGain => &mut settings.output_gain_db,
            Num::MonitorGain => &mut settings.monitor_gain_db,
            Num::NoiseGate => &mut settings.noise_gate_db,
            Num::Pitch => &mut settings.pitch,
            Num::FormantShift => &mut settings.formant_shift,
            Num::PitchOffset => &mut settings.pitch_offset_hz,
            Num::PitchFloor => &mut settings.pitch_floor_hz,
            Num::PitchFloorKeep => &mut settings.pitch_floor_keep,
            Num::PitchCeiling => &mut settings.pitch_ceiling_hz,
            Num::PitchCeilingKeep => &mut settings.pitch_ceiling_keep,
            Num::PitchBaseline => &mut settings.pitch_baseline_hz,
            Num::PitchCurveStrength => &mut settings.pitch_curve_strength,
            Num::IndexRate => &mut settings.index_rate,
            Num::BlockTime => &mut settings.block_time,
            Num::FileVolume => &mut settings.file_input_volume,
        };
        *field = value;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Toggle {
    InputDenoise,
    CudaGraphs,
    SoftenTreble,
    OutputLpf,
    VowelSmoothing,
    CreakRepair,
    MonitorMuted,
}

impl Toggle {
    fn key(self) -> &'static str {
        match self {
            Toggle::InputDenoise => "input_denoise",
            Toggle::CudaGraphs => "cuda_graphs",
            Toggle::SoftenTreble => "soften_treble",
            Toggle::OutputLpf => "output_lpf",
            Toggle::VowelSmoothing => "vowel_smoothing",
            Toggle::CreakRepair => "creak_repair",
            Toggle::MonitorMuted => "monitor_muted",
        }
    }
}

pub const RECORDING_MODES: [&str; 3] = ["separate", "mix", "stereo"];
pub const LOUDNESS_TARGETS: [&str; 2] = ["voice_chat", "streaming"];
pub const INPUT_SOURCES: [&str; 2] = ["microphone", "file"];
pub const DENOISE_METHODS: [&str; 2] = ["hushwire", "rnnoise"];
/// Hushwire's model sizes, lightest first (engine/settings.py HUSHWIRE_MODELS).
pub const HUSHWIRE_MODELS: [&str; 4] = ["c10", "c20", "c50", "c100"];

/// Connection to the engine process, as shown to the user.
#[derive(Clone, Debug)]
pub enum Connection {
    Connecting,
    /// Connected; the engine is loading PyTorch and the models.
    Starting,
    Ready,
    Failed(String),
}

/// What to do with the response to a request we sent.
#[derive(Clone, Copy, Debug)]
enum Pending {
    Start,
    Import,
    Merge,
    MergePreview,
    StopMergePreview,
    RecordStop,
    SaveLog,
}

#[derive(Clone, Debug)]
pub enum Message {
    Engine(engine::Event),
    /// The update window and settings.
    Update(crate::update::UpdateMsg),
    /// The Merge page: a slot's voice (index into merge_labels) and strength, more or fewer slots,
    /// the new voice's name, live preview, and merging.
    MergeVoice(usize, usize),
    MergeStrength(usize, f32),
    MergeAddSlot,
    MergeRemoveSlot(usize),
    MergeName(String),
    Merge,
    ToggleMergePreview,
    StopMergePreview,
    OpenMerge,
    Num(Num, f32),
    NumReleased(Num),
    /// Open or close the Model page's pitch shaping panel.
    TogglePitchAdvanced,
    PitchCurveMode(&'static str),
    PitchCurvePreset(f32),
    PitchCurvePointsChanged(Vec<[f32; 2]>),
    PitchCurveReset,
    SelectPitchCurvePreset(usize),
    PitchCurveNameInput(String),
    SavePitchCurvePreset,
    DeletePitchCurvePreset,
    LearnBaseline,
    /// Clicked a slider's value to type one instead.
    EditValue(Num),
    EditInput(String),
    EditSubmit,
    /// The value field lost focus (clicked away, Tab, or Escape).
    EditBlur,
    /// Apply the value typed before the field lost focus.
    EditBlurApply,
    EscapePressed,
    Toggle(Toggle, bool),
    /// A voice from the model selector (index into voice_names): loads its picked checkpoint.
    SelectModel(usize),
    /// A checkpoint of the selected voice (index into checkpoint_names).
    SelectCheckpoint(usize),
    SelectGpu(usize),
    SelectInputSource(usize),
    SelectInput(usize),
    SelectOutput(usize),
    SelectMonitor(usize),
    SelectRecordingMode(usize),
    SelectLoudnessTarget(usize),
    SelectDenoiseMethod(usize),
    SelectHushwireModel(usize),
    /// Show Amazon's download notice for Hushwire's model, then accept or cancel it.
    AskHushwireDownload,
    AcceptHushwireDownload,
    CancelHushwireDownload,
    Run(Function),
    Reset(&'static str),
    ReloadModels,
    ReloadDevices,
    /// Copy the command that flips the monitor, for a desktop keyboard shortcut.
    CopyMonitorCommand,
    PickAudioFile,
    PickRecordingFolder,
    Picked(PickTarget, Option<String>),
    FilePlay,
    FilePause,
    FileStop,
    FileSeek(f32),
    FileSeekReleased,
    ToggleRecording,
    OpenRecordingFolder,
    SaveLog,
    ClearLog,
    CloseToast(toaster::ToastId),
    /// Files are being dragged over the window (true) or left it (false).
    DragHover(bool),
    FilesDropped(Option<DroppedFiles>),
    /// Library: choose voice files to add, and the files chosen.
    AddVoices,
    VoicesPicked(Vec<String>),
    /// Change the output gain by the output-level suggestion.
    ApplyLoudness,
    OpenLibrary,
    LibrarySearch(String),
    LibrarySort(usize),
    /// Open or close one voice in the Library (by name).
    ToggleLibraryVoice(String),
    LibraryExpandAll,
    LibraryCollapseAll,
    /// The Library scrolled: pixels left below the visible part (more rows load near the end).
    LibraryScrolled(f32),
    LibraryShowMore,
    SelectModelByName(String),
    OpenModelFolder(String),
    /// Ask before moving a model to the Trash.
    AskDeleteModel(String),
    ConfirmDeleteModel,
    CancelDeleteModel,
    /// Ask before moving a voice and all its checkpoints (their count) to the Trash.
    AskDeleteVoice(String, usize),
    ConfirmDeleteVoice,
    CancelDeleteVoice,
    AskRenameModel(String),
    /// Ask where to save a model as one .cvc file, to share it.
    ExportModel(String),
    /// The chosen file for an export (None if cancelled).
    ExportTo(String, Option<String>),
    RenameInput(String),
    ConfirmRenameModel,
    CancelRenameModel,
    /// Library: what an update or a rebuild would bring a voice (its dialog), and its actions.
    ShowUpgrade(String),
    CloseUpgrade,
    UpdateVoice(String),
    /// Choose a folder of the voice's own recordings when its training audio isn't on this machine.
    PickUpgradeAudio(String),
    UpgradeAudioPicked(String, Option<String>),
    DismissUpgrade(String),
    /// The Library's banner was dismissed: the voices it names stop calling for attention (they keep their badges).
    AcknowledgeUpgrades,
    /// Periodic animation tick for ballistic meter decay and live control-bar glow.
    AnimTick,
}

#[derive(Clone, Copy, Debug)]
pub enum PickTarget {
    AudioFile,
    RecordingFolder,
}

pub struct App {
    core: Core,
    nav: nav_bar::Model,
    engine: Option<Handle>,
    pub connection: Connection,
    pub state: Option<State>,
    pub meters: Meters,
    pub meter_bank: crate::meter::MeterBank,
    pub log: String,
    pub status: String,
    /// Slider being dragged; its local value wins over incoming state.
    dragging: Option<Num>,
    pub seek_preview: Option<f32>,
    /// Slider value being typed in, with its text so far.
    pub editing: Option<(Num, String)>,
    pub starting: bool,
    pub drag_hover: bool,
    pending: HashMap<u64, Pending>,
    /// Request id of the log history fetched after connecting.
    log_request: Option<u64>,
    pub toasts: toaster::Toasts<Message>,
    // Dropdown labels, rebuilt when the state changes.
    pub model_names: Vec<String>,
    /// Each voice once (the Model page's selector), and the checkpoint picking each one loads.
    pub voice_names: Vec<String>,
    voice_checkpoints: Vec<String>,
    /// The selected voice's checkpoints: model names and their labels.
    pub checkpoint_names: Vec<String>,
    pub checkpoint_labels: Vec<String>,
    pub gpu_labels: Vec<String>,
    pub input_labels: Vec<String>,
    pub output_labels: Vec<String>,
    pub monitor_labels: Vec<String>,
    pub source_labels: Vec<String>,
    pub recording_mode_labels: Vec<String>,
    pub loudness_target_labels: Vec<String>,
    pub denoise_method_labels: Vec<String>,
    pub hushwire_model_labels: Vec<String>,
    /// Hushwire's download notice is open.
    pub confirm_hushwire: bool,
    /// Library page: search text, sort (index into LIBRARY_SORTS) and the
    /// model awaiting delete confirmation.
    pub library_query: String,
    pub library_sort: usize,
    pub library_sort_labels: Vec<String>,
    /// Voices open in the Library (lowercase names); None until the user opens or closes one: then only the
    /// voice in use is open. Closed voices show their header only, so a large library opens at once.
    pub library_open: Option<HashSet<String>>,
    /// The same while searching: None opens every voice the search finds; cleared by each new search.
    pub library_search_open: Option<HashSet<String>>,
    /// Rows (voice headers and checkpoints) the Library builds; more as it is scrolled to the end.
    pub library_limit: usize,
    pub confirm_delete: Option<String>,
    /// Voice (and its number of checkpoints) awaiting delete confirmation.
    pub confirm_delete_voice: Option<(String, usize)>,
    /// Model being renamed and the new name typed so far.
    pub renaming: Option<(String, String)>,
    /// The voice whose upgrade dialog is open.
    pub upgrade_voice: Option<String>,
    /// The Merge page: each slot's voice and strength (0-100), the new name, the voices that can
    /// be merged (with their families), and whether a merge or live preview is running.
    pub merge_slots: Vec<(Option<String>, f32)>,
    pub merge_name: String,
    pub merge_labels: Vec<String>,
    pub merge_families: Vec<String>,
    pub merging: bool,
    pub merge_preview_starting: bool,
    merge_preview_inflight: Option<u64>,
    merge_preview_dirty: bool,
    /// A typed value to apply once the unfocus is known not to be Escape.
    blur_pending: Option<(Num, String)>,
    /// The Model page's pitch shaping panel is open.
    pub pitch_advanced_open: bool,
    /// Saved custom pitch curve names, current selection, and name input for saving.
    pub pitch_curve_names: Vec<String>,
    pub selected_curve_preset: Option<usize>,
    pub pitch_curve_name_input: String,
    pending_saved_curve: Option<String>,
    /// When learning the user's speaking baseline: (started_at, voiced Hz samples).
    pub baseline_learn: Option<(std::time::Instant, Vec<f32>)>,
    /// New releases: the backend's state and whether the update window is open.
    pub updates: crate::update::Updates,
}

/// Library sort orders: by name, or newest first.
pub const LIBRARY_SORTS: [&str; 2] = ["name", "newest"];

impl cosmic::Application for App {
    type Executor = cosmic::executor::Default;
    type Flags = ();
    type Message = Message;
    const APP_ID: &'static str = APP_ID;

    fn core(&self) -> &Core {
        &self.core
    }

    fn core_mut(&mut self) -> &mut Core {
        &mut self.core
    }

    fn init(core: Core, _flags: ()) -> (Self, Task<Message>) {
        let mut nav = nav_bar::Model::default();
        for (page, title, icon) in [
            (Page::Model, fl!("page-model"), "avatar-default-symbolic"),
            (Page::Library, fl!("page-library"), "view-list-symbolic"),
            (Page::Merge, fl!("page-merge"), "media-playlist-shuffle-symbolic"),
            (Page::Audio, fl!("page-audio"), "audio-card-symbolic"),
            (
                Page::Performance,
                fl!("page-performance"),
                "speedometer-symbolic",
            ),
            (
                Page::Recording,
                fl!("page-recording"),
                "media-record-symbolic",
            ),
            (Page::Log, fl!("page-log"), "utilities-terminal-symbolic"),
            (Page::About, fl!("page-about"), "help-about-symbolic"),
        ] {
            nav.insert()
                .text(title)
                .icon(widget::icon::from_name(icon))
                .data(page);
        }
        nav.activate_position(0);
        let mut app = App {
            core,
            nav,
            engine: None,
            connection: Connection::Connecting,
            state: None,
            meters: Meters::default(),
            meter_bank: crate::meter::MeterBank::default(),
            log: String::new(),
            status: String::new(),
            dragging: None,
            seek_preview: None,
            editing: None,
            starting: false,
            drag_hover: false,
            pending: HashMap::new(),
            log_request: None,
            toasts: toaster::Toasts::new(Message::CloseToast),
            model_names: Vec::new(),
            voice_names: Vec::new(),
            voice_checkpoints: Vec::new(),
            checkpoint_names: Vec::new(),
            checkpoint_labels: Vec::new(),
            gpu_labels: Vec::new(),
            input_labels: Vec::new(),
            output_labels: Vec::new(),
            monitor_labels: Vec::new(),
            source_labels: vec![fl!("source-microphone"), fl!("source-file")],
            denoise_method_labels: vec![
                fl!("denoise-method-hushwire"),
                fl!("denoise-method-rnnoise"),
            ],
            hushwire_model_labels: vec![
                fl!("hushwire-model-c10"),
                fl!("hushwire-model-c20"),
                fl!("hushwire-model-c50"),
                fl!("hushwire-model-c100"),
            ],
            confirm_hushwire: false,
            loudness_target_labels: vec![
                fl!("loudness-target-voice-chat"),
                fl!("loudness-target-streaming"),
            ],
            recording_mode_labels: vec![
                fl!("recording-separate"),
                fl!("recording-mix"),
                fl!("recording-stereo"),
            ],
            library_query: String::new(),
            library_sort: 0,
            library_sort_labels: vec![fl!("library-sort-name"), fl!("library-sort-newest")],
            library_open: None,
            library_search_open: None,
            library_limit: crate::library::ROWS_STEP,
            confirm_delete: None,
            confirm_delete_voice: None,
            upgrade_voice: None,
            renaming: None,
            blur_pending: None,
            merge_slots: vec![(None, 50.0), (None, 50.0)],
            merge_name: String::new(),
            pitch_advanced_open: false,
            pitch_curve_names: Vec::new(),
            selected_curve_preset: None,
            pitch_curve_name_input: String::new(),
            pending_saved_curve: None,
            baseline_learn: None,
            merge_labels: Vec::new(),
            merge_families: Vec::new(),
            merging: false,
            merge_preview_starting: false,
            merge_preview_inflight: None,
            merge_preview_dirty: false,
            updates: crate::update::Updates::default(),
        };
        let task = app.update_title();
        (app, task)
    }

    fn nav_model(&self) -> Option<&nav_bar::Model> {
        Some(&self.nav)
    }

    fn on_nav_select(&mut self, id: nav_bar::Id) -> Task<Message> {
        self.nav.activate(id);
        self.update_title()
    }

    fn subscription(&self) -> Subscription<Message> {
        use cosmic::iced::keyboard::{self, Key, key::Named};
        use cosmic::iced::{Event, event};
        let mut subs = vec![
            Subscription::run(engine::connection).map(Message::Engine),
            // Every Escape press, also ones a text field already handled.
            event::listen_with(|event, _status, _window| match event {
                Event::Keyboard(keyboard::Event::KeyPressed {
                    key: Key::Named(Named::Escape),
                    ..
                }) => Some(Message::EscapePressed),
                _ => None,
            }),
        ];
        let running = self.state.as_ref().is_some_and(|s| s.running);
        if self.meter_bank.is_animating(running) {
            subs.push(Subscription::run(anim_ticker));
        }
        Subscription::batch(subs)
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Engine(event) => return self.handle_engine(event),
            Message::Update(msg) => {
                let effect = self.updates.on_msg(msg);
                return self.apply_update_effect(effect);
            }
            Message::Num(num, value) => {
                self.dragging = Some(num);
                if let Some(state) = &mut self.state {
                    num.set(&mut state.settings, value);
                }
                if !num.needs_restart() {
                    self.send_setting(num.key(), json!(value));
                }
            }
            Message::TogglePitchAdvanced => {
                self.pitch_advanced_open = !self.pitch_advanced_open;
            }
            Message::PitchCurveMode(mode) => {
                if let Some(state) = &mut self.state {
                    state.settings.pitch_curve_mode = mode.to_string();
                }
                self.send_setting("pitch_curve_mode", json!(mode));
            }
            Message::PitchCurvePreset(strength) => {
                if let Some(state) = &mut self.state {
                    state.settings.pitch_curve_strength = strength;
                }
                self.send_setting("pitch_curve_strength", json!(strength));
            }
            Message::PitchCurvePointsChanged(points) => {
                if let Some(state) = &mut self.state {
                    state.settings.pitch_curve_points = points.clone();
                }
                self.selected_curve_preset = None;
                self.send_setting("pitch_curve_points", json!(points));
            }
            Message::PitchCurveReset => {
                let pts = engine::default_curve_points();
                if let Some(state) = &mut self.state {
                    state.settings.pitch_curve_points = pts.clone();
                }
                self.selected_curve_preset = None;
                self.send_setting("pitch_curve_points", json!(pts));
            }
            Message::SelectPitchCurvePreset(index) => {
                if let Some(name) = self.pitch_curve_names.get(index).cloned()
                    && let Some(points) = self
                        .state
                        .as_ref()
                        .and_then(|s| s.pitch_curves.get(&name))
                        .cloned()
                {
                    self.selected_curve_preset = Some(index);
                    self.pitch_curve_name_input = name;
                    if let Some(state) = &mut self.state {
                        state.settings.pitch_curve_mode = "custom".to_string();
                        state.settings.pitch_curve_points = points.clone();
                    }
                    self.send(
                        "update_settings",
                        json!({"settings": {"pitch_curve_mode": "custom", "pitch_curve_points": points}}),
                    );
                }
            }
            Message::PitchCurveNameInput(text) => {
                self.pitch_curve_name_input = text;
            }
            Message::SavePitchCurvePreset => {
                let name: String = self.pitch_curve_name_input.trim().chars().take(64).collect();
                if !name.is_empty()
                    && let Some(points) = self
                        .state
                        .as_ref()
                        .map(|s| s.settings.pitch_curve_points.clone())
                {
                    self.pending_saved_curve = Some(name.clone());
                    self.send("save_pitch_curve", json!({"name": name, "points": points}));
                }
            }
            Message::DeletePitchCurvePreset => {
                if let Some(idx) = self.selected_curve_preset
                    && let Some(name) = self.pitch_curve_names.get(idx).cloned()
                {
                    self.selected_curve_preset = None;
                    if self.pitch_curve_name_input.trim() == name {
                        self.pitch_curve_name_input.clear();
                    }
                    self.send("delete_pitch_curve", json!({"name": name}));
                }
            }
            Message::LearnBaseline => {
                if self.baseline_learn.is_some() {
                    self.baseline_learn = None;
                } else if self.state.as_ref().is_some_and(|s| s.running) {
                    self.baseline_learn = Some((std::time::Instant::now(), Vec::new()));
                }
            }
            Message::NumReleased(num) => {
                self.dragging = None;
                if num.needs_restart()
                    && let Some(value) = self.state.as_ref().map(|s| num.get(&s.settings))
                {
                    self.send_setting(num.key(), json!(value));
                }
            }
            Message::EditValue(num) => {
                let Some(state) = &self.state else {
                    return Task::none();
                };
                self.editing = Some((num, num.edit_text(num.get(&state.settings))));
                let id = VALUE_INPUT_ID.clone();
                return Task::batch([
                    widget::text_input::focus(id.clone()),
                    widget::text_input::select_all(id),
                ]);
            }
            Message::EditInput(text) => {
                if let Some((_, current)) = &mut self.editing {
                    *current = text;
                }
            }
            Message::EditSubmit => {
                let Some((num, text)) = self.editing.take() else {
                    return Task::none();
                };
                match num.parse(&text) {
                    Some(value) => self.apply_typed(num, value),
                    // Keep the field open so the typo can be fixed.
                    None => self.editing = Some((num, text)),
                }
            }
            Message::EditBlur => {
                // Escape also unfocuses; its key event follows within a frame
                // and cancels this before it applies.
                self.blur_pending = self.editing.clone();
                return cosmic::task::future(async {
                    tokio::time::sleep(BLUR_APPLY_DELAY).await;
                    Message::EditBlurApply
                });
            }
            Message::EditBlurApply => {
                let Some((num, text)) = self.blur_pending.take() else {
                    return Task::none();
                };
                // Another value may have been opened meanwhile: close only this one.
                if self.editing.as_ref().is_some_and(|(editing, _)| *editing == num) {
                    self.editing = None;
                }
                // Invalid text is dropped: clicking away leaves the value as it was.
                if let Some(value) = num.parse(&text) {
                    self.apply_typed(num, value);
                }
            }
            Message::EscapePressed => {
                self.blur_pending = None;
                self.editing = None;
                self.confirm_delete = None;
                self.confirm_delete_voice = None;
                self.renaming = None;
            }
            Message::Toggle(toggle, value) => self.send_setting(toggle.key(), json!(value)),
            Message::SelectModel(index) => {
                if let Some(name) = self.voice_checkpoints.get(index).cloned() {
                    self.send_setting("model_name", json!(name));
                }
            }
            Message::SelectCheckpoint(index) => {
                if let Some(name) = self.checkpoint_names.get(index).cloned() {
                    self.send_setting("model_name", json!(name));
                }
            }
            Message::SelectGpu(index) => {
                let id = self
                    .state
                    .as_ref()
                    .and_then(|state| state.gpus.get(index))
                    .map(|gpu| gpu.id.clone());
                if let Some(id) = id {
                    self.send_setting("gpu", json!(id));
                }
            }
            Message::SelectInputSource(index) => {
                self.send_setting("input_source", json!(INPUT_SOURCES[index]));
            }
            Message::SelectInput(index) => {
                if let Some(label) = self.input_labels.get(index).cloned() {
                    self.send_setting("input_device", json!(label));
                }
            }
            Message::SelectOutput(index) => {
                if let Some(label) = self.output_labels.get(index).cloned() {
                    self.send_setting("output_device", json!(label));
                }
            }
            Message::SelectMonitor(index) => {
                // Index 0 is "Disabled"; the rest mirror the output list.
                let value = match index {
                    0 => Value::Null,
                    _ => self.output_labels.get(index - 1).cloned().into(),
                };
                self.send_setting("monitor_device", value);
            }
            Message::SelectLoudnessTarget(index) => {
                // The next meters event carries the reading for the new target.
                self.meters.loudness = None;
                self.send_setting("loudness_target", json!(LOUDNESS_TARGETS[index]));
            }
            Message::SelectDenoiseMethod(index) => {
                self.send_setting("input_denoise_method", json!(DENOISE_METHODS[index]));
            }
            Message::SelectHushwireModel(index) => {
                self.send_setting("hushwire_model", json!(HUSHWIRE_MODELS[index]));
            }
            Message::AskHushwireDownload => self.confirm_hushwire = true,
            Message::CancelHushwireDownload => self.confirm_hushwire = false,
            Message::AcceptHushwireDownload => {
                self.confirm_hushwire = false;
                // Sending this records the user's acceptance of the notice.
                self.send("download_hushwire", json!({}));
            }
            Message::SelectRecordingMode(index) => {
                self.send_setting("recording_mode", json!(RECORDING_MODES[index]));
            }
            Message::Run(function) => {
                let running_same = self
                    .state
                    .as_ref()
                    .is_some_and(|s| s.running && s.function == function.id());
                if running_same {
                    self.send("stop", json!({}));
                } else {
                    self.starting = true;
                    self.status = fl!("status-preparing");
                    if let Some(id) = self.send("start", json!({"function": function.id()})) {
                        self.pending.insert(id, Pending::Start);
                    }
                }
            }
            Message::Reset(group) => {
                self.send("reset_settings", json!({"group": group}));
            }
            Message::ReloadModels => {
                self.send("reload_models", json!({}));
            }
            Message::ReloadDevices => {
                self.send("reload_devices", json!({}));
            }
            Message::CopyMonitorCommand => {
                if let Some(command) = engine::monitor_toggle_command() {
                    self.status = fl!("monitor-command-copied");
                    return cosmic::iced::clipboard::write(command);
                }
            }
            Message::PickAudioFile => {
                return pick(PickTarget::AudioFile, fl!("pick-audio-file"));
            }
            Message::PickRecordingFolder => {
                return pick(PickTarget::RecordingFolder, fl!("pick-recording-folder"));
            }
            Message::Picked(_, None) => {}
            Message::Picked(PickTarget::AudioFile, Some(path)) => {
                self.send("file_select", json!({"path": path}));
            }
            Message::Picked(PickTarget::RecordingFolder, Some(path)) => {
                self.send_setting("recording_folder", json!(path));
            }
            Message::FilePlay => {
                self.send("file_play", json!({}));
            }
            Message::FilePause => {
                self.send("file_pause", json!({}));
            }
            Message::FileStop => {
                self.send("file_stop", json!({}));
            }
            Message::FileSeek(seconds) => self.seek_preview = Some(seconds),
            Message::FileSeekReleased => {
                if let Some(seconds) = self.seek_preview.take() {
                    self.send("file_seek", json!({"seconds": seconds}));
                }
            }
            Message::ToggleRecording => {
                let recording = self.state.as_ref().is_some_and(|s| s.recording);
                if recording {
                    if let Some(id) = self.send("record_stop", json!({})) {
                        self.pending.insert(id, Pending::RecordStop);
                    }
                } else {
                    self.send("record_start", json!({}));
                }
            }
            Message::OpenRecordingFolder => {
                if let Some(state) = &self.state {
                    let folder = state.settings.recording_folder.clone();
                    let _ = std::fs::create_dir_all(&folder);
                    if let Err(error) = std::process::Command::new("xdg-open").arg(&folder).spawn()
                    {
                        return self.toast(error.to_string());
                    }
                }
            }
            Message::SaveLog => {
                if let Some(id) = self.send("save_log", json!({})) {
                    self.pending.insert(id, Pending::SaveLog);
                }
            }
            Message::ClearLog => {
                self.log.clear();
                self.send("clear_log", json!({}));
            }
            Message::CloseToast(id) => self.toasts.remove(id),
            Message::DragHover(hovering) => self.drag_hover = hovering,
            Message::FilesDropped(files) => {
                self.drag_hover = false;
                let paths = files.map(|files| files.0).unwrap_or_default();
                return self.import_models(paths);
            }
            Message::AddVoices => return pick_voices(fl!("library-add")),
            Message::VoicesPicked(paths) => return self.import_models(paths),
            Message::OpenLibrary => {
                let library = self
                    .nav
                    .iter()
                    .find(|&id| self.nav.data::<Page>(id) == Some(&Page::Library));
                if let Some(id) = library {
                    return self.on_nav_select(id);
                }
            }
            Message::LibrarySearch(text) => {
                self.library_query = text;
                self.library_search_open = None;
                self.library_limit = crate::library::ROWS_STEP;
            }
            Message::LibrarySort(index) => {
                self.library_sort = index.min(LIBRARY_SORTS.len() - 1);
                self.library_limit = crate::library::ROWS_STEP;
            }
            Message::ToggleLibraryVoice(voice) => {
                let Some(state) = &self.state else { return Task::none() };
                let open = if self.library_query.trim().is_empty() {
                    let selected = crate::library::selected_voice(state);
                    self.library_open.get_or_insert_with(|| HashSet::from([selected]))
                } else {
                    let found = crate::library::matching_voices(self, state);
                    self.library_search_open.get_or_insert(found)
                };
                let key = voice.to_lowercase();
                if !open.remove(&key) {
                    open.insert(key);
                }
            }
            Message::LibraryExpandAll => {
                if !self.library_query.trim().is_empty() {
                    self.library_search_open = None;
                } else if let Some(state) = &self.state {
                    self.library_open = Some(state.models.iter().map(|m| crate::library::voice_of(m).to_lowercase()).collect());
                }
            }
            Message::LibraryCollapseAll => {
                if self.library_query.trim().is_empty() {
                    self.library_open = Some(HashSet::new());
                } else {
                    self.library_search_open = Some(HashSet::new());
                }
                self.library_limit = crate::library::ROWS_STEP;
            }
            Message::LibraryScrolled(left) => {
                if left < crate::library::LOAD_MORE_WITHIN && self.library_more() {
                    self.library_limit += crate::library::ROWS_STEP;
                }
            }
            Message::LibraryShowMore => self.library_limit += crate::library::ROWS_STEP,
            Message::SelectModelByName(name) => self.send_setting("model_name", json!(name)),
            Message::OpenModelFolder(name) => {
                // The folder the engine reports (a checkpoint lives in its voice's folder, not one
                // named after it); models/<name> from an older engine.
                let reported = self
                    .state
                    .as_ref()
                    .and_then(|state| state.models.iter().find(|model| model.name == name))
                    .map(|model| model.folder.clone())
                    .filter(|folder| !folder.is_empty());
                let folder = match reported {
                    Some(folder) => std::path::PathBuf::from(folder),
                    None => match engine::project_dir() {
                        Some(root) => root.join("models").join(&name),
                        None => return Task::none(),
                    },
                };
                if !folder.is_dir() {
                    return self.toast(format!("{} not found", folder.display()));
                }
                if let Err(error) = std::process::Command::new("xdg-open").arg(&folder).spawn() {
                    return self.toast(error.to_string());
                }
            }
            Message::ExportModel(name) => {
                return cosmic::task::future(async move {
                    let dialog = file_chooser::save::Dialog::new()
                        .title(fl!("export-model-title"))
                        .file_name(format!("{name}.cvc"));
                    let path = dialog
                        .save_file()
                        .await
                        .ok()
                        .and_then(|response| response.url().and_then(|url| url.to_file_path().ok()))
                        .map(|path| path.to_string_lossy().into_owned());
                    Message::ExportTo(name, path)
                });
            }
            Message::ExportTo(_, None) => {}
            Message::ExportTo(name, Some(path)) => {
                self.send("export_model", json!({"name": name, "path": path}));
            }
            Message::AskDeleteModel(name) => self.confirm_delete = Some(name),
            Message::CancelDeleteModel => self.confirm_delete = None,
            Message::AskDeleteVoice(voice, count) => self.confirm_delete_voice = Some((voice, count)),
            Message::CancelDeleteVoice => self.confirm_delete_voice = None,
            Message::ConfirmDeleteVoice => {
                if let Some((voice, _)) = self.confirm_delete_voice.take() {
                    self.send("delete_voice", json!({"voice": voice}));
                }
            }
            Message::ShowUpgrade(voice) => self.upgrade_voice = Some(voice),
            Message::CloseUpgrade => self.upgrade_voice = None,
            Message::UpdateVoice(voice) => {
                self.upgrade_voice = None;
                self.send("update_voice", json!({"voice": voice}));
            }
            Message::PickUpgradeAudio(voice) => {
                self.upgrade_voice = None;
                let title = fl!("upgrade-pick-audio");
                return cosmic::task::future(async move {
                    let response = file_chooser::open::Dialog::new().title(title).open_folder().await;
                    let path = response
                        .ok()
                        .and_then(|response| response.url().to_file_path().ok())
                        .map(|path| path.to_string_lossy().into_owned());
                    Message::UpgradeAudioPicked(voice, path)
                });
            }
            Message::UpgradeAudioPicked(_, None) => {}
            Message::UpgradeAudioPicked(voice, Some(audio)) => {
                self.send("update_voice", json!({"voice": voice, "audio": audio}));
            }
            Message::AcknowledgeUpgrades => {
                self.send("acknowledge_upgrades", json!({}));
            }
            Message::AnimTick => {
                let running = self.state.as_ref().is_some_and(|s| s.running);
                self.meter_bank.step(&self.meters, running);
            }
            Message::DismissUpgrade(voice) => {
                self.upgrade_voice = None;
                self.send("dismiss_upgrade", json!({"voice": voice}));
            }
            Message::AskRenameModel(name) => {
                self.renaming = Some((name.clone(), name));
                let id = RENAME_INPUT_ID.clone();
                return Task::batch([
                    widget::text_input::focus(id.clone()),
                    widget::text_input::select_all(id),
                ]);
            }
            Message::RenameInput(text) => {
                if let Some((_, current)) = &mut self.renaming {
                    *current = text;
                }
            }
            Message::CancelRenameModel => self.renaming = None,
            Message::ConfirmRenameModel => {
                if let Some((name, new_name)) = self.renaming.take() {
                    let new_name = new_name.trim().to_string();
                    if !new_name.is_empty() && new_name != name {
                        self.send("rename_model", json!({"name": name, "new_name": new_name}));
                    }
                }
            }
            Message::MergeVoice(slot, index) => {
                if let (Some(entry), Some(name)) = (self.merge_slots.get_mut(slot), self.merge_labels.get(index)) {
                    entry.0 = Some(name.clone());
                    if self.is_merge_previewing() {
                        self.send_merge_preview(false);
                    }
                }
            }
            Message::MergeStrength(slot, value) => {
                if let Some(entry) = self.merge_slots.get_mut(slot) {
                    entry.1 = value.round().clamp(0.0, 100.0);
                    if self.is_merge_previewing() {
                        self.send_merge_preview(false);
                    }
                }
            }
            Message::MergeAddSlot => self.merge_slots.push((None, 50.0)),
            Message::MergeRemoveSlot(slot) => {
                if self.merge_slots.len() > 2 && slot < self.merge_slots.len() {
                    self.merge_slots.remove(slot);
                    if self.is_merge_previewing() {
                        self.send_merge_preview(false);
                    }
                }
            }
            Message::MergeName(text) => self.merge_name = text,
            Message::Merge => {
                if crate::pages::merge_problem(self).is_none() && !self.merging {
                    let voices: Vec<Value> = self
                        .merge_slots
                        .iter()
                        .filter_map(|(name, strength)| Some(json!({"name": name.clone()?, "strength": strength})))
                        .collect();
                    let name = self.merge_name.trim().to_string();
                    if let Some(id) = self.send("merge_models", json!({"voices": voices, "name": name})) {
                        self.pending.insert(id, Pending::Merge);
                        self.merging = true;
                    }
                }
            }
            Message::ToggleMergePreview => {
                if self.is_merge_previewing() {
                    self.stop_merge_preview();
                } else if !self.merge_preview_starting && crate::pages::merge_preview_problem(self).is_none() {
                    self.send_merge_preview(true);
                }
            }
            Message::StopMergePreview => self.stop_merge_preview(),
            Message::OpenMerge => {
                let merge = self
                    .nav
                    .iter()
                    .find(|&id| self.nav.data::<Page>(id) == Some(&Page::Merge));
                if let Some(id) = merge {
                    return self.on_nav_select(id);
                }
            }
            Message::ConfirmDeleteModel => {
                if let Some(name) = self.confirm_delete.take() {
                    self.send("delete_model", json!({"name": name}));
                }
            }
            Message::ApplyLoudness => {
                let adjust = self.meters.loudness.as_ref().map_or(0.0, |l| l.adjust_db);
                if adjust != 0.0
                    && let Some(state) = &mut self.state
                {
                    let (min, max, _) = Num::OutputGain.range();
                    let value = (state.settings.output_gain_db + adjust).clamp(min, max);
                    state.settings.output_gain_db = value;
                    self.send_setting(Num::OutputGain.key(), json!(value));
                    // The next meters event (within 50 ms) brings the reading
                    // at the new gain; until then nothing can be applied twice.
                    self.meters.loudness = None;
                }
            }
        }
        Task::none()
    }

    fn view(&self) -> Element<'_, Message> {
        let page = self
            .nav
            .active_data::<Page>()
            .copied()
            .unwrap_or(Page::Model);
        let mut content = cosmic::iced::widget::Stack::new().push(pages::view(self, page));
        if self.drag_hover {
            content = content.push(pages::drop_overlay());
        }
        // Dropping .pth files anywhere on the window imports them as models.
        let drop_target = widget::dnd_destination::dnd_destination_for_data::<DroppedFiles, _>(
            content,
            |files, _action| Message::FilesDropped(files),
        )
        .on_enter(|_, _, _| Message::DragHover(true))
        .on_leave(|| Message::DragHover(false));
        widget::toaster(&self.toasts, drop_target)
    }

    fn dialog(&self) -> Option<Element<'_, Message>> {
        if let Some(dialog) = self.updates.dialog() {
            return Some(dialog.map(Message::Update));
        }
        if self.confirm_hushwire {
            return Some(
                widget::dialog()
                    .title(fl!("hushwire-notice-title"))
                    .body(fl!("hushwire-notice-body"))
                    .primary_action(
                        widget::button::suggested(fl!("hushwire-notice-accept"))
                            .on_press(Message::AcceptHushwireDownload),
                    )
                    .secondary_action(
                        widget::button::standard(fl!("cancel"))
                            .on_press(Message::CancelHushwireDownload),
                    )
                    .into(),
            );
        }
        if let Some(voice) = &self.upgrade_voice {
            if let Some(dialog) = upgrade_dialog(self, voice) {
                return Some(dialog);
            }
        }
        if let Some((name, new_name)) = &self.renaming {
            let trimmed = new_name.trim();
            let can_rename = !trimmed.is_empty() && trimmed != name;
            return Some(
                widget::dialog()
                    .title(fl!("rename-model-title"))
                    .body(fl!("rename-model-body"))
                    .control(
                        widget::text_input("", new_name.as_str())
                            .id(RENAME_INPUT_ID.clone())
                            .on_input(Message::RenameInput)
                            .on_submit(|_| Message::ConfirmRenameModel),
                    )
                    .primary_action(
                        widget::button::suggested(fl!("rename-model-confirm"))
                            .on_press_maybe(can_rename.then_some(Message::ConfirmRenameModel)),
                    )
                    .secondary_action(
                        widget::button::standard(fl!("cancel"))
                            .on_press(Message::CancelRenameModel),
                    )
                    .into(),
            );
        }
        if let Some((voice, count)) = &self.confirm_delete_voice {
            let count: usize = *count;
            return Some(
                widget::dialog()
                    .title(fl!("delete-voice-title"))
                    .icon(widget::icon::from_name("user-trash-symbolic").size(48))
                    .body(fl!("delete-voice-body", voice = voice.clone(), count = count))
                    .primary_action(
                        widget::button::destructive(fl!("delete-model-confirm"))
                            .on_press(Message::ConfirmDeleteVoice),
                    )
                    .secondary_action(
                        widget::button::standard(fl!("cancel")).on_press(Message::CancelDeleteVoice),
                    )
                    .into(),
            );
        }
        let name = self.confirm_delete.as_ref()?;
        Some(
            widget::dialog()
                .title(fl!("delete-model-title"))
                .icon(widget::icon::from_name("user-trash-symbolic").size(48))
                .body(fl!("delete-model-body", name = name.clone()))
                .primary_action(
                    widget::button::destructive(fl!("delete-model-confirm"))
                        .on_press(Message::ConfirmDeleteModel),
                )
                .secondary_action(
                    widget::button::standard(fl!("cancel")).on_press(Message::CancelDeleteModel),
                )
                .into(),
        )
    }

    fn footer(&self) -> Option<Element<'_, Message>> {
        self.state
            .as_ref()
            .map(|state| pages::control_bar(self, state))
    }
}

impl App {
    /// Whether the Library has rows it hasn't built yet (it builds `library_limit`).
    fn library_more(&self) -> bool {
        self.state.as_ref().is_some_and(|state| crate::library::row_count(self, state) > self.library_limit)
    }

    fn update_title(&mut self) -> Task<Message> {
        let page = self
            .nav
            .text(self.nav.active())
            .unwrap_or_default()
            .to_string();
        self.set_header_title(page.clone());
        let title = format!("{page} — {}", fl!("app-title"));
        match self.core.main_window_id() {
            Some(id) => self.set_window_title(title, id),
            None => Task::none(),
        }
    }

    fn send(&mut self, cmd: &str, args: Value) -> Option<u64> {
        let handle = self.engine.as_ref()?;
        Some(handle.send(cmd, args))
    }

    fn apply_update_effect(&mut self, effect: crate::update::Effect) -> Task<Message> {
        use crate::update::Effect;
        match effect {
            Effect::None => Task::none(),
            Effect::Send(cmd, args) => {
                self.send(cmd, args);
                Task::none()
            }
            Effect::Install => {
                self.send("install_update", json!({ "pid": std::process::id() }));
                Task::none()
            }
            // The installer waits for this window (and the engine, which stops by itself).
            Effect::Exit => cosmic::iced::exit(),
            Effect::Toast(text) => {
                self.status = text.clone();
                self.toast(text)
            }
            Effect::Open(url) => match crate::update::open_url(&url) {
                Ok(()) => Task::none(),
                Err(error) => self.toast(error.to_string()),
            },
        }
    }

    /// Import voice files, dropped on the window or chosen with Add voice.
    fn import_models(&mut self, paths: Vec<String>) -> Task<Message> {
        if paths.is_empty() {
            return Task::none();
        }
        if self.engine.is_none() || self.state.is_none() {
            return self.toast(fl!("error-not-ready"));
        }
        // Voice files are imported; anything else is not something this app takes.
        if !paths.iter().any(|path| is_model_file(path)) {
            return self.toast(fl!("error-import-no-model-file"));
        }
        self.status = fl!("status-importing-model");
        if let Some(id) = self.send("import_model", json!({"paths": paths})) {
            self.pending.insert(id, Pending::Import);
        }
        Task::none()
    }

    fn send_setting(&mut self, key: &str, value: Value) {
        self.send("update_settings", json!({"settings": {key: value}}));
    }

    /// Apply a typed slider value (Enter, or clicking away).
    fn apply_typed(&mut self, num: Num, value: f32) {
        if let Some(state) = &mut self.state {
            num.set(&mut state.settings, value);
        }
        self.send_setting(num.key(), json!(value));
    }

    fn toast(&mut self, text: String) -> Task<Message> {
        self.toasts
            .push(toaster::Toast::new(text))
            .map(cosmic::Action::App)
    }

    /// The Library's navigation entry says when voices there could be improved: an update icon and their count.
    fn mark_library(&mut self, count: usize) {
        let Some(id) = self.nav.iter().find(|&id| self.nav.data::<Page>(id) == Some(&Page::Library)) else {
            return;
        };
        let text = if count > 0 { fl!("page-library-attention") } else { fl!("page-library") };
        if self.nav.text(id) != Some(text.as_str()) {
            let icon = if count > 0 {
                widget::icon::icon(attention_icon())
            } else {
                widget::icon::from_name("view-list-symbolic").into()
            };
            self.nav.text_set(id, text);
            self.nav.icon_set(id, icon);
        }
    }

    fn apply_state(&mut self, mut state: State) {
        if let (Some(num), Some(old)) = (self.dragging, &self.state) {
            num.set(&mut state.settings, num.get(&old.settings));
        }
        self.model_names = state.models.iter().map(|m| m.name.clone()).collect();
        let prev_curve_name = self
            .pending_saved_curve
            .take()
            .or_else(|| {
                self.selected_curve_preset
                    .and_then(|i| self.pitch_curve_names.get(i))
                    .cloned()
            });
        self.pitch_curve_names = state.pitch_curves.keys().cloned().collect();
        self.pitch_curve_names
            .sort_by_key(|name| name.to_lowercase());
        self.selected_curve_preset = prev_curve_name
            .and_then(|name| self.pitch_curve_names.iter().position(|n| n == &name));
        if state.voices.is_empty() {
            // An older engine: every model is a voice of its own.
            state.voices = state
                .models
                .iter()
                .map(|m| crate::engine::Voice {
                    name: m.name.clone(),
                    checkpoints: vec![m.name.clone()],
                    checkpoint: m.name.clone(),
                })
                .collect();
        }
        self.voice_names = state.voices.iter().map(|v| v.name.clone()).collect();
        self.voice_checkpoints = state.voices.iter().map(|v| v.checkpoint.clone()).collect();
        self.checkpoint_names = state
            .selected_voice()
            .map(|voice| voice.checkpoints.clone())
            .unwrap_or_default();
        let newest = self
            .checkpoint_names
            .iter()
            .filter_map(|name| state.models.iter().find(|m| &m.name == name))
            .filter(|m| m.step.is_some())
            .max_by_key(|m| m.step)
            .map(|m| m.name.clone());
        self.checkpoint_labels = self
            .checkpoint_names
            .iter()
            .map(|name| {
                let label = state
                    .models
                    .iter()
                    .find(|m| &m.name == name)
                    .map(crate::library::checkpoint_label)
                    .unwrap_or_else(|| name.clone());
                if newest.as_ref() == Some(name) {
                    fl!("checkpoint-newest", label = label)
                } else {
                    label
                }
            })
            .collect();
        let mergeable: Vec<_> = state
            .models
            .iter()
            .filter_map(|m| Some((m.name.clone(), m.merge_family.clone()?)))
            .collect();
        self.merge_labels = mergeable.iter().map(|(name, _)| name.clone()).collect();
        self.merge_families = mergeable.into_iter().map(|(_, family)| family).collect();
        for slot in &mut self.merge_slots {
            if slot.0.as_ref().is_some_and(|name| !self.merge_labels.contains(name)) {
                slot.0 = None; // deleted or renamed meanwhile
            }
        }
        self.gpu_labels = state
            .gpus
            .iter()
            .map(|gpu| gpu.label.clone().unwrap_or_else(|| fl!("gpu-automatic")))
            .collect();
        self.input_labels = state
            .devices
            .inputs
            .iter()
            .map(|d| d.label.clone())
            .collect();
        self.output_labels = state
            .devices
            .outputs
            .iter()
            .map(|d| d.label.clone())
            .collect();
        self.monitor_labels = std::iter::once(fl!("monitor-disabled"))
            .chain(self.output_labels.iter().cloned())
            .collect();
        if !state.running {
            self.meters = Meters {
                file_position: self.meters.file_position.filter(|_| state.file.playing),
                ..Meters::default()
            };
        }
        self.mark_library(crate::library::attention_count(&state));
        self.state = Some(state);
    }

    fn handle_engine(&mut self, event: engine::Event) -> Task<Message> {
        use engine::Event;
        match event {
            Event::Connected(handle) => {
                self.engine = Some(handle);
                self.connection = Connection::Starting;
                self.pending.clear();
                self.starting = false;
                self.merge_preview_starting = false;
                self.merge_preview_inflight = None;
                self.merge_preview_dirty = false;
            }
            Event::Disconnected(reason) => {
                self.engine = None;
                self.state = None;
                self.connection = Connection::Failed(reason);
            }
            Event::Hello { state, init_error, update } => {
                let effect = match update {
                    Some(info) => self.updates.on_info(info),
                    None => crate::update::Effect::None,
                };
                let task = self.apply_update_effect(effect);
                if let Some(error) = init_error {
                    self.connection = Connection::Failed(error);
                } else if let Some(state) = state {
                    self.connection = Connection::Ready;
                    self.apply_state(*state);
                }
                // The log history arrives as a plain response.
                self.log_request = self.send("get_log", json!({}));
                return task;
            }
            Event::Update(info) => {
                let effect = self.updates.on_info(info);
                return self.apply_update_effect(effect);
            }
            Event::Ready(state) => {
                self.connection = Connection::Ready;
                self.apply_state(*state);
            }
            Event::Fatal(message) => self.connection = Connection::Failed(message),
            Event::State(state) => self.apply_state(*state),
            Event::Meters(meters) => {
                let in_hz = meters.input_pitch_hz;
                self.meters = meters;
                let running = self.state.as_ref().is_some_and(|s| s.running);
                self.meter_bank.step(&self.meters, running);
                if let Some((started, samples)) = &mut self.baseline_learn {
                    if in_hz >= 50.0 && in_hz <= 500.0 {
                        samples.push(in_hz);
                    }
                    if started.elapsed().as_secs_f32() >= 5.0 {
                        let mut collected = std::mem::take(samples);
                        self.baseline_learn = None;
                        if !collected.is_empty() {
                            collected.sort_by(|a, b| a.total_cmp(b));
                            let median = collected[collected.len() / 2].round().clamp(50.0, 500.0);
                            if let Some(state) = &mut self.state {
                                state.settings.pitch_baseline_hz = median;
                            }
                            self.send_setting("pitch_baseline_hz", json!(median));
                        }
                    }
                }
            }
            Event::Status { code, data } => {
                let text = status_text(&code, &data);
                if !text.is_empty() {
                    self.status = text;
                }
                if matches!(
                    code.as_str(),
                    "recording_saved"
                        | "stream_stopped"
                        | "pitch_analyzed"
                        | "model_deleted"
                        | "voice_deleted"
                        | "voice_updated"
                        | "model_renamed"
                        | "model_exported"
                        | "hushwire_downloaded"
                        | "index_added"
                ) {
                    return self.toast(self.status.clone());
                }
            }
            Event::Error(error) => {
                let text = error_text(&error);
                self.status = text.clone();
                return self.toast(text);
            }
            Event::Log(text) => self.append_log(&text),
            Event::Response { id, result } => return self.handle_response(id, result),
        }
        Task::none()
    }

    fn handle_response(&mut self, id: u64, result: Result<Value, ErrorInfo>) -> Task<Message> {
        if self.log_request == Some(id) {
            self.log_request = None;
            if let Ok(value) = &result {
                let history = value["text"].as_str().unwrap_or_default().to_string();
                // Keep lines that arrived as events after the request.
                let recent = std::mem::take(&mut self.log);
                self.log = history;
                if !self.log.ends_with(&recent) {
                    self.append_log(&recent);
                }
            }
            return Task::none();
        }
        let pending = self.pending.remove(&id);
        if matches!(pending, Some(Pending::Start)) {
            self.starting = false;
        }
        if matches!(pending, Some(Pending::Merge)) {
            self.merging = false;
        }
        if matches!(pending, Some(Pending::StopMergePreview)) {
            self.merge_preview_starting = false;
        }
        if self.merge_preview_inflight == Some(id) {
            self.merge_preview_inflight = None;
            self.merge_preview_starting = false;
            let dirty = std::mem::take(&mut self.merge_preview_dirty);
            if result.is_ok() && dirty && self.is_merge_previewing() {
                self.send_merge_preview(false);
            }
        }
        match (pending, result) {
            (_, Err(error)) => {
                let text = error_text(&error);
                self.status = text.clone();
                self.toast(text)
            }
            (Some(Pending::Import), Ok(value)) => {
                let names: Vec<&str> = value["models"]
                    .as_array()
                    .map(|names| names.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let text = fl!("model-imported", names = names.join(", "));
                self.status = text.clone();
                self.toast(text)
            }
            (Some(Pending::Merge), Ok(value)) => {
                let name = value["name"].as_str().unwrap_or_default().to_string();
                self.merge_name.clear();
                let text = fl!("merge-done", name = name);
                self.status = text.clone();
                self.toast(text)
            }
            (Some(Pending::SaveLog), Ok(value)) => {
                let path = value["path"].as_str().unwrap_or_default().to_string();
                self.toast(fl!("log-saved", path = path))
            }
            (Some(Pending::RecordStop), Ok(_))
            | (Some(Pending::MergePreview), Ok(_))
            | (Some(Pending::StopMergePreview), Ok(_))
            | (_, Ok(_)) => Task::none(),
        }
    }

    fn is_merge_previewing(&self) -> bool {
        self.state.as_ref().is_some_and(|s| s.merge_preview.is_some())
    }

    fn send_merge_preview(&mut self, mark_starting: bool) {
        if self.merge_preview_inflight.is_some() {
            self.merge_preview_dirty = true;
            return;
        }
        if crate::pages::merge_preview_problem(self).is_some() {
            return;
        }
        let voices: Vec<Value> = self
            .merge_slots
            .iter()
            .filter_map(|(name, strength)| Some(json!({"name": name.clone()?, "strength": strength})))
            .collect();
        if let Some(id) = self.send("merge_preview", json!({"voices": voices})) {
            self.pending.insert(id, Pending::MergePreview);
            self.merge_preview_inflight = Some(id);
            self.merge_preview_dirty = false;
            if mark_starting {
                self.merge_preview_starting = true;
            }
        }
    }

    fn stop_merge_preview(&mut self) {
        self.merge_preview_dirty = false;
        if let Some(id) = self.send("stop_merge_preview", json!({})) {
            self.pending.insert(id, Pending::StopMergePreview);
            self.merge_preview_starting = true;
        }
    }

    fn append_log(&mut self, text: &str) {
        self.log.push_str(text);
        if self.log.len() > MAX_LOG_CHARS {
            let mut cut = self.log.len() - MAX_LOG_CHARS;
            while !self.log.is_char_boundary(cut) {
                cut += 1;
            }
            self.log.drain(..cut);
        }
    }
}

/// What an update and a rebuild would bring `voice`, with what can be done about it here.
fn upgrade_dialog<'a>(app: &'a App, voice: &str) -> Option<Element<'a, Message>> {
    let state = app.state.as_ref()?;
    let checkpoints: Vec<&engine::Model> = state
        .models
        .iter()
        .filter(|model| crate::library::voice_of(model).eq_ignore_ascii_case(voice))
        .collect();
    let upgrade = &crate::library::upgrade_model(voice, &checkpoints, state)?.upgrade;
    let space = cosmic::theme::spacing();
    let list = |kind: &str| {
        upgrade
            .items
            .iter()
            .filter(|item| item.kind == kind)
            .fold(widget::column::with_capacity(4).spacing(space.space_xxxs), |column, item| {
                column.push(widget::text::body(format!("• {}", item.text())))
            })
    };
    let in_use = state.running
        && state.function == "vc"
        && checkpoints.iter().any(|model| {
            model.name == state.settings.model_name
                || state
                    .merge_preview
                    .as_ref()
                    .is_some_and(|p| p.voices.iter().any(|v| v.name == model.name))
        });
    let busy = state.voice_update.is_some();
    let mut body = widget::column::with_capacity(6).spacing(space.space_xs);
    if upgrade.has("update") {
        body = body
            .push(widget::text::heading(fl!("upgrade-update-heading")))
            .push(list("update"));
        if !upgrade.recordings {
            // a voice from someone else: the update estimates its brightness from the voice itself
            body = body.push(widget::text::caption(fl!("upgrade-estimate"))).push(
                widget::button::text(fl!("upgrade-use-recordings"))
                    .on_press_maybe((!in_use && !busy).then(|| Message::PickUpgradeAudio(voice.to_string()))),
            );
        }
    }
    if upgrade.has("rebuild") {
        body = body
            .push(widget::text::heading(fl!("upgrade-rebuild-heading")))
            .push(list("rebuild"))
            .push(widget::text::caption(fl!("upgrade-rebuild-how")));
    }
    if !upgrade.tracked {
        body = body.push(widget::text::caption(fl!("upgrade-untracked")));
    }
    let mut dialog = widget::dialog()
        .title(fl!("upgrade-title", voice = voice.to_string()))
        .control(widget::container(widget::scrollable(body.width(cosmic::iced::Length::Fill))).max_height(320.0))
        .secondary_action(widget::button::standard(fl!("upgrade-not-now")).on_press(Message::CloseUpgrade))
        .tertiary_action(
            widget::button::text(fl!("upgrade-dismiss")).on_press(Message::DismissUpgrade(voice.to_string())),
        );
    if upgrade.has("update") {
        dialog = dialog.primary_action(
            widget::button::suggested(fl!("upgrade-update-now")).on_press_maybe(
                (upgrade.can_update && !in_use && !busy).then(|| Message::UpdateVoice(voice.to_string())),
            ),
        );
        if in_use {
            dialog = dialog.body(fl!("upgrade-in-use"));
        }
    }
    Some(dialog.into())
}

/// The Library's navigation icon while voices there could be improved: an amber dot with a dark exclamation mark,
/// drawn here. Theme icons are recoloured to match the text, which hides an alert, and the theme's own warning
/// colour is a dark olive in the light theme; one bright amber reads on both light and dark sidebars.
const ATTENTION_ICON: &str = "<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16'>\
    <circle cx='8' cy='8' r='7.5' fill='#ffa800'/>\
    <rect x='6.9' y='3.2' width='2.2' height='6.4' rx='1.1' fill='#1a1a1a'/>\
    <circle cx='8' cy='12.1' r='1.25' fill='#1a1a1a'/></svg>";

pub fn attention_icon() -> widget::icon::Handle {
    widget::icon::from_svg_bytes(ATTENTION_ICON.as_bytes())
}

/// A voice: a .cvc file, as written when a voice is built, or an installed voice's description
/// (`.nextvc.json` is the earlier spelling).
fn is_model_file(path: &str) -> bool {
    let lower = path.to_lowercase();
    lower.ends_with(".cvc") || lower.ends_with(".causalvc.json") || lower.ends_with(".nextvc.json")
}

fn pick(target: PickTarget, title: String) -> Task<Message> {
    cosmic::task::future(async move {
        let dialog = file_chooser::open::Dialog::new().title(title);
        let response = match target {
            PickTarget::AudioFile => dialog.open_file().await,
            PickTarget::RecordingFolder => dialog.open_folder().await,
        };
        let path = response
            .ok()
            .and_then(|response| response.url().to_file_path().ok())
            .map(|path| path.to_string_lossy().into_owned());
        Message::Picked(target, path)
    })
}

/// Voice files to add (cancelling adds none).
fn pick_voices(title: String) -> Task<Message> {
    cosmic::task::future(async move {
        let response = file_chooser::open::Dialog::new().title(title).open_files().await;
        let paths = response
            .map(|response| {
                response
                    .urls()
                    .iter()
                    .filter_map(|url| url.to_file_path().ok())
                    .map(|path| path.to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        Message::VoicesPicked(paths)
    })
}

/// Translate an engine status code.
pub fn status_text(code: &str, data: &Value) -> String {
    let text = |key: &str| {
        data.get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    match code {
        "preparing" => fl!("status-preparing"),
        "loading_model" => fl!("status-loading-model"),
        "checkpoint_switched" => fl!("status-checkpoint-switched", name = text("name")),
        "preparing_inference" => fl!("status-preparing-inference"),
        "starting_audio" => fl!("status-starting-audio"),
        "conversion_started" => fl!("status-conversion-started"),
        "passthrough_started" => fl!("status-passthrough-started"),
        "conversion_stopped" => fl!("status-conversion-stopped"),
        "passthrough_stopped" => fl!("status-passthrough-stopped"),
        "settings_changed" => fl!("status-settings-changed"),
        "stream_stopped" => fl!("status-stream-stopped"),
        "file_selected" => fl!("status-file-selected", name = text("name")),
        "playing" => fl!("status-playing"),
        "paused" => fl!("status-paused"),
        "playback_stopped" => fl!("status-playback-stopped"),
        "recording_started" => fl!("status-recording-started"),
        "importing_model" => fl!("status-importing-model"),
        "merging_models" => fl!("status-merging-models"),
        // The toast from the merge response names the voice.
        "model_merged" => String::new(),
        "merge_preview_started" => fl!("status-merge-preview-started"),
        "merge_preview_stopped" => fl!("status-merge-preview-stopped"),
        "model_deleted" => fl!("status-model-deleted", name = text("name")),
        "voice_deleted" => fl!("status-voice-deleted", voice = text("voice")),
        "voice_updating" => fl!("status-voice-updating", voice = text("voice")),
        "voice_updated" => fl!("status-voice-updated", voice = text("voice")),
        "switching_model" => fl!("status-switching-model", name = text("name")),
        "model_switched" => fl!("status-model-switched", name = text("name")),
        "index_added" => {
            let replaced = data
                .get("replaced")
                .and_then(Value::as_array)
                .is_some_and(|list| !list.is_empty());
            if replaced {
                fl!("status-index-replaced", name = text("name"), index = text("index"))
            } else {
                fl!("status-index-added", name = text("name"), index = text("index"))
            }
        }
        "model_exported" => fl!("status-model-exported", name = text("name"), path = text("path")),
        "hushwire_downloaded" => fl!("status-hushwire-downloaded"),
        "model_renamed" => fl!(
            "status-model-renamed",
            name = text("name"),
            new_name = text("new_name")
        ),
        "analyzing_pitch" => fl!("status-analyzing-pitch", name = text("name")),
        "pitch_analyzed" => fl!(
            "status-pitch-analyzed",
            name = text("name"),
            hz = format!("{:.1}", data.get("median_hz").and_then(Value::as_f64).unwrap_or(0.0)),
            minutes = format!("{:.1}", data.get("seconds").and_then(Value::as_f64).unwrap_or(0.0) / 60.0)
        ),
        // The toast from the import response names the model.
        "model_imported" => String::new(),
        "recording_saved" => {
            let paths: Vec<&str> = data
                .get("paths")
                .and_then(Value::as_array)
                .map(|paths| paths.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            fl!("status-recording-saved", paths = paths.join("\n"))
        }
        other => other.to_string(),
    }
}

/// Translate an engine error; unknown codes fall back to its message.
pub fn error_text(error: &ErrorInfo) -> String {
    match error.code.as_str() {
        "no_model" => fl!("error-no-model"),
        "model_file_missing" => fl!("error-model-file-missing"),
        "index_missing" => fl!("error-index-missing"),
        "no_audio_file" => fl!("error-no-audio-file"),
        "ffmpeg_missing" => fl!("error-ffmpeg-missing"),
        "record_requires_running" => fl!("error-record-requires-running"),
        "no_common_samplerate" => fl!("error-no-common-samplerate"),
        "audio_start_failed" => fl!("error-audio-start-failed", detail = error.message.clone()),
        "asio_one_device" => fl!("error-asio-one-device"),
        "monitor_failed" => fl!("error-monitor-failed", detail = error.message.clone()),
        "not_ready" => fl!("error-not-ready"),
        "import_no_model_file" => fl!("error-import-no-model-file"),
        "import_failed" => fl!("error-import-failed", detail = error.message.clone()),
        "assets_missing" => {
            let paths: Vec<&str> = error.details["paths"]
                .as_array()
                .map(|paths| paths.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            fl!("error-assets-missing", paths = paths.join(", "))
        }
        "model_load_failed" => fl!("error-model-load-failed", detail = error.message.clone()),
        "no_voice_found" => fl!("error-no-voice-found"),
        "model_in_use" => fl!("error-model-in-use"),
        "delete_failed" => fl!("error-delete-failed", detail = error.message.clone()),
        "voice_update_failed" => fl!("error-voice-update-failed", detail = error.message.clone()),
        "voice_needs_audio" => fl!("error-voice-needs-audio"),
        "voice_update_busy" => fl!("error-voice-update-busy"),
        "voice_update_in_use" => fl!("error-voice-update-in-use"),
        "voice_updating" => fl!("error-voice-updating"),
        "model_name_taken" => fl!("error-model-name-taken"),
        "index_trained" => fl!("error-index-trained"),
        "index_not_index" | "index_missing_file" => fl!("error-index-not-index"),
        "index_copy_failed" => fl!("error-index-copy-failed", detail = error.message.clone()),
        "bad_model_name" => fl!("error-bad-model-name"),
        "rename_failed" => fl!("error-rename-failed", detail = error.message.clone()),
        "export_failed" => fl!("error-export-failed", detail = error.message.clone()),
        "merge_incompatible" => fl!("error-merge-incompatible"),
        "merge_failed" => fl!("error-merge-failed", detail = error.message.clone()),
        "hushwire_download_failed" => {
            fl!("error-hushwire-download-failed", detail = error.message.clone())
        }
        "hushwire_unavailable" => fl!("error-hushwire-unavailable"),
        "pitch_analysis_busy" => fl!("error-pitch-analysis-busy"),
        "pitch_analysis_failed" => {
            fl!("error-pitch-analysis-failed", detail = error.message.clone())
        }
        _ => error.message.clone(),
    }
}

/// 30 FPS tick stream active only while audio meters are moving or decaying.
fn anim_ticker() -> impl cosmic::iced::futures::Stream<Item = Message> {
    use cosmic::iced::futures::SinkExt;
    cosmic::iced::stream::channel(4, async |mut output| {
        let mut interval = tokio::time::interval(std::time::Duration::from_millis(33));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            if output.send(Message::AnimTick).await.is_err() {
                break;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{Num, is_model_file};

    #[test]
    fn model_files_are_told_apart_from_voice_clips() {
        assert!(is_model_file("/a/Voice-10000s.CausalVC.json"));
        assert!(is_model_file("/a/Voice.nextvc.json"));
        assert!(is_model_file("/a/Voice-10000s.CVC"));
        assert!(!is_model_file("/a/Voice.pth"));
        assert!(!is_model_file("/a/dataset.wav"));
    }

    #[test]
    fn parses_typed_values_with_units_signs_and_commas() {
        assert_eq!(Num::Pitch.parse("+11.5"), Some(11.5));
        assert_eq!(Num::Pitch.parse(" -3,25 "), Some(-3.25));
        assert_eq!(Num::OutputGain.parse("-6 dB"), Some(-6.0));
        assert_eq!(Num::BlockTime.range(), (0.01, 0.5, 0.01));
        assert_eq!(Num::BlockTime.parse("20 ms"), Some(0.02));
        assert_eq!(Num::BlockTime.parse("40"), Some(0.04));
        assert_eq!(Num::BlockTime.parse("0.04s"), Some(0.04));
        assert_eq!(Num::BlockTime.parse("900ms"), Some(0.5));
        assert_eq!(Num::BlockTime.edit_text(0.02), "20");
        assert_eq!(Num::FileVolume.parse("50%"), Some(0.5));
        assert_eq!(Num::NoiseGate.parse("Off"), Some(-60.0));
        assert_eq!(Num::PitchOffset.parse("+40 Hz"), Some(40.0));
        assert_eq!(Num::PitchOffset.parse("-1000"), Some(-300.0));
        assert_eq!(Num::PitchCeiling.parse("off"), Some(0.0));
        assert_eq!(Num::PitchCeiling.parse("320 Hz"), Some(320.0));
        assert_eq!(Num::PitchCeilingKeep.parse("25%"), Some(0.25));
        assert_eq!(Num::PitchFloor.range(), (0.0, 500.0, 5.0));
        assert_eq!(Num::PitchFloor.parse("off"), Some(0.0));
        assert_eq!(Num::PitchFloor.parse("185 Hz"), Some(185.0));
        assert_eq!(Num::PitchFloor.parse("900"), Some(500.0));
        assert_eq!(Num::PitchFloorKeep.parse("25%"), Some(0.25));
    }

    #[test]
    fn clamps_to_the_slider_range_and_rejects_garbage() {
        assert_eq!(Num::Pitch.parse("40"), Some(24.0));
        assert_eq!(Num::Pitch.parse("high"), None);
        assert_eq!(Num::Pitch.parse(""), None);
        assert_eq!(Num::Pitch.parse("NaN"), None);
    }

    #[test]
    fn edit_text_is_plain_and_round_trips() {
        assert_eq!(Num::Pitch.edit_text(11.5), "11.5");
        assert_eq!(Num::Pitch.edit_text(12.0), "12");
        assert_eq!(Num::FileVolume.edit_text(0.25), "25");
        for (num, value) in [
            (Num::Pitch, -7.3),
            (Num::FileVolume, 0.8),
        ] {
            let parsed = num.parse(&num.edit_text(value)).unwrap();
            assert!((parsed - value).abs() < 1e-4, "{num:?} {value} -> {parsed}");
        }
    }
}
