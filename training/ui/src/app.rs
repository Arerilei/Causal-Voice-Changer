//! Application state and message handling.

use std::collections::HashSet;

use cosmic::app::{Core, Task};
use cosmic::dialog::file_chooser;
use cosmic::iced::Subscription;
use cosmic::prelude::*;
use cosmic::widget::{self, nav_bar, toaster};
use serde_json::{Value, json};

use crate::fl;
use crate::pages;
use crate::trainer::{self, ErrorInfo, Event, Form, Gpu, Handle, Run, State};

pub const APP_ID: &str = "io.github.causalvc.Training";
const MAX_LOG_CHARS: usize = 60_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Page {
    Voice,
    Builds,
    Log,
    About,
}

/// The form's text fields; their names match the trainer's config keys.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Field {
    Name,
    Audio,
    Steps,
    SaveEvery,
    Batch,
    AppModels,
}

impl Field {
    pub fn key(self) -> &'static str {
        match self {
            Field::Name => "name",
            Field::Audio => "audio",
            Field::Steps => "steps",
            Field::SaveEvery => "save_every",
            Field::Batch => "batch",
            Field::AppModels => "app_models",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PickTarget {
    AudioFolder,
    AudioFile,
    AppModels,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunFilter {
    All,
    InProgress,
    Finished,
    MissingAudio,
}

impl RunFilter {
    pub fn from_index(index: usize) -> Self {
        match index {
            1 => Self::InProgress,
            2 => Self::Finished,
            3 => Self::MissingAudio,
            _ => Self::All,
        }
    }

    /// Whether `run` passes the status filter and contains every whitespace-separated word of `query`.
    pub fn matches(self, run: &Run, query: &str) -> bool {
        let status_ok = match self {
            Self::All => true,
            Self::InProgress => !run.has_checkpoint || run.step < run.config.steps,
            Self::Finished => run.has_checkpoint && run.step >= run.config.steps,
            Self::MissingAudio => !run.audio_exists,
        };
        if !status_ok {
            return false;
        }
        let name = run.name.to_lowercase();
        query
            .to_lowercase()
            .split_whitespace()
            .all(|word| name.contains(word))
    }
}

/// The trainer process, as shown to the user.
#[derive(Clone, Debug)]
pub enum Connection {
    Starting,
    Ready,
    Failed(String),
}

#[derive(Clone, Debug)]
pub enum Message {
    Trainer(Event),
    /// The update window and settings.
    Update(crate::update::UpdateMsg),
    Text(Field, String),
    Restart(bool),
    Noise(bool),
    Colour(bool),
    Install(bool),
    SelectBase(usize),
    SelectGpu(usize),
    Pick(PickTarget),
    Picked(PickTarget, Option<String>),
    /// Existing trainings under runs/models: expand/filter, populate the form, or delete one/many with confirmation.
    ToggleRunsOpen,
    RunsSearch(String),
    RunsFilter(usize),
    ClearRunsFilter,
    SelectRun(String),
    ToggleRunCheck(String, bool),
    SelectAllRuns,
    ClearRunSelection,
    AskDeleteRun(String),
    AskDeleteChecked,
    ConfirmDeleteRun,
    CancelDeleteRun,
    Start,
    Queue,
    Stop,
    Remove(usize),
    BuildNow(usize),
    /// The builds saved when the window last closed: into the queue, or forgotten.
    ResumeQueue,
    DiscardQueue,
    /// Dragging a queued build by its handle: pressed on one row, over another, released.
    DragStart(usize),
    DragOver(usize),
    DragEnd,
    ClearLog,
    CloseToast(toaster::ToastId),
    /// Periodic tick driving the progress bar shimmer while training.
    ShimmerTick,
}

pub struct App {
    core: Core,
    nav: nav_bar::Model,
    handle: Option<Handle>,
    pub connection: Connection,
    pub state: State,
    /// Existing trainings that can be selected to continue or deleted.
    pub runs: Vec<Run>,
    pub runs_open: bool,
    pub runs_query: String,
    pub runs_filter: usize,
    pub runs_filter_labels: Vec<String>,
    pub selected_run: Option<String>,
    pub checked_runs: HashSet<String>,
    pub confirm_delete: Option<Vec<String>>,
    pub log: String,
    toasts: toaster::Toasts<Message>,
    // The form.
    pub name: String,
    pub audio: String,
    pub steps: String,
    pub save_every: String,
    pub batch: String,
    pub restart: bool,
    pub noise: bool,
    pub colour: bool,
    pub install: bool,
    pub app_models: String,
    /// Base names from the trainer ("default" first) and their labels.
    pub bases: Vec<String>,
    pub base_labels: Vec<String>,
    pub base: usize,
    /// GPUs once the trainer has found them; `wanted_gpu` is the saved choice.
    pub gpus: Vec<Gpu>,
    pub gpu_labels: Vec<String>,
    pub gpu: usize,
    wanted_gpu: String,
    /// The field the trainer refused, with the reason, until it is edited.
    pub field_error: Option<(String, String)>,
    /// The queued build being dragged, and the row it would be dropped on.
    pub dragging: Option<usize>,
    pub drop_on: Option<usize>,
    /// New releases: the trainer's update state and whether the update window is open.
    pub updates: crate::update::Updates,
    /// Shimmer phase (0..1) for the active training progress bar.
    pub shimmer_phase: f32,
}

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
            (Page::Voice, fl!("page-voice"), "avatar-default-symbolic"),
            (Page::Builds, fl!("page-builds"), "view-list-symbolic"),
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
            handle: None,
            connection: Connection::Starting,
            state: State {
                phase: "idle".into(),
                ..State::default()
            },
            runs: Vec::new(),
            runs_open: false,
            runs_query: String::new(),
            runs_filter: 0,
            runs_filter_labels: vec![
                fl!("runs-filter-all"),
                fl!("runs-filter-in-progress"),
                fl!("runs-filter-finished"),
                fl!("runs-filter-missing-audio"),
            ],
            selected_run: None,
            checked_runs: HashSet::new(),
            confirm_delete: None,
            log: String::new(),
            toasts: toaster::Toasts::new(Message::CloseToast),
            name: String::new(),
            audio: String::new(),
            steps: "10000".into(),
            save_every: "1000".into(),
            batch: "8".into(),
            restart: false,
            noise: false,
            colour: true,
            install: true,
            app_models: String::new(),
            bases: vec!["default".into()],
            base_labels: vec![fl!("base-default")],
            base: 0,
            gpus: Vec::new(),
            gpu_labels: vec![fl!("gpu-loading")],
            gpu: 0,
            wanted_gpu: "cuda:0".into(),
            field_error: None,
            dragging: None,
            drop_on: None,
            updates: crate::update::Updates::default(),
            shimmer_phase: 0.0,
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
        use cosmic::iced::{Event as WindowEvent, event, mouse};
        let mut subs = vec![Subscription::run(trainer::connection).map(Message::Trainer)];
        if self.dragging.is_some() {
            // The release ends a drag wherever it happens, also outside the rows.
            subs.push(event::listen_with(|event, _status, _window| match event {
                WindowEvent::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => Some(Message::DragEnd),
                _ => None,
            }));
        }
        if self.state.phase == "training" {
            subs.push(Subscription::run(shimmer_ticker));
        }
        Subscription::batch(subs)
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Trainer(event) => return self.handle_trainer(event),
            Message::Update(msg) => {
                let effect = self.updates.on_msg(msg);
                return self.apply_update_effect(effect);
            }
            Message::Text(field, text) => {
                if self.field_error.as_ref().is_some_and(|(f, _)| f == field.key()) {
                    self.field_error = None;
                }
                if field == Field::Name && self.selected_run.as_deref() != Some(text.trim()) {
                    self.selected_run = None;
                }
                *self.text_mut(field) = text;
            }
            Message::Restart(on) => self.restart = on,
            Message::Noise(on) => self.noise = on,
            Message::Colour(on) => self.colour = on,
            Message::Install(on) => self.install = on,
            Message::SelectBase(index) => self.base = index,
            Message::SelectGpu(index) => {
                self.gpu = index;
                if let Some(gpu) = self.gpus.get(index) {
                    self.wanted_gpu = gpu.id.clone();
                }
            }
            Message::Pick(target) => {
                let title = match target {
                    PickTarget::AudioFolder => fl!("pick-audio-folder"),
                    PickTarget::AudioFile => fl!("pick-audio-file"),
                    PickTarget::AppModels => fl!("pick-install-folder"),
                };
                return pick(target, title);
            }
            Message::Picked(_, None) => {}
            Message::Picked(target, Some(path)) => {
                let field = match target {
                    PickTarget::AudioFolder | PickTarget::AudioFile => Field::Audio,
                    PickTarget::AppModels => Field::AppModels,
                };
                return self.update(Message::Text(field, path));
            }
            Message::ToggleRunsOpen => self.runs_open = !self.runs_open,
            Message::RunsSearch(text) => self.runs_query = text,
            Message::RunsFilter(index) => self.runs_filter = index,
            Message::ClearRunsFilter => {
                self.runs_query.clear();
                self.runs_filter = 0;
            }
            Message::SelectRun(name) => {
                if let Some(run) = self.runs.iter().find(|run| run.name == name).cloned() {
                    self.load_form_fields(run.config);
                    self.restart = false;
                    self.field_error = None;
                    self.selected_run = Some(run.name.clone());
                    return self.toast(fl!("run-loaded", name = run.name));
                }
            }
            Message::ToggleRunCheck(name, on) => {
                if on && !self.is_run_busy(&name) {
                    self.checked_runs.insert(name);
                } else {
                    self.checked_runs.remove(&name);
                }
            }
            Message::SelectAllRuns => {
                let deletable: Vec<String> = self
                    .filtered_runs()
                    .into_iter()
                    .filter(|run| !self.is_run_busy(&run.name))
                    .map(|run| run.name.clone())
                    .collect();
                self.checked_runs.extend(deletable);
            }
            Message::ClearRunSelection => {
                let visible: Vec<String> = self
                    .filtered_runs()
                    .into_iter()
                    .map(|run| run.name.clone())
                    .collect();
                for name in &visible {
                    self.checked_runs.remove(name);
                }
            }
            Message::AskDeleteRun(name) => {
                self.confirm_delete = Some(vec![name]);
            }
            Message::AskDeleteChecked => {
                let names: Vec<String> = self
                    .filtered_runs()
                    .into_iter()
                    .filter(|run| self.checked_runs.contains(&run.name) && !self.is_run_busy(&run.name))
                    .map(|run| run.name.clone())
                    .collect();
                if !names.is_empty() {
                    self.confirm_delete = Some(names);
                }
            }
            Message::ConfirmDeleteRun => {
                if let Some(names) = self.confirm_delete.take() {
                    for name in &names {
                        self.checked_runs.remove(name);
                        if self.selected_run.as_deref() == Some(name.as_str()) {
                            self.selected_run = None;
                        }
                    }
                    if names.len() == 1 {
                        let name = names[0].clone();
                        self.send("delete_run", json!({"name": name}));
                        return self.toast(fl!("run-deleted", name = name));
                    } else if !names.is_empty() {
                        let count = names.len();
                        self.send("delete_runs", json!({"names": names}));
                        return self.toast(fl!("runs-deleted", count = count));
                    }
                }
            }
            Message::CancelDeleteRun => {
                self.confirm_delete = None;
            }
            Message::Start => self.send_build("start"),
            Message::Queue => self.send_build("queue"),
            Message::Stop => self.send("stop", json!({})),
            Message::Remove(index) => self.send("remove", json!({"index": index})),
            Message::BuildNow(index) => self.send("build_now", json!({"index": index})),
            Message::ResumeQueue => self.send("resume_queue", json!({})),
            Message::DiscardQueue => self.send("discard_queue", json!({})),
            Message::DragStart(index) => {
                self.dragging = Some(index);
                self.drop_on = Some(index);
            }
            Message::DragOver(index) => {
                if self.dragging.is_some() {
                    self.drop_on = Some(index);
                }
            }
            Message::DragEnd => {
                if let (Some(from), Some(to)) = (self.dragging.take(), self.drop_on.take()) {
                    if from != to && from < self.state.queue.len() && to < self.state.queue.len() {
                        self.send("move", json!({"from": from, "to": to}));
                    }
                }
            }
            Message::ClearLog => self.log.clear(),
            Message::CloseToast(id) => self.toasts.remove(id),
            Message::ShimmerTick => {
                self.shimmer_phase = (self.shimmer_phase + 0.033 / 1.8) % 1.0;
            }
        }
        Task::none()
    }

    fn view(&self) -> Element<'_, Message> {
        let page = self.nav.active_data::<Page>().copied().unwrap_or(Page::Voice);
        widget::toaster(&self.toasts, pages::view(self, page))
    }

    fn dialog(&self) -> Option<Element<'_, Message>> {
        if let Some(names) = &self.confirm_delete {
            let (title, body) = if names.len() == 1 {
                (
                    fl!("delete-run-title", name = names[0].clone()),
                    fl!("delete-run-body"),
                )
            } else {
                let preview = if names.len() <= 6 {
                    names.join(", ")
                } else {
                    format!(
                        "{}, … (+{})",
                        names[..6].join(", "),
                        names.len() - 6
                    )
                };
                (
                    fl!("delete-runs-title", count = names.len()),
                    fl!("delete-runs-body", names = preview),
                )
            };
            return Some(
                widget::dialog()
                    .title(title)
                    .body(body)
                    .primary_action(
                        widget::button::destructive(fl!("delete")).on_press(Message::ConfirmDeleteRun),
                    )
                    .secondary_action(
                        widget::button::standard(fl!("cancel")).on_press(Message::CancelDeleteRun),
                    )
                    .into(),
            );
        }
        self.updates.dialog().map(|dialog| dialog.map(Message::Update))
    }

    fn footer(&self) -> Option<Element<'_, Message>> {
        matches!(self.connection, Connection::Ready).then(|| pages::control_bar(self))
    }
}

impl App {
    pub fn is_run_busy(&self, name: &str) -> bool {
        (self.state.running()
            && self.state.current.as_ref().is_some_and(|b| b.name == name))
            || self.state.next.as_ref().is_some_and(|b| b.name == name)
            || self.state.queue.iter().any(|b| b.name == name)
    }

    pub fn runs_filter_active(&self) -> bool {
        !self.runs_query.trim().is_empty() || self.runs_filter != 0
    }

    pub fn filtered_runs(&self) -> Vec<&Run> {
        let filter = RunFilter::from_index(self.runs_filter);
        self.runs
            .iter()
            .filter(|run| filter.matches(run, &self.runs_query))
            .collect()
    }

    fn update_title(&mut self) -> Task<Message> {
        let page = self.nav.text(self.nav.active()).unwrap_or_default().to_string();
        self.set_header_title(page.clone());
        let title = format!("{page} — {}", fl!("app-title"));
        match self.core.main_window_id() {
            Some(id) => self.set_window_title(title, id),
            None => Task::none(),
        }
    }

    fn text_mut(&mut self, field: Field) -> &mut String {
        match field {
            Field::Name => &mut self.name,
            Field::Audio => &mut self.audio,
            Field::Steps => &mut self.steps,
            Field::SaveEvery => &mut self.save_every,
            Field::Batch => &mut self.batch,
            Field::AppModels => &mut self.app_models,
        }
    }

    fn send(&self, cmd: &str, args: Value) {
        if let Some(handle) = &self.handle {
            handle.send(cmd, args);
        }
    }

    /// The form as a build config; the trainer checks it.
    fn send_build(&mut self, cmd: &str) {
        let device = self
            .gpus
            .get(self.gpu)
            .map_or(self.wanted_gpu.clone(), |gpu| gpu.id.clone());
        self.send(
            cmd,
            json!({
                "name": self.name.trim(),
                "audio": self.audio.trim(),
                "steps": self.steps.trim(),
                "save_every": self.save_every.trim(),
                "batch": self.batch.trim(),
                "base": self.bases.get(self.base).cloned().unwrap_or_else(|| "default".into()),
                "device": device,
                // Not offered in the window: every voice trains with the quality fixes.
                "fixes": true,
                "noise": self.noise,
                "colour": self.colour,
                "restart": self.restart,
                "app_models": if self.install { self.app_models.trim() } else { "" },
            }),
        );
        // Like the Tk window: starting over applies to the build just sent.
        self.restart = false;
        self.field_error = None;
    }

    fn handle_trainer(&mut self, event: Event) -> Task<Message> {
        match event {
            Event::Started(handle) => {
                self.handle = Some(handle);
                self.connection = Connection::Ready;
            }
            Event::Ended(reason) => {
                self.handle = None;
                self.connection = Connection::Failed(reason);
            }
            Event::Hello { form, bases, runs, update } => {
                self.runs = runs;
                self.apply_form(form, bases);
                if let Some(info) = update {
                    let effect = self.updates.on_info(info);
                    return self.apply_update_effect(effect);
                }
            }
            Event::Update(info) => {
                let effect = self.updates.on_info(info);
                return self.apply_update_effect(effect);
            }
            Event::Gpus(gpus) => {
                self.gpu_labels = gpus
                    .iter()
                    .map(|gpu| match &gpu.label {
                        Some(label) => format!("{label} ({})", gpu.id),
                        None if gpu.id == "cpu" => fl!("gpu-cpu"),
                        None => gpu.id.clone(),
                    })
                    .collect();
                self.gpu = gpus.iter().position(|gpu| gpu.id == self.wanted_gpu).unwrap_or(0);
                self.gpus = gpus;
            }
            Event::Runs(runs) => {
                if let Some(selected) = &self.selected_run
                    && !runs.iter().any(|run| &run.name == selected)
                {
                    self.selected_run = None;
                }
                self.checked_runs
                    .retain(|name| runs.iter().any(|run| &run.name == name));
                self.runs = runs;
            }
            Event::State(state) => {
                if state.queue.len() != self.state.queue.len() {
                    // The rows changed under the pointer: drop the drag rather than move the wrong build.
                    self.dragging = None;
                    self.drop_on = None;
                }
                let ended = self.state.running() && !state.running();
                self.state = state;
                let busy: Vec<String> = self
                    .checked_runs
                    .iter()
                    .filter(|name| self.is_run_busy(name))
                    .cloned()
                    .collect();
                for name in busy {
                    self.checked_runs.remove(&name);
                }
                if ended {
                    return self.toast(pages::phase_text(&self.state));
                }
            }
            Event::Log(text) => self.append_log(&text),
            Event::Queued { name, position } => {
                return self.toast(fl!("build-queued", name = name, position = position));
            }
            Event::Error(error) => {
                let text = error_text(&error);
                if let Some(field) = error.field.clone() {
                    self.field_error = Some((field, text.clone()));
                }
                return self.toast(text);
            }
        }
        Task::none()
    }

    fn apply_form(&mut self, form: Form, bases: Vec<String>) {
        self.base_labels = bases
            .iter()
            .map(|base| if base == "default" { fl!("base-default") } else { base.clone() })
            .collect();
        self.bases = bases;
        // The trainer restarts after a crash: keep what was typed since.
        if !self.name.is_empty() || !self.audio.is_empty() {
            self.base = self.bases.iter().position(|base| *base == form.base).unwrap_or(self.base.min(self.bases.len().saturating_sub(1)));
            return;
        }
        self.load_form_fields(form);
    }

    fn load_form_fields(&mut self, form: Form) {
        self.base = self.bases.iter().position(|base| *base == form.base).unwrap_or(0);
        self.name = form.name;
        self.audio = form.audio;
        self.steps = form.steps.to_string();
        self.save_every = form.save_every.to_string();
        self.batch = form.batch.to_string();
        self.noise = form.noise;
        self.colour = form.colour;
        self.install = !form.app_models.is_empty();
        if !form.app_models.is_empty() {
            self.app_models = form.app_models;
        } else if let Some(root) = trainer::project_dir() {
            self.app_models = root.join("realtime").join("models").to_string_lossy().into_owned();
        }
        if !form.device.is_empty() {
            self.wanted_gpu = form.device;
            if let Some(index) = self.gpus.iter().position(|gpu| gpu.id == self.wanted_gpu) {
                self.gpu = index;
            }
        }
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
            // The installer waits for this window and the trainer (which ends with it).
            Effect::Exit => cosmic::iced::exit(),
            Effect::Toast(text) => self.toast(text),
            Effect::Open(url) => match crate::update::open_url(&url) {
                Ok(()) => Task::none(),
                Err(error) => self.toast(error.to_string()),
            },
        }
    }

    fn toast(&mut self, text: String) -> Task<Message> {
        self.toasts
            .push(toaster::Toast::new(text))
            .map(cosmic::Action::App)
    }

    fn append_log(&mut self, text: &str) {
        self.log.push_str(text);
        self.log.push('\n');
        if self.log.len() > MAX_LOG_CHARS {
            let mut cut = self.log.len() - MAX_LOG_CHARS;
            while !self.log.is_char_boundary(cut) {
                cut += 1;
            }
            self.log.drain(..cut);
        }
    }
}

pub fn error_text(error: &ErrorInfo) -> String {
    match error.code.as_str() {
        "invalid_name" => fl!("error-invalid_name"),
        "missing_audio" => fl!("error-missing_audio"),
        "invalid_numbers" => fl!("error-invalid_numbers"),
        "busy" => fl!("error-busy"),
        "missing_saved" => fl!("error-missing_saved", names = error.names.join(", ")),
        "run_busy" => fl!("error-run_busy"),
        "missing_run" => fl!("error-missing_run"),
        _ => fl!("error-other", message = error.message.clone()),
    }
}

fn pick(target: PickTarget, title: String) -> Task<Message> {
    cosmic::task::future(async move {
        let dialog = file_chooser::open::Dialog::new().title(title);
        let response = match target {
            PickTarget::AudioFile => dialog.open_file().await,
            PickTarget::AudioFolder | PickTarget::AppModels => dialog.open_folder().await,
        };
        let path = response
            .ok()
            .and_then(|response| response.url().to_file_path().ok())
            .map(|path| path.to_string_lossy().into_owned());
        Message::Picked(target, path)
    })
}

/// 30 FPS tick stream active only while a training build is actively running.
fn shimmer_ticker() -> impl cosmic::iced::futures::Stream<Item = Message> {
    use cosmic::iced::futures::SinkExt;
    cosmic::iced::stream::channel(4, async |mut output| {
        let mut interval = tokio::time::interval(std::time::Duration::from_millis(33));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            if output.send(Message::ShimmerTick).await.is_err() {
                break;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_run(name: &str, step: u64, steps: u64, has_checkpoint: bool, audio_exists: bool) -> Run {
        Run {
            name: name.to_string(),
            step,
            has_checkpoint,
            audio_exists,
            config: Form {
                name: name.to_string(),
                steps,
                ..Form::default()
            },
        }
    }

    #[test]
    fn run_filter_matches_status_and_multi_word_query() {
        let in_progress = sample_run("Kira-v2-clean", 2500, 10_000, true, true);
        let no_ckpt = sample_run("Kira-fresh", 0, 10_000, false, true);
        let finished = sample_run("Nova-final", 10_000, 10_000, true, true);
        let missing_audio = sample_run("Old-voice", 4000, 10_000, true, false);

        assert!(RunFilter::All.matches(&in_progress, ""));
        assert!(RunFilter::All.matches(&in_progress, "kira clean"));
        assert!(RunFilter::All.matches(&in_progress, "  V2  KIRA "));
        assert!(!RunFilter::All.matches(&in_progress, "kira nova"));

        assert!(RunFilter::InProgress.matches(&in_progress, ""));
        assert!(RunFilter::InProgress.matches(&no_ckpt, ""));
        assert!(!RunFilter::InProgress.matches(&finished, ""));

        assert!(RunFilter::Finished.matches(&finished, ""));
        assert!(!RunFilter::Finished.matches(&in_progress, ""));
        assert!(!RunFilter::Finished.matches(&no_ckpt, ""));

        assert!(RunFilter::MissingAudio.matches(&missing_audio, ""));
        assert!(RunFilter::MissingAudio.matches(&missing_audio, "old"));
        assert!(!RunFilter::MissingAudio.matches(&in_progress, ""));
        assert!(!RunFilter::MissingAudio.matches(&missing_audio, "kira"));
    }
}
