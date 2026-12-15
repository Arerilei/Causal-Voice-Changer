//! The update window and the update settings, word for word the same in the realtime app
//! (realtime/ui/src/update.rs) and the training app (training/ui/src/update.rs): keep both copies equal.
//!
//! The Python side (causalvc/update.py, behind the engine or the trainer) checks GitHub, downloads
//! and installs; it reports every change as an `update` event carrying an [`UpdateInfo`]. This module
//! shows that and turns the user's choices into commands for it.

use cosmic::iced::Length;
use cosmic::prelude::*;
use cosmic::widget::{self, settings};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::fl;

/// The backend's update state (see causalvc.update.Updater).
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct UpdateInfo {
    /// idle, checking, none, available, downloading, ready, installing, error, failed.
    pub state: String,
    pub current: String,
    /// This folder is a git checkout: updates come with git pull, not from here.
    pub git: bool,
    pub check_at_launch: bool,
    pub version: String,
    pub name: String,
    pub notes: String,
    /// The releases before `version`, newest first, sent with "available".
    pub history: Vec<PastRelease>,
    pub url: String,
    pub progress: f32,
    pub error: String,
    /// The last check was asked for (Check for updates), not the one at launch.
    pub manual: bool,
    pub patch_notes: PatchNotes,
}

/// The installed release's notes and the earlier ones', loaded when first asked for.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct PatchNotes {
    /// idle, loading, ready, error.
    pub state: String,
    pub releases: Vec<PastRelease>,
    pub error: String,
}

#[derive(Clone, Debug)]
pub enum UpdateMsg {
    /// Download and install (or, in a git checkout, open the release page).
    Update,
    /// Ask me next time.
    Later,
    /// Skip this version.
    Skip,
    /// Check for updates now.
    Check,
    /// Check for updates at launch.
    SetCheck(bool),
    OpenPage,
    /// Show or hide the earlier releases' notes.
    ToggleHistory,
    /// Open the patch notes (or, after an error, load them again).
    PatchNotes,
    ClosePatchNotes,
    /// Close the window (a download carries on).
    Dismiss,
}

/// A release in a list of notes: Previous release notes in the update window, and the patch notes.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct PastRelease {
    pub version: String,
    /// YYYY-MM-DD, or empty.
    pub date: String,
    pub notes: String,
}

/// What the app does next.
pub enum Effect {
    None,
    /// Send this command to the backend.
    Send(&'static str, Value),
    /// The update is downloaded: send `install_update` with this process's id.
    Install,
    /// The installer has started and waits for this window: close it.
    Exit,
    Toast(String),
    /// Open this address in the browser.
    Open(String),
}

#[derive(Default)]
pub struct Updates {
    pub info: Option<UpdateInfo>,
    /// The update window is open.
    pub open: bool,
    /// Previous release notes are shown in the update window.
    pub history_open: bool,
    /// The patch notes window is open (the update window goes first).
    pub patch_notes_open: bool,
}

impl Updates {
    /// A new state from the backend (in its hello, or an `update` event).
    pub fn on_info(&mut self, info: UpdateInfo) -> Effect {
        let changed = self.info.as_ref().map(|old| old.state.as_str()) != Some(info.state.as_str());
        let effect = if !changed {
            Effect::None
        } else {
            match info.state.as_str() {
                "available" | "failed" => {
                    self.open = true;
                    self.history_open = false;
                    Effect::None
                }
                "ready" => Effect::Install,
                "installing" => Effect::Exit,
                "none" if info.manual => {
                    self.open = false;
                    Effect::Toast(fl!("update-none", version = info.current.clone()))
                }
                "error" => {
                    self.open = false;
                    Effect::Toast(info.error.clone())
                }
                _ => Effect::None,
            }
        };
        self.info = Some(info);
        effect
    }

    pub fn on_msg(&mut self, msg: UpdateMsg) -> Effect {
        let (version, url, git) = self
            .info
            .as_ref()
            .map(|info| (info.version.clone(), info.url.clone(), info.git))
            .unwrap_or_default();
        match msg {
            UpdateMsg::Update if git => {
                self.open = false;
                Effect::Open(url)
            }
            UpdateMsg::Update => Effect::Send("download_update", json!({})),
            UpdateMsg::Later => {
                self.open = false;
                Effect::Send("later_update", json!({}))
            }
            UpdateMsg::Skip => {
                self.open = false;
                Effect::Send("skip_update", json!({ "version": version }))
            }
            UpdateMsg::Check => Effect::Send("check_update", json!({ "manual": true })),
            UpdateMsg::SetCheck(on) => {
                if let Some(info) = &mut self.info {
                    info.check_at_launch = on;
                }
                Effect::Send("set_update_check", json!({ "on": on }))
            }
            UpdateMsg::OpenPage => Effect::Open(url),
            UpdateMsg::ToggleHistory => {
                self.history_open = !self.history_open;
                Effect::None
            }
            UpdateMsg::PatchNotes => {
                self.patch_notes_open = true;
                Effect::Send("get_patch_notes", json!({}))
            }
            UpdateMsg::ClosePatchNotes => {
                self.patch_notes_open = false;
                Effect::None
            }
            UpdateMsg::Dismiss => {
                self.open = false;
                Effect::None
            }
        }
    }

    pub fn dialog(&self) -> Option<Element<'_, UpdateMsg>> {
        if !self.open {
            return self.patch_notes_dialog();
        }
        let info = self.info.as_ref()?;
        let dialog = match info.state.as_str() {
            "available" => {
                let has_history = !info.history.is_empty();
                // With the earlier notes open, the new ones give up some room so the window keeps its size.
                let notes_height = if has_history && self.history_open { 120.0 } else { 240.0 };
                let notes = (!info.notes.is_empty()).then(|| {
                    widget::container(widget::scrollable(
                        widget::container(notes_view(&info.notes)).padding(clear_of_scrollbar()),
                    ))
                    .max_height(notes_height)
                });
                let mut dialog = widget::dialog()
                    .title(fl!("update-available-title", version = info.version.clone()))
                    .body(if info.git {
                        fl!("update-available-git", current = info.current.clone())
                    } else {
                        fl!("update-available-body", current = info.current.clone())
                    })
                    .primary_action(
                        widget::button::suggested(if info.git {
                            fl!("update-open-page")
                        } else {
                            fl!("update-now")
                        })
                        .on_press(UpdateMsg::Update),
                    )
                    .secondary_action(widget::button::standard(fl!("update-later")).on_press(UpdateMsg::Later))
                    .tertiary_action(widget::button::text(fl!("update-skip")).on_press(UpdateMsg::Skip));
                if let Some(notes) = notes {
                    dialog = dialog.control(notes);
                }
                if has_history {
                    dialog = dialog.control(self.history(&info.history));
                }
                dialog
            }
            "downloading" | "ready" | "installing" => widget::dialog()
                .title(fl!("update-downloading", version = info.version.clone()))
                .body(if info.state == "downloading" {
                    fl!("update-downloading-body")
                } else {
                    fl!("update-restarting")
                })
                .control(widget::progress_bar::linear::Linear::new().progress(info.progress).girth(6.0))
                .secondary_action(widget::button::standard(fl!("update-hide")).on_press(UpdateMsg::Dismiss)),
            "failed" => widget::dialog()
                .title(fl!("update-failed-title"))
                .body(info.error.as_str())
                .primary_action(widget::button::suggested(fl!("update-try-again")).on_press(UpdateMsg::Check))
                .secondary_action(widget::button::standard(fl!("update-close")).on_press(UpdateMsg::Dismiss)),
            _ => return None,
        };
        Some(dialog.into())
    }

    /// Previous release notes: a toggle, and when open the earlier releases' notes, newest first.
    fn history<'a>(&self, history: &'a [PastRelease]) -> Element<'a, UpdateMsg> {
        let space = cosmic::theme::spacing();
        let chevron = if self.history_open { "go-down-symbolic" } else { "go-next-symbolic" };
        let toggle = widget::button::custom(
            widget::row::with_capacity(2)
                .push(widget::icon::from_name(chevron).size(16))
                .push(widget::text::body(fl!("update-history")))
                .spacing(space.space_xs)
                .align_y(cosmic::iced::Alignment::Center),
        )
        .class(cosmic::theme::Button::Text)
        .on_press(UpdateMsg::ToggleHistory);
        let mut column = widget::column::with_capacity(2).push(toggle).spacing(space.space_xs);
        if self.history_open {
            column = column.push(widget::container(release_list(history)).max_height(240.0));
        }
        column.into()
    }

    /// View patch notes: what the installed release and the earlier ones changed.
    fn patch_notes_dialog(&self) -> Option<Element<'_, UpdateMsg>> {
        if !self.patch_notes_open {
            return None;
        }
        let notes = &self.info.as_ref()?.patch_notes;
        let dialog = widget::dialog()
            .title(fl!("patch-notes"))
            .secondary_action(widget::button::standard(fl!("update-close")).on_press(UpdateMsg::ClosePatchNotes));
        let dialog = match notes.state.as_str() {
            // Filling the height, not asking for one: the list then leaves room for Close in a small window.
            "ready" => dialog
                .control(widget::container(release_list(&notes.releases)).height(Length::Fill))
                .max_height(640.0),
            "error" => dialog
                .body(notes.error.as_str())
                .primary_action(widget::button::suggested(fl!("update-try-again")).on_press(UpdateMsg::PatchNotes)),
            _ => dialog.body(fl!("patch-notes-loading")),
        };
        Some(dialog.into())
    }

    /// The settings: this version, checking at launch, and checking now.
    pub fn section(&self) -> Element<'_, UpdateMsg> {
        let info = self.info.clone().unwrap_or_default();
        let known = self.info.is_some();
        let busy = matches!(info.state.as_str(), "checking" | "downloading" | "ready" | "installing");
        let percent = (info.progress * 100.0).round() as i64;
        let status = match info.state.as_str() {
            _ if !known => fl!("update-status-unknown"),
            "checking" => fl!("update-status-checking"),
            "available" => fl!("update-status-available", version = info.version.clone()),
            "downloading" => fl!("update-status-downloading", percent = percent),
            "none" => fl!("update-none", version = info.current.clone()),
            "error" | "failed" => info.error.clone(),
            _ => fl!("update-status-idle"),
        };
        let current = if known { info.current.clone() } else { String::from("—") };
        settings::section()
            .title(fl!("section-updates"))
            .add(settings::item(
                fl!("update-version"),
                widget::row::with_capacity(2)
                    .push(widget::text::body(current))
                    .push(
                        widget::button::standard(fl!("patch-notes-view"))
                            .on_press_maybe(known.then_some(UpdateMsg::PatchNotes)),
                    )
                    .spacing(cosmic::theme::spacing().space_s)
                    .align_y(cosmic::iced::Alignment::Center),
            ))
            .add(
                settings::item::builder(fl!("update-check-at-launch"))
                    .description(fl!("update-check-at-launch-detail"))
                    .toggler(info.check_at_launch, UpdateMsg::SetCheck),
            )
            .add(
                settings::item::builder(fl!("update-check"))
                    .description(status)
                    .control(
                        widget::row::with_capacity(2)
                            .push_maybe((!info.url.is_empty()).then(|| {
                                widget::button::text(fl!("update-open-page")).on_press(UpdateMsg::OpenPage)
                            }))
                            .push(
                                widget::button::standard(fl!("update-check-button"))
                                    .on_press_maybe((known && !busy).then_some(UpdateMsg::Check)),
                            )
                            .spacing(cosmic::theme::spacing().space_xs),
                    ),
            )
            .into()
    }
}

/// One line of release notes (see notes_text in causalvc/update.py).
#[derive(Debug, PartialEq)]
struct NoteLine<'a> {
    heading: bool,
    /// How deep in nested lists, from 0.
    level: usize,
    /// A list item's bullet or number.
    marker: Option<&'a str>,
    text: &'a str,
}

fn note_line(line: &str) -> NoteLine<'_> {
    if let Some(text) = line.strip_prefix("# ") {
        return NoteLine { heading: true, level: 0, marker: None, text };
    }
    let text = line.trim_start_matches(' ');
    let level = (line.len() - text.len()) / 2;
    let is_number = |marker: &str| {
        marker
            .strip_suffix(['.', ')'])
            .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
    };
    match text.split_once(' ') {
        Some((marker, text)) if marker == "•" || is_number(marker) => {
            NoteLine { heading: false, level, marker: Some(marker), text }
        }
        _ => NoteLine { heading: false, level, marker: None, text },
    }
}

/// Release notes: bold headings, and list items whose wrapped lines stay clear of their bullet.
fn notes_view(notes: &str) -> Element<'_, UpdateMsg> {
    let space = cosmic::theme::spacing();
    let mut column = widget::column::with_capacity(notes.lines().count()).spacing(space.space_xxxs).width(Length::Fill);
    for line in notes.lines().map(note_line) {
        let text = if line.heading { widget::text::heading(line.text) } else { widget::text::body(line.text) };
        column = column.push(
            widget::row::with_capacity(2)
                .push_maybe(line.marker.map(widget::text::body))
                .push(text.width(Length::Fill))
                .spacing(space.space_xxs)
                .padding([0, 0, 0, space.space_s * line.level as u16]),
        );
    }
    column.into()
}

/// Releases with their notes, in the order given.
fn release_list(releases: &[PastRelease]) -> Element<'_, UpdateMsg> {
    let space = cosmic::theme::spacing();
    let entries = releases.iter().map(|release| {
        let title = if release.date.is_empty() {
            release.version.clone()
        } else {
            format!("{} · {}", release.version, release.date)
        };
        widget::column::with_capacity(2)
            .push(widget::text::title4(title))
            .push_maybe((!release.notes.is_empty()).then(|| notes_view(&release.notes)))
            .spacing(space.space_xxs)
            .into()
    });
    widget::scrollable(
        widget::column::with_children(entries)
            .spacing(space.space_m)
            .width(Length::Fill)
            .padding(clear_of_scrollbar()),
    )
    .into()
}

/// Room on the right of a scrolled text, so the scrollbar does not cover its line ends.
fn clear_of_scrollbar() -> [u16; 4] {
    [0, cosmic::theme::spacing().space_s, 0, 0]
}

/// Open an address in the default browser.
pub fn open_url(url: &str) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    let mut command = std::process::Command::new("explorer");
    #[cfg(not(target_os = "windows"))]
    let mut command = std::process::Command::new("xdg-open");
    command.arg(url).spawn().map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(state: &str, manual: bool) -> UpdateInfo {
        UpdateInfo { state: state.into(), version: "v9.0.0".into(), current: "v1.0.0".into(), manual, ..Default::default() }
    }

    #[test]
    fn a_found_update_opens_the_window_once() {
        let mut updates = Updates::default();
        assert!(matches!(updates.on_info(info("available", false)), Effect::None));
        assert!(updates.open && updates.dialog().is_some());
        assert!(matches!(updates.on_msg(UpdateMsg::Later), Effect::Send("later_update", _)));
        assert!(!updates.open);
        updates.on_info(info("available", false)); // the same state again: stays closed
        assert!(!updates.open);
    }

    #[test]
    fn skip_names_the_version_and_downloaded_means_install() {
        let mut updates = Updates::default();
        updates.on_info(info("available", false));
        match updates.on_msg(UpdateMsg::Skip) {
            Effect::Send("skip_update", args) => assert_eq!(args["version"], "v9.0.0"),
            _ => panic!("skip should send skip_update"),
        }
        assert!(matches!(updates.on_info(info("ready", false)), Effect::Install));
        assert!(matches!(updates.on_info(info("installing", false)), Effect::Exit));
    }

    #[test]
    fn up_to_date_is_only_said_when_asked() {
        let mut updates = Updates::default();
        assert!(matches!(updates.on_info(info("none", false)), Effect::None));
        let mut asked = Updates::default();
        assert!(matches!(asked.on_info(info("none", true)), Effect::Toast(_)));
    }

    #[test]
    fn earlier_notes_open_on_request_and_start_closed_each_time() {
        let mut updates = Updates::default();
        let past = PastRelease { version: "v8.0.0".into(), date: "2026-12-01".into(), notes: "• older".into() };
        updates.on_info(UpdateInfo { history: vec![past], ..info("available", false) });
        assert!(!updates.history_open);
        assert!(matches!(updates.on_msg(UpdateMsg::ToggleHistory), Effect::None));
        assert!(updates.history_open && updates.dialog().is_some());
        updates.on_msg(UpdateMsg::Later);
        updates.on_info(info("idle", false));
        updates.on_info(info("available", true));
        assert!(updates.open && !updates.history_open);
    }

    #[test]
    fn patch_notes_open_on_request_and_make_way_for_an_update() {
        let mut updates = Updates::default();
        updates.on_info(info("idle", false));
        assert!(updates.dialog().is_none());
        assert!(matches!(updates.on_msg(UpdateMsg::PatchNotes), Effect::Send("get_patch_notes", _)));
        assert!(!updates.open && updates.dialog().is_some()); // loading
        let past = PastRelease { version: "v1.0.0".into(), date: "2026-12-01".into(), notes: "• mine".into() };
        let patch_notes = PatchNotes { state: "ready".into(), releases: vec![past], ..Default::default() };
        assert!(matches!(updates.on_info(UpdateInfo { patch_notes: patch_notes.clone(), ..info("idle", false) }), Effect::None));
        assert!(updates.patch_notes_open && updates.dialog().is_some());
        updates.on_info(UpdateInfo { patch_notes, ..info("available", false) });
        assert!(updates.open); // the update window goes first, and closing it comes back to the notes
        updates.on_msg(UpdateMsg::Later);
        assert!(updates.dialog().is_some());
        updates.on_msg(UpdateMsg::ClosePatchNotes);
        assert!(updates.dialog().is_none());
    }

    #[test]
    fn note_lines_are_headings_list_items_or_text() {
        let line = |heading, level, marker, text| NoteLine { heading, level, marker, text };
        assert_eq!(note_line("# What's new"), line(true, 0, None, "What's new"));
        assert_eq!(note_line("• one thing"), line(false, 0, Some("•"), "one thing"));
        assert_eq!(note_line("    • deep"), line(false, 2, Some("•"), "deep"));
        assert_eq!(note_line("  12. twelfth"), line(false, 1, Some("12."), "twelfth"));
        assert_eq!(note_line("  more of it"), line(false, 1, None, "more of it"));
        assert_eq!(note_line("v2. is not a number"), line(false, 0, None, "v2. is not a number"));
        assert_eq!(note_line(""), line(false, 0, None, ""));
    }

    #[test]
    fn a_git_checkout_opens_the_release_page_instead() {
        let mut updates = Updates::default();
        updates.on_info(UpdateInfo { git: true, url: "https://x".into(), ..info("available", false) });
        assert!(matches!(updates.on_msg(UpdateMsg::Update), Effect::Open(url) if url == "https://x"));
    }

    #[test]
    fn backend_json_parses_with_missing_fields() {
        let parsed: UpdateInfo =
            serde_json::from_value(json!({"state": "available", "version": "v2", "progress": 0.5})).unwrap();
        assert_eq!(parsed.state, "available");
        assert!(!parsed.check_at_launch);
        assert!(parsed.history.is_empty());
        let parsed: UpdateInfo =
            serde_json::from_value(json!({"state": "available", "history": [{"version": "v1", "notes": "• a"}]})).unwrap();
        assert_eq!(parsed.history[0].version, "v1");
        assert_eq!(parsed.history[0].date, "");
        assert_eq!(parsed.patch_notes, PatchNotes::default());
        let parsed: UpdateInfo =
            serde_json::from_value(json!({"patch_notes": {"state": "ready", "releases": [{"version": "v1"}]}})).unwrap();
        assert_eq!(parsed.patch_notes.releases[0].version, "v1");
    }
}
