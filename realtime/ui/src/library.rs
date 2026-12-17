//! The model library page: search, models grouped by voice, delete.
//!
//! Model folders are usually named like `Willow-shortstream-50m-1.6_200e_14200s`:
//! the voice, a description of the training run, then the epochs and steps
//! of the checkpoint.  Grouping by voice puts several checkpoints of one
//! voice side by side: the engine names each model's voice (its folder,
//! `models/Kira/Kira-1000s.cvc`); a name is parsed only for an older engine.

use cosmic::iced::{Alignment, Length};
use cosmic::prelude::*;
use cosmic::widget::{self, settings};

use crate::app::{App, Message};
use crate::engine::{Model, State};
use crate::fl;

/// A model folder name split into its parts.
#[derive(Debug, PartialEq)]
pub struct ModelName<'a> {
    pub voice: &'a str,
    /// The rest of the name without the epoch/step suffix (may be empty).
    pub detail: &'a str,
    pub epochs: Option<u32>,
}

/// Split `Voice-detail_200e_14200s` into voice, detail and epochs.  Names
/// that do not follow the pattern become their own voice.
pub fn parse_model_name(name: &str) -> ModelName<'_> {
    let mut base = name;
    let mut epochs = None;
    // Trailing `_<n>e_<n>s` (epochs and steps), a common way to name checkpoints.
    let mut parts = name.rsplitn(3, '_');
    if let (Some(steps), Some(epoch), Some(rest)) = (parts.next(), parts.next(), parts.next()) {
        let number = |text: &str, unit: char| {
            text.strip_suffix(unit)
                .filter(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
                .and_then(|digits| digits.parse::<u32>().ok())
        };
        if let (Some(count), Some(_)) = (number(epoch, 'e'), number(steps, 's')) {
            base = rest;
            epochs = Some(count);
        }
    }
    let split = base.find(['-', '_', ' ']).filter(|&at| at > 0);
    let (voice, detail) = match split {
        Some(at) => (&base[..at], &base[at + 1..]),
        None => (base, ""),
    };
    ModelName {
        voice,
        detail,
        epochs,
    }
}

/// Every whitespace-separated word of the query appears in the name.
pub fn matches(name: &str, query: &str) -> bool {
    let name = name.to_lowercase();
    query
        .to_lowercase()
        .split_whitespace()
        .all(|word| name.contains(word))
}

/// The voice a model belongs to: the engine's, else the first part of its name.
pub fn voice_of(model: &Model) -> &str {
    if model.voice.is_empty() {
        parse_model_name(&model.name).voice
    } else {
        &model.voice
    }
}

/// A short name for a checkpoint within its voice: `10000 steps` for `Kira-10000s`,
/// else the part of its name after the voice.
pub fn checkpoint_label(model: &Model) -> String {
    let voice = voice_of(model);
    let rest = model
        .name
        .get(..voice.len())
        .filter(|start| start.eq_ignore_ascii_case(voice))
        .map(|_| model.name[voice.len()..].trim_start_matches(['-', '_', ' ']))
        .unwrap_or(&model.name);
    match model.step {
        Some(step) if rest == format!("{step}s") => fl!("checkpoint-step", step = step),
        _ => {
            let parsed = parse_model_name(&model.name);
            match (parsed.detail.is_empty(), parsed.epochs) {
                (false, Some(epochs)) => fl!("library-checkpoint", detail = parsed.detail, epochs = epochs),
                (true, Some(epochs)) => fl!("library-epochs", epochs = epochs),
                _ if !rest.is_empty() => rest.to_string(),
                _ => model.name.clone(),
            }
        }
    }
}

/// Models matching `query` (by name or voice), grouped by voice.  `newest` sorts groups and
/// their models by date (newest first); otherwise by name, and checkpoints by step.
pub fn grouped<'a>(models: &'a [Model], query: &str, newest: bool) -> Vec<(String, Vec<&'a Model>)> {
    let mut groups: Vec<(String, Vec<&Model>)> = Vec::new();
    for model in models
        .iter()
        .filter(|model| matches(&format!("{} {}", voice_of(model), model.name), query))
    {
        let voice = voice_of(model);
        match groups
            .iter_mut()
            .find(|(name, _)| name.eq_ignore_ascii_case(voice))
        {
            Some((_, members)) => members.push(model),
            None => groups.push((voice.to_string(), vec![model])),
        }
    }
    for (_, members) in &mut groups {
        if newest {
            members.sort_by_key(|model| std::cmp::Reverse(model.modified));
        } else {
            members.sort_by(|a, b| {
                let (left, right) = (parse_model_name(&a.name), parse_model_name(&b.name));
                (a.step.is_none(), a.step)
                    .cmp(&(b.step.is_none(), b.step))
                    .then(left.detail.to_lowercase().cmp(&right.detail.to_lowercase()))
                    .then(left.epochs.cmp(&right.epochs))
            });
        }
    }
    if newest {
        let latest = |members: &[&Model]| members.iter().map(|m| m.modified).max().unwrap_or(0);
        groups.sort_by_key(|(_, members)| std::cmp::Reverse(latest(members)));
    } else {
        groups.sort_by_key(|(voice, _)| voice.to_lowercase());
    }
    groups
}

pub fn format_size(bytes: u64) -> String {
    let megabytes = bytes as f64 / 1_000_000.0;
    if megabytes >= 1000.0 {
        format!("{:.1} GB", megabytes / 1000.0)
    } else {
        format!("{megabytes:.0} MB")
    }
}

/// `YYYY-MM-DD` (UTC) of a Unix time.
pub fn format_date(unix_seconds: i64) -> String {
    // Howard Hinnant's days-to-civil algorithm.
    let days = unix_seconds.div_euclid(86_400) + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 { month_index + 3 } else { month_index - 9 };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// Rows (voice headers and checkpoints) the Library builds at first, and adds each time it is scrolled near its end.
pub const ROWS_STEP: usize = 60;
/// Pixels from the end of the Library at which it builds more rows.
pub const LOAD_MORE_WITHIN: f32 = 800.0;

/// The voice of the selected model, lowercase ("" when none is selected).
pub fn selected_voice(state: &State) -> String {
    state
        .models
        .iter()
        .find(|model| model.name == state.settings.model_name)
        .map(|model| voice_of(model).to_lowercase())
        .unwrap_or_default()
}

/// Whether a voice shows its checkpoints: all do while searching; otherwise the ones the user opened, or only
/// the voice in use until they open or close one.
pub fn is_open(app: &App, state: &State, voice: &str) -> bool {
    voice_open(&app.library_query, app.library_open.as_ref(), app.library_search_open.as_ref(), &selected_voice(state), voice)
}

/// While searching, every matching voice is open until the user closes one (`search_open`, cleared with each new
/// search); otherwise `open` holds the open voices, or only the selected one is open before the user picks.
fn voice_open(
    query: &str,
    open: Option<&std::collections::HashSet<String>>,
    search_open: Option<&std::collections::HashSet<String>>,
    selected: &str,
    voice: &str,
) -> bool {
    let key = voice.to_lowercase();
    if !query.trim().is_empty() {
        return search_open.is_none_or(|open| open.contains(&key));
    }
    match open {
        Some(open) => open.contains(&key),
        None => key == selected,
    }
}

/// The voices a search shows (lowercase).
pub fn matching_voices(app: &App, state: &State) -> std::collections::HashSet<String> {
    grouped(&state.models, &app.library_query, false).into_iter().map(|(voice, _)| voice.to_lowercase()).collect()
}

/// How many rows the Library would build with no limit: a header per voice shown, plus the checkpoints of
/// the open ones.
pub fn row_count(app: &App, state: &State) -> usize {
    grouped(&state.models, &app.library_query, app.library_sort == 1)
        .iter()
        .map(|(voice, members)| 1 + if is_open(app, state, voice) { members.len() } else { 0 })
        .sum()
}

/// Narrower than this, the search box can't show its text between its two icons.
const SEARCH_MIN_WIDTH: f32 = 220.0;

pub fn page<'a>(app: &'a App, state: &'a State) -> Element<'a, Message> {
    let space = cosmic::theme::spacing();
    let newest = app.library_sort == 1;
    let groups = grouped(&state.models, &app.library_query, newest);
    let shown: usize = groups.iter().map(|(_, members)| members.len()).sum();
    let converting_with =
        (state.running && state.function == "vc").then_some(state.settings.model_name.as_str());

    // Wraps when the window is narrow: the buttons that don't fit go to another line, two at a time, and the
    // search box fills what is left of its own, never less than SEARCH_MIN_WIDTH.
    let pair = |first: Element<'a, Message>, second: Element<'a, Message>| -> Element<'a, Message> {
        widget::row::with_children(vec![first, second]).spacing(space.space_xs).align_y(Alignment::Center).into()
    };
    let toolbar = widget::flex_row(vec![
        widget::search_input(fl!("library-search"), app.library_query.as_str())
            .on_input(Message::LibrarySearch)
            .on_clear(Message::LibrarySearch(String::new()))
            .width(Length::Fill)
            .into(),
        widget::dropdown(
            &app.library_sort_labels,
            Some(app.library_sort),
            Message::LibrarySort,
        )
        .into(),
        pair(
            widget::button::standard(fl!("library-expand-all")).on_press(Message::LibraryExpandAll).into(),
            widget::button::standard(fl!("library-collapse-all")).on_press(Message::LibraryCollapseAll).into(),
        ),
        pair(
            widget::button::standard(fl!("reload"))
                .leading_icon(widget::icon::from_name("view-refresh-symbolic"))
                .on_press(Message::ReloadModels)
                .into(),
            widget::button::standard(fl!("library-add"))
                .leading_icon(widget::icon::from_name("list-add-symbolic"))
                .on_press(Message::AddVoices)
                .into(),
        ),
    ])
    .spacing(space.space_xs)
    .min_item_width(SEARCH_MIN_WIDTH)
    .align_items(Alignment::Center);

    let mut sections: Vec<Element<'a, Message>> = attention_banner(state).into_iter().collect();
    sections.extend([
        toolbar.into(),
        widget::text::caption(fl!(
            "library-count",
            shown = shown,
            total = state.models.len()
        ))
        .into(),
    ]);
    if state.models.is_empty() {
        sections.push(widget::text::body(fl!("models-empty")).into());
    } else if groups.is_empty() {
        sections.push(widget::text::body(fl!("library-no-match")).into());
    }
    // Built up to library_limit rows (also part of one voice's checkpoints); scrolling near the end, or the
    // button, builds more.
    let mut budget = app.library_limit;
    let mut cut = false;
    for (voice, members) in groups {
        if budget == 0 {
            cut = true;
            break;
        }
        let open = is_open(app, state, &voice);
        let header = voice_header(&voice, members.len(), open, state, converting_with);
        budget -= 1;
        if open {
            let mut section = settings::section().header(header);
            for model in members.iter().take(budget) {
                section = section.add(model_row(model, state, converting_with));
            }
            cut = members.len() > budget;
            budget = budget.saturating_sub(members.len());
            sections.push(section.into());
            if cut {
                break;
            }
        } else {
            sections.push(header);
        }
    }
    if cut {
        sections.push(widget::button::standard(fl!("library-show-more")).on_press(Message::LibraryShowMore).into());
    }
    settings::view_column(sections).into()
}

/// A voice's title with a button that moves the voice and all its checkpoints to the Trash
/// (all of them, also those a search hides).
fn voice_header<'a>(
    voice: &str,
    shown: usize,
    open: bool,
    state: &'a State,
    converting_with: Option<&str>,
) -> Element<'a, Message> {
    let space = cosmic::theme::spacing();
    let checkpoints: Vec<&Model> = state
        .models
        .iter()
        .filter(|model| voice_of(model).eq_ignore_ascii_case(voice))
        .collect();
    let in_preview = |name: &str| {
        state
            .merge_preview
            .as_ref()
            .is_some_and(|p| p.voices.iter().any(|v| v.name == name))
    };
    let in_use = checkpoints
        .iter()
        .any(|model| converting_with == Some(model.name.as_str()) || in_preview(&model.name));
    let tip = if in_use {
        fl!("library-delete-voice-in-use")
    } else {
        fl!("library-delete-voice")
    };
    let chevron = if open { "go-down-symbolic" } else { "go-next-symbolic" };
    let title = widget::button::custom(
        widget::row::with_capacity(2)
            .push(widget::icon::from_name(chevron).size(16))
            .push(widget::text::heading(fl!("library-voice", voice = voice.to_string(), count = shown)))
            .spacing(space.space_xs)
            .align_y(Alignment::Center),
    )
    .class(cosmic::theme::Button::Text)
    .on_press(Message::ToggleLibraryVoice(voice.to_string()))
    .width(Length::Fill);
    let mut row = widget::row::with_capacity(4).push(title);
    if state.voice_update.as_deref().is_some_and(|v| v.eq_ignore_ascii_case(voice)) {
        row = row.push(widget::text::caption(fl!("library-updating")));
    } else if let Some(model) = upgrade_model(voice, &checkpoints, state).filter(|m| m.upgrade.shows()) {
        let label = if model.upgrade.level == "rebuild" {
            fl!("library-rebuild-badge")
        } else {
            fl!("library-update-badge")
        };
        row = row.push(widget::tooltip(
            widget::button::text(label)
                .leading_icon(widget::icon::from_name("software-update-available-symbolic"))
                .on_press(Message::ShowUpgrade(voice.to_string())),
            widget::text::caption(fl!("library-upgrade-tip")),
            widget::tooltip::Position::Top,
        ));
    }
    row.push(widget::tooltip(
            widget::button::icon(widget::icon::from_name("user-trash-symbolic"))
                .class(cosmic::theme::Button::Destructive)
                .on_press_maybe(
                    (!in_use).then(|| Message::AskDeleteVoice(voice.to_string(), checkpoints.len())),
                ),
            widget::text::caption(tip),
            widget::tooltip::Position::Top,
        ))
        .spacing(space.space_xs)
        .align_y(Alignment::Center)
        .into()
}

/// The checkpoint whose upgrade a voice's header shows: the selected one when it is this voice's, else the one
/// picking the voice loads, else its newest.
pub fn upgrade_model<'a>(voice: &str, checkpoints: &[&'a Model], state: &State) -> Option<&'a Model> {
    pick_upgrade_model(voice, checkpoints, &state.settings.model_name, &state.voices)
}

/// How many voices would gain from an update or a rebuild the user hasn't dismissed (for the Library's
/// entry in the navigation).
pub fn attention_count(state: &State) -> usize {
    attention_voices(state).len()
}

/// The voices calling for attention (an update or rebuild not yet acknowledged or dismissed), by name.
pub fn attention_voices(state: &State) -> Vec<String> {
    grouped(&state.models, "", false)
        .into_iter()
        .filter(|(voice, members)| upgrade_model(voice, members, state).is_some_and(|m| m.upgrade.calls()))
        .map(|(voice, _)| voice)
        .collect()
}

/// How many of the voices calling for attention can take a quick update, and how many would gain from a rebuild
/// (a voice can count in both).
pub fn attention_kinds(state: &State) -> (usize, usize) {
    grouped(&state.models, "", false)
        .iter()
        .filter_map(|(voice, members)| upgrade_model(voice, members, state).filter(|m| m.upgrade.calls()))
        .fold((0, 0), |(updates, rebuilds), m| {
            (updates + m.upgrade.has("update") as usize, rebuilds + m.upgrade.has("rebuild") as usize)
        })
}

/// Why the Library is flagged in the navigation: how many voices could be improved, in what way, and where to look.
fn attention_banner<'a>(state: &State) -> Option<Element<'a, Message>> {
    let count = attention_count(state);
    if count == 0 {
        return None;
    }
    let (updates, rebuilds) = attention_kinds(state);
    let space = cosmic::theme::spacing();
    let mut text = widget::column::with_capacity(4)
        .push(widget::text::heading(fl!("library-attention-title", count = count)))
        .spacing(space.space_xxxs)
        .width(Length::Fill);
    if updates > 0 {
        text = text.push(widget::text::body(fl!("library-attention-updates", count = updates)));
    }
    if rebuilds > 0 {
        text = text.push(widget::text::body(fl!("library-attention-rebuilds", count = rebuilds)));
    }
    text = text.push(widget::text::caption(fl!("library-attention-body")));
    let row = widget::row::with_capacity(3)
        .push(widget::icon(crate::app::attention_icon()).size(24))
        .push(text)
        .push(widget::button::standard(fl!("library-attention-dismiss")).on_press(Message::AcknowledgeUpgrades))
        .spacing(space.space_s)
        .align_y(Alignment::Center);
    Some(
        widget::container(row)
            .padding(space.space_s)
            .width(Length::Fill)
            .class(cosmic::theme::Container::Card)
            .into(),
    )
}

fn pick_upgrade_model<'a>(
    voice: &str,
    checkpoints: &[&'a Model],
    selected: &str,
    voices: &[crate::engine::Voice],
) -> Option<&'a Model> {
    let by_name = |name: &str| checkpoints.iter().copied().find(|m| m.name == name);
    by_name(selected)
        .or_else(|| {
            voices
                .iter()
                .find(|v| v.name.eq_ignore_ascii_case(voice))
                .and_then(|v| by_name(&v.checkpoint))
        })
        .or_else(|| checkpoints.iter().copied().max_by_key(|m| (m.step.unwrap_or(0), m.modified)))
}

fn model_row<'a>(
    model: &'a Model,
    state: &'a State,
    converting_with: Option<&str>,
) -> Element<'a, Message> {
    let space = cosmic::theme::spacing();
    let title = checkpoint_label(model);
    let description = format!(
        "{} · {}",
        format_size(model.size_bytes),
        format_date(model.modified)
    );
    let selected = model.name == state.settings.model_name && state.merge_preview.is_none();
    let in_use = converting_with == Some(model.name.as_str())
        || state
            .merge_preview
            .as_ref()
            .is_some_and(|p| p.voices.iter().any(|v| v.name == model.name));

    let use_button: Element<_> = if selected {
        widget::button::standard(fl!("library-selected")).into()
    } else {
        widget::button::standard(fl!("library-use"))
            .on_press(Message::SelectModelByName(model.name.clone()))
            .into()
    };
    let delete_tip = if in_use {
        fl!("library-delete-in-use")
    } else {
        fl!("library-delete")
    };
    let rename_tip = if in_use {
        fl!("library-rename-in-use")
    } else {
        fl!("library-rename")
    };
    let controls = widget::row::with_capacity(6)
        .push(use_button)
        .push(widget::tooltip(
            widget::button::icon(widget::icon::from_name("document-edit-symbolic"))
                .on_press_maybe((!in_use).then(|| Message::AskRenameModel(model.name.clone()))),
            widget::text::caption(rename_tip),
            widget::tooltip::Position::Top,
        ))
        .push(widget::tooltip(
            widget::button::icon(widget::icon::from_name("document-save-as-symbolic"))
                .on_press(Message::ExportModel(model.name.clone())),
            widget::text::caption(fl!("library-export")),
            widget::tooltip::Position::Top,
        ))
        .push(widget::tooltip(
            widget::button::icon(widget::icon::from_name("folder-open-symbolic"))
                .on_press(Message::OpenModelFolder(model.name.clone())),
            widget::text::caption(fl!("library-open-folder")),
            widget::tooltip::Position::Top,
        ))
        .push(widget::tooltip(
            widget::button::icon(widget::icon::from_name("user-trash-symbolic"))
                .class(cosmic::theme::Button::Destructive)
                .on_press_maybe((!in_use).then(|| Message::AskDeleteModel(model.name.clone()))),
            widget::text::caption(delete_tip),
            widget::tooltip::Position::Top,
        ))
        .spacing(space.space_xxs)
        .align_y(Alignment::Center);

    let mut item = settings::item::builder(title).description(description);
    if selected {
        item = item.icon(widget::icon::from_name("object-select-symbolic").size(16));
    }
    widget::tooltip(
        item.control(controls),
        widget::text::caption(model.name.as_str()),
        widget::tooltip::Position::Bottom,
    )
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str, modified: i64) -> Model {
        Model {
            name: name.to_string(),
            model_file: format!("{name}.causalvc.json"),
            size_bytes: 56_223_809,
            modified,
            merge_family: None,
            has_index: false,
            voice: String::new(),
            step: None,
            folder: String::new(),
            upgrade: Default::default(),
        }
    }

    fn checkpoint(name: &str, voice: &str, step: Option<u64>) -> Model {
        Model {
            voice: voice.to_string(),
            step,
            ..model(name, 0)
        }
    }

    #[test]
    fn only_the_voice_in_use_starts_open_and_a_search_opens_all() {
        use std::collections::HashSet;
        assert!(voice_open("", None, None, "jett", "Jett"));
        assert!(!voice_open("", None, None, "jett", "Kira"));
        let open: HashSet<String> = HashSet::from(["kira".to_string()]);
        assert!(voice_open("", Some(&open), None, "jett", "Kira"));
        assert!(!voice_open("", Some(&open), None, "jett", "Jett")); // closed by the user
        assert!(voice_open("ki", Some(&HashSet::new()), None, "jett", "Kira")); // a search opens what it finds
        assert!(!voice_open("ki", None, Some(&HashSet::new()), "jett", "Kira")); // ...until closed in it
    }

    #[test]
    fn groups_by_the_engines_voice_and_orders_checkpoints_by_step() {
        let models = vec![
            checkpoint("Jett-10000s", "Jett", Some(10000)),
            checkpoint("Jett-ema-4000s", "Jett-ema", Some(4000)),
            checkpoint("Jett-best", "Jett", None),
            checkpoint("Jett-2000s", "Jett", Some(2000)),
        ];
        let groups = grouped(&models, "", false);
        let names: Vec<(&str, Vec<&str>)> = groups
            .iter()
            .map(|(voice, members)| (voice.as_str(), members.iter().map(|m| m.name.as_str()).collect()))
            .collect();
        assert_eq!(
            names,
            vec![
                ("Jett", vec!["Jett-2000s", "Jett-10000s", "Jett-best"]),
                ("Jett-ema", vec!["Jett-ema-4000s"]),
            ]
        );
        // Searching for the voice finds all of its checkpoints.
        assert_eq!(grouped(&models, "jett-ema", false)[0].1.len(), 1);
        assert_eq!(grouped(&models, "jett", false).len(), 2);
    }

    #[test]
    fn labels_checkpoints_within_their_voice() {
        let plain = |text: String| text.replace(['\u{2068}', '\u{2069}'], "");
        assert_eq!(plain(checkpoint_label(&checkpoint("Jett-10000s", "Jett", Some(10000)))), "10000 steps");
        assert_eq!(checkpoint_label(&checkpoint("Jett-best", "Jett", None)), "best");
        assert_eq!(checkpoint_label(&checkpoint("Rowan", "Rowan", None)), "Rowan");
    }

    #[test]
    fn splits_trainer_names_into_voice_detail_and_epochs() {
        assert_eq!(
            parse_model_name("Willow-shortstream-50m-1.6_200e_14200s"),
            ModelName {
                voice: "Willow",
                detail: "shortstream-50m-1.6",
                epochs: Some(200)
            }
        );
        assert_eq!(
            parse_model_name("Lex-100Lola50Lydi15-hfg"),
            ModelName {
                voice: "Lex",
                detail: "100Lola50Lydi15-hfg",
                epochs: None
            }
        );
        assert_eq!(
            parse_model_name("MyVoice"),
            ModelName {
                voice: "MyVoice",
                detail: "",
                epochs: None
            }
        );
        // Not an epoch/step suffix: kept in the detail.
        assert_eq!(parse_model_name("Kye_v2_final").detail, "v2_final");
        assert_eq!(parse_model_name("Kye_40e_7600s").epochs, Some(40));
    }

    #[test]
    fn search_needs_every_word() {
        assert!(matches("Willow-shortstream-50m-1.6_200e_14200s", "willow 200e"));
        assert!(!matches("Willow-shortstream-50m-1.6_120e_8520s", "willow 200e"));
        assert!(matches("Anything", "  "));
    }

    #[test]
    fn groups_checkpoints_of_one_voice_together() {
        let models = vec![
            model("Willow-shortstream-50m-1.6_200e_14200s", 30),
            model("Jett-comb-longer-1.6_200e_15800s", 10),
            model("willow-shortstream-50m-1.6_120e_8520s", 20),
        ];
        let by_name = grouped(&models, "", false);
        let names: Vec<(&str, Vec<&str>)> = by_name
            .iter()
            .map(|(voice, members)| (voice.as_str(), members.iter().map(|m| m.name.as_str()).collect()))
            .collect();
        assert_eq!(
            names,
            vec![
                ("Jett", vec!["Jett-comb-longer-1.6_200e_15800s"]),
                (
                    "Willow",
                    vec![
                        "willow-shortstream-50m-1.6_120e_8520s",
                        "Willow-shortstream-50m-1.6_200e_14200s"
                    ]
                ),
            ]
        );
        let newest = grouped(&models, "", true);
        assert_eq!(newest[0].0, "Willow");
        assert_eq!(newest[0].1[0].modified, 30);
        assert_eq!(grouped(&models, "jett", false).len(), 1);
    }

    #[test]
    fn formats_sizes_and_dates() {
        assert_eq!(format_size(56_223_809), "56 MB");
        assert_eq!(format_size(1_500_000_000), "1.5 GB");
        assert_eq!(format_date(0), "1970-01-01");
        assert_eq!(format_date(1_791_067_045), "2026-10-03");
        assert_eq!(format_date(951_782_400), "2000-02-29");
    }

    #[test]
    fn a_voice_header_shows_the_selected_checkpoints_upgrade_else_the_newest() {
        use crate::engine::{Upgrade, UpgradeItem};
        let mut old = checkpoint("Kira-1000s", "Kira", Some(1000));
        let mut new = checkpoint("Kira-2000s", "Kira", Some(2000));
        let item = |kind: &str| UpgradeItem { kind: kind.into(), en: "Steadier".into(), ja: String::new() };
        old.upgrade = Upgrade { level: "rebuild".into(), items: vec![item("rebuild")], ..Default::default() };
        new.upgrade = Upgrade { level: "none".into(), ..Default::default() };
        let members = [&old, &new];
        let pick = |selected: &str| pick_upgrade_model("Kira", &members, selected, &[]).map(|m| m.name.clone());
        assert_eq!(pick("Other").as_deref(), Some("Kira-2000s"));
        let voices = [crate::engine::Voice {
            name: "Kira".into(),
            checkpoints: vec!["Kira-1000s".into(), "Kira-2000s".into()],
            checkpoint: "Kira-1000s".into(),
        }];
        let loads = pick_upgrade_model("Kira", &members, "Other", &voices).expect("model");
        assert_eq!(loads.name, "Kira-1000s"); // the checkpoint picking the voice loads
        let shown = pick_upgrade_model("Kira", &members, "Kira-1000s", &[]).expect("model");
        assert_eq!(shown.name, "Kira-1000s");
        assert!(shown.upgrade.shows() && shown.upgrade.has("rebuild") && !shown.upgrade.has("update"));
        old.upgrade.dismissed = true;
        assert!(!old.upgrade.shows());
        assert!(!Upgrade::default().shows()); // from an older engine
    }

}
