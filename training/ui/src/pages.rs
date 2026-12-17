//! The pages, the bottom control bar, and the view shown while the trainer starts.

use cosmic::iced::{Alignment, Length};
use cosmic::prelude::*;
use cosmic::widget::{self, settings};

use crate::app::{App, Connection, Field, Message, Page, PickTarget};
use crate::fl;
use crate::trainer::{Run, State};

const NUMBER_WIDTH: f32 = 120.0;
const PATH_WIDTH: f32 = 320.0;
const MAX_UNSCROLLED_RUNS: usize = 6;
const RUNS_LIST_MAX_HEIGHT: f32 = 360.0;

pub fn view(app: &App, page: Page) -> Element<'_, Message> {
    if !matches!(app.connection, Connection::Ready) && page != Page::About {
        return connection_view(app);
    }
    let content = match page {
        Page::Voice => voice_page(app),
        Page::Builds => builds_page(app),
        Page::Log => return log_page(app),
        Page::About => settings::view_column(vec![app.updates.section().map(Message::Update)]).into(),
    };
    widget::scrollable(
        // Room at the end so the last section clears the control bar.
        widget::container(content).max_width(900).padding(
            cosmic::iced::Padding::from([0, cosmic::theme::spacing().space_s])
                .bottom(cosmic::theme::spacing().space_l),
        ),
    )
    .width(Length::Fill)
    .into()
}

fn connection_view(app: &App) -> Element<'_, Message> {
    let space = cosmic::theme::spacing();
    let column = match &app.connection {
        Connection::Failed(reason) => widget::column::with_capacity(4)
            .push(widget::icon::from_name("dialog-error-symbolic").size(48))
            .push(widget::text::title3(fl!("service-unavailable")))
            .push(widget::text::body(fl!("service-retrying")))
            .push(
                widget::container(widget::text::monotext(reason.as_str()))
                    .class(cosmic::theme::Container::Card)
                    .padding(space.space_s)
                    .max_width(720),
            ),
        _ => widget::column::with_capacity(3)
            .push(widget::progress_bar::circular::Circular::new().size(40.0))
            .push(widget::text::title3(fl!("service-starting")))
            .push(widget::text::caption(fl!("service-starting-detail"))),
    };
    widget::container(column.spacing(space.space_s).align_x(Alignment::Center))
        .center(Length::Fill)
        .into()
}

/// A text field that shows the trainer's complaint about it, if any.
fn field<'a>(app: &'a App, field: Field, value: &'a str, width: f32) -> Element<'a, Message> {
    let placeholder = match field {
        Field::Audio => fl!("audio-placeholder"),
        _ => String::new(),
    };
    let mut input = widget::text_input(placeholder, value)
        .on_input(move |text| Message::Text(field, text))
        .width(Length::Fixed(width));
    if let Some((key, text)) = &app.field_error
        && key == field.key()
    {
        input = input.error(text.as_str());
    }
    input.into()
}

fn run_row<'a>(app: &'a App, run: &'a Run, multi: bool) -> Element<'a, Message> {
    let space = cosmic::theme::spacing();
    let progress = if !run.has_checkpoint {
        fl!("run-no-checkpoint")
    } else if run.step >= run.config.steps {
        fl!("run-complete", step = run.step, total = run.config.steps)
    } else {
        fl!("progress", step = run.step, total = run.config.steps)
    };
    let mut detail = format!(
        "{progress} · {}",
        fl!(
            "run-summary",
            batch = run.config.batch,
            save_every = run.config.save_every
        )
    );
    if !run.audio_exists {
        detail.push_str(" · ");
        detail.push_str(&fl!("run-missing-audio"));
    }
    let selected = app.selected_run.as_deref() == Some(run.name.as_str())
        && app.name.trim() == run.name;
    let select_button: Element<'_, Message> = if selected {
        widget::button::suggested(fl!("run-selected"))
            .leading_icon(widget::icon::from_name("object-select-symbolic"))
            .on_press(Message::SelectRun(run.name.clone()))
            .into()
    } else {
        widget::button::standard(fl!("run-select"))
            .on_press(Message::SelectRun(run.name.clone()))
            .into()
    };
    let busy = app.is_run_busy(&run.name);
    let delete_button = widget::button::destructive(fl!("delete"))
        .leading_icon(widget::icon::from_name("edit-delete-symbolic"))
        .on_press_maybe((!busy).then(|| Message::AskDeleteRun(run.name.clone())));
    let controls = widget::row::with_capacity(2)
        .spacing(space.space_xs)
        .push(select_button)
        .push(delete_button);
    let mut item = settings::item::builder(run.name.clone()).description(detail);
    if multi {
        let checked = !busy && app.checked_runs.contains(&run.name);
        let mut checkbox = widget::checkbox(checked);
        if !busy {
            let name = run.name.clone();
            checkbox = checkbox.on_toggle(move |on| Message::ToggleRunCheck(name.clone(), on));
        }
        item = item.icon(checkbox);
    }
    item.control(controls).into()
}

fn runs_section(app: &App) -> Element<'_, Message> {
    let space = cosmic::theme::spacing();
    let multi = app.runs.len() > 1;
    let filtered = app.filtered_runs();
    let filter_active = app.runs_filter_active();

    let mut summary = if app.runs_open && filter_active {
        fl!(
            "runs-count-filtered",
            shown = filtered.len(),
            total = app.runs.len()
        )
    } else {
        fl!("runs-count", count = app.runs.len())
    };
    if let Some(selected) = app
        .selected_run
        .as_deref()
        .filter(|selected| app.name.trim() == *selected)
    {
        summary.push_str(" · ");
        summary.push_str(&fl!("runs-loaded-tag", name = selected));
    }

    let chevron = widget::icon::from_name(if app.runs_open {
        "go-up-symbolic"
    } else {
        "go-down-symbolic"
    })
    .size(16);
    let header = widget::list_column::button(
        settings::item::builder(fl!("section-runs"))
            .description(summary)
            .control(chevron),
    )
    .on_press(Message::ToggleRunsOpen);

    let mut runs = settings::section().add(header);
    if !app.runs_open {
        return runs.into();
    }

    let filter_bar = widget::row::with_capacity(2)
        .push(
            widget::search_input(fl!("runs-search"), app.runs_query.as_str())
                .on_input(Message::RunsSearch)
                .on_clear(Message::RunsSearch(String::new()))
                .width(Length::Fill),
        )
        .push(widget::dropdown(
            &app.runs_filter_labels,
            Some(app.runs_filter),
            Message::RunsFilter,
        ))
        .spacing(space.space_xs)
        .align_y(Alignment::Center);
    runs = runs.add(filter_bar);

    let mut deletable_count = 0usize;
    let mut checked_count = 0usize;
    for run in &filtered {
        if !app.is_run_busy(&run.name) {
            deletable_count += 1;
            if app.checked_runs.contains(&run.name) {
                checked_count += 1;
            }
        }
    }

    if filtered.is_empty() {
        runs = runs.add(
            settings::item::builder(fl!("runs-no-match")).control(
                widget::button::standard(fl!("runs-clear-filter"))
                    .on_press(Message::ClearRunsFilter),
            ),
        );
    } else if filtered.len() <= MAX_UNSCROLLED_RUNS {
        for run in &filtered {
            runs = runs.add(run_row(app, run, multi));
        }
    } else {
        let mut inner = widget::list_column::with_capacity(filtered.len())
            .style(cosmic::theme::Container::Transparent)
            .list_item_padding(cosmic::iced::Padding {
                top: space.space_xxs as f32,
                right: space.space_s as f32,
                bottom: space.space_xxs as f32,
                left: 0.0,
            });
        for run in &filtered {
            inner = inner.add(run_row(app, run, multi));
        }
        runs = runs.add(
            widget::container(widget::scrollable(inner).width(Length::Fill))
                .max_height(RUNS_LIST_MAX_HEIGHT),
        );
    }

    if multi {
        if checked_count > 0 {
            let mut actions = widget::row::with_capacity(3).spacing(space.space_xs);
            if checked_count < deletable_count {
                actions = actions.push(
                    widget::button::standard(fl!("runs-select-all"))
                        .on_press(Message::SelectAllRuns),
                );
            }
            actions = actions
                .push(
                    widget::button::standard(fl!("runs-clear-selection"))
                        .on_press(Message::ClearRunSelection),
                )
                .push(
                    widget::button::destructive(fl!(
                        "runs-delete-selected",
                        count = checked_count
                    ))
                    .leading_icon(widget::icon::from_name("edit-delete-symbolic"))
                    .on_press(Message::AskDeleteChecked),
                );
            runs = runs.add(
                settings::item::builder(fl!("runs-selected-count", count = checked_count))
                    .control(actions),
            );
        } else if deletable_count > 0 {
            runs = runs.add(
                settings::item::builder(fl!("runs-detail")).control(
                    widget::button::standard(fl!("runs-select-all"))
                        .on_press(Message::SelectAllRuns),
                ),
            );
        } else {
            runs = runs.add(settings::item_row(vec![
                widget::text::caption(fl!("runs-detail")).into(),
            ]));
        }
    } else {
        runs = runs.add(settings::item_row(vec![
            widget::text::caption(fl!("runs-detail")).into(),
        ]));
    }
    runs.into()
}

fn voice_page(app: &App) -> Element<'_, Message> {
    let space = cosmic::theme::spacing();
    let mut sections: Vec<Element<'_, Message>> = Vec::with_capacity(5);
    if !app.runs.is_empty() {
        sections.push(runs_section(app));
    }

    // Typed or pasted, or filled in by the pickers; the trainer's complaint shows under it.
    let audio = settings::item::builder(fl!("audio")).description(fl!("audio-detail")).control(
        widget::row::with_capacity(3)
            .push(field(app, Field::Audio, &app.audio, PATH_WIDTH))
            .push(widget::button::standard(fl!("choose-folder")).on_press(Message::Pick(PickTarget::AudioFolder)))
            .push(widget::button::standard(fl!("choose-file")).on_press(Message::Pick(PickTarget::AudioFile)))
            .spacing(space.space_xs)
            .align_y(Alignment::Center),
    );

    let dataset = settings::section()
        .title(fl!("section-dataset"))
        .add(audio)
        .add(
            settings::item::builder(fl!("voice-name"))
                .description(fl!("voice-name-detail"))
                .control(field(app, Field::Name, &app.name, 240.0)),
        );

    let training = settings::section()
        .title(fl!("section-training"))
        .add(
            settings::item::builder(fl!("steps"))
                .description(fl!("steps-detail"))
                .control(field(app, Field::Steps, &app.steps, NUMBER_WIDTH)),
        )
        .add(
            settings::item::builder(fl!("save-every"))
                .description(fl!("save-every-detail"))
                .control(field(app, Field::SaveEvery, &app.save_every, NUMBER_WIDTH)),
        )
        .add(
            settings::item::builder(fl!("batch"))
                .description(fl!("batch-detail"))
                .control(field(app, Field::Batch, &app.batch, NUMBER_WIDTH)),
        )
        .add(
            settings::item::builder(fl!("noise"))
                .description(fl!("noise-detail"))
                .toggler(app.noise, Message::Noise),
        )
        .add(
            settings::item::builder(fl!("colour"))
                .description(fl!("colour-detail"))
                .toggler(app.colour, Message::Colour),
        )
        .add(
            settings::item::builder(fl!("restart"))
                .description(fl!("restart-detail"))
                .toggler(app.restart, Message::Restart),
        );

    let hardware = settings::section()
        .title(fl!("section-hardware"))
        .add(
            settings::item::builder(fl!("base"))
                .description(fl!("base-detail"))
                .control(widget::dropdown(&app.base_labels, Some(app.base), Message::SelectBase)),
        )
        .add(
            settings::item::builder(fl!("gpu"))
                .description(fl!("gpu-detail"))
                .control(widget::dropdown(
                    &app.gpu_labels,
                    (!app.gpus.is_empty()).then_some(app.gpu),
                    Message::SelectGpu,
                )),
        );

    let mut install = settings::section().title(fl!("section-install")).add(
        settings::item::builder(fl!("install"))
            .description(fl!("install-detail"))
            .toggler(app.install, Message::Install),
    );
    if app.install {
        install = install.add(
            settings::item::builder(fl!("install-folder")).control(
                widget::row::with_capacity(2)
                    .push(
                        widget::text::body(app.app_models.as_str())
                            .width(Length::Fixed(PATH_WIDTH)),
                    )
                    .push(widget::button::standard(fl!("change")).on_press(Message::Pick(PickTarget::AppModels)))
                    .spacing(space.space_xs)
                    .align_y(Alignment::Center),
            ),
        );
    }

    sections.extend([dataset.into(), training.into(), hardware.into(), install.into()]);
    settings::view_column(sections).into()
}

fn builds_page(app: &App) -> Element<'_, Message> {
    let state = &app.state;
    let current = settings::section().title(fl!("builds-current")).add(match &state.current {
        Some(build) if state.running() => settings::item::builder(build.name.clone())
            .description(phase_text(state))
            .control(widget::text::caption(fl!("builds-steps", steps = build.steps))),
        _ => settings::item::builder(fl!("builds-none")).control(widget::Space::new()),
    });
    let mut queue = settings::section().title(fl!("builds-queue"));
    if state.queue.is_empty() {
        queue = queue.add(settings::item_row(vec![
            widget::text::body(fl!("builds-queue-empty")).into(),
        ]));
    }
    let space = cosmic::theme::spacing();
    for (index, build) in state.queue.iter().enumerate() {
        let handle = widget::mouse_area(
            widget::icon::from_name("list-drag-handle-symbolic").size(16).icon(),
        )
        .on_press(Message::DragStart(index))
        .interaction(if app.dragging.is_some() {
            cosmic::iced::mouse::Interaction::Grabbing
        } else {
            cosmic::iced::mouse::Interaction::Grab
        });
        let buttons = widget::row::with_capacity(2)
            .spacing(space.space_xs)
            .push(
                widget::button::standard(fl!("build-now"))
                    .leading_icon(widget::icon::from_name("media-playback-start-symbolic"))
                    .on_press(Message::BuildNow(index)),
            )
            .push(
                widget::button::standard(fl!("remove"))
                    .leading_icon(widget::icon::from_name("list-remove-symbolic"))
                    .on_press(Message::Remove(index)),
            );
        let row = settings::item::builder(format!("{}. {}", index + 1, build.name))
            .description(fl!("builds-steps", steps = build.steps))
            .icon(handle)
            .control(buttons);
        let target = app.dragging.is_some_and(|from| from != index) && app.drop_on == Some(index);
        let row = widget::container(row).class(if target {
            cosmic::theme::Container::custom(|theme| {
                let cosmic = theme.cosmic();
                cosmic::iced::widget::container::Style {
                    border: cosmic::iced::Border {
                        color: cosmic.accent_color().into(),
                        width: 2.0,
                        radius: cosmic.corner_radii.radius_s.into(),
                    },
                    ..Default::default()
                }
            })
        } else {
            cosmic::theme::Container::Transparent
        });
        queue = queue.add(widget::mouse_area(row).on_enter(Message::DragOver(index)));
    }
    if !state.queue.is_empty() {
        queue = queue.add(settings::item_row(vec![
            widget::text::caption(fl!("builds-queue-drag")).into(),
        ]));
    }
    let mut sections: Vec<Element<'_, Message>> = vec![current.into(), queue.into()];
    if !state.saved.is_empty() {
        let mut saved = settings::section().title(fl!("builds-saved"));
        for build in &state.saved {
            saved = saved.add(
                settings::item::builder(build.name.clone())
                    .control(widget::text::caption(fl!("builds-steps", steps = build.steps))),
            );
        }
        saved = saved.add(
            settings::item::builder(fl!("builds-saved-detail")).control(
                widget::row::with_capacity(2)
                    .spacing(space.space_xs)
                    .push(
                        widget::button::suggested(fl!("resume-queue"))
                            .leading_icon(widget::icon::from_name("media-playback-start-symbolic"))
                            .on_press(Message::ResumeQueue),
                    )
                    .push(
                        widget::button::standard(fl!("discard-queue"))
                            .leading_icon(widget::icon::from_name("edit-delete-symbolic"))
                            .on_press(Message::DiscardQueue),
                    ),
            ),
        );
        sections.push(saved.into());
    }
    sections.push(widget::text::caption(fl!("close-note")).into());
    settings::view_column(sections).into()
}

fn log_page(app: &App) -> Element<'_, Message> {
    let space = cosmic::theme::spacing();
    let text: Element<_> = if app.log.is_empty() {
        widget::text::body(fl!("log-empty")).into()
    } else {
        widget::text::monotext(app.log.as_str()).width(Length::Fill).into()
    };
    widget::column::with_capacity(2)
        .push(
            widget::row::with_capacity(2)
                .push(widget::space::horizontal())
                .push(widget::button::standard(fl!("clear-log")).on_press(Message::ClearLog)),
        )
        .push(
            widget::container(widget::scrollable(text).anchor_bottom().height(Length::Fill))
                .class(cosmic::theme::Container::Card)
                .padding(space.space_s)
                .height(Length::Fill),
        )
        .spacing(space.space_s)
        .padding([0, space.space_s, space.space_s, space.space_s])
        .height(Length::Fill)
        .into()
}

/// One line saying what the trainer is doing.
pub fn phase_text(state: &State) -> String {
    let name = state
        .current
        .as_ref()
        .map(|build| build.name.clone())
        .unwrap_or_default();
    match state.phase.as_str() {
        "starting" => fl!("phase-starting", name = name),
        "training" => fl!("phase-training", name = name),
        "stopping" => match &state.next {
            Some(next) => fl!("phase-switching", name = name, next = next.name.clone()),
            None => fl!("phase-stopping", name = name),
        },
        "finished" => fl!("phase-finished", name = name),
        "stopped" => fl!("phase-stopped", name = name),
        "failed" => fl!(
            "phase-failed",
            name = name,
            code = state.exit_code.map(|code| code.to_string()).unwrap_or_default()
        ),
        _ => fl!("phase-idle"),
    }
}

pub fn control_bar(app: &App) -> Element<'_, Message> {
    let space = cosmic::theme::spacing();
    let state = &app.state;
    let primary = if state.running() {
        let stopping = state.phase == "stopping";
        widget::tooltip(
            widget::button::destructive(if stopping { fl!("end-now") } else { fl!("stop") })
                .leading_icon(widget::icon::from_name("media-playback-stop-symbolic"))
                .on_press(Message::Stop),
            widget::text::caption(fl!("stop-detail")),
            widget::tooltip::Position::Top,
        )
        .into()
    } else {
        Element::from(
            widget::button::suggested(fl!("start"))
                .leading_icon(widget::icon::from_name("media-playback-start-symbolic"))
                .on_press(Message::Start),
        )
    };
    let queue = widget::button::standard(fl!("queue-build"))
        .leading_icon(widget::icon::from_name("list-add-symbolic"))
        .on_press(Message::Queue);

    let finished = state.phase == "finished";
    let status_heading: Element<'_, Message> = if finished {
        widget::row::with_capacity(2)
            .push(widget::icon::from_name("object-select-symbolic").size(16))
            .push(widget::text::body(phase_text(state)))
            .spacing(space.space_xxs)
            .align_y(Alignment::Center)
            .into()
    } else {
        widget::text::body(phase_text(state)).into()
    };
    let mut status = widget::column::with_capacity(3)
        .push(status_heading)
        .spacing(space.space_xxs)
        .width(Length::Fill);
    if let Some(progress) = state.progress.as_ref().filter(|_| state.running()) {
        let frac = progress.step as f32 / progress.total.max(1) as f32;
        status = status
            .push(crate::shimmer_bar::view(
                frac,
                app.shimmer_phase,
                state.phase == "training",
                false,
            ))
            .push(widget::text::caption(format!(
                "{} · {}",
                fl!("progress", step = progress.step, total = progress.total),
                fl!(
                    "progress-times",
                    elapsed = progress.elapsed.clone(),
                    remaining = progress.remaining.clone(),
                    rate = format!("{:.2}", progress.rate)
                )
            )));
    } else if state.phase == "starting" {
        status = status.push(widget::progress_bar::indeterminate_linear().girth(6.0).width(Length::Fill));
    } else if finished {
        status = status.push(crate::shimmer_bar::view(1.0, 0.0, false, true));
    }

    let resume = (!state.saved.is_empty()).then(|| {
        widget::button::standard(fl!("resume-queue-count", count = state.saved.len()))
            .leading_icon(widget::icon::from_name("view-refresh-symbolic"))
            .on_press(Message::ResumeQueue)
    });

    widget::container(
        widget::row::with_capacity(4)
            .push(primary)
            .push(queue)
            .push_maybe(resume)
            .push(status)
            .spacing(space.space_s)
            .align_y(Alignment::Center),
    )
    .class(cosmic::theme::Container::Card)
    .padding(space.space_s)
    .into()
}
