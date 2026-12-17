//! Ballistic audio level meters and audio-reactive live control-bar glow.
//!
//! Renders color-graded (green → amber → red) meters with smooth exponential decay,
//! peak-hold ticks, clip flashes, and an optional noise-gate threshold notch on the
//! input meter.

use std::time::Instant;

use cosmic::iced::mouse;
use cosmic::iced::widget::canvas::{self, Canvas, Frame, Geometry, Path};
use cosmic::iced::{Color, Length, Point, Rectangle, Size};
use cosmic::{Element, Renderer, Theme};

use crate::app::Message;
use crate::engine::Meters;

const DECAY_TAU_S: f32 = 0.14;
const PEAK_HOLD_S: f32 = 0.60;
const PEAK_FALL_PER_S: f32 = 0.75;
const CLIP_HOLD_S: f32 = 1.20;
const CLIP_FADE_S: f32 = 0.40;
const SETTLE_EPS: f32 = 0.002;

const ZONE_AMBER: f32 = 0.72;
const ZONE_RED: f32 = 0.90;

const COL_GREEN: Color = Color { r: 0.20, g: 0.83, b: 0.55, a: 1.0 };
const COL_AMBER: Color = Color { r: 0.98, g: 0.75, b: 0.14, a: 1.0 };
const COL_RED: Color = Color { r: 0.97, g: 0.44, b: 0.44, a: 1.0 };
const COL_CLIP: Color = Color { r: 1.0, g: 0.28, b: 0.28, a: 1.0 };
const COL_PASSTHROUGH: Color = Color { r: 0.96, g: 0.68, b: 0.15, a: 1.0 };

#[derive(Clone, Copy, Debug, Default)]
pub struct MeterChannel {
    pub level: f32,
    pub peak: f32,
    peak_hold_s: f32,
    pub clip_hold_s: f32,
}

impl MeterChannel {
    pub fn update(&mut self, target: f32, clipped: bool, dt: f32) {
        let target = target.clamp(0.0, 1.0);
        if target >= self.level {
            self.level = target;
        } else {
            self.level *= (-dt / DECAY_TAU_S).exp();
            if self.level < SETTLE_EPS {
                self.level = 0.0;
            }
        }

        if target >= self.peak && target > 0.01 {
            self.peak = target;
            self.peak_hold_s = PEAK_HOLD_S;
        } else if self.peak_hold_s > 0.0 {
            self.peak_hold_s = (self.peak_hold_s - dt).max(0.0);
        } else {
            self.peak = (self.peak - PEAK_FALL_PER_S * dt).max(self.level);
            if self.peak < SETTLE_EPS {
                self.peak = 0.0;
            }
        }

        if target >= 0.98 || clipped {
            self.clip_hold_s = CLIP_HOLD_S;
        } else {
            self.clip_hold_s = (self.clip_hold_s - dt).max(0.0);
        }
    }

    pub fn is_active(&self) -> bool {
        self.level > SETTLE_EPS || self.peak > SETTLE_EPS || self.clip_hold_s > 0.0
    }
}

#[derive(Clone, Debug, Default)]
pub struct MeterBank {
    pub input: MeterChannel,
    pub output: MeterChannel,
    pub monitor: MeterChannel,
    last_tick: Option<Instant>,
}

impl MeterBank {
    pub fn step(&mut self, raw: &Meters, running: bool) {
        let now = Instant::now();
        let dt = self
            .last_tick
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
            .unwrap_or(0.033)
            .clamp(0.001, 0.1);
        self.last_tick = Some(now);

        let (in_v, out_v, mon_v) = if running {
            (raw.input, raw.output, raw.monitor)
        } else {
            (0.0, 0.0, 0.0)
        };
        let out_clip = running
            && raw
                .loudness
                .as_ref()
                .is_some_and(|l| l.over_percent > 0.5);

        self.input.update(in_v, false, dt);
        self.output.update(out_v, out_clip, dt);
        self.monitor.update(mon_v, false, dt);
    }

    pub fn is_animating(&self, running: bool) -> bool {
        running || self.input.is_active() || self.output.is_active() || self.monitor.is_active()
    }
}

fn zone_color(norm: f32) -> Color {
    if norm >= ZONE_RED {
        COL_RED
    } else if norm >= ZONE_AMBER {
        COL_AMBER
    } else {
        COL_GREEN
    }
}

#[derive(Clone, Copy, Debug)]
struct AudioMeter {
    channel: MeterChannel,
    /// Optional normalized threshold (0..1) for the noise gate on the input meter.
    gate_norm: Option<f32>,
}

/// Ballistic level meter widget with color-graded zones, peak-hold tick,
/// clip flash, and optional noise-gate threshold marker.
pub fn meter_view(channel: MeterChannel, gate_norm: Option<f32>, width: f32) -> Element<'static, Message> {
    Canvas::new(AudioMeter { channel, gate_norm })
        .width(Length::Fixed(width))
        .height(Length::Fixed(8.0))
        .into()
}

impl canvas::Program<Message, Theme, Renderer> for AudioMeter {
    type State = ();

    fn draw(
        &self,
        _state: &Self::State,
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry<Renderer>> {
        let cosmic = theme.cosmic();
        let text_col: Color = cosmic.on_bg_color().into();

        let mut frame = Frame::new(renderer, bounds.size());
        let w = bounds.width.max(1.0);
        let h = bounds.height.max(1.0);
        let r = h * 0.5;

        // Recessed track
        let track = Path::rounded_rectangle(Point::ORIGIN, Size::new(w, h), r.into());
        frame.fill(&track, Color { a: 0.14, ..text_col });

        // Active color-graded fill
        let level = self.channel.level.clamp(0.0, 1.0);
        if level > SETTLE_EPS {
            let gated = self.gate_norm.is_some_and(|g| level < g);
            let alpha = if gated { 0.38 } else { 0.92 };
            let zones = [
                (0.0, ZONE_AMBER, COL_GREEN),
                (ZONE_AMBER, ZONE_RED, COL_AMBER),
                (ZONE_RED, 1.0, COL_RED),
            ];
            for (z0, z1, col) in zones {
                if level <= z0 {
                    break;
                }
                let seg_end = level.min(z1);
                let x0 = z0 * w;
                let seg_w = ((seg_end - z0) * w).max(0.0);
                if seg_w <= 0.25 {
                    continue;
                }
                let radius = if z0 == 0.0 && seg_end == level {
                    r
                } else {
                    (r * 0.6).min(seg_w * 0.5)
                };
                let rect = Path::rounded_rectangle(
                    Point::new(x0, 0.0),
                    Size::new(seg_w, h),
                    radius.into(),
                );
                frame.fill(&rect, Color { a: alpha, ..col });
            }
        }

        // Peak-hold tick
        let peak = self.channel.peak.clamp(0.0, 1.0);
        if peak > 0.015 {
            let px = (peak * w - 1.0).clamp(0.0, (w - 2.0).max(0.0));
            let col = zone_color(peak);
            frame.fill_rectangle(
                Point::new(px, 0.5),
                Size::new(2.0, (h - 1.0).max(1.0)),
                Color { a: 0.95, ..col },
            );
        }

        // Noise-gate threshold notch
        if let Some(g) = self.gate_norm {
            let gx = (g.clamp(0.0, 1.0) * w).clamp(1.0, (w - 2.0).max(1.0));
            frame.fill_rectangle(
                Point::new(gx - 0.75, 0.0),
                Size::new(1.5, h),
                Color { a: 0.75, ..text_col },
            );
        }

        // Clip flash cap at the right edge
        if self.channel.clip_hold_s > 0.0 {
            let alpha = (self.channel.clip_hold_s / CLIP_FADE_S).clamp(0.0, 1.0);
            let cap_w = 4.0_f32.min(w);
            let cap = Path::rounded_rectangle(
                Point::new(w - cap_w, 0.0),
                Size::new(cap_w, h),
                (r * 0.75).into(),
            );
            frame.fill(&cap, Color { a: alpha, ..COL_CLIP });
        }

        vec![frame.into_geometry()]
    }
}

#[derive(Clone, Copy, Debug)]
struct LiveGlowStrip {
    level: f32,
    passthrough: bool,
}

/// Sleek 2.5 px audio-reactive glow strip along the top edge of the control bar while running.
pub fn live_glow_bar(level: f32, passthrough: bool) -> Element<'static, Message> {
    Canvas::new(LiveGlowStrip {
        level: level.clamp(0.0, 1.0),
        passthrough,
    })
    .width(Length::Fill)
    .height(Length::Fixed(2.5))
    .into()
}

impl canvas::Program<Message, Theme, Renderer> for LiveGlowStrip {
    type State = ();

    fn draw(
        &self,
        _state: &Self::State,
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry<Renderer>> {
        let mut frame = Frame::new(renderer, bounds.size());
        let w = bounds.width.max(1.0);
        let h = bounds.height.max(1.0);
        let base_col: Color = if self.passthrough {
            COL_PASSTHROUGH
        } else {
            theme.cosmic().accent_color().into()
        };

        // Soft full-width base rail
        let rail_alpha = 0.24 + 0.26 * self.level;
        let rail = Path::rounded_rectangle(Point::ORIGIN, Size::new(w, h), (h * 0.5).into());
        frame.fill(&rail, Color { a: rail_alpha, ..base_col });

        // Brighter center core that breathes outward with the output audio level
        let core_frac = 0.28 + 0.68 * self.level;
        let core_w = (w * core_frac).max(16.0).min(w);
        let core_x = (w - core_w) * 0.5;
        let core_alpha = 0.45 + 0.50 * self.level;
        let core = Path::rounded_rectangle(
            Point::new(core_x, 0.0),
            Size::new(core_w, h),
            (h * 0.5).into(),
        );
        frame.fill(&core, Color { a: core_alpha, ..base_col });

        vec![frame.into_geometry()]
    }
}
