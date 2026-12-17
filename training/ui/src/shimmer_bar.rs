//! Training progress bar with an animated translucent sheen while training
//! and an emerald completion state when finished.

use cosmic::iced::mouse;
use cosmic::iced::widget::canvas::{self, Canvas, Frame, Geometry, Path};
use cosmic::iced::{Color, Length, Point, Rectangle, Size};
use cosmic::{Element, Renderer, Theme};

use crate::app::Message;

const COL_FINISHED: Color = Color { r: 0.20, g: 0.83, b: 0.55, a: 1.0 };

#[derive(Clone, Copy, Debug)]
struct ShimmerBar {
    progress: f32,
    phase: f32,
    shimmering: bool,
    finished: bool,
}

pub fn view(progress: f32, phase: f32, shimmering: bool, finished: bool) -> Element<'static, Message> {
    Canvas::new(ShimmerBar {
        progress: progress.clamp(0.0, 1.0),
        phase: phase.rem_euclid(1.0),
        shimmering,
        finished,
    })
    .width(Length::Fill)
    .height(Length::Fixed(6.0))
    .into()
}

impl canvas::Program<Message, Theme, Renderer> for ShimmerBar {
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
        let fill_col: Color = if self.finished {
            COL_FINISHED
        } else {
            cosmic.accent_color().into()
        };

        let mut frame = Frame::new(renderer, bounds.size());
        let w = bounds.width.max(1.0);
        let h = bounds.height.max(1.0);
        let r = h * 0.5;

        // Track
        let track = Path::rounded_rectangle(Point::ORIGIN, Size::new(w, h), r.into());
        frame.fill(&track, Color { a: 0.14, ..text_col });

        // Filled bar
        let fill_w = (self.progress * w).clamp(0.0, w);
        if fill_w > 0.5 {
            let radius = r.min(fill_w * 0.5);
            let bar = Path::rounded_rectangle(Point::ORIGIN, Size::new(fill_w, h), radius.into());
            frame.fill(&bar, fill_col);

            // Animated shimmer sheen sweeping across the filled portion while training
            if self.shimmering && fill_w > 10.0 {
                let sheen_w = (w * 0.24).clamp(36.0, 120.0).min(fill_w * 0.85);
                let travel = fill_w + sheen_w;
                let center = -sheen_w * 0.5 + self.phase * travel;
                let steps = 9usize;
                let step_w = sheen_w / steps as f32;
                for i in 0..steps {
                    let t = (i as f32 + 0.5) / steps as f32; // 0..1 across sheen
                    // Smooth bell curve peaking in the center of the sheen
                    let bell = (std::f32::consts::PI * t).sin();
                    let alpha = 0.36 * bell * bell;
                    let sx = center - sheen_w * 0.5 + i as f32 * step_w;
                    let x0 = sx.max(0.0);
                    let x1 = (sx + step_w).min(fill_w);
                    if x1 > x0 {
                        frame.fill_rectangle(
                            Point::new(x0, 0.0),
                            Size::new(x1 - x0, h),
                            Color::from_rgba(1.0, 1.0, 1.0, alpha),
                        );
                    }
                }
            }
        }

        vec![frame.into_geometry()]
    }
}
