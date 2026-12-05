//! [`DrawControls`]: Mapbox GL Draw's control bar as a gpui view. One button
//! per drawing tool and action (point, line, polygon, trash, combine,
//! uncombine), the active mode highlighted, an action greyed out while it
//! would do nothing (`draw.actionable`). The host places it, usually over a
//! corner of the map.
//!
//! Over the map on macOS, the map must let gpui draw above it:
//! `MapView::set_chrome_above_map(true)` before its first paint, and no
//! opaque gpui element behind the map's area (see that method). Without it
//! the map's layer covers the bar; beside the map it needs nothing.

use gpui::{canvas, div, point, prelude::*, px, rgb, Bounds, Context, Entity, Hsla, PathBuilder, Pixels, SharedString, Window};

use super::{DrawMode, MapDraw};

/// Which buttons [`DrawControls`] shows (GL Draw's `controls` and
/// `displayControlsDefault`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ControlsOptions {
    pub point: bool,
    pub line_string: bool,
    pub polygon: bool,
    pub trash: bool,
    pub combine_features: bool,
    pub uncombine_features: bool,
    /// Lay the buttons out in a row instead of a column (GL Draw's bar is
    /// a column).
    pub horizontal: bool,
    /// Show each button's name beside its icon. Off by default: icons only,
    /// as GL Draw's bar.
    pub labels: bool,
}

impl Default for ControlsOptions {
    /// Every button, in a column.
    fn default() -> Self {
        Self::all(true)
    }
}

impl ControlsOptions {
    /// Every button on or off (GL Draw's `displayControlsDefault`), in a
    /// column; set the ones to differ afterwards.
    pub fn all(on: bool) -> Self {
        Self {
            point: on,
            line_string: on,
            polygon: on,
            trash: on,
            combine_features: on,
            uncombine_features: on,
            horizontal: false,
            labels: false,
        }
    }
}

/// What a button does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Button {
    Mode(DrawMode),
    Trash,
    Combine,
    Uncombine,
}

/// The control bar. Create it with the editor it drives
/// (`cx.new(|cx| DrawControls::new(draw.clone(), ControlsOptions::default(), cx))`)
/// and render it where the host wants it.
pub struct DrawControls {
    draw: Entity<MapDraw>,
    options: ControlsOptions,
    _subscription: gpui::Subscription,
}

impl DrawControls {
    pub fn new(draw: Entity<MapDraw>, options: ControlsOptions, cx: &mut Context<Self>) -> Self {
        // The editor notifies on every change, including the ones that
        // announce no event (a reload with `set_features`); the bar is
        // small, so any change repaints it.
        let subscription = cx.observe(&draw, |_, _, cx| cx.notify());
        Self { draw, options, _subscription: subscription }
    }

}

/// The buttons `o` shows, in GL Draw's order, with their labels.
fn buttons(o: ControlsOptions) -> Vec<(Button, &'static str)> {
    [
        (o.line_string, Button::Mode(DrawMode::DrawLineString), "Line"),
        (o.polygon, Button::Mode(DrawMode::DrawPolygon), "Polygon"),
        (o.point, Button::Mode(DrawMode::DrawPoint), "Point"),
        (o.trash, Button::Trash, "Delete"),
        (o.combine_features, Button::Combine, "Combine"),
        (o.uncombine_features, Button::Uncombine, "Uncombine"),
    ]
    .into_iter()
    .filter(|(on, ..)| *on)
    .map(|(_, button, label)| (button, label))
    .collect()
}

impl Render for DrawControls {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let draw = self.draw.read(cx);
        let mode = draw.mode();
        let actions = draw.actions();
        // `occlude`: a click on the bar stops here instead of also reaching
        // the map under it (a press would pan, a click would draw).
        let bar = div().id("gpui-maps-draw-controls").occlude().flex().p(px(2.0)).gap(px(2.0)).rounded(px(4.0)).bg(rgb(0xffffff)).shadow_md();
        let bar = if self.options.horizontal { bar.flex_row() } else { bar.flex_col() };
        bar.children(buttons(self.options).into_iter().map(|(button, label)| {
            let (active, enabled) = match button {
                Button::Mode(m) => (mode == m, true),
                Button::Trash => (false, actions.trash),
                Button::Combine => (false, actions.combine),
                Button::Uncombine => (false, actions.uncombine),
            };
            let text: Hsla = if enabled { rgb(0x333333).into() } else { rgb(0xb0b0b0).into() };
            let id: SharedString = format!("gpui-maps-draw-{label}").into();
            let ink: Hsla = if active { rgb(0x111111).into() } else { text };
            let mut el = div()
                .id(id)
                .flex()
                .flex_row()
                .items_center()
                .gap(px(6.0))
                .p(px(6.0))
                .rounded(px(3.0))
                .text_size(px(12.0))
                .text_color(ink)
                .child(icon(button, ink));
            if self.options.labels {
                el = el.pr(px(10.0)).child(label);
            }
            if active {
                el = el.bg(rgb(0xfbb03b));
            }
            if enabled {
                // The hover shade only on an inactive button: on the active
                // one it would hide the highlight right after the click.
                if !active {
                    el = el.hover(|s| s.bg(rgb(0xeeeeee)));
                }
                el = el.cursor_pointer().on_click(cx.listener(move |this, _, _, cx| {
                    this.draw.update(cx, |draw, cx| match button {
                        // A second click on the active tool goes back to
                        // simple select, as GL Draw's buttons do.
                        Button::Mode(m) if draw.mode() == m => draw.set_mode(DrawMode::SimpleSelect, cx),
                        Button::Mode(m) => draw.set_mode(m, cx),
                        Button::Trash => draw.trash(cx),
                        Button::Combine => draw.combine(cx),
                        Button::Uncombine => draw.uncombine(cx),
                    });
                    cx.notify();
                }));
            }
            el
        }))
    }
}

/// The icon size, in pixels; the drawings are on a 24-unit grid.
const ICON: f32 = 18.0;

/// A button's icon, drawn as vector paths in `color` (no image assets: a
/// library cannot rely on the host's asset source).
fn icon(button: Button, color: Hsla) -> impl IntoElement {
    canvas(|_, _, _| (), move |bounds, _, window, _| paint_icon(button, bounds, color, window)).size(px(ICON))
}

fn paint_icon(button: Button, bounds: Bounds<Pixels>, color: Hsla, window: &mut Window) {
    let k = f32::from(bounds.size.width) / 24.0;
    let at = |x: f32, y: f32| point(bounds.origin.x + px(x * k), bounds.origin.y + px(y * k));
    let mut stroke = |points: &[(f32, f32)], closed: bool| {
        let mut path = PathBuilder::stroke(px(1.6 * k));
        let Some(&(x0, y0)) = points.first() else { return };
        path.move_to(at(x0, y0));
        for &(x, y) in &points[1..] {
            path.line_to(at(x, y));
        }
        if closed {
            path.close();
        }
        if let Ok(path) = path.build() {
            window.paint_path(path, color);
        }
    };
    // A filled dot of radius `r` (an octagon: round at this size).
    let dot = |window: &mut Window, (cx, cy): (f32, f32), r: f32| {
        let mut path = PathBuilder::fill();
        for i in 0..8 {
            let a = std::f32::consts::TAU * i as f32 / 8.0;
            let p = at(cx + r * a.cos(), cy + r * a.sin());
            if i == 0 {
                path.move_to(p);
            } else {
                path.line_to(p);
            }
        }
        path.close();
        if let Ok(path) = path.build() {
            window.paint_path(path, color);
        }
    };
    match button {
        Button::Mode(DrawMode::DrawLineString) => {
            let v = [(4.0, 18.0), (10.0, 8.0), (15.0, 14.0), (20.0, 5.0)];
            stroke(&v, false);
            for p in v {
                dot(window, p, 2.2);
            }
        }
        Button::Mode(DrawMode::DrawPolygon) => {
            let v = [(5.0, 10.0), (12.0, 4.0), (19.0, 10.0), (16.5, 19.0), (7.5, 19.0)];
            stroke(&v, true);
            for p in v {
                dot(window, p, 2.2);
            }
        }
        Button::Mode(_) => {
            // A map pin: a round head over a point.
            let head: Vec<(f32, f32)> = (0..=16)
                .map(|i| {
                    let a = std::f32::consts::PI * (0.75 + 1.5 * i as f32 / 16.0);
                    (12.0 + 5.5 * a.cos(), 9.5 + 5.5 * a.sin())
                })
                .collect();
            let mut pin = head;
            pin.push((12.0, 21.0));
            stroke(&pin, true);
            dot(window, (12.0, 9.5), 2.0);
        }
        Button::Trash => {
            stroke(&[(4.5, 7.0), (19.5, 7.0)], false);
            stroke(&[(9.5, 7.0), (10.0, 4.5), (14.0, 4.5), (14.5, 7.0)], false);
            stroke(&[(6.5, 7.0), (7.5, 20.0), (16.5, 20.0), (17.5, 7.0)], false);
            stroke(&[(10.5, 10.5), (10.5, 16.5)], false);
            stroke(&[(13.5, 10.5), (13.5, 16.5)], false);
        }
        Button::Combine => {
            // Two shapes overlapping: one feature from two.
            stroke(&[(4.0, 4.0), (14.0, 4.0), (14.0, 14.0), (4.0, 14.0)], true);
            stroke(&[(10.0, 10.0), (20.0, 10.0), (20.0, 20.0), (10.0, 20.0)], true);
            dot(window, (12.0, 12.0), 2.0);
        }
        Button::Uncombine => {
            // The same two, apart.
            stroke(&[(3.0, 3.0), (11.0, 3.0), (11.0, 11.0), (3.0, 11.0)], true);
            stroke(&[(13.0, 13.0), (21.0, 13.0), (21.0, 21.0), (13.0, 21.0)], true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_options_choose_the_buttons_in_gl_draws_order() {
        let all = ControlsOptions::default();
        assert!(all.point && all.uncombine_features && !all.horizontal);
        let mut some = ControlsOptions::all(false);
        some.polygon = true;
        some.trash = true;
        let labels = |o: ControlsOptions| buttons(o).into_iter().map(|(_, l)| l).collect::<Vec<_>>();
        assert_eq!(labels(all), ["Line", "Polygon", "Point", "Delete", "Combine", "Uncombine"]);
        assert_eq!(labels(some), ["Polygon", "Delete"]);
    }
}
