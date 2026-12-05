//! The map editor (`gpui_maps::draw::MapDraw`) on a real map: draw and edit
//! a geofence and a route, as Mapbox GL Draw does.
//!
//! ```text
//! cargo run --release --features draw --example draw_editor
//! ```
//!
//! It opens over Singapore with one geofence and one route already loaded.
//!
//! - The control bar over the map (`DrawControls`, GL Draw's): Line,
//!   Polygon, Point, Delete, Combine, Uncombine; keys 1-4 switch mode too.
//!   The geofence keeps its own colour (`DrawStyle::user_properties`).
//! - Draw: click to add vertices. Double-click, Enter, or a click on the
//!   last vertex finishes (a polygon also on its first vertex); Escape
//!   cancels; Backspace removes the last vertex; Trash drops the shape.
//! - Simple select (1): click a shape to select it, Shift+click to add or
//!   remove one, Shift+drag a box to add what it touches; drag a selected
//!   shape to move them all. Trash deletes them; Combine and Uncombine join
//!   or split Multi* shapes.
//! - Direct select (click the one selected shape again, or a vertex):
//!   click a vertex, Shift+click for more, drag to move them, click or drag
//!   a midpoint to add one. Trash deletes the selected vertices.
//! - "Print GeoJSON" writes the current features to stdout.
//!
//! The status line shows the last edit (Create, Update, Delete) and the
//! current selection or mode; every `DrawEvent` is also printed.

use gpui::{
    div, prelude::*, px, rgb, size, App, Bounds, Context, Entity, FocusHandle, KeyDownEvent, SharedString, Window, WindowBounds,
    WindowOptions,
};
use gpui_maps::basemaps::{self, Basemap};
use gpui_maps::draw::{ControlsOptions, DrawControls, DrawEvent, DrawMode, DrawOptions, MapDraw};
use gpui_maps::map_view::MapView;

/// One geofence around Marina Bay and one route along the river, loaded at
/// start so there is something to edit straight away.
const SAMPLE: &str = r##"{"type":"FeatureCollection","features":[
 {"type":"Feature","id":"geofence-marina","properties":{"name":"Marina Bay","fill-color":"#7b61ff","line-color":"#7b61ff"},
  "geometry":{"type":"Polygon","coordinates":[[[103.852,1.279],[103.862,1.279],[103.864,1.287],[103.856,1.292],[103.850,1.286],[103.852,1.279]]]}},
 {"type":"Feature","id":"route-river","properties":{"name":"River route"},
  "geometry":{"type":"LineString","coordinates":[[103.836,1.289],[103.842,1.288],[103.846,1.287],[103.850,1.288]]}}
]}"##;

struct Editor {
    map: Entity<MapView>,
    draw: Entity<MapDraw>,
    controls: Entity<DrawControls>,
    focus: FocusHandle,
    /// The last Create, Update or Delete.
    edit: SharedString,
    /// The last selection or mode change.
    status: SharedString,
}

impl Editor {
    fn new(map: Entity<MapView>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        // The geofence keeps its own colour while unselected
        // (`user_properties`, GL Draw's `userProperties`).
        let mut options = DrawOptions::default();
        options.style.user_properties = true;
        let draw = cx.new(|cx| MapDraw::with_options(map.clone(), options, cx));
        let controls = cx.new(|cx| DrawControls::new(draw.clone(), ControlsOptions::default(), cx));
        draw.update(cx, |draw, cx| {
            if let Err(e) = draw.set_geojson(SAMPLE, cx) {
                eprintln!("sample GeoJSON refused: {e}");
            }
        });
        cx.subscribe(&draw, |this, _, event: &DrawEvent, cx| {
            let text: SharedString = describe(event).into();
            println!("{text}");
            // A finish emits Create then Selection in one batch: keep the
            // edit in its own slot so the selection does not hide it.
            match event {
                DrawEvent::Create(_)
                | DrawEvent::Update { .. }
                | DrawEvent::Delete(_)
                | DrawEvent::Combine { .. }
                | DrawEvent::Uncombine { .. } => this.edit = text,
                _ => this.status = text,
            }
            cx.notify();
        })
        .detach();
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        Self { map, draw, controls, focus, edit: "No edits yet".into(), status:"Ready. 1 Select, 2 Point, 3 Line, 4 Polygon.".into() }
    }

    fn set_mode(&mut self, mode: DrawMode, cx: &mut Context<Self>) {
        self.draw.update(cx, |draw, cx| draw.set_mode(mode, cx));
        cx.notify();
    }

    fn on_key(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let mode = match key {
            "1" => Some(DrawMode::SimpleSelect),
            "2" => Some(DrawMode::DrawPoint),
            "3" => Some(DrawMode::DrawLineString),
            "4" => Some(DrawMode::DrawPolygon),
            _ => None,
        };
        if let Some(mode) = mode {
            self.set_mode(mode, cx);
        } else if self.draw.update(cx, |draw, cx| draw.key(key, cx)) {
            cx.notify();
        }
    }
}

fn describe(event: &DrawEvent) -> String {
    let ids = |features: &[gpui_maps::draw::DrawFeature]| features.iter().map(|f| f.id.as_str()).collect::<Vec<_>>().join(", ");
    match event {
        DrawEvent::Create(f) => format!("Create: {}", f.id),
        DrawEvent::Update { features, action } => format!("Update ({action:?}): {}", ids(features)),
        DrawEvent::Delete(features) => format!("Delete: {}", ids(features)),
        DrawEvent::Combine { created, deleted } => format!("Combine: {} into {}", ids(deleted), created.id),
        DrawEvent::Uncombine { created, deleted } => format!("Uncombine: {} into {}", ids(deleted), ids(created)),
        DrawEvent::SelectionChange { features, points } => {
            let points: Vec<String> = points.iter().map(ToString::to_string).collect();
            format!("Selection: [{}] vertices [{}]", features.join(", "), points.join(", "))
        }
        DrawEvent::ModeChange(mode) => format!("Mode: {}", mode.gl_name()),
        other => format!("{other:?}"),
    }
}

impl Render for Editor {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let action = |id: &'static str, label: &'static str| {
            div().id(id).px_3().py_1().rounded_md().cursor_pointer().bg(rgb(0x2a2d33)).text_color(rgb(0xe6e6e6)).child(label)
        };
        let count = self.draw.read(cx).features().len();
        div()
            .size_full()
            .flex()
            .flex_col()
            // No background here: with the chrome above the map, an opaque
            // root would hide it. The two bars carry their own.
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::on_key))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_2()
                    .p_2()
                    .bg(rgb(0x16181c))
                    .text_sm()
                    .child(div().text_color(rgb(0xb0b0b0)).child("Keys: 1 select, 2 point, 3 line, 4 polygon, Esc, Enter, Delete"))
                    .child(action("print", "Print GeoJSON").on_click(cx.listener(|this, _, _, cx| {
                        println!("{}", this.draw.read(cx).to_geojson());
                        this.status = "GeoJSON printed to the terminal.".into();
                        cx.notify();
                    }))),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .min_h_0()
                    .relative()
                    .overflow_hidden()
                    .child(div().size_full().child(self.map.clone()))
                    // GL Draw's control bar, over the map's top-left corner.
                    .child(div().absolute().top(px(10.0)).left(px(10.0)).child(self.controls.clone())),
            )
            .child(
                div()
                    .px_2()
                    .py_1()
                    .bg(rgb(0x16181c))
                    .text_xs()
                    .text_color(rgb(0xb0b0b0))
                    .child(format!("{} features | {} | {}", count, self.edit, self.status)),
            )
    }
}

fn main() {
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let rt = runtime.handle().clone();
    gpui_platform::application().run(move |cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1200.0), px(820.0)), cx);
        let options = WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
        cx.open_window(options, move |window, cx| {
            let b = basemaps::load(Basemap::Liberty).expect("the bundled Liberty style compiles");
            let map = cx.new(|_| {
                let mut map = MapView::new(103.852, 1.286, 14.5, 1200.0, 760.0, b.style, b.source, rt.clone());
                // The control bar is ordinary gpui drawn over the map: on
                // macOS the map's layer has to go below gpui's for that.
                map.set_chrome_above_map(true);
                map
            });
            if let Some(sprite) = b.sprite {
                basemaps::spawn_sprites(map.downgrade(), sprite, None, rt, cx);
            }
            cx.new(|cx| Editor::new(map, window, cx))
        })
        .expect("open the window");
    });
    std::mem::forget(runtime); // the app owns the process from here
}
