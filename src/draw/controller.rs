//! [`MapDraw`]: the editor ([`super::DrawState`]) on a [`MapView`].
//!
//! It draws the editor as four overlay sources, in this order (later on
//! top):
//!
//! - [`FEATURES_SOURCE`]: every feature but the selected one. Not draggable:
//!   a press on an unselected shape pans the map, as in Mapbox GL Draw.
//! - [`DRAFT_SOURCE`]: the shape being drawn, with its next edge to the
//!   cursor. Its own source so that the line following the cursor re-pushes
//!   a few positions, never the host's hundred geofences.
//! - [`SELECTED_SOURCE`]: the selected feature, draggable (moves it).
//! - [`HANDLES_SOURCE`]: vertex and midpoint handles, draggable.
//!
//! All four bake inside the push (`set_source_immediate`), so a dragged
//! vertex and the edges it pulls draw in the frame the mouse moved, and a
//! source whose content did not change is not pushed at all. Every overlay
//! feature has its own id (a source refuses a repeated one); a prefix says
//! which part of a shape or handle it draws, and [`target_of`] reads the
//! editor's target back from it.
//!
//! While attached it turns the map's pointer events on, the double-click
//! zoom off while a line or polygon is being drawn, and shows a crosshair
//! while drawing; detaching (or dropping the editor) puts the host's own
//! settings back.

use gpui::{App, Context, Entity, EventEmitter, Subscription};
use serde_json::{json, Value};

use super::custom::{self, CustomMode, DisplayFeature, ModeApi};
use super::{CoordPath, DrawEvent, DrawFeature, DrawGeometry, DrawMode, DrawState, DrawTarget, LineEnd, LonLat, UpdateAction, DRAFT_ID};
use crate::map_view::{MapPointerEvent, MapView};
use crate::overlay::{FeatureDragEvent, FeatureId, FeatureRef};

/// The unselected features.
pub const FEATURES_SOURCE: &str = "gpui-maps-draw/features";
/// The shape being drawn.
pub const DRAFT_SOURCE: &str = "gpui-maps-draw/draft";
/// The selected feature.
pub const SELECTED_SOURCE: &str = "gpui-maps-draw/selected";
/// Vertex and midpoint handles.
pub const HANDLES_SOURCE: &str = "gpui-maps-draw/handles";

/// The four, in draw order.
const SOURCES: [&str; 4] = [FEATURES_SOURCE, DRAFT_SOURCE, SELECTED_SOURCE, HANDLES_SOURCE];

/// How the editor paints (GL Draw's `styles`). The defaults are GL
/// Draw's: inactive `#3bb2d0`, active (selected, being drawn) `#fbb03b`, a
/// white halo under each vertex.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DrawStyle {
    /// Unselected features.
    pub inactive_color: String,
    /// Selected features, the shape being drawn, vertices and midpoints.
    pub active_color: String,
    /// The ring under a vertex dot.
    pub halo_color: String,
    /// The Shift+drag box.
    pub box_color: String,
    pub fill_opacity: f64,
    pub line_width: f64,
    /// A Point feature's dot.
    pub point_radius: f64,
    pub vertex_radius: f64,
    /// A selected vertex, and the vertex a click finishes on.
    pub vertex_radius_emphasised: f64,
    pub midpoint_radius: f64,
    /// GL Draw's `userProperties`: an unselected feature's own properties
    /// `fill-color`, `fill-opacity`, `line-color`, `line-width`,
    /// `circle-color` and `circle-radius`, when present, paint it instead
    /// of the inactive style (a geofence keeps its zone colour). Colours as
    /// `#hex` or `rgb()`/`rgba()`, sizes as plain numbers; any other value
    /// (a colour name, `null`, an expression) falls back to the style.
    pub user_properties: bool,
}

impl Default for DrawStyle {
    fn default() -> Self {
        Self {
            inactive_color: "#3bb2d0".into(),
            active_color: "#fbb03b".into(),
            halo_color: "#ffffff".into(),
            box_color: "#3bb2d0".into(),
            fill_opacity: 0.1,
            line_width: 2.0,
            point_radius: 6.0,
            vertex_radius: 5.0,
            vertex_radius_emphasised: 7.0,
            midpoint_radius: 3.0,
            user_properties: false,
        }
    }
}

/// The paint of one shape: its colour plus the style's sizes, with a
/// feature's own properties on top when `user_properties` allows.
struct ShapePaint<'a> {
    style: &'a DrawStyle,
    color: &'a str,
    dashed: bool,
    user: Option<&'a serde_json::Map<String, Value>>,
}

impl ShapePaint<'_> {
    /// A feature's own value for `key` when it is one the overlay accepts,
    /// else `default`. Unchecked, one bad value (`"red"`, `null`, a string
    /// width) has the store refuse the whole source and every unselected
    /// feature with it.
    fn get(&self, key: &str, default: Value) -> Value {
        self.user.and_then(|p| p.get(key)).filter(|v| paint_value_ok(key, v)).cloned().unwrap_or(default)
    }
}

/// Whether the overlay store accepts `value` for paint property `key`:
/// a colour it parses, an opacity in 0..=1, a finite size not below 0.
fn paint_value_ok(key: &str, value: &Value) -> bool {
    if key.ends_with("-color") {
        return value.as_str().is_some_and(|c| crate::overlay::paint::parse_color(c).is_some());
    }
    let Some(n) = value.as_f64().filter(|n| n.is_finite()) else { return false };
    if key.ends_with("-opacity") {
        (0.0..=1.0).contains(&n)
    } else {
        n >= 0.0
    }
}

impl DrawStyle {
    /// Every value the overlay store would refuse replaced by the default's
    /// (an invalid colour or size would blank whole sources, the editor
    /// with them).
    fn sanitized(self) -> Self {
        let d = Self::default();
        let color = |c: String, fallback: String| {
            if crate::overlay::paint::parse_color(&c).is_some() {
                c
            } else {
                eprintln!("gpui-maps draw: style colour {c:?} is not one the map reads; using {fallback}");
                fallback
            }
        };
        let size = |v: f64, fallback: f64| if v.is_finite() && v >= 0.0 { v } else { fallback };
        Self {
            inactive_color: color(self.inactive_color, d.inactive_color),
            active_color: color(self.active_color, d.active_color),
            halo_color: color(self.halo_color, d.halo_color),
            box_color: color(self.box_color, d.box_color),
            fill_opacity: if (0.0..=1.0).contains(&self.fill_opacity) { self.fill_opacity } else { d.fill_opacity },
            line_width: size(self.line_width, d.line_width),
            point_radius: size(self.point_radius, d.point_radius),
            vertex_radius: size(self.vertex_radius, d.vertex_radius),
            vertex_radius_emphasised: size(self.vertex_radius_emphasised, d.vertex_radius_emphasised),
            midpoint_radius: size(self.midpoint_radius, d.midpoint_radius),
            user_properties: self.user_properties,
        }
    }
}

/// How a [`MapDraw`] behaves: Mapbox GL Draw's options.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DrawOptions {
    /// Whether `MapDraw::key` acts on keys (`keybindings`). Default on.
    pub keybindings: bool,
    /// Whether a Shift+drag selects a box in simple select (`boxSelect`).
    /// Default on.
    pub box_select: bool,
    /// Pixels around a point, line or outline that still count as on it,
    /// for [`MapDraw::feature_ids_at`] (`clickBuffer`). Default 2.
    pub click_buffer: f32,
    /// The mode the editor starts in (`defaultMode`). Default simple
    /// select.
    pub default_mode: DrawMode,
    /// Whether the data API ([`MapDraw::add`], [`MapDraw::set`],
    /// [`MapDraw::delete`], [`MapDraw::delete_all`]) announces what it
    /// changed (`suppressAPIEvents`, default on as in GL Draw: a host that
    /// changed the data knows). The user's edits, `trash`, `combine`,
    /// `uncombine` and mode changes always announce.
    pub suppress_api_events: bool,
    /// How the editor paints.
    pub style: DrawStyle,
}

impl Default for DrawOptions {
    fn default() -> Self {
        Self {
            keybindings: true,
            box_select: true,
            click_buffer: 2.0,
            default_mode: DrawMode::SimpleSelect,
            suppress_api_events: true,
            style: DrawStyle::default(),
        }
    }
}

/// The editor on a map. Create it with the map it edits; it emits
/// [`DrawEvent`]s (`cx.subscribe(&draw, |host, _, event: &DrawEvent, cx| ..)`).
///
/// Keyboard input is the host's to route (the map does not take focus):
/// pass Escape, Enter, Delete and Backspace to [`Self::key`].
///
/// Push the host's own sources BEFORE creating it: a source pushed later
/// draws over the editor's and takes its clicks.
pub struct MapDraw {
    map: Entity<MapView>,
    state: DrawState,
    options: DrawOptions,
    /// The host's modes, `DrawMode::Custom(n)` being `custom_modes[n]`.
    custom_modes: Vec<Box<dyn CustomMode>>,
    /// The custom mode whose `on_setup` ran and whose `on_stop` has not.
    active_custom: Option<usize>,
    /// A `default_mode` naming a custom mode not registered yet: entered
    /// when `add_mode` registers it.
    pending_default: Option<DrawMode>,
    /// What each of [`SOURCES`] last received, to skip unchanged pushes.
    pushed: [Option<String>; 4],
    /// The host's settings before the editor changed them.
    host_pointer_events: bool,
    host_double_click_zoom: bool,
    host_box_select: bool,
    detached: bool,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<DrawEvent> for MapDraw {}

impl MapDraw {
    /// Attaches an editor to `map`, in simple select with no features.
    pub fn new(map: Entity<MapView>, cx: &mut Context<Self>) -> Self {
        Self::with_options(map, DrawOptions::default(), cx)
    }

    /// [`Self::new`] with `options`.
    pub fn with_options(map: Entity<MapView>, mut options: DrawOptions, cx: &mut Context<Self>) -> Self {
        options.style = options.style.sanitized();
        let subscriptions = vec![
            cx.subscribe(&map, |this, _, event: &MapPointerEvent, cx| this.on_pointer(event, cx)),
            cx.subscribe(&map, |this, _, event: &FeatureDragEvent, cx| this.on_drag(event, cx)),
            // Dropped without `detach`: the map still gets its own back.
            cx.on_release(|this, cx| this.restore_map(cx)),
        ];
        let (host_pointer_events, host_double_click_zoom, host_box_select) = map.update(cx, |map, _| {
            for name in SOURCES {
                map.set_source_immediate(name, true);
            }
            map.set_source_draggable(SELECTED_SOURCE, true);
            map.set_source_draggable(HANDLES_SOURCE, true);
            let saved = (map.pointer_events(), map.double_click_zoom(), map.box_select());
            map.set_pointer_events(true);
            saved
        });
        let mut draw = Self {
            map,
            state: DrawState::new(),
            options,
            custom_modes: Vec::new(),
            active_custom: None,
            pending_default: None,
            pushed: Default::default(),
            host_pointer_events,
            host_double_click_zoom,
            host_box_select,
            detached: false,
            _subscriptions: subscriptions,
        };
        let start = draw.options.default_mode;
        if matches!(start, DrawMode::Custom(_)) {
            draw.pending_default = Some(start);
        } else if start != DrawMode::SimpleSelect {
            // Only a drawing mode can start: direct select needs a feature.
            let _ = draw.state.set_mode(start);
        }
        draw.redraw(cx);
        draw
    }

    pub fn options(&self) -> &DrawOptions {
        &self.options
    }

    /// Adds features from GeoJSON (a Feature, a FeatureCollection or a
    /// bare geometry), replacing any with the same id (GL Draw's `add`).
    /// A feature without an id gets one. Returns the ids added or
    /// replaced; invalid geometries are skipped.
    pub fn add(&mut self, geojson: &str, cx: &mut Context<Self>) -> Result<Vec<String>, String> {
        let mut ids = Vec::new();
        let mut events = Vec::new();
        for feature in self.with_fresh_ids(parse_features(geojson)?) {
            let id = feature.id.clone();
            if let Some(more) = self.state.add(feature) {
                events.extend(more);
                ids.push(id);
            }
        }
        self.apply_api(events, &ids, cx);
        Ok(ids)
    }

    /// The parsed features, each id-less one given a fresh `draw-N` (never
    /// one that is taken, nor one given in the same batch).
    fn with_fresh_ids(&mut self, parsed: Vec<(DrawFeature, bool)>) -> Vec<DrawFeature> {
        let given: Vec<String> = parsed.iter().filter(|(_, g)| *g).map(|(f, _)| f.id.clone()).collect();
        parsed
            .into_iter()
            .map(|(mut feature, has_id)| {
                if !has_id {
                    feature.id = loop {
                        let id = self.state.fresh_id();
                        if !given.contains(&id) {
                            break id;
                        }
                    };
                }
                feature
            })
            .collect()
    }

    /// Feature `id` (GL Draw's `get`).
    pub fn get(&self, id: &str) -> Option<&DrawFeature> {
        self.state.feature(id)
    }

    /// Makes the editor hold exactly the features of `geojson` (GL Draw's
    /// `set`): others are deleted, these added or replaced. Returns the
    /// ids it now holds.
    pub fn set(&mut self, geojson: &str, cx: &mut Context<Self>) -> Result<Vec<String>, String> {
        let parsed = parse_features(geojson)?;
        if parsed.is_empty() && !is_empty_collection(geojson) {
            // Items were given and none can be held: refuse rather than
            // read it as "delete everything".
            return Err("no feature in it can be edited".into());
        }
        let features = self.with_fresh_ids(parsed);
        let mut named: Vec<String> = features.iter().map(|f| f.id.clone()).collect();
        named.extend(self.state.features().iter().map(|f| f.id.clone()));
        let events = self.state.set(features);
        self.apply_api(events, &named, cx);
        Ok(self.state.features().iter().map(|f| f.id.clone()).collect())
    }

    /// Sets one property of feature `id` (GL Draw's `setFeatureProperty`).
    pub fn set_feature_property(&mut self, id: &str, key: &str, value: Value, cx: &mut Context<Self>) -> bool {
        let unchanged = self.state.feature(id).and_then(|f| f.properties.get(key)) == Some(&value);
        let found = self.state.set_feature_property(id, key, value);
        let events: Vec<DrawEvent> = self
            .state
            .feature(id)
            .filter(|_| found && !unchanged)
            .map(|f| DrawEvent::Update { features: vec![f.clone()], action: UpdateAction::ChangeProperties })
            .into_iter()
            .collect();
        self.apply_api(events, &[id.to_string()], cx);
        found
    }

    /// Continues line `id` from one end (GL Draw's
    /// `changeMode('draw_line_string', { featureId, from })`).
    pub fn continue_line(&mut self, id: &str, from: LineEnd, cx: &mut Context<Self>) {
        let events = self.state.continue_line(id, from);
        self.apply(events, cx);
    }

    /// The ids of the editor's features under map pixel `(x, y)`, topmost
    /// first, within `click_buffer` (GL Draw's `getFeatureIdsAt`).
    pub fn feature_ids_at(&self, x: f32, y: f32, cx: &App) -> Vec<String> {
        let map = self.map.read(cx);
        let style = &self.options.style;
        let reach = (style.point_radius as f32, (style.line_width / 2.0) as f32);
        self.state.feature_ids_at((x, y), self.options.click_buffer, reach, |p| map.screen_point_unclipped(p[0], p[1]))
    }

    /// The editor's state: features, mode, selection.
    pub fn state(&self) -> &DrawState {
        &self.state
    }

    pub fn mode(&self) -> DrawMode {
        self.state.mode()
    }

    pub fn features(&self) -> &[DrawFeature] {
        self.state.features()
    }

    /// Switches mode (Mapbox GL Draw's `changeMode`). A custom mode not
    /// registered with [`Self::add_mode`] is refused. The custom mode that
    /// is on already restarts (`on_stop`, then `on_setup`).
    pub fn set_mode(&mut self, mode: DrawMode, cx: &mut Context<Self>) {
        if matches!(mode, DrawMode::Custom(n) if usize::from(n) >= self.custom_modes.len()) {
            return;
        }
        let mut events = Vec::new();
        if mode == self.state.mode() && self.active_custom.is_some() {
            events.extend(self.stop_active());
        }
        events.extend(self.state.set_mode(mode));
        self.apply(events, cx);
    }

    /// Registers a custom mode (GL Draw's `modes` option) and returns the
    /// mode to pass to [`Self::set_mode`]. A `default_mode` naming it
    /// starts it now.
    pub fn add_mode(&mut self, mode: Box<dyn CustomMode>, cx: &mut Context<Self>) -> DrawMode {
        let n = u16::try_from(self.custom_modes.len()).unwrap_or(u16::MAX);
        self.custom_modes.push(mode);
        let mut events = Vec::new();
        if self.pending_default == Some(DrawMode::Custom(n)) {
            self.pending_default = None;
            events.extend(self.state.set_mode(DrawMode::Custom(n)));
        }
        self.apply(events, cx);
        DrawMode::Custom(n)
    }

    /// The custom mode the state is in, if it is a registered one.
    fn custom_index(&self) -> Option<usize> {
        match self.state.mode() {
            DrawMode::Custom(n) => Some(usize::from(n)).filter(|i| *i < self.custom_modes.len()),
            _ => None,
        }
    }

    /// `on_stop` of the custom mode that was set up, applying a switch it
    /// asks for.
    fn stop_active(&mut self) -> Vec<DrawEvent> {
        custom::stop_active(&mut self.state, &mut self.custom_modes, &mut self.active_custom)
    }

    /// See [`custom::reconcile`].
    fn reconcile_custom(&mut self) -> Vec<DrawEvent> {
        custom::reconcile(&mut self.state, &mut self.custom_modes, &mut self.active_custom)
    }

    /// Runs a hook of the custom mode that is on (its mode switch, setup and
    /// stop follow in `apply`).
    fn run_custom(&mut self, hook: impl FnOnce(&mut dyn CustomMode, &mut ModeApi)) -> Option<Vec<DrawEvent>> {
        if self.detached {
            return None;
        }
        let i = self.custom_index()?;
        let registered = self.custom_modes.len();
        Some(custom::run(&mut self.state, self.custom_modes[i].as_mut(), registered, hook))
    }

    /// Replaces every feature (loading the geofences or routes to edit).
    /// See [`DrawState::set_features`] for what is skipped or renamed.
    pub fn set_features(&mut self, features: Vec<DrawFeature>, cx: &mut Context<Self>) {
        self.state.set_features(features);
        self.apply(Vec::new(), cx);
    }

    /// Replaces every feature with a GeoJSON FeatureCollection's features:
    /// every geometry but a GeometryCollection, holes and Multi* parts kept
    /// (an invalid one is skipped; a feature without an id gets one).
    /// Returns how many were loaded.
    pub fn set_geojson(&mut self, geojson: &str, cx: &mut Context<Self>) -> Result<usize, String> {
        let features = parse_features(geojson)?.into_iter().map(|(f, _)| f).collect();
        self.set_features(features, cx);
        Ok(self.state.features().len())
    }

    /// Every feature as a GeoJSON FeatureCollection (ids as strings).
    pub fn to_geojson(&self) -> String {
        let features: Vec<Value> = self.state.features().iter().map(DrawFeature::to_geojson).collect();
        json!({"type": "FeatureCollection", "features": features}).to_string()
    }

    /// Selects `ids` in simple select (GL Draw's `changeMode('simple_select',
    /// { featureIds })`).
    pub fn select(&mut self, ids: &[&str], cx: &mut Context<Self>) {
        let events = self.state.select(ids.iter().map(|s| s.to_string()).collect());
        self.apply(events, cx);
    }

    /// Edits feature `id` in direct select, with `points` selected (GL
    /// Draw's `changeMode('direct_select', { featureId })`).
    pub fn direct_select(&mut self, id: &str, points: Vec<CoordPath>, cx: &mut Context<Self>) {
        let events = self.state.direct_select(id, points);
        self.apply(events, cx);
    }

    /// Selected feature ids (GL Draw's `getSelectedIds`).
    pub fn selected_ids(&self) -> &[String] {
        self.state.selected_ids()
    }

    /// The selected features (GL Draw's `getSelected`).
    pub fn selected(&self) -> Vec<DrawFeature> {
        self.state.selected_ids().iter().filter_map(|id| self.state.feature(id).cloned()).collect()
    }

    /// Selected vertices of the feature in direct select, as paths and
    /// positions (GL Draw's `getSelectedPoints`).
    pub fn selected_points(&self) -> Vec<(CoordPath, LonLat)> {
        let Some(f) = self.state.direct_feature() else { return Vec::new() };
        self.state.selected_points().iter().filter_map(|p| Some((*p, f.geometry.position(*p)?))).collect()
    }

    /// What trash, combine and uncombine would do now.
    pub fn actions(&self) -> crate::draw::Actions {
        self.state.actions()
    }

    /// Deletes features `ids` (GL Draw's `delete`).
    pub fn delete(&mut self, ids: &[&str], cx: &mut Context<Self>) {
        let ids: Vec<String> = ids.iter().map(|s| s.to_string()).collect();
        let events = self.state.delete(&ids);
        self.apply_api(events, &ids, cx);
    }

    /// Deletes every feature (GL Draw's `deleteAll`).
    pub fn delete_all(&mut self, cx: &mut Context<Self>) {
        let all: Vec<String> = self.state.features().iter().map(|f| f.id.clone()).collect();
        let events = self.state.delete_all();
        self.apply_api(events, &all, cx);
    }

    /// GL Draw's `trash`: the last vertex while drawing, the selected
    /// vertices in direct select, the selected features in simple select.
    pub fn trash(&mut self, cx: &mut Context<Self>) {
        let events = match self.run_custom(|m, api| m.on_trash(api)) {
            Some(events) => events,
            None => self.state.trash(),
        };
        self.apply(events, cx);
    }

    /// Combines the selected features into one Multi* feature (GL Draw's
    /// `combineFeatures`).
    pub fn combine(&mut self, cx: &mut Context<Self>) {
        let events = self.state.combine();
        self.apply(events, cx);
    }

    /// Splits the selected Multi* features into their parts (GL Draw's
    /// `uncombineFeatures`).
    pub fn uncombine(&mut self, cx: &mut Context<Self>) {
        let events = self.state.uncombine();
        self.apply(events, cx);
    }

    /// Finishes the line or polygon being drawn.
    pub fn finish(&mut self, cx: &mut Context<Self>) {
        let events = self.state.finish();
        self.apply(events, cx);
    }

    /// Drops the shape being drawn, or the selection.
    pub fn cancel(&mut self, cx: &mut Context<Self>) {
        let events = self.state.cancel();
        self.apply(events, cx);
    }

    /// A key the host routed here, by gpui's key name: `"escape"` cancels,
    /// `"enter"` finishes, `"delete"` trashes, `"backspace"` takes back the
    /// last vertex while drawing and trashes otherwise. Returns
    /// whether the editor used it.
    pub fn key(&mut self, key: &str, cx: &mut Context<Self>) -> bool {
        if !self.options.keybindings {
            return false;
        }
        if self.custom_index().is_some() {
            let before = self.state.mode();
            let mut used = false;
            let events = self.run_custom(|m, api| used = m.on_key(api, key)).unwrap_or_default();
            self.apply(events, cx);
            if used || self.state.mode() != before {
                return true;
            }
            // What the mode leaves: Escape back to simple select, Delete and
            // Backspace to its `on_trash` (GL Draw routes them there).
            match key {
                "escape" => self.set_mode(DrawMode::SimpleSelect, cx),
                "delete" | "backspace" => self.trash(cx),
                _ => return false,
            }
            return true;
        }
        match key {
            "escape" => self.cancel(cx),
            "enter" => self.finish(cx),
            // Backspace while drawing takes back one vertex; otherwise,
            // and Delete always, it is GL Draw's trash.
            "backspace" if self.state.mode().is_drawing() => {
                let events = self.state.remove_last_vertex();
                self.apply(events, cx);
            }
            "delete" | "backspace" => self.trash(cx),
            _ => return false,
        }
        true
    }

    /// Takes the editor off the map for good: its sources removed, the
    /// map's pointer events, double-click zoom and cursor back to what the
    /// host had. Later calls change the editor's state but draw nothing.
    pub fn detach(&mut self, cx: &mut Context<Self>) {
        if self.detached {
            return;
        }
        // A custom mode is stopped as GL Draw stops it on remove, and the
        // state leaves it, so no later call sets it up again.
        let mut events = self.state.set_mode(DrawMode::SimpleSelect);
        events.extend(self.stop_active());
        cx.notify(); // the control bar observes, and the mode just changed
        for event in events {
            cx.emit(event);
        }
        self.detached = true;
        self._subscriptions.clear();
        self.restore_map(cx);
    }

    fn restore_map(&mut self, cx: &mut App) {
        let (pointer_events, double_click_zoom, box_select) =
            (self.host_pointer_events, self.host_double_click_zoom, self.host_box_select);
        self.map.update(cx, |map, cx| {
            for name in SOURCES {
                map.remove_source(name, cx);
                map.set_source_immediate(name, false);
                map.set_source_draggable(name, false);
            }
            map.set_pointer_events(pointer_events);
            map.set_double_click_zoom(double_click_zoom);
            map.set_box_select(box_select);
            map.set_map_cursor(None, cx);
        });
    }

    fn on_pointer(&mut self, event: &MapPointerEvent, cx: &mut Context<Self>) {
        if self.custom_index().is_some() {
            let mut redraw = false;
            let events = match event {
                MapPointerEvent::Click { lon_lat, feature, shift, .. } => {
                    let target = target_of(feature.as_ref());
                    self.run_custom(|m, api| m.on_click(api, to_lon_lat(*lon_lat), target.as_ref(), *shift))
                }
                MapPointerEvent::DoubleClick { lon_lat, .. } => self.run_custom(|m, api| m.on_double_click(api, to_lon_lat(*lon_lat))),
                MapPointerEvent::Move { lon_lat, .. } => self.run_custom(|m, api| redraw = m.on_pointer_move(api, to_lon_lat(*lon_lat))),
                _ => None,
            }
            .unwrap_or_default();
            // A click may change what the mode displays or its cursor with
            // no event at all; a move says so itself. The redraw pushes
            // only what changed.
            let clicked = matches!(event, MapPointerEvent::Click { .. } | MapPointerEvent::DoubleClick { .. });
            if events.is_empty() {
                if redraw || clicked {
                    self.redraw(cx);
                }
                return;
            }
            self.apply(events, cx);
            return;
        }
        let events = match event {
            MapPointerEvent::Click { lon_lat, feature, shift, .. } => {
                self.state.click(to_lon_lat(*lon_lat), target_of(feature.as_ref()), *shift)
            }
            MapPointerEvent::DoubleClick { lon_lat, .. } => self.state.double_click(to_lon_lat(*lon_lat)),
            MapPointerEvent::Move { lon_lat, .. } => {
                if self.state.pointer_move(to_lon_lat(*lon_lat)) {
                    self.redraw(cx);
                }
                return;
            }
            MapPointerEvent::Box { .. } if !self.options.box_select => return,
            MapPointerEvent::Box { corners, done, .. } => {
                let quad = corners.map(|c| c.map(to_lon_lat));
                self.state.box_select(quad, *done)
            }
        };
        self.apply(events, cx);
    }

    fn on_drag(&mut self, event: &FeatureDragEvent, cx: &mut Context<Self>) {
        let events = match event {
            FeatureDragEvent::DragStart { feature, lon_lat } => {
                let Some(target) = target_of(Some(feature)) else { return };
                self.state.drag_start(&target, to_lon_lat(*lon_lat))
            }
            FeatureDragEvent::Drag { lon_lat, .. } => {
                if !self.state.dragging() {
                    return;
                }
                self.state.drag_to(to_lon_lat(*lon_lat))
            }
            FeatureDragEvent::DragEnd { lon_lat, .. } => {
                if !self.state.dragging() {
                    return;
                }
                self.state.drag_end(to_lon_lat(*lon_lat))
            }
        };
        self.apply(events, cx);
    }

    /// For the data API: redraws, and announces `events`, except, with
    /// `suppress_api_events`, the `Create`, `Update` and `Delete` of only
    /// the features the call named. Mode and selection changes always go
    /// out, and so does the `Update` of a user's drag the call ended (it
    /// carries features the call did not name).
    fn apply_api(&mut self, events: Vec<DrawEvent>, named: &[String], cx: &mut Context<Self>) {
        let only_named = |features: &[DrawFeature]| features.iter().all(|f| named.contains(&f.id));
        let events = if self.options.suppress_api_events {
            events
                .into_iter()
                .filter(|e| match e {
                    DrawEvent::Create(f) => !named.contains(&f.id),
                    DrawEvent::Update { features, .. } | DrawEvent::Delete(features) => !only_named(features),
                    _ => true,
                })
                .collect()
        } else {
            events
        };
        self.apply(events, cx);
    }

    /// Redraws, then announces `events`.
    fn apply(&mut self, mut events: Vec<DrawEvent>, cx: &mut Context<Self>) {
        if !self.detached {
            events.extend(self.reconcile_custom());
        }
        self.redraw(cx);
        // Observers (the control bar) refresh on every change, including
        // the ones that announce nothing (`set_features`).
        cx.notify();
        for event in events {
            cx.emit(event);
        }
    }

    /// Pushes the sources that changed and the map settings the mode wants.
    fn redraw(&mut self, cx: &mut Context<Self>) {
        if self.detached {
            return;
        }
        let mut display = self.custom_index().map(|i| self.custom_modes[i].display(&self.state)).unwrap_or_default();
        // A repeated id or an invalid geometry would have the overlay store
        // refuse the whole draft source: drop those.
        let mut seen = std::collections::HashSet::new();
        display.retain(|d| d.geometry.is_valid() && seen.insert(d.id.clone()));
        let custom_cursor = self.custom_index().and_then(|i| self.custom_modes[i].cursor());
        let rendered = render(&self.state, &display, &self.options.style);
        let mut changed: Vec<(&'static str, String)> = Vec::new();
        for ((name, json), pushed) in SOURCES.into_iter().zip(rendered).zip(self.pushed.iter_mut()) {
            if pushed.as_deref() != Some(json.as_str()) {
                *pushed = Some(json.clone());
                changed.push((name, json));
            }
        }
        let mode = self.state.mode();
        let host_box_select = self.host_box_select;
        let box_select = self.options.box_select;
        // A double-click finishes a line or polygon, and is a custom mode's
        // own: it does not zoom then.
        let double_click_zoom =
            self.host_double_click_zoom && !matches!(mode, DrawMode::DrawLineString | DrawMode::DrawPolygon | DrawMode::Custom(_));
        self.map.update(cx, |map, cx| {
            for (name, json) in changed {
                if let Err(error) = map.set_source(name, &json, cx) {
                    eprintln!("gpui-maps draw: {name} was refused: {error}");
                }
            }
            map.set_double_click_zoom(double_click_zoom);
            // Shift+drag is a box only in simple select (GL Draw); in the
            // other modes it tilts or rotates as the host had it.
            map.set_box_select((box_select && mode == DrawMode::SimpleSelect) || host_box_select);
            let cursor = match mode {
                DrawMode::Custom(_) => custom_cursor,
                m => m.is_drawing().then_some(gpui::CursorStyle::Crosshair),
            };
            map.set_map_cursor(cursor, cx);
        });
    }
}

/// The features of a GeoJSON FeatureCollection, Feature or bare geometry,
/// each with whether its id was given (an id-less one gets `loaded-<n>`,
/// its index in the document). A geometry this editor cannot hold, or an
/// invalid one (a line of one position), is skipped; a
/// document that is none of these is an error, never an empty result (a
/// `set` would read that as "delete everything").
fn parse_features(geojson: &str) -> Result<Vec<(DrawFeature, bool)>, String> {
    const GEOMETRIES: [&str; 6] = ["Point", "LineString", "Polygon", "MultiPoint", "MultiLineString", "MultiPolygon"];
    let value: Value = serde_json::from_str(geojson).map_err(|e| e.to_string())?;
    let kind = value.get("type").and_then(Value::as_str);
    let single;
    let items: &[Value] = match kind {
        Some("FeatureCollection") | None if value.get("features").is_some() => {
            value.get("features").and_then(Value::as_array).map(Vec::as_slice).ok_or("`features` is not an array")?
        }
        Some("FeatureCollection") => return Err("a FeatureCollection without features".into()),
        Some("Feature") => std::slice::from_ref(&value),
        Some(k) if GEOMETRIES.contains(&k) => {
            single = json!({"type": "Feature", "geometry": value, "properties": {}});
            std::slice::from_ref(&single)
        }
        Some(k) => return Err(format!("cannot edit a GeoJSON {k}")),
        None => return Err("not GeoJSON".into()),
    };
    let mut features = Vec::new();
    for (n, item) in items.iter().enumerate() {
        let Some(geometry) = item.get("geometry").and_then(DrawGeometry::from_geojson).filter(DrawGeometry::is_valid) else {
            continue;
        };
        let (id, given) = match item.get("id") {
            Some(Value::String(s)) => (s.clone(), true),
            Some(Value::Number(v)) => (v.to_string(), true),
            // Its place in the document; `add` and `set` give a fresh id.
            _ => (format!("loaded-{n}"), false),
        };
        let properties = item.get("properties").and_then(Value::as_object).cloned().unwrap_or_default();
        features.push((DrawFeature { id, geometry, properties }, given));
    }
    Ok(features)
}

/// A FeatureCollection with no features at all: `set` with it is a real
/// "delete everything".
fn is_empty_collection(geojson: &str) -> bool {
    serde_json::from_str::<Value>(geojson)
        .ok()
        .and_then(|v| v.get("features").and_then(Value::as_array).map(Vec::is_empty))
        .unwrap_or(false)
}

fn to_lon_lat((lon, lat): (f64, f64)) -> LonLat {
    [lon, lat]
}

/// What a map hit is to the editor: one of its features or handles, or
/// nothing (the shape being drawn, and the host's own features, count as
/// empty ground).
fn target_of(feature: Option<&FeatureRef>) -> Option<DrawTarget> {
    let feature = feature?;
    let id = match feature.id.as_ref()? {
        FeatureId::String(s) => s.clone(),
        FeatureId::Number(n) => n.to_string(),
    };
    match &*feature.source {
        FEATURES_SOURCE | SELECTED_SOURCE => {
            // `<part>:<id>`: which part of the shape (fill, outline, line,
            // point) this overlay feature draws.
            let (_, id) = id.split_once(':')?;
            Some(DrawTarget::Feature(id.to_string()))
        }
        HANDLES_SOURCE => DrawTarget::from_handle_id(&id),
        DRAFT_SOURCE => id.strip_prefix("x:").map(|own| DrawTarget::Custom(own.to_string())),
        _ => None,
    }
}

/// The four sources' GeoJSON for `state`, in [`SOURCES`] order.
fn render(state: &DrawState, display: &[DisplayFeature], style: &DrawStyle) -> [String; 4] {
    let mut features = Vec::new();
    let mut chosen = Vec::new();
    for feature in state.features() {
        if state.continuing() == Some(feature.id.as_str()) {
            continue; // drawn as the draft while it grows
        }
        let active = state.is_selected(&feature.id);
        let out = if active { &mut chosen } else { &mut features };
        let p = if active {
            ShapePaint { style, color: &style.active_color, dashed: false, user: None }
        } else {
            ShapePaint { style, color: &style.inactive_color, dashed: false, user: style.user_properties.then_some(&feature.properties) }
        };
        shape(out, &feature.id, &feature.geometry, &p);
    }

    let mut draft = Vec::new();
    let mut handles = Vec::new();
    match state.mode() {
        mode if mode.is_drawing() => {
            // The shape so far, with its next edge to the cursor, dashed.
            let mut ring: Vec<LonLat> = state.draft().to_vec();
            ring.extend(state.cursor());
            match mode {
                DrawMode::DrawPolygon if ring.len() >= 3 => {
                    shape(&mut draft, DRAFT_ID, &DrawGeometry::polygon(ring), &ShapePaint { style, color: &style.active_color, dashed: true, user: None })
                }
                DrawMode::DrawPolygon | DrawMode::DrawLineString if ring.len() >= 2 => {
                    shape(&mut draft, DRAFT_ID, &DrawGeometry::LineString(ring), &ShapePaint { style, color: &style.active_color, dashed: true, user: None })
                }
                _ => {}
            }
            // The vertex a click finishes on is emphasised: the first one
            // of a new shape, the growing end of a continued line.
            let emphasised = if state.continuing().is_some() { state.draft().len().saturating_sub(1) } else { 0 };
            for (index, at) in state.draft().iter().enumerate() {
                vertex(&mut handles, style, DRAFT_ID, CoordPath::at(index), *at, index == emphasised);
            }
        }
        DrawMode::DirectSelect => {
            // Every line's and ring's vertices, midpoints on their edges (a
            // MultiPoint: its points, no edges); selected vertices larger.
            if let Some(feature) = state.direct_feature() {
                for run in feature.geometry.sequences() {
                    let v = run.positions;
                    let base = CoordPath::new(run.part, run.ring, 0);
                    if !run.point {
                        let edges = if run.closed { v.len() } else { v.len().saturating_sub(1) };
                        for index in 0..edges {
                            let (a, b) = (v[index], v[(index + 1) % v.len()]);
                            let target = DrawTarget::Midpoint { feature: feature.id.clone(), path: CoordPath { index, ..base } };
                            handles.push(point(&target.handle_id(), super::midpoint(a, b), style.midpoint_radius, &style.active_color));
                        }
                    }
                    for (index, at) in v.iter().enumerate() {
                        let path = CoordPath { index, ..base };
                        vertex(&mut handles, style, &feature.id, path, *at, state.selected_points().contains(&path));
                    }
                }
            }
        }
        _ => {
            // Simple select: the selected lines' and polygons' vertices, as
            // GL Draw shows them; a press on one edits that vertex. Points
            // and MultiPoints show none, so a press reaches their body.
            for id in state.selected_ids() {
                let Some(feature) = state.feature(id) else { continue };
                if matches!(feature.geometry, DrawGeometry::Point(_) | DrawGeometry::MultiPoint(_)) {
                    continue;
                }
                for run in feature.geometry.sequences() {
                    for (index, at) in run.positions.iter().enumerate() {
                        vertex(&mut handles, style, &feature.id, CoordPath::new(run.part, run.ring, index), *at, false);
                    }
                }
            }
        }
    }
    // A custom mode's own drawing, in the draft source; a click on one is
    // `DrawTarget::Custom`.
    for d in display {
        draft.push(feature(&format!("x:{}", d.id), d.geometry.to_geojson(), d.paint.clone()));
    }
    if let Some(quad) = state.selection_box() {
        // The Shift+drag box, dashed, in the draft source (its hits are
        // ground).
        let ring: Vec<LonLat> = quad.to_vec();
        shape(&mut draft, "\u{2}box", &DrawGeometry::polygon(ring), &ShapePaint { style, color: &style.box_color, dashed: true, user: None });
    }
    [collection(features), collection(draft), collection(chosen), collection(handles)]
}

fn collection(features: Vec<Value>) -> String {
    json!({"type": "FeatureCollection", "features": features}).to_string()
}

/// A shape as overlay features, each with its own id `<part>:<id>`: a
/// polygon's fill (`f`) and one outline per ring (`o<part>.<ring>`), a line
/// (`l`), a point (`p`, `p<n>` for a MultiPoint's). The part code never has
/// a colon, so [`target_of`] reads the id back after the first one.
fn shape(out: &mut Vec<Value>, id: &str, geometry: &DrawGeometry, p: &ShapePaint) {
    let style = p.style;
    let mut line = json!({
        "line-color": p.get("line-color", json!(p.color)),
        "line-width": p.get("line-width", json!(style.line_width)),
    });
    if p.dashed {
        line["line-dasharray"] = json!([2.0, 2.0]);
    }
    let dot = |id: String, at: LonLat| {
        feature(
            &id,
            json!({"type": "Point", "coordinates": at}),
            json!({
                "circle-radius": p.get("circle-radius", json!(style.point_radius)),
                "circle-color": p.get("circle-color", json!(p.color)),
            }),
        )
    };
    match geometry {
        DrawGeometry::Point(at) => out.push(dot(format!("p:{id}"), *at)),
        DrawGeometry::MultiPoint(v) => {
            for (n, at) in v.iter().enumerate() {
                out.push(dot(format!("p{n}:{id}"), *at));
            }
        }
        DrawGeometry::LineString(_) | DrawGeometry::MultiLineString(_) => {
            out.push(feature(&format!("l:{id}"), geometry.to_geojson(), line))
        }
        DrawGeometry::Polygon(_) | DrawGeometry::MultiPolygon(_) => {
            let fill = json!({
                "fill-color": p.get("fill-color", json!(p.color)),
                "fill-opacity": p.get("fill-opacity", json!(style.fill_opacity)),
            });
            out.push(feature(&format!("f:{id}"), geometry.to_geojson(), fill));
            for run in geometry.sequences() {
                let mut ring = run.positions.to_vec();
                ring.extend(run.positions.first());
                let code = format!("o{}.{}", run.part, run.ring);
                out.push(feature(&format!("{code}:{id}"), json!({"type": "LineString", "coordinates": ring}), line.clone()));
            }
        }
    }
}

/// A vertex handle: a halo (`h:`) under a dot (`v:`), both read back as
/// the same vertex.
fn vertex(out: &mut Vec<Value>, style: &DrawStyle, feature_id: &str, path: CoordPath, at: LonLat, emphasised: bool) {
    let radius = if emphasised { style.vertex_radius_emphasised } else { style.vertex_radius };
    out.push(point(&format!("h:{path}:{feature_id}"), at, radius + 2.0, &style.halo_color));
    let dot = DrawTarget::Vertex { feature: feature_id.to_string(), path };
    out.push(point(&dot.handle_id(), at, radius, &style.active_color));
}

fn point(id: &str, at: LonLat, radius: f64, color: &str) -> Value {
    feature(id, json!({"type": "Point", "coordinates": at}), json!({"circle-radius": radius, "circle-color": color}))
}

fn feature(id: &str, geometry: Value, properties: Value) -> Value {
    json!({"type": "Feature", "id": id, "geometry": geometry, "properties": properties})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_features() -> DrawState {
        let mut state = DrawState::new();
        state.set_features(vec![
            DrawFeature { id: "a".into(), geometry: DrawGeometry::polygon(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), properties: Default::default() },
            DrawFeature { id: "b".into(), geometry: DrawGeometry::LineString(vec![[2.0, 0.0], [3.0, 0.0]]), properties: Default::default() },
        ]);
        state
    }

    #[test]
    fn a_selected_polygon_draws_its_handles_and_the_rest_draws_inactive() {
        let mut state = two_features();
        state.select(vec!["a".into()]);
        let [features, draft, selected, handles] = render(&state, &[], &DrawStyle::default());
        let count = |s: &str| serde_json::from_str::<Value>(s).unwrap()["features"].as_array().unwrap().len();
        assert_eq!(count(&features), 1, "the line, unselected");
        assert_eq!(count(&draft), 0);
        assert_eq!(count(&selected), 2, "the polygon's fill and outline");
        assert_eq!(count(&handles), 3 * 2, "simple select: three haloed vertices, no midpoints");
        state.direct_select("a", Vec::new());
        let [_, _, _, handles] = render(&state, &[], &DrawStyle::default());
        assert_eq!(count(&handles), 3 + 3 * 2, "direct select: three midpoints and three haloed vertices");
        let style = DrawStyle::default();
        assert!(selected.contains(&style.active_color) && features.contains(&style.inactive_color));
    }

    /// The review's blocker: a source refuses a repeated id, so every
    /// source the editor renders must go through a real store, in select
    /// with a polygon selected and while a polygon is being drawn.
    #[test]
    fn every_rendered_source_is_accepted_by_the_overlay_store() {
        let mut state = two_features();
        state.direct_select("a", vec![CoordPath::at(1)]);
        let mut drawing = two_features();
        drawing.set_mode(DrawMode::DrawPolygon);
        for at in [[5.0, 5.0], [6.0, 5.0], [6.0, 6.0]] {
            drawing.click(at, None, false);
        }
        drawing.pointer_move([5.5, 6.5]);
        let mut multi = two_features();
        let _ = multi.add(DrawFeature {
            id: "mp".into(),
            geometry: DrawGeometry::MultiPolygon(vec![
                vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]],
                vec![vec![[5.0, 5.0], [9.0, 5.0], [9.0, 9.0], [5.0, 9.0]], vec![[6.0, 6.0], [7.0, 6.0], [7.0, 7.0]]],
            ]),
            properties: Default::default(),
        });
        let _ = multi.add(DrawFeature { id: "pts".into(), geometry: DrawGeometry::MultiPoint(vec![[3.0, 3.0], [4.0, 4.0]]), properties: Default::default() });
        multi.direct_select("mp", vec![CoordPath::new(1, 1, 0)]);
        let mut points = multi.clone();
        points.direct_select("pts", Vec::new());
        let mut boxed = two_features();
        boxed.select(vec!["a".into(), "b".into()]);
        boxed.box_select(Some([[-1.0, -1.0], [9.0, -1.0], [9.0, 9.0], [-1.0, 9.0]]), false);
        for state in [&state, &drawing, &multi, &points, &boxed] {
            let mut store = crate::overlay::OverlayStore::new();
            for (name, json) in SOURCES.into_iter().zip(render(state, &[], &DrawStyle::default())) {
                store.set_source(name, &json, 12).unwrap_or_else(|e| panic!("{name} refused: {e:?}\n{json}"));
            }
        }
    }

    #[test]
    fn a_selected_multi_polygon_draws_every_ring_with_handles() {
        let mut state = DrawState::new();
        state.set_features(vec![DrawFeature {
            id: "mp".into(),
            geometry: DrawGeometry::MultiPolygon(vec![
                vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]],
                vec![vec![[5.0, 5.0], [9.0, 5.0], [9.0, 9.0], [5.0, 9.0]], vec![[6.0, 6.0], [7.0, 6.0], [7.0, 7.0]]],
            ]),
            properties: Default::default(),
        }]);
        state.direct_select("mp", Vec::new());
        let [_, _, selected, handles] = render(&state, &[], &DrawStyle::default());
        let count = |s: &str| serde_json::from_str::<Value>(s).unwrap()["features"].as_array().unwrap().len();
        assert_eq!(count(&selected), 1 + 3, "one fill, an outline per ring");
        assert_eq!(count(&handles), 10 * 2 + 10, "ten haloed vertices and ten midpoints over three rings");
        assert!(handles.contains("v:1.1.2:mp") && handles.contains("m:1.0.3:mp"), "{handles}");
    }

    #[test]
    fn hits_map_back_to_targets() {
        let hit = |source: &str, id: &str| FeatureRef { source: source.into(), index: 0, id: Some(FeatureId::String(id.into())) };
        assert_eq!(target_of(Some(&hit(SELECTED_SOURCE, "f:a"))), Some(DrawTarget::Feature("a".into())));
        assert_eq!(target_of(Some(&hit(FEATURES_SOURCE, "o:zone:1"))), Some(DrawTarget::Feature("zone:1".into())));
        assert_eq!(target_of(Some(&hit(HANDLES_SOURCE, "v:0.0.2:a"))), Some(DrawTarget::Vertex { feature: "a".into(), path: CoordPath::at(2) }));
        assert_eq!(target_of(Some(&hit(HANDLES_SOURCE, "h:1.2.0:a"))), Some(DrawTarget::Vertex { feature: "a".into(), path: CoordPath::new(1, 2, 0) }));
        assert_eq!(target_of(Some(&hit(SELECTED_SOURCE, "o1.2:zone:1"))), Some(DrawTarget::Feature("zone:1".into())), "a hole's outline");
        assert_eq!(target_of(Some(&hit(DRAFT_SOURCE, "f:x"))), None, "the shape being drawn is ground");
        assert_eq!(target_of(Some(&hit(DRAFT_SOURCE, "x:guide"))), Some(DrawTarget::Custom("guide".into())), "a custom mode's own feature");
        assert_eq!(target_of(Some(&hit("host-layer", "f:a"))), None, "the host's features are ground");
    }

    #[test]
    fn geojson_parses_as_a_collection_a_feature_or_a_bare_geometry() {
        let fc = r#"{"type":"FeatureCollection","features":[{"type":"Feature","id":7,"geometry":{"type":"Point","coordinates":[1,2]},"properties":{"k":1}},{"type":"Feature","geometry":{"type":"GeometryCollection","geometries":[]}}]}"#;
        let got = parse_features(fc).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!((got[0].0.id.as_str(), got[0].1), ("7", true));
        let one = parse_features(r#"{"type":"Feature","geometry":{"type":"LineString","coordinates":[[0,0],[1,1]]},"properties":null}"#).unwrap();
        assert_eq!((one[0].0.id.as_str(), one[0].1), ("loaded-0", false), "no id given");
        let bare = parse_features(r#"{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]]]}"#).unwrap();
        assert!(matches!(bare[0].0.geometry, DrawGeometry::Polygon(_)));
        assert!(parse_features(r#"{"features":[]}"#).unwrap().is_empty(), "a collection without its type still reads");
        assert!(parse_features("[1,2]").is_err());
        assert!(parse_features(r#"{"type":"GeometryCollection","geometries":[]}"#).is_err(), "never an empty set");
        assert!(parse_features(r#"{"type":"Polgon","coordinates":[]}"#).is_err());
        let invalid = r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"LineString","coordinates":[[0,0]]}}]}"#;
        assert!(parse_features(invalid).unwrap().is_empty(), "an invalid geometry is skipped, so `set` refuses it");
    }

    #[test]
    fn a_custom_modes_display_features_render_into_the_draft_source() {
        let mut state = two_features();
        state.set_mode(DrawMode::Custom(0));
        let display = vec![
            DisplayFeature { id: "guide".into(), geometry: DrawGeometry::LineString(vec![[0.0, 0.0], [5.0, 5.0]]), paint: json!({"line-color": "#f00"}) },
            DisplayFeature { id: "dot".into(), geometry: DrawGeometry::Point([1.0, 1.0]), paint: json!({"circle-radius": 4}) },
        ];
        let rendered = render(&state, &display, &DrawStyle::default());
        assert!(rendered[1].contains("x:guide") && rendered[1].contains("x:dot"), "{}", rendered[1]);
        assert!(!rendered[3].contains("v:"), "no handles in a custom mode");
        let mut store = crate::overlay::OverlayStore::new();
        for (name, json) in SOURCES.into_iter().zip(rendered) {
            store.set_source(name, &json, 12).unwrap_or_else(|e| panic!("{name} refused: {e:?}"));
        }
    }

    #[test]
    fn user_properties_paint_unselected_features_and_the_style_sets_sizes() {
        let mut state = DrawState::new();
        let mut props = serde_json::Map::new();
        props.insert("fill-color".into(), json!("#00ff00"));
        state.set_features(vec![DrawFeature { id: "zone".into(), geometry: DrawGeometry::polygon(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), properties: props }]);
        let [features, ..] = render(&state, &[], &DrawStyle::default());
        assert!(!features.contains("#00ff00"), "off by default");
        let style = DrawStyle { user_properties: true, line_width: 4.0, ..DrawStyle::default() };
        let [features, ..] = render(&state, &[], &style);
        assert!(features.contains("#00ff00") && features.contains("4.0"), "{features}");
        state.select(vec!["zone".into()]);
        let [_, _, selected, _] = render(&state, &[], &style);
        assert!(!selected.contains("#00ff00"), "a selected feature shows the active style");
    }

    #[test]
    fn bad_user_and_style_values_never_reach_the_overlay_store() {
        let mut state = DrawState::new();
        let mut bad = serde_json::Map::new();
        bad.insert("fill-color".into(), json!("red"));
        bad.insert("line-color".into(), Value::Null);
        bad.insert("line-width".into(), json!("3"));
        bad.insert("fill-opacity".into(), json!(1.5));
        let mut good = serde_json::Map::new();
        good.insert("fill-color".into(), json!("#00ff00"));
        state.set_features(vec![
            DrawFeature { id: "bad".into(), geometry: DrawGeometry::polygon(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), properties: bad },
            DrawFeature { id: "good".into(), geometry: DrawGeometry::polygon(vec![[5.0, 0.0], [6.0, 0.0], [6.0, 1.0]]), properties: good },
        ]);
        let style = DrawStyle { user_properties: true, inactive_color: "red".into(), point_radius: f64::NAN, fill_opacity: 3.0, ..DrawStyle::default() }.sanitized();
        assert_eq!(style.inactive_color, DrawStyle::default().inactive_color);
        let rendered = render(&state, &[], &style);
        assert!(rendered[0].contains("#00ff00"), "a good user colour still paints");
        let mut store = crate::overlay::OverlayStore::new();
        for (name, json) in SOURCES.into_iter().zip(rendered) {
            store.set_source(name, &json, 12).unwrap_or_else(|e| panic!("{name} refused: {e:?}\n{json}"));
        }
    }
}

