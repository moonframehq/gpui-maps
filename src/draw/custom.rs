//! Custom modes: a host's own editing behaviour, as Mapbox GL Draw's
//! `modes` option takes objects with `onSetup`, `onClick`, `onKeyUp`,
//! `toDisplayFeatures` and the rest.
//!
//! A mode implements [`CustomMode`] and is registered with
//! `MapDraw::add_mode`, which returns its [`DrawMode::Custom`]. While it
//! is the mode, the built-in rules step aside: every click, double-click,
//! pointer move and key goes to the mode's hooks, which act on the editor
//! through a [`ModeApi`] (read the features, add or replace, delete, switch
//! mode, announce events). What it wants drawn besides the features (a
//! guide line, a measured circle) it returns from [`CustomMode::display`];
//! a click on one of those comes back as [`DrawTarget::Custom`].
//!
//! Features in a custom mode are drawn but not selected, so no feature or
//! handle is dragged: a press pans the map.

use serde_json::Value;

use super::{DrawEvent, DrawFeature, DrawGeometry, DrawMode, DrawState, DrawTarget, LonLat};

/// What a custom mode draws besides the features: an overlay feature in
/// the editor's draft source, painted by `paint` (overlay paint
/// properties, e.g. `{"line-color": "#f00", "line-width": 2}`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DisplayFeature {
    /// Unique among this mode's display features.
    pub id: String,
    pub geometry: DrawGeometry,
    pub paint: Value,
}

impl DisplayFeature {
    pub fn new(id: impl Into<String>, geometry: DrawGeometry, paint: Value) -> Self {
        Self { id: id.into(), geometry, paint }
    }
}

/// The editor as a custom mode's hooks see it. Changes go through it so
/// that every one announces its event; a mode switch asked for here takes
/// effect after the hook returns.
pub struct ModeApi<'a> {
    state: &'a mut DrawState,
    events: Vec<DrawEvent>,
    next_mode: Option<DrawMode>,
}

impl<'a> ModeApi<'a> {
    pub(crate) fn new(state: &'a mut DrawState) -> Self {
        Self { state, events: Vec::new(), next_mode: None }
    }

    /// The features, the mode, and the rest of the editor's state.
    pub fn state(&self) -> &DrawState {
        self.state
    }

    /// Adds or replaces a feature (`Create` or `Update`). `false` for an
    /// invalid geometry.
    pub fn add(&mut self, feature: DrawFeature) -> bool {
        match self.state.add(feature) {
            Some(events) => {
                self.events.extend(events);
                true
            }
            None => false,
        }
    }

    /// Deletes features `ids` (`Delete`).
    pub fn delete(&mut self, ids: &[String]) {
        let events = self.state.delete(ids);
        self.events.extend(events);
    }

    /// An id no feature has.
    pub fn fresh_id(&mut self) -> String {
        self.state.fresh_id()
    }

    /// Switches to `mode` once the hook returns (GL Draw's
    /// `this.changeMode`). The last call wins.
    pub fn set_mode(&mut self, mode: DrawMode) {
        self.next_mode = Some(mode);
    }

    /// Announces `event` to the host, after the hook returns.
    pub fn emit(&mut self, event: DrawEvent) {
        self.events.push(event);
    }

    pub(crate) fn finish(self) -> (Vec<DrawEvent>, Option<DrawMode>) {
        (self.events, self.next_mode)
    }
}

/// A host's own mode. Every hook has a default that does nothing, so a
/// mode implements only what it needs.
pub trait CustomMode {
    /// A name for logs and debugging.
    fn name(&self) -> &str;

    /// The mode was entered (GL Draw's `onSetup`).
    fn on_setup(&mut self, _api: &mut ModeApi) {}

    /// The mode was left (`onStop`). It runs after the switch: `api` sees
    /// the new mode, and a `set_mode` here is ignored.
    fn on_stop(&mut self, _api: &mut ModeApi) {}

    /// A click at `at` on `target` (a feature, a handle, one of this mode's
    /// display features, or nothing); `shift` held (`onClick`).
    fn on_click(&mut self, _api: &mut ModeApi, _at: LonLat, _target: Option<&DrawTarget>, _shift: bool) {}

    /// The second press of a double-click (`onDoubleClick`).
    fn on_double_click(&mut self, _api: &mut ModeApi, _at: LonLat) {}

    /// The pointer moved with no button held (`onMouseMove`). Return
    /// whether [`Self::display`] changed, so the editor redraws.
    fn on_pointer_move(&mut self, _api: &mut ModeApi, _at: LonLat) -> bool {
        false
    }

    /// A key the host routed to `MapDraw::key` (`onKeyUp`). Return whether
    /// the mode used it; an unused Escape goes back to simple select.
    fn on_key(&mut self, _api: &mut ModeApi, _key: &str) -> bool {
        false
    }

    /// `MapDraw::trash` (`onTrash`).
    fn on_trash(&mut self, _api: &mut ModeApi) {}

    /// What to draw besides the features (`toDisplayFeatures`).
    fn display(&self, _state: &DrawState) -> Vec<DisplayFeature> {
        Vec::new()
    }

    /// The cursor over the map while this mode is on. Default a crosshair.
    fn cursor(&self) -> Option<gpui::CursorStyle> {
        Some(gpui::CursorStyle::Crosshair)
    }
}

/// Runs `hook` on `mode` against `state`, then applies the mode switch it
/// asked for. Returns every event, in order, with the `Actionable` the
/// change owes. `on_stop` and `on_setup` around a switch are the
/// controller's (`MapDraw` reconciles them after every change).
pub(crate) fn run(
    state: &mut DrawState,
    mode: &mut dyn CustomMode,
    registered: usize,
    hook: impl FnOnce(&mut dyn CustomMode, &mut ModeApi),
) -> Vec<DrawEvent> {
    let mut api = ModeApi::new(state);
    hook(mode, &mut api);
    let (mut events, next) = api.finish();
    // A custom mode that is not registered is refused, as the host's
    // `set_mode` refuses it.
    let known = |m: &DrawMode| !matches!(m, DrawMode::Custom(k) if usize::from(*k) >= registered);
    if let Some(next) = next.filter(|n| *n != state.mode()).filter(known) {
        events.extend(state.set_mode(next));
    }
    events.extend(state.announce_actions());
    events
}

/// `on_stop` of the custom mode that was set up (`active`). It runs after
/// the state left the mode (its `ModeApi` sees the new mode); a mode
/// switch it asks for is ignored, so it never overrides the mode that
/// replaced it.
pub(crate) fn stop_active(state: &mut DrawState, modes: &mut [Box<dyn CustomMode>], active: &mut Option<usize>) -> Vec<DrawEvent> {
    let Some(i) = active.take() else { return Vec::new() };
    let Some(mode) = modes.get_mut(i) else { return Vec::new() };
    let mut api = ModeApi::new(state);
    mode.on_stop(&mut api);
    api.finish().0
}

/// Brings the custom modes' lifecycle in line with the state's mode,
/// whatever path changed it (a host call, a hook, Escape, a refused switch
/// that changed nothing): the mode that was set up (`active`) and is no
/// longer the mode gets `on_stop`, the one that now is gets `on_setup`,
/// until neither moves the mode again. An unregistered custom mode falls
/// back to simple select.
pub(crate) fn reconcile(state: &mut DrawState, modes: &mut [Box<dyn CustomMode>], active: &mut Option<usize>) -> Vec<DrawEvent> {
    let mut events = Vec::new();
    let registered = modes.len();
    // Bounded: modes that keep redirecting each other stop here.
    for round in 0..16 {
        if round == 15 {
            eprintln!("gpui-maps draw: custom modes kept redirecting in on_setup; back to simple select");
            events.extend(stop_active(state, modes, active));
            events.extend(state.set_mode(DrawMode::SimpleSelect));
            break;
        }
        let want = match state.mode() {
            DrawMode::Custom(n) if usize::from(n) >= modes.len() => {
                events.extend(state.set_mode(DrawMode::SimpleSelect));
                continue;
            }
            DrawMode::Custom(n) => Some(usize::from(n)),
            _ => None,
        };
        if want == *active {
            break;
        }
        if active.is_some() {
            events.extend(stop_active(state, modes, active));
            continue;
        }
        if let Some(n) = want {
            *active = Some(n);
            events.extend(run(state, modes[n].as_mut(), registered, |m, api| m.on_setup(api)));
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Map;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Records `setup:<name>` and `stop:<name>`; on setup it can redirect.
    struct Probe {
        name: &'static str,
        log: Rc<RefCell<Vec<String>>>,
        redirect: Option<DrawMode>,
    }

    impl CustomMode for Probe {
        fn name(&self) -> &str {
            self.name
        }
        fn on_setup(&mut self, api: &mut ModeApi) {
            self.log.borrow_mut().push(format!("setup:{}", self.name));
            if let Some(m) = self.redirect {
                api.set_mode(m);
            }
        }
        fn on_stop(&mut self, _api: &mut ModeApi) {
            self.log.borrow_mut().push(format!("stop:{}", self.name));
        }
    }

    fn probes(redirect_b: Option<DrawMode>) -> (Vec<Box<dyn CustomMode>>, Rc<RefCell<Vec<String>>>) {
        let log = Rc::new(RefCell::new(Vec::new()));
        let modes: Vec<Box<dyn CustomMode>> = vec![
            Box::new(Probe { name: "a", log: log.clone(), redirect: None }),
            Box::new(Probe { name: "b", log: log.clone(), redirect: redirect_b }),
            Box::new(Probe { name: "c", log: log.clone(), redirect: None }),
        ];
        (modes, log)
    }

    #[test]
    fn every_path_in_and_out_of_a_custom_mode_sets_it_up_and_stops_it_once() {
        let (mut modes, log) = probes(None);
        let mut active = None;
        let mut state = DrawState::new();
        state.set_features(vec![DrawFeature { id: "l".into(), geometry: DrawGeometry::LineString(vec![[0.0, 0.0], [1.0, 0.0]]), properties: Map::new() }]);
        state.set_mode(DrawMode::Custom(0));
        reconcile(&mut state, &mut modes, &mut active);
        // A refused switch (direct select needs a selection) changes nothing.
        state.set_mode(DrawMode::DirectSelect);
        reconcile(&mut state, &mut modes, &mut active);
        // Leaving through a host call that is not set_mode.
        state.select(vec!["l".into()]);
        reconcile(&mut state, &mut modes, &mut active);
        state.set_mode(DrawMode::Custom(1));
        reconcile(&mut state, &mut modes, &mut active);
        state.continue_line("l", crate::draw::LineEnd::End);
        reconcile(&mut state, &mut modes, &mut active);
        assert_eq!(*log.borrow(), ["setup:a", "stop:a", "setup:b", "stop:b"]);
        assert_eq!(active, None);
    }

    #[test]
    fn a_redirect_in_setup_sets_up_where_it_lands_and_an_unregistered_mode_falls_back() {
        let (mut modes, log) = probes(Some(DrawMode::Custom(2)));
        let mut active = None;
        let mut state = DrawState::new();
        state.set_mode(DrawMode::Custom(1));
        reconcile(&mut state, &mut modes, &mut active);
        assert_eq!(*log.borrow(), ["setup:b", "stop:b", "setup:c"]);
        assert_eq!((state.mode(), active), (DrawMode::Custom(2), Some(2)));
        state.set_mode(DrawMode::Custom(9));
        reconcile(&mut state, &mut modes, &mut active);
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
        assert_eq!(log.borrow().last().map(String::as_str), Some("stop:c"));
    }

    /// A mode that drops a point at every click and leaves on Enter.
    #[derive(Default)]
    struct Pins {
        hover: Option<LonLat>,
    }

    impl CustomMode for Pins {
        fn name(&self) -> &str {
            "pins"
        }
        fn on_click(&mut self, api: &mut ModeApi, at: LonLat, _target: Option<&DrawTarget>, _shift: bool) {
            let id = api.fresh_id();
            api.add(DrawFeature { id, geometry: DrawGeometry::Point(at), properties: Map::new() });
        }
        fn on_pointer_move(&mut self, _api: &mut ModeApi, at: LonLat) -> bool {
            self.hover = Some(at);
            true
        }
        fn on_key(&mut self, api: &mut ModeApi, key: &str) -> bool {
            if key == "enter" {
                api.set_mode(DrawMode::SimpleSelect);
                return true;
            }
            false
        }
        fn display(&self, _state: &DrawState) -> Vec<DisplayFeature> {
            self.hover
                .map(|at| DisplayFeature { id: "hover".into(), geometry: DrawGeometry::Point(at), paint: serde_json::json!({"circle-radius": 4}) })
                .into_iter()
                .collect()
        }
    }

    #[test]
    fn a_custom_mode_adds_through_its_api_and_switches_mode_after_the_hook() {
        let mut state = DrawState::new();
        let mut pins = Pins::default();
        state.set_mode(DrawMode::Custom(0));
        let events = run(&mut state, &mut pins, 1, |m, api| m.on_click(api, [1.0, 2.0], None, false));
        assert!(matches!(events.first(), Some(DrawEvent::Create(f)) if f.geometry == DrawGeometry::Point([1.0, 2.0])), "{events:?}");
        assert_eq!(state.features().len(), 1);
        assert_eq!(state.mode(), DrawMode::Custom(0), "still the custom mode");
        // Built-in input is ignored while it is on.
        assert!(state.click([5.0, 5.0], None, false).is_empty());
        let events = run(&mut state, &mut pins, 1, |m, api| {
            m.on_key(api, "enter");
        });
        assert!(events.contains(&DrawEvent::ModeChange(DrawMode::SimpleSelect)), "{events:?}");
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
    }

    #[test]
    fn static_mode_edits_nothing() {
        let mut state = DrawState::new();
        state.set_features(vec![DrawFeature { id: "a".into(), geometry: DrawGeometry::Point([0.0, 0.0]), properties: Map::new() }]);
        state.set_mode(DrawMode::Static);
        assert!(state.click([0.0, 0.0], Some(DrawTarget::Feature("a".into())), false).is_empty());
        assert!(state.drag_start(&DrawTarget::Feature("a".into()), [0.0, 0.0]).is_empty() && !state.dragging());
        assert!(state.trash().is_empty());
        assert!(state.cancel().is_empty());
        assert_eq!(state.mode(), DrawMode::Static);
    }

    #[test]
    fn a_hook_asking_for_an_unregistered_mode_is_refused() {
        struct Lost;
        impl CustomMode for Lost {
            fn name(&self) -> &str {
                "lost"
            }
            fn on_click(&mut self, api: &mut ModeApi, _at: LonLat, _target: Option<&DrawTarget>, _shift: bool) {
                api.set_mode(DrawMode::Custom(5));
            }
        }
        let mut state = DrawState::new();
        state.set_mode(DrawMode::Custom(0));
        let events = run(&mut state, &mut Lost, 1, |m, api| m.on_click(api, [0.0, 0.0], None, false));
        assert!(events.is_empty(), "{events:?}");
        assert_eq!(state.mode(), DrawMode::Custom(0));
    }
}

