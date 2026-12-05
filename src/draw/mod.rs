//! Drawing and editing points, lines and polygons on the map: what Mapbox
//! GL Draw is to Mapbox GL JS. A geofence drawn and reshaped, a route's
//! line edited vertex by vertex.
//!
//! Two halves:
//!
//! - [`DrawState`], this file: the editor as a pure state machine. It holds
//!   the features, the mode, the selection and the shape being drawn,
//!   takes pointer input in lon/lat with what was under the pointer
//!   ([`DrawTarget`]), and answers with [`DrawEvent`]s. No gpui, no map:
//!   every rule is tested here without a window.
//! - [`MapDraw`] (`controller.rs`): the editor on a [`crate::map_view::MapView`].
//!   It draws the state as four overlay sources, feeds the map's pointer
//!   and drag events in, and emits the `DrawEvent`s to the host.
//!
//! The modes are Mapbox GL Draw's:
//!
//! - **Simple select** (`simple_select`): a click selects a feature,
//!   Shift+click adds or removes one, a Shift+drag box adds what it
//!   touches. Dragging a selected feature moves every selected one. The
//!   selected lines and polygons show their vertices; a click on the one
//!   selected feature, or on a vertex, enters direct select. Trash deletes
//!   the selected features; combine and uncombine join or split Multi*
//!   features.
//! - **Direct select** (`direct_select`): one feature's vertices and, on
//!   its edges, midpoints. A click selects a vertex, Shift+click adds or
//!   removes one; a drag moves every selected vertex, a midpoint drag or
//!   click adds a vertex there, a body drag moves the feature. Trash
//!   deletes the selected vertices. Escape, or a click elsewhere, goes
//!   back to simple select.
//! - **Draw point / line / polygon**: each click adds a vertex, a line to
//!   the cursor shows the next edge. A double-click, Enter, or a click on
//!   the first vertex (polygon) or the last one (line) finishes; Escape
//!   cancels. The new feature comes back selected, in simple select.
//!
//! Every GeoJSON geometry but a GeometryCollection is edited: a polygon's
//! holes and each line or polygon of a Multi* geometry show their own
//! vertices and midpoints, addressed by [`CoordPath`] (Mapbox GL Draw's
//! `"0.1.3"`). A selected Point or MultiPoint shows no handles and moves
//! whole; one point of a MultiPoint is edited in direct select (parity
//! phase 2).
//! Deleting a vertex a hole or part cannot spare drops that hole or part;
//! the feature goes only when nothing valid would be left.
//!
//! Compiled with the cargo feature `draw`.

mod controller;
mod controls;
pub mod custom;

pub use controller::{DrawOptions, DrawStyle, MapDraw};
pub use controls::{ControlsOptions, DrawControls};
pub use custom::{CustomMode, DisplayFeature, ModeApi};

use serde_json::{Map, Value};

/// A position, `[lon, lat]`, as GeoJSON writes one.
pub type LonLat = [f64; 2];

/// The farthest latitude the Web Mercator map draws: a dragged shape stops
/// at it.
const MAX_LAT: f64 = 85.051_128_8;

/// Where a position sits in a geometry: Mapbox GL Draw's coordinate path
/// (`"0.1.3"`), as numbers. `part` is the part of a Multi* geometry, `ring`
/// the ring of a polygon (0 the exterior, 1.. the holes), `index` the
/// position in it. A field a geometry kind does not have is 0: vertex 3 of a
/// LineString is `0.0.3`, point 2 of a MultiPoint is `2.0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
#[non_exhaustive]
pub struct CoordPath {
    pub part: usize,
    pub ring: usize,
    pub index: usize,
}

impl CoordPath {
    pub const fn new(part: usize, ring: usize, index: usize) -> Self {
        Self { part, ring, index }
    }

    /// Position `index` of the first part's first ring: a LineString's or
    /// a simple Polygon's exterior vertex.
    pub const fn at(index: usize) -> Self {
        Self { part: 0, ring: 0, index }
    }

    /// The same part and ring, another position.
    const fn with_index(self, index: usize) -> Self {
        Self { index, ..self }
    }
}

impl std::fmt::Display for CoordPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.part, self.ring, self.index)
    }
}

impl std::str::FromStr for CoordPath {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        let mut it = s.split('.').map(str::parse::<usize>);
        let (Some(Ok(part)), Some(Ok(ring)), Some(Ok(index)), None) = (it.next(), it.next(), it.next(), it.next()) else {
            return Err(());
        };
        Ok(Self { part, ring, index })
    }
}

/// A drawn feature's shape: every GeoJSON geometry Mapbox GL Draw edits.
/// Rings are OPEN: the first position is not repeated at the end (GeoJSON
/// output closes them). A polygon's ring 0 is its exterior, the rest holes.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum DrawGeometry {
    Point(LonLat),
    LineString(Vec<LonLat>),
    Polygon(Vec<Vec<LonLat>>),
    MultiPoint(Vec<LonLat>),
    MultiLineString(Vec<Vec<LonLat>>),
    MultiPolygon(Vec<Vec<Vec<LonLat>>>),
}

/// One editable run of positions: a line, a ring, or a lone point.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Sequence<'a> {
    pub part: usize,
    pub ring: usize,
    /// A polygon ring: its last position joins its first.
    pub closed: bool,
    /// A Point or a MultiPoint's point: no edges, no midpoints.
    pub point: bool,
    pub positions: &'a [LonLat],
}

/// What deleting a position did to the geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Removal {
    /// The position went; the geometry is still valid.
    Position,
    /// The position would have left its line or ring too short, so the
    /// whole line, hole or part went.
    Part,
    /// Nothing valid would be left: the caller deletes the feature.
    Feature,
}

impl DrawGeometry {
    /// A one-ring polygon (the shape the polygon tool draws).
    pub fn polygon(ring: Vec<LonLat>) -> Self {
        Self::Polygon(vec![ring])
    }

    /// Every run of positions, in path order.
    pub fn sequences(&self) -> Vec<Sequence<'_>> {
        let one = |part, ring, closed, point, positions| Sequence { part, ring, closed, point, positions };
        match self {
            Self::Point(p) => vec![one(0, 0, false, true, std::slice::from_ref(p))],
            Self::MultiPoint(v) => v.iter().enumerate().map(|(i, p)| one(i, 0, false, true, std::slice::from_ref(p))).collect(),
            Self::LineString(v) => vec![one(0, 0, false, false, v)],
            Self::MultiLineString(parts) => parts.iter().enumerate().map(|(i, v)| one(i, 0, false, false, v)).collect(),
            Self::Polygon(rings) => rings.iter().enumerate().map(|(r, v)| one(0, r, true, false, v)).collect(),
            Self::MultiPolygon(parts) => parts
                .iter()
                .enumerate()
                .flat_map(|(i, rings)| rings.iter().enumerate().map(move |(r, v)| one(i, r, true, false, v)))
                .collect(),
        }
    }

    /// Every position, in path order.
    pub fn positions(&self) -> Vec<LonLat> {
        self.sequences().iter().flat_map(|s| s.positions.iter().copied()).collect()
    }

    /// The position at `path`.
    pub fn position(&self, path: CoordPath) -> Option<LonLat> {
        self.sequences().into_iter().find(|s| s.part == path.part && s.ring == path.ring).and_then(|s| {
            let i = if s.point { 0 } else { path.index };
            s.positions.get(i).copied()
        })
    }

    /// The editable positions of the first line or ring: a LineString's
    /// vertices, a Polygon's exterior. Kept for hosts that only draw simple
    /// shapes; [`Self::sequences`] sees every part and hole.
    pub fn vertices(&self) -> &[LonLat] {
        match self {
            Self::Point(p) => std::slice::from_ref(p),
            Self::LineString(v) => v,
            Self::Polygon(rings) => rings.first().map_or(&[], Vec::as_slice),
            Self::MultiPoint(v) => v,
            Self::MultiLineString(parts) => parts.first().map_or(&[], Vec::as_slice),
            Self::MultiPolygon(parts) => parts.first().and_then(|r| r.first()).map_or(&[], Vec::as_slice),
        }
    }

    /// The line or ring at (`part`, `ring`), for editing.
    fn run_mut(&mut self, part: usize, ring: usize) -> Option<&mut Vec<LonLat>> {
        match self {
            Self::Point(_) | Self::MultiPoint(_) => None,
            Self::LineString(v) => (part == 0 && ring == 0).then_some(v),
            Self::MultiLineString(parts) => parts.get_mut(part).filter(|_| ring == 0),
            Self::Polygon(rings) => rings.get_mut(ring).filter(|_| part == 0),
            Self::MultiPolygon(parts) => parts.get_mut(part)?.get_mut(ring),
        }
    }

    fn position_mut(&mut self, path: CoordPath) -> Option<&mut LonLat> {
        match self {
            Self::Point(p) => (path.part == 0).then_some(p),
            Self::MultiPoint(v) => v.get_mut(path.part),
            _ => self.run_mut(path.part, path.ring)?.get_mut(path.index),
        }
    }

    fn for_each_position_mut(&mut self, mut f: impl FnMut(&mut LonLat)) {
        match self {
            Self::Point(p) => f(p),
            Self::LineString(v) | Self::MultiPoint(v) => v.iter_mut().for_each(f),
            Self::Polygon(rings) | Self::MultiLineString(rings) => rings.iter_mut().flatten().for_each(f),
            Self::MultiPolygon(parts) => parts.iter_mut().flatten().flatten().for_each(f),
        }
    }

    /// Every line has 2 positions or more, every ring 3 or more, every
    /// Multi* at least one part, every polygon an exterior.
    pub fn is_valid(&self) -> bool {
        let rings_ok = |rings: &Vec<Vec<LonLat>>| !rings.is_empty() && rings.iter().all(|r| r.len() >= 3);
        match self {
            Self::Point(_) => true,
            Self::MultiPoint(v) => !v.is_empty(),
            Self::LineString(v) => v.len() >= 2,
            Self::MultiLineString(parts) => !parts.is_empty() && parts.iter().all(|v| v.len() >= 2),
            Self::Polygon(rings) => rings_ok(rings),
            Self::MultiPolygon(parts) => !parts.is_empty() && parts.iter().all(rings_ok),
        }
    }

    /// Deletes the position at `path`. A line or ring that would be left
    /// too short goes whole (a hole, a part); see [`Removal`].
    fn remove_position(&mut self, path: CoordPath) -> Removal {
        let CoordPath { part, ring, index } = path;
        match self {
            Self::Point(_) => Removal::Feature,
            Self::MultiPoint(v) => {
                if v.len() <= 1 {
                    return Removal::Feature;
                }
                if part < v.len() {
                    v.remove(part);
                }
                Removal::Part
            }
            Self::LineString(v) => remove_from(v, index, 2).unwrap_or(Removal::Feature),
            Self::MultiLineString(parts) => match parts.get_mut(part).map(|v| remove_from(v, index, 2)) {
                Some(Some(done)) => done,
                Some(None) if parts.len() > 1 => {
                    parts.remove(part);
                    Removal::Part
                }
                _ => Removal::Feature,
            },
            Self::Polygon(rings) => remove_ring_position(rings, ring, index).unwrap_or(Removal::Feature),
            Self::MultiPolygon(parts) => match parts.get_mut(part).map(|rings| remove_ring_position(rings, ring, index)) {
                Some(Some(done)) => done,
                Some(None) if parts.len() > 1 => {
                    parts.remove(part);
                    Removal::Part
                }
                _ => Removal::Feature,
            },
        }
    }

    /// Inserts a position halfway along the edge that starts at `path`.
    /// Returns the new position's path.
    fn insert_midpoint(&mut self, path: CoordPath) -> Option<CoordPath> {
        let closed = matches!(self, Self::Polygon(_) | Self::MultiPolygon(_));
        let v = self.run_mut(path.part, path.ring)?;
        let n = v.len();
        let next = if closed { (path.index + 1) % n.max(1) } else { path.index + 1 };
        if path.index >= n || next >= n {
            return None;
        }
        let at = midpoint(v[path.index], v[next]);
        v.insert(path.index + 1, at);
        Some(path.with_index(path.index + 1))
    }

    /// The GeoJSON geometry object (rings closed).
    pub fn to_geojson(&self) -> Value {
        fn closed(ring: &[LonLat]) -> Vec<LonLat> {
            let mut out = ring.to_vec();
            out.extend(ring.first());
            out
        }
        let rings = |rings: &Vec<Vec<LonLat>>| rings.iter().map(|r| closed(r)).collect::<Vec<_>>();
        match self {
            Self::Point(p) => serde_json::json!({"type": "Point", "coordinates": p}),
            Self::LineString(v) => serde_json::json!({"type": "LineString", "coordinates": v}),
            Self::Polygon(r) => serde_json::json!({"type": "Polygon", "coordinates": rings(r)}),
            Self::MultiPoint(v) => serde_json::json!({"type": "MultiPoint", "coordinates": v}),
            Self::MultiLineString(v) => serde_json::json!({"type": "MultiLineString", "coordinates": v}),
            Self::MultiPolygon(p) => {
                serde_json::json!({"type": "MultiPolygon", "coordinates": p.iter().map(rings).collect::<Vec<_>>()})
            }
        }
    }

    /// Reads any GeoJSON geometry but a GeometryCollection. Rings come back
    /// open. The result may be invalid (a ring of two); [`Self::is_valid`]
    /// says.
    pub fn from_geojson(geometry: &Value) -> Option<Self> {
        fn position(v: &Value) -> Option<LonLat> {
            let a = v.as_array()?;
            Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
        }
        fn positions(v: &Value) -> Option<Vec<LonLat>> {
            v.as_array()?.iter().map(position).collect()
        }
        fn ring(v: &Value) -> Option<Vec<LonLat>> {
            let mut ring = positions(v)?;
            if ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            Some(ring)
        }
        fn rings(v: &Value) -> Option<Vec<Vec<LonLat>>> {
            v.as_array()?.iter().map(ring).collect()
        }
        let coords = geometry.get("coordinates")?;
        Some(match geometry.get("type")?.as_str()? {
            "Point" => Self::Point(position(coords)?),
            "LineString" => Self::LineString(positions(coords)?),
            "Polygon" => Self::Polygon(rings(coords)?),
            "MultiPoint" => Self::MultiPoint(positions(coords)?),
            "MultiLineString" => Self::MultiLineString(coords.as_array()?.iter().map(positions).collect::<Option<_>>()?),
            "MultiPolygon" => Self::MultiPolygon(coords.as_array()?.iter().map(rings).collect::<Option<_>>()?),
            _ => return None,
        })
    }
}

/// The three kinds a geometry and its Multi* form share: what
/// [`DrawGeometry::combine`] can join.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BaseKind {
    Point,
    Line,
    Polygon,
}

impl DrawGeometry {
    pub fn base_kind(&self) -> BaseKind {
        match self {
            Self::Point(_) | Self::MultiPoint(_) => BaseKind::Point,
            Self::LineString(_) | Self::MultiLineString(_) => BaseKind::Line,
            Self::Polygon(_) | Self::MultiPolygon(_) => BaseKind::Polygon,
        }
    }

    pub fn is_multi(&self) -> bool {
        matches!(self, Self::MultiPoint(_) | Self::MultiLineString(_) | Self::MultiPolygon(_))
    }

    /// The single geometries a Multi* one is made of (itself, for a single
    /// one).
    pub fn parts(&self) -> Vec<DrawGeometry> {
        match self {
            Self::MultiPoint(v) => v.iter().map(|p| Self::Point(*p)).collect(),
            Self::MultiLineString(v) => v.iter().cloned().map(Self::LineString).collect(),
            Self::MultiPolygon(v) => v.iter().cloned().map(Self::Polygon).collect(),
            single => vec![single.clone()],
        }
    }

    /// One Multi* geometry of every part of `geometries`, which must share
    /// a [`BaseKind`]; `None` when they do not, or there are none.
    pub fn combine<'a>(geometries: impl IntoIterator<Item = &'a DrawGeometry>) -> Option<DrawGeometry> {
        let mut out: Option<DrawGeometry> = None;
        for g in geometries {
            for part in g.parts() {
                out = Some(match (out, part) {
                    (None, Self::Point(p)) => Self::MultiPoint(vec![p]),
                    (None, Self::LineString(v)) => Self::MultiLineString(vec![v]),
                    (None, Self::Polygon(r)) => Self::MultiPolygon(vec![r]),
                    (Some(Self::MultiPoint(mut a)), Self::Point(p)) => {
                        a.push(p);
                        Self::MultiPoint(a)
                    }
                    (Some(Self::MultiLineString(mut a)), Self::LineString(v)) => {
                        a.push(v);
                        Self::MultiLineString(a)
                    }
                    (Some(Self::MultiPolygon(mut a)), Self::Polygon(r)) => {
                        a.push(r);
                        Self::MultiPolygon(a)
                    }
                    _ => return None,
                });
            }
        }
        out
    }
}

/// Removes `v[index]` if `v` keeps at least `min` positions; `None` if it
/// would not.
fn remove_from(v: &mut Vec<LonLat>, index: usize, min: usize) -> Option<Removal> {
    if v.len() <= min {
        return None;
    }
    if index < v.len() {
        v.remove(index);
    }
    Some(Removal::Position)
}

/// A position of a polygon's ring: removed, or the hole it would leave too
/// short dropped; `None` when the exterior would be left too short.
fn remove_ring_position(rings: &mut Vec<Vec<LonLat>>, ring: usize, index: usize) -> Option<Removal> {
    let r = rings.get_mut(ring)?;
    if let Some(done) = remove_from(r, index, 3) {
        return Some(done);
    }
    if ring == 0 {
        return None;
    }
    rings.remove(ring);
    Some(Removal::Part)
}

/// One feature the editor holds.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DrawFeature {
    /// Unique among the editor's features. New features get `"draw-N"`.
    pub id: String,
    pub geometry: DrawGeometry,
    /// The host's own properties, kept as given and written back out.
    pub properties: Map<String, Value>,
}

impl DrawFeature {
    /// A feature with no properties (the struct is `non_exhaustive`, so a
    /// host builds one here, then sets `properties` if it has any).
    pub fn new(id: impl Into<String>, geometry: DrawGeometry) -> Self {
        Self { id: id.into(), geometry, properties: Map::new() }
    }

    /// The GeoJSON Feature.
    pub fn to_geojson(&self) -> Value {
        serde_json::json!({
            "type": "Feature",
            "id": self.id,
            "geometry": self.geometry.to_geojson(),
            "properties": Value::Object(self.properties.clone()),
        })
    }
}

/// What the editor is doing: Mapbox GL Draw's modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DrawMode {
    /// `simple_select`: select features (Shift+click adds or removes one,
    /// Shift+drag selects a box) and move them together.
    #[default]
    SimpleSelect,
    /// `direct_select`: one feature's vertices. Select vertices (Shift+click
    /// adds or removes one), drag them together, add one at a midpoint.
    DirectSelect,
    DrawPoint,
    DrawLineString,
    DrawPolygon,
    /// `static`: the features are drawn and nothing edits them.
    Static,
    /// A host's own mode, registered with `MapDraw::add_mode`
    /// ([`custom::CustomMode`]); the number is its registration order.
    Custom(u16),
}

impl DrawMode {
    /// One of the three drawing modes.
    pub fn is_drawing(self) -> bool {
        matches!(self, Self::DrawPoint | Self::DrawLineString | Self::DrawPolygon)
    }

    /// Mapbox GL Draw's name for the mode (`"simple_select"`, ...).
    pub fn gl_name(self) -> &'static str {
        match self {
            Self::SimpleSelect => "simple_select",
            Self::DirectSelect => "direct_select",
            Self::DrawPoint => "draw_point",
            Self::DrawLineString => "draw_line_string",
            Self::DrawPolygon => "draw_polygon",
            Self::Static => "static",
            Self::Custom(_) => "custom",
        }
    }
}

/// What an `Update` changed (GL Draw's `draw.update` `action`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UpdateAction {
    /// Whole features moved.
    Move,
    /// Vertices moved, were added or deleted.
    ChangeCoordinates,
    /// A property changed (`MapDraw::set_feature_property`).
    ChangeProperties,
}

/// Which of trash, combine and uncombine would do something now
/// (GL Draw's `draw.actionable`): what a toolbar enables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Actions {
    pub trash: bool,
    pub combine: bool,
    pub uncombine: bool,
}

/// What the editor tells its host. Mapbox GL Draw's `draw.*` events.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum DrawEvent {
    /// A feature was drawn (`draw.create`).
    Create(DrawFeature),
    /// Features changed (`draw.update`). Once per finished gesture, not per
    /// mouse move.
    Update { features: Vec<DrawFeature>, action: UpdateAction },
    /// Features were deleted (`draw.delete`).
    Delete(Vec<DrawFeature>),
    /// Features were combined into one Multi* feature (`draw.combine`).
    Combine { created: DrawFeature, deleted: Vec<DrawFeature> },
    /// Multi* features were split into their parts (`draw.uncombine`).
    Uncombine { created: Vec<DrawFeature>, deleted: Vec<DrawFeature> },
    /// The selected features, or the selected vertices of the feature in
    /// direct select, changed (`draw.selectionchange`).
    SelectionChange { features: Vec<String>, points: Vec<CoordPath> },
    /// The mode changed (`draw.modechange`).
    ModeChange(DrawMode),
    /// What trash, combine and uncombine could do changed
    /// (`draw.actionable`).
    Actionable(Actions),
}

/// What the pointer is on, as the editor's own sources name it. Built from
/// a map hit by [`MapDraw`]; given directly in tests.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum DrawTarget {
    /// A feature's body (its fill, its line, its point).
    Feature(String),
    /// The vertex at `path` of a feature (in a drawing mode: of the shape
    /// being drawn, whose feature is [`DRAFT_ID`]).
    Vertex { feature: String, path: CoordPath },
    /// The midpoint of the edge that starts at `path`.
    Midpoint { feature: String, path: CoordPath },
    /// A feature a custom mode displays ([`custom::DisplayFeature`]), by
    /// its id.
    Custom(String),
}

/// The id the shape being drawn carries in the editor's sources.
pub const DRAFT_ID: &str = "\u{1}draft";

impl DrawTarget {
    /// The overlay feature id a handle carries: `v:<part.ring.index>:<id>`.
    pub(crate) fn handle_id(&self) -> String {
        match self {
            Self::Feature(id) => id.clone(),
            Self::Custom(id) => format!("x:{id}"),
            Self::Vertex { feature, path } => format!("v:{path}:{feature}"),
            Self::Midpoint { feature, path } => format!("m:{path}:{feature}"),
        }
    }

    /// Reads a handle id back (`None` for anything that is not one).
    pub(crate) fn from_handle_id(id: &str) -> Option<Self> {
        let mut parts = id.splitn(3, ':');
        let kind = parts.next()?;
        let path = parts.next()?.parse().ok()?;
        let feature = parts.next()?.to_string();
        match kind {
            // `h`: the white halo drawn under a vertex's dot; a feature of
            // its own (ids are unique within a source), the same target.
            "v" | "h" => Some(Self::Vertex { feature, path }),
            "m" => Some(Self::Midpoint { feature, path }),
            _ => None,
        }
    }
}

/// A drag in progress.
#[derive(Debug, Clone, PartialEq)]
enum DragOp {
    /// Vertices of one feature (direct select).
    Points { feature: String, paths: Vec<CoordPath>, last: LonLat },
    /// Whole features (the selection, or the feature in direct select).
    Features { ids: Vec<String>, last: LonLat },
}

impl DragOp {
    fn touches(&self, id: &str) -> bool {
        match self {
            Self::Points { feature, .. } => feature == id,
            Self::Features { ids, .. } => ids.iter().any(|i| i == id),
        }
    }
}

/// The editor, without the map. See the module doc.
#[derive(Debug, Clone, Default)]
pub struct DrawState {
    features: Vec<DrawFeature>,
    mode: DrawMode,
    /// Selected feature ids, in selection order. In direct select, exactly
    /// the one feature being edited.
    selected: Vec<String>,
    /// Selected vertices of the feature in direct select.
    points: Vec<CoordPath>,
    /// The vertices placed so far in a drawing mode.
    draft: Vec<LonLat>,
    /// The pointer, while drawing: the end of the line to the cursor.
    cursor: Option<LonLat>,
    /// The Shift+drag box in progress: its ground corners.
    selection_box: Option<[LonLat; 4]>,
    drag: Option<DragOp>,
    /// The last `Actionable` announced, to announce only changes.
    actions: Actions,
    next_id: u64,
    /// A line being continued (`continue_line`): its id, the end the draft
    /// grows from, and how many vertices it had. The draft holds its
    /// vertices, that end last.
    continuing: Option<(String, LineEnd, usize)>,
}

/// Which end of a line [`DrawState::continue_line`] extends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LineEnd {
    Start,
    End,
}

impl DrawState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mode(&self) -> DrawMode {
        self.mode
    }

    pub fn features(&self) -> &[DrawFeature] {
        &self.features
    }

    pub fn feature(&self, id: &str) -> Option<&DrawFeature> {
        self.features.iter().find(|f| f.id == id)
    }

    /// Selected feature ids (GL Draw's `getSelectedIds`).
    pub fn selected_ids(&self) -> &[String] {
        &self.selected
    }

    pub fn is_selected(&self, id: &str) -> bool {
        self.selected.iter().any(|s| s == id)
    }

    /// The feature in direct select.
    pub fn direct_feature(&self) -> Option<&DrawFeature> {
        (self.mode == DrawMode::DirectSelect).then(|| self.selected.first()).flatten().and_then(|id| self.feature(id))
    }

    /// Selected vertices of the feature in direct select (GL Draw's
    /// `getSelectedPoints`, as paths).
    pub fn selected_points(&self) -> &[CoordPath] {
        &self.points
    }

    /// The vertices placed so far while drawing.
    pub fn draft(&self) -> &[LonLat] {
        &self.draft
    }

    pub fn cursor(&self) -> Option<LonLat> {
        self.cursor
    }

    /// The box being dragged out, as ground corners.
    pub fn selection_box(&self) -> Option<[LonLat; 4]> {
        self.selection_box
    }

    /// Whether a drag is moving something.
    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// What trash, combine and uncombine would do now.
    pub fn actions(&self) -> Actions {
        let selected: Vec<&DrawFeature> = self.selected.iter().filter_map(|id| self.feature(id)).collect();
        let trash = match self.mode {
            DrawMode::DirectSelect => !self.points.is_empty(),
            DrawMode::Static => false,
            // A custom mode decides what its trash does.
            DrawMode::Custom(_) => true,
            m if m.is_drawing() => !self.draft.is_empty(),
            _ => !selected.is_empty(),
        };
        let select = self.mode == DrawMode::SimpleSelect;
        let combine = select && selected.len() >= 2 && {
            let kind = selected[0].geometry.base_kind();
            selected.iter().all(|f| f.geometry.base_kind() == kind)
        };
        let uncombine = select && selected.iter().any(|f| f.geometry.is_multi());
        Actions { trash, combine, uncombine }
    }

    /// An `Actionable` if the actions changed since the last one announced.
    pub(crate) fn announce_actions(&mut self) -> Vec<DrawEvent> {
        self.with_actions(Vec::new())
    }

    /// `events`, with an `Actionable` after them when the actions changed.
    fn with_actions(&mut self, mut events: Vec<DrawEvent>) -> Vec<DrawEvent> {
        let actions = self.actions();
        if actions != self.actions {
            self.actions = actions;
            events.push(DrawEvent::Actionable(actions));
        }
        events
    }

    /// Replaces every feature (a host loading the geofences it has). Clears
    /// the selection and any shape being drawn, back in simple select;
    /// emits nothing.
    ///
    /// An invalid shape ([`DrawGeometry::is_valid`]: a line under two
    /// positions, a ring under three) is skipped, and a repeated id gets a
    /// `-2`, `-3`... suffix: the editor's ids must be unique.
    pub fn set_features(&mut self, features: Vec<DrawFeature>) {
        let mut kept: Vec<DrawFeature> = Vec::with_capacity(features.len());
        for mut feature in features {
            if !feature.geometry.is_valid() {
                continue;
            }
            if kept.iter().any(|f| f.id == feature.id) {
                let base = feature.id.clone();
                let mut n = 2;
                while kept.iter().any(|f| f.id == format!("{base}-{n}")) {
                    n += 1;
                }
                feature.id = format!("{base}-{n}");
            }
            kept.push(feature);
        }
        self.features = kept;
        self.selected.clear();
        self.points.clear();
        self.draft.clear();
        self.continuing = None;
        self.cursor = None;
        self.selection_box = None;
        self.drag = None;
        if self.mode == DrawMode::DirectSelect {
            self.mode = DrawMode::SimpleSelect;
        }
        self.actions = self.actions();
    }

    /// Adds a feature, or replaces the one with the same id (GL Draw's
    /// `add`). `None`, and nothing changed, for an invalid geometry.
    /// Otherwise the events: `Create` or `Update` for the feature, and what
    /// replacing it did to the rest. A drag on it ends (with its `Update`
    /// for everything it moved); a line being continued stops; in direct
    /// select its vertex selection goes (the paths were the old
    /// geometry's), and direct select ends if it became a Point.
    pub fn add(&mut self, feature: DrawFeature) -> Option<Vec<DrawEvent>> {
        if !feature.geometry.is_valid() {
            return None;
        }
        let id = feature.id.clone();
        // The same feature again (a host refresh re-sending its data) is
        // no change: nothing the user is doing with it is disturbed.
        if self.feature(&id) == Some(&feature) {
            return Some(Vec::new());
        }
        let mut events = Vec::new();
        if self.drag.as_ref().is_some_and(|d| d.touches(&id)) {
            events.extend(self.end_drag());
        }
        if self.continuing() == Some(id.as_str()) {
            events.extend(self.change_mode(DrawMode::SimpleSelect));
        }
        let point = matches!(feature.geometry, DrawGeometry::Point(_));
        match self.features.iter_mut().find(|f| f.id == id) {
            Some(existing) => {
                *existing = feature.clone();
                events.push(DrawEvent::Update { features: vec![feature], action: UpdateAction::ChangeCoordinates });
            }
            None => {
                self.features.push(feature.clone());
                events.push(DrawEvent::Create(feature));
            }
        }
        if self.direct_feature().is_some_and(|f| f.id == id) {
            if point {
                events.extend(self.change_mode(DrawMode::SimpleSelect));
            } else {
                events.extend(self.set_selection(vec![id], Vec::new()));
            }
        }
        Some(self.with_actions(events))
    }

    /// Switches mode (GL Draw's `changeMode`). Leaving a drawing mode drops
    /// its unfinished shape; entering one drops the selection. Direct
    /// select needs exactly one selected feature that is not a Point (it
    /// stays in simple select otherwise).
    pub fn set_mode(&mut self, mode: DrawMode) -> Vec<DrawEvent> {
        let events = self.change_mode(mode);
        self.with_actions(events)
    }

    /// [`Self::set_mode`] without the `Actionable`: the public entry points
    /// add it once, after everything they did.
    fn change_mode(&mut self, mode: DrawMode) -> Vec<DrawEvent> {
        // The same drawing mode again restarts it, except that a line being
        // continued becomes a new line (GL Draw's `changeMode` without a
        // `featureId`).
        if mode == self.mode && self.continuing.is_none() {
            return Vec::new();
        }
        if mode == DrawMode::DirectSelect && !self.can_direct_select() {
            return Vec::new();
        }
        // A drag in progress ends here, with its Update: its geometry has
        // already moved, and its DragEnd will find nothing to finish.
        let mut events = self.end_drag();
        self.draft.clear();
        self.continuing = None;
        self.cursor = None;
        self.selection_box = None;
        if mode.is_drawing() || matches!(mode, DrawMode::Static | DrawMode::Custom(_)) {
            events.extend(self.set_selection(Vec::new(), Vec::new()));
        } else if self.mode == DrawMode::DirectSelect {
            // Leaving direct select keeps the feature, not its vertices.
            let keep = self.selected.clone();
            events.extend(self.set_selection(keep, Vec::new()));
        }
        let changed = self.mode != mode;
        self.mode = mode;
        if changed {
            events.push(DrawEvent::ModeChange(mode));
        }
        events
    }

    fn can_direct_select(&self) -> bool {
        matches!(self.selected.as_slice(), [id] if self.feature(id).is_some_and(|f| !matches!(f.geometry, DrawGeometry::Point(_))))
    }

    /// Selects exactly `features` (unknown and repeated ids are dropped)
    /// and, in direct select, `points` of its feature (paths it lacks are
    /// dropped).
    fn set_selection(&mut self, features: Vec<String>, points: Vec<CoordPath>) -> Vec<DrawEvent> {
        let mut unique: Vec<String> = Vec::with_capacity(features.len());
        for id in features {
            if self.feature(&id).is_some() && !unique.contains(&id) {
                unique.push(id);
            }
        }
        let features = unique;
        let direct = self.mode == DrawMode::DirectSelect;
        let mut points: Vec<CoordPath> = match (direct, features.first().and_then(|id| self.feature(id))) {
            (true, Some(f)) => points.into_iter().filter(|p| f.geometry.position(*p).is_some()).collect(),
            _ => Vec::new(),
        };
        points.sort();
        points.dedup();
        if features == self.selected && points == self.points {
            return Vec::new();
        }
        self.selected = features.clone();
        self.points = points.clone();
        vec![DrawEvent::SelectionChange { features, points }]
    }

    /// Selects `ids` in simple select (GL Draw's `changeMode('simple_select',
    /// { featureIds })`), leaving any other mode and ending any drag.
    pub fn select(&mut self, ids: Vec<String>) -> Vec<DrawEvent> {
        let mut events = self.end_drag();
        events.extend(self.select_quiet(ids));
        self.with_actions(events)
    }

    fn select_quiet(&mut self, ids: Vec<String>) -> Vec<DrawEvent> {
        let mut events = Vec::new();
        if self.mode != DrawMode::SimpleSelect {
            events.extend(self.change_mode(DrawMode::SimpleSelect));
        }
        events.extend(self.set_selection(ids, Vec::new()));
        events
    }

    /// Edits feature `id` in direct select, with `points` selected (GL
    /// Draw's `changeMode('direct_select', { featureId })`). Nothing for an
    /// unknown id or a Point.
    pub fn direct_select(&mut self, id: &str, points: Vec<CoordPath>) -> Vec<DrawEvent> {
        let mut events = self.end_drag();
        events.extend(self.direct_quiet(id, points));
        self.with_actions(events)
    }

    /// [`Self::direct_select`] without the `Actionable`. One `ModeChange`
    /// and at most one `SelectionChange`, whatever mode it starts from.
    fn direct_quiet(&mut self, id: &str, points: Vec<CoordPath>) -> Vec<DrawEvent> {
        if !self.feature(id).is_some_and(|f| !matches!(f.geometry, DrawGeometry::Point(_))) {
            return Vec::new();
        }
        let before = (self.selected.clone(), self.points.clone());
        let mut events = Vec::new();
        if self.mode.is_drawing() {
            // Drops the draft; the selection is already empty.
            events.extend(self.change_mode(DrawMode::SimpleSelect));
        }
        if self.mode != DrawMode::DirectSelect {
            self.selection_box = None;
            self.mode = DrawMode::DirectSelect;
            events.push(DrawEvent::ModeChange(DrawMode::DirectSelect));
        }
        let geometry = self.feature(id).map(|f| f.geometry.clone());
        let mut points: Vec<CoordPath> =
            points.into_iter().filter(|p| geometry.as_ref().is_some_and(|g| g.position(*p).is_some())).collect();
        points.sort();
        points.dedup();
        self.selected = vec![id.to_string()];
        self.points = points;
        if (self.selected.clone(), self.points.clone()) != before {
            events.push(DrawEvent::SelectionChange { features: self.selected.clone(), points: self.points.clone() });
        }
        events
    }

    /// A click (a press and release that did not drag) at `at`, on `target`;
    /// `shift` held.
    pub fn click(&mut self, at: LonLat, target: Option<DrawTarget>, shift: bool) -> Vec<DrawEvent> {
        let events = match self.mode {
            // Nothing edits in static; a custom mode gets its clicks itself.
            DrawMode::Static | DrawMode::Custom(_) => Vec::new(),
            DrawMode::SimpleSelect => match target {
                Some(DrawTarget::Feature(id)) => {
                    if shift {
                        let mut ids = self.selected.clone();
                        match ids.iter().position(|s| *s == id) {
                            Some(i) => {
                                ids.remove(i);
                            }
                            None => ids.push(id),
                        }
                        self.set_selection(ids, Vec::new())
                    } else if self.is_selected(&id) && self.feature(&id).is_some_and(|f| !matches!(f.geometry, DrawGeometry::Point(_))) {
                        // A click on a selected line or polygon edits it
                        // (GL Draw: even one of several selected).
                        self.direct_quiet(&id, Vec::new())
                    } else if self.is_selected(&id) {
                        // A selected Point: nothing (GL Draw keeps the
                        // selection as it is).
                        Vec::new()
                    } else {
                        self.set_selection(vec![id], Vec::new())
                    }
                }
                // A vertex shown on a selected feature: edit it there.
                Some(DrawTarget::Vertex { feature, path }) | Some(DrawTarget::Midpoint { feature, path }) => {
                    self.direct_quiet(&feature, vec![path])
                }
                None if shift => Vec::new(),
                // A custom mode's display feature (only drawn while that
                // mode is on): ground here.
                None | Some(DrawTarget::Custom(_)) => self.set_selection(Vec::new(), Vec::new()),
            },
            DrawMode::DirectSelect => {
                let direct = self.selected.first().cloned().unwrap_or_default();
                match target {
                    Some(DrawTarget::Vertex { feature, path }) if feature == direct => {
                        let mut points = if shift { self.points.clone() } else { Vec::new() };
                        match points.iter().position(|p| *p == path) {
                            Some(i) if shift => {
                                points.remove(i);
                            }
                            _ => points.push(path),
                        }
                        self.set_selection(vec![direct], points)
                    }
                    Some(DrawTarget::Midpoint { feature, path }) if feature == direct => {
                        let (mut events, inserted) = self.insert_vertex(&feature, path);
                        events.extend(self.set_selection(vec![direct], inserted.into_iter().collect()));
                        events
                    }
                    Some(DrawTarget::Feature(id)) if id == direct => self.set_selection(vec![direct], Vec::new()),
                    // Anything else (another feature, the ground) leaves
                    // direct select with nothing selected (GL Draw's
                    // `clickInactive` and `clickNoTarget`).
                    _ => self.select_quiet(Vec::new()),
                }
            }
            DrawMode::DrawPoint => self.finish_with(DrawGeometry::Point(at)),
            DrawMode::DrawLineString | DrawMode::DrawPolygon => {
                if let Some(DrawTarget::Vertex { feature, path }) = &target {
                    if feature == DRAFT_ID {
                        let index = path.index;
                        let last = index + 1 == self.draft.len();
                        let closes = match self.mode {
                            // The first vertex closes the ring; the last
                            // one finishes it as it is (Mapbox GL Draw).
                            DrawMode::DrawPolygon => (index == 0 || last) && self.draft.len() >= 3,
                            _ => last && self.draft.len() >= 2,
                        };
                        if closes {
                            return self.finish();
                        }
                        // Any other vertex of the shape being drawn: no
                        // new vertex on top of an existing one.
                        return Vec::new();
                    }
                }
                // Not a repeat of the last vertex (the first click of a
                // double-click lands on the vertex the second finishes on).
                if self.draft.last() != Some(&at) {
                    self.draft.push(at);
                }
                Vec::new()
            }
        };
        self.with_actions(events)
    }

    /// The second press of a double-click: finishes a line or polygon.
    /// The click before it already placed the last vertex.
    pub fn double_click(&mut self, _at: LonLat) -> Vec<DrawEvent> {
        match self.mode {
            DrawMode::DrawLineString | DrawMode::DrawPolygon => self.finish(),
            _ => Vec::new(),
        }
    }

    /// The pointer moved to `at` with no button held.
    /// Returns whether anything drawn changed (the line to the cursor).
    pub fn pointer_move(&mut self, at: LonLat) -> bool {
        if !matches!(self.mode, DrawMode::DrawLineString | DrawMode::DrawPolygon) || self.draft.is_empty() {
            return false;
        }
        self.cursor = Some(at);
        true
    }

    /// A Shift+drag box with these ground corners; `done` on release, when
    /// the features it touches join the selection (simple select only).
    pub fn box_select(&mut self, corners: Option<[LonLat; 4]>, done: bool) -> Vec<DrawEvent> {
        if self.mode != DrawMode::SimpleSelect {
            self.selection_box = None;
            return Vec::new();
        }
        self.selection_box = if done { None } else { corners };
        let Some(quad) = corners.filter(|_| done) else { return Vec::new() };
        let mut ids = self.selected.clone();
        for f in &self.features {
            if !ids.contains(&f.id) && touches_quad(&f.geometry, &quad) {
                ids.push(f.id.clone());
            }
        }
        let events = self.set_selection(ids, Vec::new());
        self.with_actions(events)
    }

    /// Finishes the shape being drawn: created and selected, back in
    /// simple select. With too few vertices for its kind it is dropped.
    pub fn finish(&mut self) -> Vec<DrawEvent> {
        let mut vertices = std::mem::take(&mut self.draft);
        if self.continuing.is_none() {
            vertices.dedup();
        }
        if let Some((id, end, _)) = self.continuing.take() {
            // A continued line: its own feature changes, no new one (GL
            // Draw fires `create` here; an `Update` says what happened).
            let still_a_line = matches!(self.feature(&id).map(|f| &f.geometry), Some(DrawGeometry::LineString(_)));
            if self.mode != DrawMode::DrawLineString || vertices.len() < 2 || !still_a_line {
                return self.set_mode(DrawMode::SimpleSelect);
            }
            if end == LineEnd::Start {
                vertices.reverse();
            }
            let Some(f) = self.features.iter_mut().find(|f| f.id == id) else { return Vec::new() };
            let changed = f.geometry != DrawGeometry::LineString(vertices.clone());
            f.geometry = DrawGeometry::LineString(vertices);
            let updated = f.clone();
            let mut events = Vec::new();
            if changed {
                events.push(DrawEvent::Update { features: vec![updated], action: UpdateAction::ChangeCoordinates });
            }
            events.extend(self.change_mode(DrawMode::SimpleSelect));
            events.extend(self.set_selection(vec![id], Vec::new()));
            return self.with_actions(events);
        }
        if self.mode == DrawMode::DrawPolygon && vertices.len() > 1 && vertices.first() == vertices.last() {
            vertices.pop();
        }
        let geometry = match self.mode {
            DrawMode::DrawLineString if vertices.len() >= 2 => DrawGeometry::LineString(vertices),
            DrawMode::DrawPolygon if vertices.len() >= 3 => DrawGeometry::polygon(vertices),
            m if !m.is_drawing() || m == DrawMode::DrawPoint => return Vec::new(),
            _ => return self.set_mode(DrawMode::SimpleSelect),
        };
        self.finish_with(geometry)
    }

    /// Continues line `id` from one end (GL Draw's
    /// `changeMode('draw_line_string', { featureId, from })`): draw line
    /// mode with the line's vertices as the draft, `from` its growing end.
    /// Each click adds a vertex there; finishing writes the line back
    /// (`Update`, no `Create`); cancelling leaves it as it was. Nothing for
    /// an id that is not a LineString.
    pub fn continue_line(&mut self, id: &str, from: LineEnd) -> Vec<DrawEvent> {
        let Some(DrawGeometry::LineString(v)) = self.feature(id).map(|f| f.geometry.clone()) else { return Vec::new() };
        let events = self.change_mode(DrawMode::DrawLineString);
        let mut draft = v;
        if from == LineEnd::Start {
            draft.reverse();
        }
        let original = draft.len();
        self.draft = draft;
        self.cursor = None;
        self.continuing = Some((id.to_string(), from, original));
        self.with_actions(events)
    }

    /// The line being continued, if any: hidden from the features while
    /// its draft is drawn.
    pub fn continuing(&self) -> Option<&str> {
        self.continuing.as_ref().map(|(id, _, _)| id.as_str())
    }

    /// Sets one property of feature `id` (GL Draw's `setFeatureProperty`).
    /// Emits nothing; returns whether the feature exists.
    pub fn set_feature_property(&mut self, id: &str, key: &str, value: Value) -> bool {
        match self.features.iter_mut().find(|f| f.id == id) {
            Some(f) => {
                f.properties.insert(key.to_string(), value);
                true
            }
            None => false,
        }
    }

    /// Makes the editor hold exactly `features` (GL Draw's `set`): ids not
    /// among them are deleted, the rest added or replaced. Invalid ones
    /// are skipped. Returns the events (`Delete` for what went, `Create` or
    /// `Update` for each feature given); the selection keeps what still
    /// exists.
    pub fn set(&mut self, features: Vec<DrawFeature>) -> Vec<DrawEvent> {
        let keep: Vec<&str> = features.iter().filter(|f| f.geometry.is_valid()).map(|f| f.id.as_str()).collect();
        let gone: Vec<String> = self.features.iter().filter(|f| !keep.contains(&f.id.as_str())).map(|f| f.id.clone()).collect();
        let mut events = if gone.is_empty() { Vec::new() } else { self.delete(&gone) };
        for feature in features {
            events.extend(self.add(feature).unwrap_or_default());
        }
        let points = self.points.clone();
        let selected = self.selected.clone();
        events.extend(self.set_selection(selected, points));
        self.with_actions(events)
    }

    /// The ids of the features under screen point `at`, topmost first (GL
    /// Draw's `getFeatureIdsAt`): within `buffer` pixels of a point's dot, a
    /// line or an outline, or inside a polygon (not in a hole). `project`
    /// maps a position to screen pixels, off-screen ones included
    /// (`MapView::screen_point_unclipped`); a run with a position it cannot
    /// place (behind the camera) is skipped.
    pub fn feature_ids_at(
        &self,
        at: (f32, f32),
        buffer: f32,
        (point_radius, line_half_width): (f32, f32),
        project: impl Fn(LonLat) -> Option<(f32, f32)>,
    ) -> Vec<String> {
        // What is drawn counts as on it: a point's dot, a line's half
        // width; plus the buffer.
        let (point_reach, line_reach) = (buffer + point_radius, buffer + line_half_width);
        let near = |p: (f32, f32), reach: f32| (p.0 - at.0).hypot(p.1 - at.1) <= reach;
        let mut ids = Vec::new();
        // Topmost first: the selected features draw above the rest.
        let order = self
            .features
            .iter()
            .rev()
            .filter(|f| self.is_selected(&f.id))
            .chain(self.features.iter().rev().filter(|f| !self.is_selected(&f.id)));
        for f in order {
            let mut hit = false;
            let mut polygon_rings: Vec<(usize, Vec<(f32, f32)>)> = Vec::new();
            for run in f.geometry.sequences() {
                let screen: Vec<(f32, f32)> = run.positions.iter().filter_map(|p| project(*p)).collect();
                if screen.len() != run.positions.len() {
                    continue;
                }
                let reach = if run.point { point_reach } else { line_reach };
                if screen.iter().any(|p| near(*p, reach)) {
                    hit = true;
                    break;
                }
                if !run.point {
                    let edges = if run.closed { screen.len() } else { screen.len().saturating_sub(1) };
                    if (0..edges).any(|i| segment_distance(at, screen[i], screen[(i + 1) % screen.len()]) <= line_reach) {
                        hit = true;
                        break;
                    }
                }
                if run.closed {
                    polygon_rings.push((run.part * 1_000_000 + run.ring, screen));
                }
            }
            if !hit {
                // Inside an exterior ring and none of its holes.
                let here = [f64::from(at.0), f64::from(at.1)];
                let as_ring = |r: &[(f32, f32)]| r.iter().map(|p| [f64::from(p.0), f64::from(p.1)]).collect::<Vec<LonLat>>();
                hit = polygon_rings.iter().filter(|(key, _)| key % 1_000_000 == 0).any(|(key, outer)| {
                    inside_ring(here, &as_ring(outer))
                        && !polygon_rings.iter().any(|(k, hole)| k / 1_000_000 == key / 1_000_000 && k % 1_000_000 != 0 && inside_ring(here, &as_ring(hole)))
                });
            }
            if hit {
                ids.push(f.id.clone());
            }
        }
        ids
    }

    /// Escape: drops the shape being drawn; in direct select, back to
    /// simple select with the feature still selected; in simple select,
    /// nothing (GL Draw). A drag in progress ends where it is.
    pub fn cancel(&mut self) -> Vec<DrawEvent> {
        match self.mode {
            // Static: nothing to cancel (GL Draw). A custom mode handles its
            // own keys; one that passes Escape on gets this.
            DrawMode::SimpleSelect | DrawMode::Static => {
                let events = self.end_drag();
                self.with_actions(events)
            }
            _ => self.set_mode(DrawMode::SimpleSelect),
        }
    }

    /// Takes back the last vertex of the shape being drawn (Backspace);
    /// with none left the shape stays empty, still in the drawing mode.
    /// Announces only an `Actionable` (the last vertex gone leaves nothing
    /// to trash).
    pub fn remove_last_vertex(&mut self) -> Vec<DrawEvent> {
        // A continued line gives back only what was added to it.
        let floor = self.continuing.as_ref().map_or(0, |(_, _, original)| *original);
        if !self.mode.is_drawing() || self.draft.len() <= floor || self.draft.pop().is_none() {
            return Vec::new();
        }
        if self.draft.is_empty() {
            self.cursor = None;
        }
        self.with_actions(Vec::new())
    }

    /// An id no feature has (`draw-N`).
    pub fn fresh_id(&mut self) -> String {
        loop {
            self.next_id += 1;
            let id = format!("draw-{}", self.next_id);
            if self.feature(&id).is_none() {
                return id;
            }
        }
    }

    fn finish_with(&mut self, geometry: DrawGeometry) -> Vec<DrawEvent> {
        let id = self.fresh_id();
        let feature = DrawFeature { id: id.clone(), geometry, properties: Map::new() };
        self.features.push(feature.clone());
        let mut events = vec![DrawEvent::Create(feature)];
        events.extend(self.change_mode(DrawMode::SimpleSelect));
        events.extend(self.set_selection(vec![id], Vec::new()));
        self.with_actions(events)
    }

    /// GL Draw's `trash`. Drawing: drops the shape being drawn, back to
    /// simple select ([`Self::remove_last_vertex`] takes back one vertex).
    /// Direct select: deletes the selected vertices (a line or ring left
    /// too short goes whole; the feature goes when nothing valid is left).
    /// Simple select: deletes the selected features.
    pub fn trash(&mut self) -> Vec<DrawEvent> {
        if self.mode.is_drawing() {
            return self.set_mode(DrawMode::SimpleSelect);
        }
        if matches!(self.mode, DrawMode::Static | DrawMode::Custom(_)) {
            return Vec::new();
        }
        if self.drag.is_some() {
            // Mid-drag the vertex paths are the drag's: not now.
            return Vec::new();
        }
        if self.mode == DrawMode::DirectSelect {
            let Some(id) = self.selected.first().cloned() else { return Vec::new() };
            let Some(position) = self.features.iter().position(|f| f.id == id) else { return Vec::new() };
            if self.points.is_empty() {
                return Vec::new();
            }
            let mut geometry = self.features[position].geometry.clone();
            // From the last path back, so a removal never shifts a path
            // still to come within its run. When a removal drops a whole
            // hole or part, the rest of that run's paths went with it: they
            // are skipped, or they would name the run that slid into its
            // place.
            let mut paths = self.points.clone();
            paths.sort();
            let mut gone = false;
            let mut dropped: Option<(usize, Option<usize>)> = None;
            for path in paths.into_iter().rev() {
                let in_dropped = dropped.is_some_and(|(part, ring)| path.part == part && ring.is_none_or(|r| path.ring == r));
                if in_dropped || geometry.position(path).is_none() {
                    continue;
                }
                match geometry.remove_position(path) {
                    Removal::Feature => {
                        gone = true;
                        break;
                    }
                    Removal::Part => {
                        // A hole (ring > 0 of a polygon kind) went alone;
                        // anything else took its whole part.
                        let hole = path.ring > 0;
                        dropped = Some((path.part, hole.then_some(path.ring)));
                    }
                    Removal::Position => {}
                }
            }
            if gone {
                let removed = self.features.remove(position);
                let mut events = vec![DrawEvent::Delete(vec![removed])];
                events.extend(self.select_quiet(Vec::new()));
                return self.with_actions(events);
            }
            self.features[position].geometry = geometry;
            let updated = self.features[position].clone();
            let mut events = vec![DrawEvent::Update { features: vec![updated], action: UpdateAction::ChangeCoordinates }];
            events.extend(self.set_selection(vec![id], Vec::new()));
            return self.with_actions(events);
        }
        let ids = self.selected.clone();
        self.delete(&ids)
    }

    /// Deletes features `ids` (GL Draw's `delete`), whatever is selected.
    pub fn delete(&mut self, ids: &[String]) -> Vec<DrawEvent> {
        if !ids.iter().any(|id| self.feature(id).is_some()) {
            return Vec::new();
        }
        // A drag on any of them ends first, announcing what it moved
        // (the others it carried keep their move).
        let mut events = Vec::new();
        if self.drag.as_ref().is_some_and(|d| ids.iter().any(|id| d.touches(id))) {
            events.extend(self.end_drag());
        }
        // A line being continued that goes: the continuation stops.
        if self.continuing().is_some_and(|c| ids.iter().any(|id| id == c)) {
            events.extend(self.change_mode(DrawMode::SimpleSelect));
        }
        let mut removed = Vec::new();
        for id in ids {
            if let Some(position) = self.features.iter().position(|f| &f.id == id) {
                removed.push(self.features.remove(position));
            }
        }
        events.push(DrawEvent::Delete(removed));
        if self.mode == DrawMode::DirectSelect && self.selected.first().is_some_and(|id| self.feature(id).is_none()) {
            events.extend(self.change_mode(DrawMode::SimpleSelect));
        }
        let keep: Vec<String> = self.selected.iter().filter(|id| self.feature(id).is_some()).cloned().collect();
        let points = self.points.clone();
        events.extend(self.set_selection(keep, points));
        self.with_actions(events)
    }

    /// Deletes every feature (GL Draw's `deleteAll`).
    pub fn delete_all(&mut self) -> Vec<DrawEvent> {
        let ids: Vec<String> = self.features.iter().map(|f| f.id.clone()).collect();
        self.delete(&ids)
    }

    /// Combines the selected features into one Multi* feature (GL Draw's
    /// `combineFeatures`): all Points or MultiPoints, all lines, or all
    /// polygons; two or more. The new feature takes the first one's
    /// properties and is selected.
    pub fn combine(&mut self) -> Vec<DrawEvent> {
        if !self.actions().combine {
            return Vec::new();
        }
        let deleted: Vec<DrawFeature> = self.selected.iter().filter_map(|id| self.feature(id).cloned()).collect();
        let Some(geometry) = DrawGeometry::combine(deleted.iter().map(|f| &f.geometry)) else { return Vec::new() };
        let properties = deleted[0].properties.clone();
        self.features.retain(|f| !deleted.iter().any(|d| d.id == f.id));
        let id = self.fresh_id();
        let created = DrawFeature { id: id.clone(), geometry, properties };
        self.features.push(created.clone());
        let mut events = vec![DrawEvent::Combine { created, deleted }];
        events.extend(self.set_selection(vec![id], Vec::new()));
        self.with_actions(events)
    }

    /// Splits the selected Multi* features into one feature per part (GL
    /// Draw's `uncombineFeatures`); each part keeps its feature's
    /// properties, and the parts are selected.
    pub fn uncombine(&mut self) -> Vec<DrawEvent> {
        if !self.actions().uncombine {
            return Vec::new();
        }
        let (mut created, mut deleted, mut selection) = (Vec::new(), Vec::new(), Vec::new());
        for id in self.selected.clone() {
            let Some(f) = self.feature(&id).cloned() else { continue };
            if !f.geometry.is_multi() {
                selection.push(id);
                continue;
            }
            for part in f.geometry.parts() {
                let new = DrawFeature { id: self.fresh_id(), geometry: part, properties: f.properties.clone() };
                selection.push(new.id.clone());
                created.push(new);
            }
            self.features.retain(|x| x.id != f.id);
            deleted.push(f);
        }
        self.features.extend(created.iter().cloned());
        let mut events = vec![DrawEvent::Uncombine { created, deleted }];
        events.extend(self.set_selection(selection, Vec::new()));
        self.with_actions(events)
    }

    /// Inserts a vertex at the midpoint of the edge starting at `path` of
    /// `feature`: `Update`, and the new vertex's path.
    fn insert_vertex(&mut self, feature: &str, path: CoordPath) -> (Vec<DrawEvent>, Option<CoordPath>) {
        let Some(f) = self.features.iter_mut().find(|f| f.id == feature) else { return (Vec::new(), None) };
        match f.geometry.insert_midpoint(path) {
            Some(inserted) => {
                (vec![DrawEvent::Update { features: vec![f.clone()], action: UpdateAction::ChangeCoordinates }], Some(inserted))
            }
            None => (Vec::new(), None),
        }
    }

    /// A press on `target` started a drag at `at`. [`Self::dragging`] says
    /// afterwards whether the editor took it (a drawing mode, or a target
    /// that is not one of its features, does not).
    ///
    /// Simple select: a selected feature drags every selected feature; a
    /// vertex handle enters direct select and drags that vertex. Direct
    /// select: a selected vertex drags every selected vertex, another
    /// vertex drags alone, a midpoint inserts a vertex and drags it, the
    /// feature's body moves the feature.
    pub fn drag_start(&mut self, target: &DrawTarget, at: LonLat) -> Vec<DrawEvent> {
        if !matches!(self.mode, DrawMode::SimpleSelect | DrawMode::DirectSelect) {
            return Vec::new();
        }
        let mut events = Vec::new();
        match target {
            // Direct select with vertices selected: dragging the feature's
            // body drags those vertices (GL Draw's direct_select `onDrag`).
            DrawTarget::Feature(id)
                if self.mode == DrawMode::DirectSelect && self.selected.first() == Some(id) && !self.points.is_empty() =>
            {
                self.drag = Some(DragOp::Points { feature: id.clone(), paths: self.points.clone(), last: at });
            }
            DrawTarget::Feature(id) if self.feature(id).is_some() => {
                let ids = if self.mode == DrawMode::SimpleSelect && self.is_selected(id) {
                    self.selected.clone()
                } else if self.mode == DrawMode::DirectSelect && self.selected.first() == Some(id) {
                    vec![id.clone()]
                } else {
                    events.extend(self.select_quiet(vec![id.clone()]));
                    vec![id.clone()]
                };
                self.drag = Some(DragOp::Features { ids, last: at });
            }
            DrawTarget::Vertex { feature, path } if self.feature(feature).is_some_and(|f| f.geometry.position(*path).is_some()) => {
                let paths = if self.direct_feature().is_some_and(|f| &f.id == feature) && self.points.contains(path) {
                    self.points.clone()
                } else {
                    events.extend(self.direct_quiet(feature, vec![*path]));
                    vec![*path]
                };
                let from = self.feature(feature).and_then(|f| f.geometry.position(*path)).unwrap_or(at);
                self.drag = Some(DragOp::Points { feature: feature.clone(), paths, last: from });
            }
            DrawTarget::Midpoint { feature, path } => {
                // Inserted now, announced with the drag's end.
                if self.direct_feature().map(|f| f.id.as_str()) != Some(feature.as_str()) {
                    events.extend(self.direct_quiet(feature, Vec::new()));
                }
                let (_, Some(new_path)) = self.insert_vertex(feature, *path) else { return events };
                events.extend(self.set_selection(vec![feature.clone()], vec![new_path]));
                let from = self.feature(feature).and_then(|f| f.geometry.position(new_path)).unwrap_or(at);
                self.drag = Some(DragOp::Points { feature: feature.clone(), paths: vec![new_path], last: from });
            }
            _ => return events,
        }
        events.extend(self.drag_to(at));
        self.with_actions(events)
    }

    /// The drag moved to `at`. Returns nothing: the change is announced
    /// once, at [`Self::drag_end`].
    pub fn drag_to(&mut self, at: LonLat) -> Vec<DrawEvent> {
        let Some(drag) = self.drag.clone() else { return Vec::new() };
        let last = match &drag {
            DragOp::Points { last, .. } | DragOp::Features { last, .. } => *last,
        };
        let (dx, dy) = (at[0] - last[0], at[1] - last[1]);
        // Every position the drag moves, to clamp the whole move at once: a
        // shape pushed against the map's edge stops there instead of being
        // squashed vertex by vertex.
        let moved: Vec<LonLat> = match &drag {
            DragOp::Points { feature, paths, .. } => {
                self.feature(feature).map(|f| paths.iter().filter_map(|p| f.geometry.position(*p)).collect()).unwrap_or_default()
            }
            DragOp::Features { ids, .. } => ids.iter().filter_map(|id| self.feature(id)).flat_map(|f| f.geometry.positions()).collect(),
        };
        let (low, high) = moved.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v[1]), hi.max(v[1])));
        // A shape taller than the map (a whole-world polygon loaded from
        // GeoJSON) has no room: it moves sideways only. `f64::clamp` would
        // panic on bounds the wrong way round.
        let (down, up) = (-MAX_LAT - low, MAX_LAT - high);
        let dy = if down <= up && dy.is_finite() { dy.clamp(down, up) } else { 0.0 };
        let dx = if dx.is_finite() { dx } else { 0.0 };
        match &drag {
            DragOp::Points { feature, paths, .. } => {
                if let Some(f) = self.features.iter_mut().find(|f| &f.id == feature) {
                    for path in paths {
                        if let Some(v) = f.geometry.position_mut(*path) {
                            v[0] += dx;
                            v[1] += dy;
                        }
                    }
                }
            }
            DragOp::Features { ids, .. } => {
                for f in self.features.iter_mut().filter(|f| ids.contains(&f.id)) {
                    f.geometry.for_each_position_mut(|v| {
                        v[0] += dx;
                        v[1] += dy;
                    });
                }
            }
        }
        // Only as far as the shape went: the cursor past the edge does not
        // bank latitude to spend on the way back.
        let last = [last[0] + dx, last[1] + dy];
        self.drag = Some(match drag {
            DragOp::Points { feature, paths, .. } => DragOp::Points { feature, paths, last },
            DragOp::Features { ids, .. } => DragOp::Features { ids, last },
        });
        Vec::new()
    }

    /// The drag ended at `at`: `Update` for what it moved.
    pub fn drag_end(&mut self, at: LonLat) -> Vec<DrawEvent> {
        self.drag_to(at);
        self.end_drag()
    }

    /// Ends a drag in progress where it is: `Update` for what it moved.
    fn end_drag(&mut self) -> Vec<DrawEvent> {
        let (ids, action) = match self.drag.take() {
            Some(DragOp::Points { feature, .. }) => (vec![feature], UpdateAction::ChangeCoordinates),
            Some(DragOp::Features { ids, .. }) => (ids, UpdateAction::Move),
            None => return Vec::new(),
        };
        let features: Vec<DrawFeature> = ids.iter().filter_map(|id| self.feature(id).cloned()).collect();
        if features.is_empty() {
            return Vec::new();
        }
        vec![DrawEvent::Update { features, action }]
    }
}

/// Whether `geometry` touches the quad (a screen box's ground corners): a
/// position inside it, an edge crossing it, or the quad inside a polygon.
fn touches_quad(geometry: &DrawGeometry, quad: &[LonLat; 4]) -> bool {
    let quad_ring = quad.to_vec();
    for run in geometry.sequences() {
        let v = run.positions;
        if v.iter().any(|p| inside_ring(*p, &quad_ring)) {
            return true;
        }
        if !run.point {
            let edges = if run.closed { v.len() } else { v.len().saturating_sub(1) };
            for i in 0..edges {
                let (a, b) = (v[i], v[(i + 1) % v.len()]);
                for j in 0..4 {
                    if segments_cross(a, b, quad[j], quad[(j + 1) % 4]) {
                        return true;
                    }
                }
            }
        }
    }
    // The box wholly inside a polygon's exterior (and not in a hole).
    let polygons: Vec<Vec<&[LonLat]>> = match geometry {
        DrawGeometry::Polygon(rings) => vec![rings.iter().map(Vec::as_slice).collect()],
        DrawGeometry::MultiPolygon(parts) => parts.iter().map(|rings| rings.iter().map(Vec::as_slice).collect()).collect(),
        _ => Vec::new(),
    };
    polygons.iter().any(|rings| {
        rings.first().is_some_and(|outer| inside_ring(quad[0], outer)) && !rings.iter().skip(1).any(|hole| inside_ring(quad[0], hole))
    })
}

/// Distance in pixels from `p` to segment `ab`.
fn segment_distance(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    (p.0 - (a.0 + t * dx)).hypot(p.1 - (a.1 + t * dy))
}

/// Ray casting, in lon/lat.
fn inside_ring(p: LonLat, ring: &[LonLat]) -> bool {
    let mut inside = false;
    let n = ring.len();
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + n - 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
    }
    inside
}

/// Whether segments `ab` and `cd` cross properly (a touch at an end does
/// not count: a box edge exactly along a shape's edge is measure zero).
fn segments_cross(a: LonLat, b: LonLat, c: LonLat, d: LonLat) -> bool {
    let orient = |p: LonLat, q: LonLat, r: LonLat| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let (d1, d2, d3, d4) = (orient(c, d, a), orient(c, d, b), orient(a, b, c), orient(a, b, d));
    ((d1 > 0.0) != (d2 > 0.0) && d1 != 0.0 && d2 != 0.0) && ((d3 > 0.0) != (d4 > 0.0) && d3 != 0.0 && d4 != 0.0)
}

/// The point halfway between `a` and `b` (in lon/lat: fine at the sizes an
/// edited edge has on screen).
fn midpoint(a: LonLat, b: LonLat) -> LonLat {
    [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(id: &str, geometry: DrawGeometry) -> DrawFeature {
        DrawFeature { id: id.into(), geometry, properties: Map::new() }
    }

    fn tri(x: f64) -> DrawGeometry {
        DrawGeometry::polygon(vec![[x, 0.0], [x + 1.0, 0.0], [x + 1.0, 1.0]])
    }

    fn polygon_drawn(state: &mut DrawState) -> String {
        state.set_mode(DrawMode::DrawPolygon);
        for at in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]] {
            state.click(at, None, false);
        }
        let events = state.click([0.0, 0.0], Some(DrawTarget::Vertex { feature: DRAFT_ID.into(), path: CoordPath::at(0) }), false);
        let Some(DrawEvent::Create(f)) = events.first() else { panic!("{events:?}") };
        f.id.clone()
    }

    fn update_of(events: &[DrawEvent]) -> Option<(&[DrawFeature], UpdateAction)> {
        events.iter().find_map(|e| match e {
            DrawEvent::Update { features, action } => Some((features.as_slice(), *action)),
            _ => None,
        })
    }

    #[test]
    fn a_polygon_is_drawn_by_clicks_and_closed_on_its_first_vertex() {
        let mut state = DrawState::new();
        let id = polygon_drawn(&mut state);
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
        assert_eq!(state.selected_ids(), std::slice::from_ref(&id), "the new shape comes back selected");
        assert_eq!(state.feature(&id).unwrap().geometry, tri(0.0));
        let json = state.feature(&id).unwrap().geometry.to_geojson();
        assert_eq!(json["coordinates"][0].as_array().unwrap().len(), 4, "GeoJSON closes the ring");
    }

    #[test]
    fn a_double_click_finishes_a_line_without_a_repeated_vertex() {
        let mut state = DrawState::new();
        state.set_mode(DrawMode::DrawLineString);
        state.click([0.0, 0.0], None, false);
        state.click([1.0, 1.0], None, false);
        state.click([1.0, 1.0], None, false);
        let events = state.double_click([1.0, 1.0]);
        let Some(DrawEvent::Create(f)) = events.first() else { panic!("{events:?}") };
        assert_eq!(f.geometry, DrawGeometry::LineString(vec![[0.0, 0.0], [1.0, 1.0]]));
    }

    #[test]
    fn too_few_vertices_is_no_shape() {
        let mut state = DrawState::new();
        state.set_mode(DrawMode::DrawPolygon);
        state.click([0.0, 0.0], None, false);
        state.click([1.0, 0.0], None, false);
        let events = state.finish();
        assert!(events.iter().all(|e| !matches!(e, DrawEvent::Create(_))), "{events:?}");
        assert!(state.features().is_empty());
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
    }

    #[test]
    fn a_polygon_also_finishes_on_its_last_vertex_and_never_stacks_vertices() {
        let mut state = DrawState::new();
        state.set_mode(DrawMode::DrawPolygon);
        for at in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]] {
            state.click(at, None, false);
        }
        assert!(state.click([1.0, 0.0], Some(DrawTarget::Vertex { feature: DRAFT_ID.into(), path: CoordPath::at(1) }), false).is_empty());
        assert_eq!(state.draft().len(), 3, "a click on a middle vertex adds nothing");
        let events = state.click([1.0, 1.0], Some(DrawTarget::Vertex { feature: DRAFT_ID.into(), path: CoordPath::at(2) }), false);
        assert!(matches!(events.first(), Some(DrawEvent::Create(_))), "{events:?}");
    }

    #[test]
    fn a_click_on_the_one_selected_feature_enters_direct_select_and_escape_leaves_it() {
        let mut state = DrawState::new();
        let id = polygon_drawn(&mut state);
        let events = state.click([0.5, 0.2], Some(DrawTarget::Feature(id.clone())), false);
        assert!(events.contains(&DrawEvent::ModeChange(DrawMode::DirectSelect)), "{events:?}");
        assert_eq!(state.direct_feature().map(|f| f.id.clone()), Some(id.clone()));
        state.cancel();
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
        assert_eq!(state.selected_ids(), std::slice::from_ref(&id), "Escape keeps the feature selected");
        state.cancel();
        assert_eq!(state.selected_ids(), [id], "Escape in simple select changes nothing (GL Draw)");
    }

    #[test]
    fn shift_click_adds_and_removes_and_a_drag_moves_every_selected_feature() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", tri(0.0)), f("b", tri(5.0)), f("c", tri(10.0))]);
        state.click([0.5, 0.2], Some(DrawTarget::Feature("a".into())), false);
        state.click([5.5, 0.2], Some(DrawTarget::Feature("b".into())), true);
        state.click([10.5, 0.2], Some(DrawTarget::Feature("c".into())), true);
        state.click([10.5, 0.2], Some(DrawTarget::Feature("c".into())), true);
        assert_eq!(state.selected_ids(), ["a".to_string(), "b".into()]);
        state.drag_start(&DrawTarget::Feature("b".into()), [5.5, 0.2]);
        let events = state.drag_end([6.5, 0.2]);
        let (moved, action) = update_of(&events).unwrap();
        assert_eq!(action, UpdateAction::Move);
        assert_eq!(moved.len(), 2);
        assert_eq!(state.feature("a").unwrap().geometry.vertices()[0], [1.0, 0.0]);
        assert_eq!(state.feature("c").unwrap().geometry.vertices()[0], [10.0, 0.0], "c was not selected");
    }

    #[test]
    fn a_box_adds_what_it_touches_to_the_selection() {
        let mut state = DrawState::new();
        state.set_features(vec![
            f("in", tri(0.0)),
            f("crossed", DrawGeometry::LineString(vec![[-5.0, 3.0], [5.0, 3.0]])),
            f("around", DrawGeometry::polygon(vec![[-50.0, -50.0], [50.0, -50.0], [50.0, 50.0], [-50.0, 50.0]])),
            f("out", tri(20.0)),
        ]);
        let quad = [[-1.0, -1.0], [4.0, -1.0], [4.0, 4.0], [-1.0, 4.0]];
        assert!(state.box_select(Some(quad), false).is_empty());
        assert_eq!(state.selection_box(), Some(quad));
        state.box_select(Some(quad), true);
        assert_eq!(state.selection_box(), None);
        let mut ids = state.selected_ids().to_vec();
        ids.sort();
        assert_eq!(ids, ["around", "crossed", "in"]);
    }

    #[test]
    fn direct_select_drags_every_selected_vertex_together() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", DrawGeometry::polygon(vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]))]);
        state.direct_select("a", vec![CoordPath::at(1)]);
        state.click([4.0, 4.0], Some(DrawTarget::Vertex { feature: "a".into(), path: CoordPath::at(2) }), true);
        assert_eq!(state.selected_points(), [CoordPath::at(1), CoordPath::at(2)]);
        state.drag_start(&DrawTarget::Vertex { feature: "a".into(), path: CoordPath::at(2) }, [4.0, 4.0]);
        let events = state.drag_end([5.0, 4.5]);
        assert_eq!(update_of(&events).map(|(_, a)| a), Some(UpdateAction::ChangeCoordinates));
        assert_eq!(state.feature("a").unwrap().geometry.vertices(), &[[0.0, 0.0], [5.0, 0.5], [5.0, 4.5], [0.0, 4.0]]);
    }

    #[test]
    fn a_vertex_drag_from_simple_select_enters_direct_select_on_that_vertex() {
        let mut state = DrawState::new();
        let id = polygon_drawn(&mut state);
        state.drag_start(&DrawTarget::Vertex { feature: id.clone(), path: CoordPath::at(1) }, [1.0, 0.0]);
        assert_eq!(state.mode(), DrawMode::DirectSelect);
        assert!(state.drag_to([2.0, 0.5]).is_empty(), "nothing announced mid-drag");
        state.drag_end([2.0, 0.5]);
        assert_eq!(state.feature(&id).unwrap().geometry.vertices()[1], [2.0, 0.5]);
    }

    #[test]
    fn dragging_a_midpoint_inserts_a_vertex_there() {
        let mut state = DrawState::new();
        let id = polygon_drawn(&mut state);
        // Between vertex 2 and vertex 0: the polygon's closing edge.
        state.drag_start(&DrawTarget::Midpoint { feature: id.clone(), path: CoordPath::at(2) }, [0.5, 0.5]);
        state.drag_end([0.2, 0.8]);
        assert_eq!(state.feature(&id).unwrap().geometry.vertices(), &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.2, 0.8]]);
    }

    #[test]
    fn trash_in_direct_select_deletes_the_selected_vertices_then_the_feature() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", DrawGeometry::polygon(vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [-1.0, 2.0]]))]);
        state.direct_select("a", vec![CoordPath::at(1), CoordPath::at(3)]);
        let events = state.trash();
        assert_eq!(update_of(&events).map(|(f, _)| f[0].geometry.vertices().len()), Some(3));
        assert!(state.trash().is_empty(), "no vertex selected: GL Draw's trash does nothing");
        state.direct_select("a", vec![CoordPath::at(0)]);
        let events = state.trash();
        assert!(matches!(events.first(), Some(DrawEvent::Delete(gone)) if gone[0].id == "a"), "{events:?}");
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
    }

    #[test]
    fn trash_in_simple_select_deletes_every_selected_feature_in_one_event() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", tri(0.0)), f("b", tri(5.0)), f("c", tri(10.0))]);
        state.select(vec!["a".into(), "c".into()]);
        let events = state.trash();
        assert!(matches!(events.first(), Some(DrawEvent::Delete(gone)) if gone.len() == 2), "{events:?}");
        assert_eq!(state.features().len(), 1);
        assert!(state.selected_ids().is_empty());
    }

    #[test]
    fn combine_and_uncombine_round_trip_and_announce_actions() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", tri(0.0)), f("b", tri(5.0)), f("l", DrawGeometry::LineString(vec![[0.0, 9.0], [1.0, 9.0]]))]);
        let events = state.select(vec!["a".into(), "b".into()]);
        assert!(events.contains(&DrawEvent::Actionable(Actions { trash: true, combine: true, uncombine: false })), "{events:?}");
        let events = state.combine();
        let Some(DrawEvent::Combine { created, deleted }) = events.first() else { panic!("{events:?}") };
        assert_eq!(deleted.len(), 2);
        assert!(matches!(&created.geometry, DrawGeometry::MultiPolygon(p) if p.len() == 2));
        assert_eq!(state.selected_ids(), std::slice::from_ref(&created.id));
        assert!(state.actions().uncombine && !state.actions().combine);
        let events = state.uncombine();
        let Some(DrawEvent::Uncombine { created, .. }) = events.first() else { panic!("{events:?}") };
        assert_eq!(created.len(), 2);
        assert_eq!(state.features().len(), 3);
        state.select(vec!["l".into(), created[0].id.clone()]);
        assert!(!state.actions().combine, "a line and a polygon do not combine");
    }

    #[test]
    fn a_mode_change_mid_drag_announces_what_the_drag_moved() {
        let mut state = DrawState::new();
        let id = polygon_drawn(&mut state);
        state.drag_start(&DrawTarget::Vertex { feature: id.clone(), path: CoordPath::at(1) }, [1.0, 0.0]);
        state.drag_to([3.0, 0.0]);
        assert!(state.trash().is_empty(), "no delete mid-drag");
        let events = state.set_mode(DrawMode::DrawLineString);
        assert!(matches!(update_of(&events), Some((f, _)) if f[0].geometry.vertices()[1] == [3.0, 0.0]), "{events:?}");
        assert!(!state.dragging());
    }

    #[test]
    fn loaded_features_need_enough_vertices_and_unique_ids() {
        let mut state = DrawState::new();
        state.set_features(vec![
            f("a", DrawGeometry::polygon(vec![[0.0, 0.0], [1.0, 0.0]])),
            f("b", DrawGeometry::LineString(vec![[0.0, 0.0], [1.0, 0.0]])),
            f("b", DrawGeometry::Point([2.0, 2.0])),
        ]);
        let ids: Vec<&str> = state.features().iter().map(|f| f.id.as_str()).collect();
        assert_eq!(ids, ["b", "b-2"]);
    }

    #[test]
    fn a_shape_dragged_against_the_map_edge_stops_whole() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", DrawGeometry::polygon(vec![[0.0, 80.0], [1.0, 80.0], [1.0, 84.0]]))]);
        state.select(vec!["a".into()]);
        state.drag_start(&DrawTarget::Feature("a".into()), [0.5, 82.0]);
        state.drag_end([0.5, 120.0]);
        let v = state.feature("a").unwrap().geometry.vertices().to_vec();
        assert!((v[2][1] - MAX_LAT).abs() < 1e-9 && (v[2][1] - v[0][1] - 4.0).abs() < 1e-9, "{v:?}");
    }

    #[test]
    fn a_shape_taller_than_the_map_moves_sideways_without_panicking() {
        let mut state = DrawState::new();
        let world = serde_json::json!({"type": "Polygon", "coordinates": [[[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]]});
        state.set_features(vec![f("w", DrawGeometry::from_geojson(&world).unwrap())]);
        state.drag_start(&DrawTarget::Feature("w".into()), [0.0, 0.0]);
        state.drag_end([10.0, 20.0]);
        assert_eq!(state.feature("w").unwrap().geometry.vertices()[0], [-170.0, -90.0]);
    }

    #[test]
    fn handle_ids_round_trip_with_colons_in_the_feature_id() {
        for target in [
            DrawTarget::Vertex { feature: "zone:a:b".into(), path: CoordPath::new(1, 2, 7) },
            DrawTarget::Midpoint { feature: "x".into(), path: CoordPath::at(0) },
        ] {
            assert_eq!(DrawTarget::from_handle_id(&target.handle_id()), Some(target));
        }
        assert_eq!(DrawTarget::from_handle_id("plain"), None);
    }

    #[test]
    fn geojson_polygons_load_open_and_keep_their_holes() {
        let g = serde_json::json!({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]], [[0.2, 0.2], [0.3, 0.2], [0.3, 0.3], [0.2, 0.2]]]});
        let geometry = DrawGeometry::from_geojson(&g).unwrap();
        assert_eq!(geometry, DrawGeometry::Polygon(vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], vec![[0.2, 0.2], [0.3, 0.2], [0.3, 0.3]]]));
        assert_eq!(geometry.to_geojson(), serde_json::json!({"type": "Polygon", "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]], [[0.2, 0.2], [0.3, 0.2], [0.3, 0.3], [0.2, 0.2]]]}));
    }

    #[test]
    fn every_multi_geometry_round_trips_through_geojson() {
        for g in [
            serde_json::json!({"type": "MultiPoint", "coordinates": [[0.0, 0.0], [1.0, 1.0]]}),
            serde_json::json!({"type": "MultiLineString", "coordinates": [[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]}),
            serde_json::json!({"type": "MultiPolygon", "coordinates": [
                [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
                [[[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 5.0]], [[5.2, 5.1], [5.8, 5.1], [5.8, 5.7], [5.2, 5.1]]]
            ]}),
        ] {
            let geometry = DrawGeometry::from_geojson(&g).unwrap();
            assert!(geometry.is_valid(), "{g}");
            assert_eq!(geometry.to_geojson(), g);
        }
        assert_eq!(DrawGeometry::from_geojson(&serde_json::json!({"type": "GeometryCollection", "geometries": []})), None);
    }

    #[test]
    fn coord_paths_reach_every_part_and_ring() {
        let g = DrawGeometry::MultiPolygon(vec![
            vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]],
            vec![vec![[5.0, 5.0], [6.0, 5.0], [6.0, 6.0]], vec![[5.2, 5.1], [5.8, 5.1], [5.8, 5.7]]],
        ]);
        assert_eq!(g.position(CoordPath::new(1, 1, 2)), Some([5.8, 5.7]));
        assert_eq!(g.position(CoordPath::new(2, 0, 0)), None);
        assert_eq!(g.sequences().len(), 3);
        assert_eq!("1.1.2".parse::<CoordPath>(), Ok(CoordPath::new(1, 1, 2)));
        assert_eq!(CoordPath::new(1, 1, 2).to_string(), "1.1.2");
        assert!("1.1".parse::<CoordPath>().is_err() && "1.1.2.3".parse::<CoordPath>().is_err());
        let mp = DrawGeometry::MultiPoint(vec![[0.0, 0.0], [3.0, 3.0]]);
        assert_eq!(mp.position(CoordPath::new(1, 0, 0)), Some([3.0, 3.0]));
    }

    fn holed() -> DrawState {
        let mut state = DrawState::new();
        state.set_features(vec![f(
            "z",
            DrawGeometry::Polygon(vec![vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], vec![[2.0, 2.0], [4.0, 2.0], [4.0, 4.0]]]),
        )]);
        state
    }

    #[test]
    fn a_hole_vertex_drags_and_a_hole_midpoint_inserts() {
        let mut state = holed();
        state.drag_start(&DrawTarget::Vertex { feature: "z".into(), path: CoordPath::new(0, 1, 2) }, [4.0, 4.0]);
        let events = state.drag_end([5.0, 5.0]);
        assert!(update_of(&events).is_some(), "{events:?}");
        let g = &state.feature("z").unwrap().geometry;
        assert_eq!(g.position(CoordPath::new(0, 1, 2)), Some([5.0, 5.0]));
        assert_eq!(g.vertices().len(), 4, "the exterior did not move");
        state.click([3.0, 2.0], Some(DrawTarget::Midpoint { feature: "z".into(), path: CoordPath::new(0, 1, 0) }), false);
        assert_eq!(state.feature("z").unwrap().geometry.position(CoordPath::new(0, 1, 1)), Some([3.0, 2.0]));
        assert_eq!(state.selected_points(), [CoordPath::new(0, 1, 1)]);
    }

    #[test]
    fn deleting_a_vertex_of_a_minimal_hole_drops_the_hole_not_the_polygon() {
        let mut state = holed();
        state.direct_select("z", vec![CoordPath::new(0, 1, 0)]);
        let events = state.trash();
        assert!(update_of(&events).is_some(), "{events:?}");
        assert_eq!(state.feature("z").unwrap().geometry.sequences().len(), 1, "the hole went");
    }

    #[test]
    fn a_multi_part_vertex_delete_drops_the_part_and_a_body_drag_moves_all_parts() {
        let mut state = DrawState::new();
        state.set_features(vec![f("m", DrawGeometry::MultiLineString(vec![vec![[0.0, 0.0], [1.0, 0.0]], vec![[5.0, 5.0], [6.0, 5.0], [7.0, 5.0]]]))]);
        state.drag_start(&DrawTarget::Feature("m".into()), [0.0, 0.0]);
        state.drag_end([1.0, 1.0]);
        assert_eq!(state.feature("m").unwrap().geometry.position(CoordPath::new(1, 0, 2)), Some([8.0, 6.0]));
        state.direct_select("m", vec![CoordPath::new(0, 0, 1)]);
        state.trash();
        assert_eq!(state.feature("m").unwrap().geometry, DrawGeometry::MultiLineString(vec![vec![[6.0, 6.0], [7.0, 6.0], [8.0, 6.0]]]));
    }

    #[test]
    fn invalid_loaded_geometries_are_skipped_and_add_refuses_them() {
        let mut state = DrawState::new();
        state.set_features(vec![
            f("hole-too-short", DrawGeometry::Polygon(vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], vec![[0.2, 0.2], [0.3, 0.2]]])),
            f("empty-multi", DrawGeometry::MultiPolygon(vec![])),
            f("ok", DrawGeometry::MultiPoint(vec![[0.0, 0.0]])),
        ]);
        let ids: Vec<&str> = state.features().iter().map(|f| f.id.as_str()).collect();
        assert_eq!(ids, ["ok"]);
        assert!(state.add(f("bad", DrawGeometry::MultiPoint(vec![]))).is_none());
    }

    #[test]
    fn a_path_the_geometry_lacks_is_never_selected() {
        let mut state = holed();
        state.direct_select("z", vec![CoordPath::new(0, 5, 0)]);
        assert!(state.selected_points().is_empty());
        state.direct_select("z", vec![CoordPath::new(0, 1, 0)]);
        assert!(state.add(f("z", tri(0.0))).is_some());
        assert!(state.selected_points().is_empty(), "replacing the feature drops its stale paths");
    }

    #[test]
    fn a_point_cannot_be_direct_selected() {
        let mut state = DrawState::new();
        state.set_features(vec![f("p", DrawGeometry::Point([1.0, 1.0]))]);
        assert!(state.direct_select("p", Vec::new()).is_empty());
        state.click([1.0, 1.0], Some(DrawTarget::Feature("p".into())), false);
        state.click([1.0, 1.0], Some(DrawTarget::Feature("p".into())), false);
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
    }

    #[test]
    fn trashing_several_vertices_never_reaches_the_run_that_slid_into_a_dropped_one() {
        let mut state = DrawState::new();
        state.set_features(vec![f("m", DrawGeometry::MultiLineString(vec![vec![[0.0, 0.0], [1.0, 0.0]], vec![[5.0, 5.0], [6.0, 5.0]]]))]);
        state.direct_select("m", vec![CoordPath::new(0, 0, 0), CoordPath::new(0, 0, 1)]);
        let events = state.trash();
        assert!(update_of(&events).is_some(), "{events:?}");
        assert_eq!(state.feature("m").unwrap().geometry, DrawGeometry::MultiLineString(vec![vec![[5.0, 5.0], [6.0, 5.0]]]));

        let mut state = DrawState::new();
        let part = |x: f64| vec![vec![[x, 0.0], [x + 1.0, 0.0], [x + 1.0, 1.0]]];
        state.set_features(vec![f("p", DrawGeometry::MultiPolygon(vec![part(0.0), part(5.0)]))]);
        state.direct_select("p", vec![CoordPath::new(0, 0, 0), CoordPath::new(0, 0, 2)]);
        state.trash();
        assert_eq!(state.feature("p").unwrap().geometry, DrawGeometry::MultiPolygon(vec![part(5.0)]), "part 1 untouched");

        let mut state = holed();
        let _ = state.add(f("z", DrawGeometry::Polygon(vec![
            vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
            vec![[2.0, 2.0], [4.0, 2.0], [4.0, 4.0]],
            vec![[6.0, 6.0], [8.0, 6.0], [8.0, 8.0]],
        ])));
        state.direct_select("z", vec![CoordPath::new(0, 1, 0), CoordPath::new(0, 1, 1)]);
        state.trash();
        let g = &state.feature("z").unwrap().geometry;
        assert_eq!(g.sequences().len(), 2, "hole 1 went whole");
        assert_eq!(g.position(CoordPath::new(0, 1, 0)), Some([6.0, 6.0]), "hole 2 kept every vertex");
    }

    #[test]
    fn a_click_off_the_direct_feature_goes_back_to_simple_select_with_nothing() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", tri(0.0)), f("b", tri(5.0))]);
        state.direct_select("a", vec![CoordPath::at(0)]);
        state.click([5.5, 0.2], Some(DrawTarget::Feature("b".into())), false);
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
        assert!(state.selected_ids().is_empty());
    }

    #[test]
    fn a_body_drag_in_direct_select_drags_the_selected_vertices() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", DrawGeometry::polygon(vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]))]);
        state.direct_select("a", vec![CoordPath::at(2)]);
        state.drag_start(&DrawTarget::Feature("a".into()), [2.0, 2.0]);
        let events = state.drag_end([3.0, 2.0]);
        assert_eq!(update_of(&events).map(|(_, a)| a), Some(UpdateAction::ChangeCoordinates));
        assert_eq!(state.feature("a").unwrap().geometry.vertices(), &[[0.0, 0.0], [4.0, 0.0], [5.0, 4.0], [0.0, 4.0]]);
    }

    #[test]
    fn trash_while_drawing_drops_the_shape_and_backspace_takes_one_vertex() {
        let mut state = DrawState::new();
        state.set_mode(DrawMode::DrawLineString);
        state.click([0.0, 0.0], None, false);
        state.click([1.0, 0.0], None, false);
        state.pointer_move([2.0, 0.0]);
        assert!(state.remove_last_vertex().is_empty(), "one vertex left: still something to trash");
        assert_eq!(state.draft(), &[[0.0, 0.0]]);
        let events = state.remove_last_vertex();
        assert!(events.contains(&DrawEvent::Actionable(Actions::default())), "nothing left to trash: {events:?}");
        assert_eq!(state.cursor(), None, "no stale edge to the cursor");
        state.click([0.0, 0.0], None, false);
        let events = state.trash();
        assert!(events.contains(&DrawEvent::ModeChange(DrawMode::SimpleSelect)), "{events:?}");
        assert!(state.draft().is_empty() && state.features().is_empty());
    }

    #[test]
    fn selection_drops_repeated_ids_and_a_mode_jump_announces_once() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", tri(0.0)), f("b", tri(5.0))]);
        state.select(vec!["a".into(), "b".into(), "a".into()]);
        assert_eq!(state.selected_ids(), ["a".to_string(), "b".into()]);
        state.set_mode(DrawMode::DrawPolygon);
        let events = state.direct_select("a", vec![CoordPath::at(1)]);
        let count = |pred: fn(&DrawEvent) -> bool| events.iter().filter(|e| pred(e)).count();
        assert_eq!(count(|e| matches!(e, DrawEvent::ModeChange(DrawMode::DirectSelect))), 1, "{events:?}");
        assert_eq!(count(|e| matches!(e, DrawEvent::SelectionChange { .. })), 1, "{events:?}");
        assert!(count(|e| matches!(e, DrawEvent::Actionable(_))) <= 1, "{events:?}");
    }

    #[test]
    fn a_line_continues_from_either_end_and_cancel_leaves_it() {
        let line = || f("l", DrawGeometry::LineString(vec![[0.0, 0.0], [1.0, 0.0]]));
        let mut state = DrawState::new();
        state.set_features(vec![line()]);
        state.continue_line("l", LineEnd::End);
        assert_eq!(state.mode(), DrawMode::DrawLineString);
        assert_eq!(state.continuing(), Some("l"));
        state.click([2.0, 0.0], None, false);
        let events = state.finish();
        assert!(events.iter().all(|e| !matches!(e, DrawEvent::Create(_))), "{events:?}");
        assert_eq!(state.feature("l").unwrap().geometry, DrawGeometry::LineString(vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]));
        assert_eq!(state.selected_ids(), ["l".to_string()]);

        state.continue_line("l", LineEnd::Start);
        state.click([-1.0, 0.0], None, false);
        state.finish();
        assert_eq!(state.feature("l").unwrap().geometry.vertices(), &[[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], "direction kept");

        state.set_features(vec![line()]);
        state.continue_line("l", LineEnd::End);
        state.click([9.0, 9.0], None, false);
        state.cancel();
        assert_eq!(state.feature("l").unwrap().geometry, line().geometry);
        assert_eq!(state.continuing(), None);
        assert!(state.continue_line("nope", LineEnd::End).is_empty());
    }

    #[test]
    fn set_replaces_the_whole_collection_and_properties_can_change() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", tri(0.0)), f("b", tri(5.0))]);
        state.select(vec!["a".into(), "b".into()]);
        let events = state.set(vec![f("b", tri(6.0)), f("c", tri(9.0))]);
        assert!(matches!(events.first(), Some(DrawEvent::Delete(gone)) if gone.len() == 1 && gone[0].id == "a"), "{events:?}");
        let ids: Vec<&str> = state.features().iter().map(|f| f.id.as_str()).collect();
        assert_eq!(ids, ["b", "c"]);
        assert_eq!(state.selected_ids(), ["b".to_string()]);
        assert!(state.set_feature_property("c", "name", serde_json::json!("Zone C")));
        assert_eq!(state.feature("c").unwrap().properties["name"], "Zone C");
        assert!(!state.set_feature_property("zz", "name", serde_json::json!(1)));
    }

    #[test]
    fn feature_ids_at_finds_points_lines_and_insides_but_not_holes() {
        let mut state = DrawState::new();
        state.set_features(vec![
            f("ring", DrawGeometry::Polygon(vec![vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]], vec![[40.0, 40.0], [60.0, 40.0], [60.0, 60.0], [40.0, 60.0]]])),
            f("line", DrawGeometry::LineString(vec![[0.0, 200.0], [100.0, 200.0]])),
            f("pt", DrawGeometry::Point([10.0, 10.0])),
        ]);
        let project = |p: LonLat| Some((p[0] as f32, p[1] as f32));
        assert_eq!(state.feature_ids_at((11.0, 10.0), 2.0, (6.0, 1.0), project), ["pt".to_string(), "ring".into()], "topmost first");
        assert_eq!(state.feature_ids_at((50.0, 201.5), 2.0, (6.0, 1.0), project), ["line".to_string()]);
        assert!(state.feature_ids_at((50.0, 205.0), 2.0, (6.0, 1.0), project).is_empty());
        assert!(state.feature_ids_at((50.0, 50.0), 2.0, (6.0, 1.0), project).is_empty(), "inside the hole");
        assert_eq!(state.feature_ids_at((20.0, 80.0), 2.0, (6.0, 1.0), project), ["ring".to_string()]);
    }

    #[test]
    fn a_continuation_stops_when_its_line_is_replaced_or_deleted_and_keeps_its_vertices() {
        let line = || f("l", DrawGeometry::LineString(vec![[0.0, 0.0], [1.0, 0.0]]));
        let mut state = DrawState::new();
        state.set_features(vec![line()]);
        state.continue_line("l", LineEnd::End);
        assert!(state.remove_last_vertex().is_empty(), "the original vertices are not Backspace's");
        assert_eq!(state.draft().len(), 2);
        let events = state.add(f("l", DrawGeometry::LineString(vec![[5.0, 5.0], [6.0, 6.0]]))).unwrap();
        assert!(events.contains(&DrawEvent::ModeChange(DrawMode::SimpleSelect)), "{events:?}");
        assert_eq!(state.continuing(), None);
        assert!(state.finish().is_empty());
        assert_eq!(state.feature("l").unwrap().geometry.vertices(), &[[5.0, 5.0], [6.0, 6.0]], "the host's geometry stands");

        state.continue_line("l", LineEnd::End);
        state.delete(&["l".into()]);
        assert_eq!(state.continuing(), None);
        assert!(state.draft().is_empty());

        state.set_features(vec![line()]);
        state.continue_line("l", LineEnd::End);
        state.set_mode(DrawMode::DrawLineString);
        assert_eq!(state.continuing(), None, "the line tool again starts a new line");
        assert!(state.draft().is_empty());
    }

    #[test]
    fn add_and_set_announce_what_they_changed_and_never_leave_direct_select_on_a_point() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", tri(0.0))]);
        let events = state.set(vec![f("a", tri(1.0)), f("b", tri(5.0))]);
        assert!(events.iter().any(|e| matches!(e, DrawEvent::Update { .. })), "{events:?}");
        assert!(events.iter().any(|e| matches!(e, DrawEvent::Create(f) if f.id == "b")), "{events:?}");
        state.direct_select("a", vec![CoordPath::at(1)]);
        let events = state.add(f("a", DrawGeometry::Point([0.0, 0.0]))).unwrap();
        assert!(events.contains(&DrawEvent::ModeChange(DrawMode::SimpleSelect)), "{events:?}");
        assert_eq!(state.mode(), DrawMode::SimpleSelect);
        assert_eq!(state.selected_ids(), ["a".to_string()]);
    }

    #[test]
    fn replacing_one_dragged_feature_still_announces_the_others_move() {
        let mut state = DrawState::new();
        state.set_features(vec![f("a", tri(0.0)), f("b", tri(5.0))]);
        state.select(vec!["a".into(), "b".into()]);
        state.drag_start(&DrawTarget::Feature("a".into()), [0.5, 0.2]);
        state.drag_to([1.5, 0.2]);
        let events = state.delete(&["a".into()]);
        assert!(matches!(update_of(&events), Some((moved, UpdateAction::Move)) if moved.iter().any(|f| f.id == "b")), "{events:?}");
        assert!(!state.dragging());
    }

    #[test]
    fn re_sending_an_unchanged_feature_disturbs_nothing() {
        let line = f("l", DrawGeometry::LineString(vec![[0.0, 0.0], [1.0, 0.0]]));
        let mut state = DrawState::new();
        state.set_features(vec![line.clone(), f("a", tri(5.0))]);
        state.continue_line("l", LineEnd::End);
        state.click([2.0, 0.0], None, false);
        assert_eq!(state.add(line.clone()), Some(Vec::new()));
        let events = state.set(vec![line, f("a", tri(5.0))]);
        assert!(events.is_empty(), "{events:?}");
        assert_eq!(state.continuing(), Some("l"), "the user's continuation goes on");
        assert_eq!(state.draft().len(), 3);
    }
}

