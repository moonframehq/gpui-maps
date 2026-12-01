//! The bytes a browser bake worker sends back for one basemap tile: the
//! mesh half of a bake (`MapView`'s `bake_tile_mesh` and its GPU split),
//! as one `Vec<u8>` the page receives as a transferable `ArrayBuffer`.
//!
//! What crosses: the kept triangulation's vertices and indices, its op
//! spans, the extrusions, and the prepared GPU split. What does not: the
//! decoded tile, the style match and the plans. The page makes those
//! itself (Option A of `agentdocs/spec/web-bake-workers`), and with them
//! the parts of the mesh that are a function of the plan (the kept mesh's
//! paint runs, the mask ranks).
//!
//! The format is private to one build: the page and the worker are the
//! same engine version, so there is no versioning beyond a magic word and
//! a length check. Every array of a `bytemuck::Pod` type is its raw bytes
//! (little-endian on every wasm target), read back with a copy, so the
//! receiving buffer needs no alignment. Decoding returns `None` on any
//! truncation or bad tag, and the caller bakes in place instead.

use crate::render::compact::{
    CompactMesh, IndexList, IndexWindow, MaskIndexLists, RunBody, SplitTileMesh, StrokePaint, TableBody, TablePaint,
    TileRun,
};
use crate::render::extrusion::{ExtrusionChunk, ExtrusionMesh, GroupSpan, HeightGrid};
use crate::render::kept::PreparedSplit;
use crate::render::mesh::OpSpan;
use crate::style::Rgba;

const MAGIC: u32 = 0x4b41_4231; // "1BAK"

/// Bumped with any change to the format or to what `bake_mesh_bytes`
/// makes, so a worker file the browser cached from another engine build
/// is refused (the page then bakes in place), not decoded as garbage.
const FORMAT: u32 = 1;

/// The sizes of the raw arrays the format carries, as one word: a layout
/// change the `FORMAT` bump forgot is refused too.
fn layout() -> u32 {
    use std::mem::size_of;
    let sizes = [
        size_of::<crate::render::kept::KeptVertex>(),
        size_of::<crate::render::mesh::Vertex>(),
        size_of::<crate::render::compact::CompactVertex>(),
        size_of::<crate::render::compact::CompactStrokeVertex>(),
        size_of::<crate::render::compact::TableVertex>(),
        size_of::<crate::render::extrusion::ExtrusionVertex>(),
        size_of::<crate::render::extrusion::ExtrusionParams>(),
    ];
    sizes.iter().fold(0x811c_9dc5u32, |h, &n| (h ^ n as u32).wrapping_mul(0x0100_0193))
}

/// The mesh half of one tile bake, as it crosses: see the module doc.
#[derive(Debug, Clone)]
pub struct MeshTransfer {
    /// The kept triangulation: `Packed` vertices, or the full 92-byte ones
    /// when the compact form would not give them back (see `render::kept`).
    pub kept: KeptTransfer,
    pub indices: Vec<u32>,
    pub ranges: Vec<OpSpan>,
    pub extrusion: ExtrusionMesh,
    pub split: Option<PreparedSplit>,
    /// [`plan_digest`] of the plan the worker baked. The page takes the
    /// mesh only when its own plan has the same digest: a host that edits
    /// a compiled style after giving its JSON gets an in-place bake, never
    /// a mesh of another plan.
    pub plan_digest: u64,
}

/// The vertices of a kept mesh, in the form they were kept in.
#[derive(Debug, Clone)]
pub enum KeptTransfer {
    Packed(Vec<crate::render::kept::KeptVertex>),
    Full(Vec<crate::render::mesh::Vertex>),
}

/// What a browser bake worker runs for one basemap tile: decode `bytes`,
/// match and resolve the paint plan at `bake_zoom`, tessellate it (flat
/// mesh packed to the kept form, extrusions), prepare the GPU split for
/// the ranks a frame `masked` (or not) installs with, and encode it all.
/// `None` when the bytes do not decode.
///
/// Free of `MapView` and gpui, so the separate worker crate reaches it by
/// source. The symbol plan is not made here: the page makes it, with the
/// rest of the plans, from its own decode (`MapView`'s
/// `bake_tile_from_transfer`).
#[must_use]
pub fn bake_mesh_bytes(
    bytes: Vec<u8>,
    tile: crate::geo::TileId,
    style: &crate::style::Style,
    bake_zoom: u8,
    masked: bool,
) -> Option<Vec<u8>> {
    let decoded = crate::mvt::decode(bytes).ok()?;
    let tile_match = crate::style::match_tile_static_masked(&decoded, style, masked);
    let (plan, mask) = crate::style::resolve_plan_with_mask(&decoded, style, &tile_match, bake_zoom);
    drop(tile_match);
    drop(decoded);
    let plan = std::sync::Arc::new(plan);
    let (mesh, ranges) = crate::render::tessellate_plan_with_ranges(
        &plan,
        crate::mvt::MVT_EXTENT,
        crate::render::mesh::COORD_SCALE,
        crate::render::subdivide::Subdivision::for_tile(tile),
    );
    let extrusion = crate::render::extrusion::tessellate_extrusions(&plan);
    let kept = crate::render::kept::KeptMesh::pack(mesh, &ranges, &plan);
    let ranks = if masked { mask } else { crate::overlay::dotgrid::mask_class::MaskRanks::default() };
    let split = kept.prepare_split(&ranges, &ranks);
    let (kept, indices) = kept.into_transfer();
    let plan_digest = plan_digest(&plan);
    Some(encode(&MeshTransfer { kept, indices, ranges, extrusion, split, plan_digest }))
}

/// A digest of what a plan draws: each op's kind, paint and geometry
/// shape (type, point count, first point). Two plans of one tile digest
/// the same exactly when they came from the same style, short of an edit
/// that changes no op's paint, count or order. One pass over the ops, no
/// allocation.
#[must_use]
pub fn plan_digest(plan: &crate::style::PaintPlan) -> u64 {
    use crate::style::PaintOp;
    let mut h = Digest(0x243f_6a88_85a3_08d3);
    h.word(plan.ops.len() as u64);
    for op in &plan.ops {
        match op {
            PaintOp::Background { color } => {
                h.word(1);
                h.rgba(color);
            }
            PaintOp::Fill { color_from, color_to, geometry } => {
                h.word(2);
                h.rgba(color_from);
                h.rgba(color_to);
                h.geometry(geometry);
            }
            PaintOp::Line {
                color_from,
                color_to,
                width_from,
                width_to,
                gap_from,
                gap_to,
                cap,
                join,
                dash,
                metrics,
                geometry,
            } => {
                h.word(3);
                h.rgba(color_from);
                h.rgba(color_to);
                for v in [width_from, width_to, gap_from, gap_to] {
                    h.word(u64::from(v.to_bits()));
                }
                h.word((*cap as u64) << 16 | (*join as u64) << 8 | u64::from(*metrics));
                h.word(u64::from(dash.count));
                for v in dash.runs {
                    h.word(u64::from(v.to_bits()));
                }
                h.geometry(geometry);
            }
            PaintOp::Extrusion { group, row, geometry } => {
                h.word(4 | u64::from(*group) << 8);
                h.rgba(&row.color_from);
                h.rgba(&row.color_to);
                for v in [row.base_from, row.height_from, row.base_to, row.height_to] {
                    h.word(u64::from(v.to_bits()));
                }
                h.geometry(geometry);
            }
        }
    }
    h.0
}

struct Digest(u64);

impl Digest {
    fn word(&mut self, w: u64) {
        self.0 = (self.0 ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    }

    fn rgba(&mut self, c: &Rgba) {
        self.word(u64::from(c.r.to_bits()) | u64::from(c.g.to_bits()) << 32);
        self.word(u64::from(c.b.to_bits()) | u64::from(c.a.to_bits()) << 32);
    }

    fn point(&mut self, c: Option<geo_types::Coord<i32>>) {
        let c = c.unwrap_or(geo_types::Coord { x: i32::MIN, y: i32::MIN });
        self.word(u64::from(c.x as u32) | u64::from(c.y as u32) << 32);
    }

    fn geometry(&mut self, g: &geo_types::Geometry<i32>) {
        use geo_types::Geometry as G;
        match g {
            G::Point(p) => {
                self.word(10);
                self.point(Some(p.0));
            }
            G::MultiPoint(m) => {
                self.word(11 | (m.0.len() as u64) << 8);
                self.point(m.0.first().map(|p| p.0));
            }
            G::LineString(l) => {
                self.word(12 | (l.0.len() as u64) << 8);
                self.point(l.0.first().copied());
            }
            G::MultiLineString(m) => {
                self.word(13 | (m.0.iter().map(|l| l.0.len()).sum::<usize>() as u64) << 8);
                self.point(m.0.first().and_then(|l| l.0.first().copied()));
            }
            G::Polygon(p) => {
                self.word(14 | (p.exterior().0.len() as u64) << 8 | (p.interiors().len() as u64) << 40);
                self.point(p.exterior().0.first().copied());
            }
            G::MultiPolygon(m) => {
                let n: usize = m.0.iter().map(|p| p.exterior().0.len() + p.interiors().len()).sum();
                self.word(15 | (n as u64) << 8 | (m.0.len() as u64) << 40);
                self.point(m.0.first().and_then(|p| p.exterior().0.first().copied()));
            }
            other => {
                self.word(16);
                self.word(format!("{other:?}").len() as u64);
            }
        }
    }
}

/// `transfer` as bytes.
#[must_use]
pub fn encode(transfer: &MeshTransfer) -> Vec<u8> {
    let mut e = Enc(Vec::with_capacity(estimate(transfer)));
    e.u32(MAGIC);
    e.u32(FORMAT);
    e.u32(layout());
    e.u32(transfer.plan_digest as u32);
    e.u32((transfer.plan_digest >> 32) as u32);
    match &transfer.kept {
        KeptTransfer::Packed(v) => {
            e.u32(0);
            e.pod(v);
        }
        KeptTransfer::Full(v) => {
            e.u32(1);
            e.pod(v);
        }
    }
    e.pod(&transfer.indices);
    e.len(transfer.ranges.len());
    for span in &transfer.ranges {
        e.len(span.vertices.start);
        e.len(span.vertices.end);
        e.len(span.indices.start);
        e.len(span.indices.end);
    }
    extrusion(&mut e, &transfer.extrusion);
    match &transfer.split {
        None => e.u32(0),
        Some(split) => {
            e.u32(1);
            prepared(&mut e, split);
        }
    }
    e.0
}

/// The transfer `bytes` encode, or `None` if they are not one.
#[must_use]
pub fn decode(bytes: &[u8]) -> Option<MeshTransfer> {
    let mut d = Dec { b: bytes, at: 0 };
    if d.u32()? != MAGIC || d.u32()? != FORMAT || d.u32()? != layout() {
        return None;
    }
    let plan_digest = u64::from(d.u32()?) | (u64::from(d.u32()?) << 32);
    let kept = match d.u32()? {
        0 => KeptTransfer::Packed(d.pod()?),
        1 => KeptTransfer::Full(d.pod()?),
        _ => return None,
    };
    let indices = d.pod()?;
    let n = d.len()?;
    let mut ranges = Vec::with_capacity(n.min(d.remaining() / 32));
    for _ in 0..n {
        let (a, b, c, e) = (d.len()?, d.len()?, d.len()?, d.len()?);
        ranges.push(OpSpan { vertices: a..b, indices: c..e });
    }
    let extrusion = read_extrusion(&mut d)?;
    let split = match d.u32()? {
        0 => None,
        1 => Some(read_prepared(&mut d)?),
        _ => return None,
    };
    (d.remaining() == 0).then_some(MeshTransfer { kept, indices, ranges, extrusion, split, plan_digest })
}

fn estimate(t: &MeshTransfer) -> usize {
    let kept = match &t.kept {
        KeptTransfer::Packed(v) => std::mem::size_of_val(&v[..]),
        KeptTransfer::Full(v) => std::mem::size_of_val(&v[..]),
    };
    let split = t.split.as_ref().map_or(0, PreparedSplit::footprint_bytes);
    kept + t.indices.len() * 4 + t.ranges.len() * 32 + split + 1024
}

fn index_list(e: &mut Enc, list: &IndexList) {
    match list {
        IndexList::U16(v) => {
            e.u32(0);
            e.pod(v);
        }
        IndexList::U32(v) => {
            e.u32(1);
            e.pod(v);
        }
    }
}

fn read_index_list(d: &mut Dec) -> Option<IndexList> {
    match d.u32()? {
        0 => Some(IndexList::U16(d.pod()?)),
        1 => Some(IndexList::U32(d.pod()?)),
        _ => None,
    }
}

fn extrusion(e: &mut Enc, m: &ExtrusionMesh) {
    e.pod(&m.height_grid.cells);
    e.f32(m.height_grid.max);
    e.len(m.roof_failures);
    e.len(m.chunks.len());
    for c in &m.chunks {
        e.pod(&c.vertices);
        index_list(e, &c.indices);
        e.pod(&c.table);
        e.len(c.spans.len());
        for s in &c.spans {
            e.u32(u32::from(s.group));
            e.u32(s.first_index);
            e.u32(s.index_count);
        }
        e.len(c.walls);
    }
}

fn read_extrusion(d: &mut Dec) -> Option<ExtrusionMesh> {
    let cells = d.pod()?;
    let max = d.f32()?;
    let roof_failures = d.len()?;
    let n = d.len()?;
    let mut chunks = Vec::with_capacity(n.min(d.remaining()));
    for _ in 0..n {
        let vertices = d.pod()?;
        let indices = read_index_list(d)?;
        let table = d.pod()?;
        let spans_n = d.len()?;
        let mut spans = Vec::with_capacity(spans_n.min(d.remaining() / 12));
        for _ in 0..spans_n {
            spans.push(GroupSpan { group: u16::try_from(d.u32()?).ok()?, first_index: d.u32()?, index_count: d.u32()? });
        }
        let walls = d.len()?;
        chunks.push(ExtrusionChunk { vertices, indices, table, spans, walls });
    }
    Some(ExtrusionMesh { height_grid: HeightGrid { cells, max }, chunks, roof_failures })
}

fn f32x4(e: &mut Enc, v: [f32; 4]) {
    for x in v {
        e.f32(x);
    }
}

fn read_f32x4(d: &mut Dec) -> Option<[f32; 4]> {
    Some([d.f32()?, d.f32()?, d.f32()?, d.f32()?])
}

fn rgba(e: &mut Enc, c: &Rgba) {
    f32x4(e, [c.r, c.g, c.b, c.a]);
}

fn read_rgba(d: &mut Dec) -> Option<Rgba> {
    let [r, g, b, a] = read_f32x4(d)?;
    Some(Rgba { r, g, b, a })
}

fn windows(e: &mut Enc, w: &[IndexWindow]) {
    e.len(w.len());
    for x in w {
        e.u32(x.base_vertex);
        e.u32(x.first);
    }
}

fn read_windows(d: &mut Dec) -> Option<Vec<IndexWindow>> {
    let n = d.len()?;
    let mut out = Vec::with_capacity(n.min(d.remaining() / 8));
    for _ in 0..n {
        out.push(IndexWindow { base_vertex: d.u32()?, first: d.u32()? });
    }
    Some(out)
}

fn prepared(e: &mut Enc, p: &PreparedSplit) {
    let s = &p.split;
    e.pod(&s.legacy.vertices);
    e.pod(&s.legacy.indices);
    e.pod(&s.compact.vertices);
    index_list(e, &s.compact.fill);
    index_list(e, &s.compact.outline);
    e.len(s.paints.len());
    for (a, b) in &s.paints {
        rgba(e, a);
        rgba(e, b);
    }
    e.pod(&s.strokes);
    index_list(e, &s.stroke_indices);
    e.len(s.stroke_paints.len());
    for p in &s.stroke_paints {
        f32x4(e, p.color);
        f32x4(e, p.color_to);
        f32x4(e, p.widths);
    }
    e.len(s.table_paints.len());
    for p in &s.table_paints {
        f32x4(e, p.color);
        f32x4(e, p.color_to);
        f32x4(e, p.widths);
        e.f32(p.is_stroke);
        f32x4(e, p.dash_runs);
    }
    e.len(s.runs.len());
    for r in &s.runs {
        e.u32(match r.body {
            RunBody::Legacy => 0,
            RunBody::Fill => 1,
            RunBody::Stroke => 2,
        });
        e.u32(r.indices.start);
        e.u32(r.indices.end);
        e.u32(r.base_vertex);
    }
    let l = &p.lists;
    for k in 0..3 {
        e.pod(&l.compact[k]);
        e.pod(&l.legacy[k]);
        windows(e, &l.compact_windows[k]);
        windows(e, &l.legacy_windows[k]);
    }
    e.u32(u32::from(l.legacy_wide));
}

fn read_prepared(d: &mut Dec) -> Option<PreparedSplit> {
    let legacy = TableBody { vertices: d.pod()?, indices: d.pod()? };
    let compact = CompactMesh { vertices: d.pod()?, fill: read_index_list(d)?, outline: read_index_list(d)? };
    let n = d.len()?;
    let mut paints = Vec::with_capacity(n.min(d.remaining() / 32));
    for _ in 0..n {
        paints.push((read_rgba(d)?, read_rgba(d)?));
    }
    let strokes = d.pod()?;
    let stroke_indices = read_index_list(d)?;
    let n = d.len()?;
    let mut stroke_paints = Vec::with_capacity(n.min(d.remaining() / 48));
    for _ in 0..n {
        stroke_paints.push(StrokePaint { color: read_f32x4(d)?, color_to: read_f32x4(d)?, widths: read_f32x4(d)? });
    }
    let n = d.len()?;
    let mut table_paints = Vec::with_capacity(n.min(d.remaining() / 68));
    for _ in 0..n {
        table_paints.push(TablePaint {
            color: read_f32x4(d)?,
            color_to: read_f32x4(d)?,
            widths: read_f32x4(d)?,
            is_stroke: d.f32()?,
            dash_runs: read_f32x4(d)?,
        });
    }
    let n = d.len()?;
    let mut runs = Vec::with_capacity(n.min(d.remaining() / 16));
    for _ in 0..n {
        let body = match d.u32()? {
            0 => RunBody::Legacy,
            1 => RunBody::Fill,
            2 => RunBody::Stroke,
            _ => return None,
        };
        let (start, end, base_vertex) = (d.u32()?, d.u32()?, d.u32()?);
        runs.push(TileRun { body, indices: start..end, base_vertex });
    }
    let split = SplitTileMesh { legacy, compact, paints, strokes, stroke_indices, stroke_paints, table_paints, runs };
    let mut lists = MaskIndexLists::default();
    for k in 0..3 {
        lists.compact[k] = d.pod()?;
        lists.legacy[k] = d.pod()?;
        lists.compact_windows[k] = read_windows(d)?;
        lists.legacy_windows[k] = read_windows(d)?;
    }
    lists.legacy_wide = match d.u32()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    Some(PreparedSplit { split, lists })
}

struct Enc(Vec<u8>);

impl Enc {
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    fn len(&mut self, v: usize) {
        self.0.extend_from_slice(&(v as u64).to_le_bytes());
    }

    fn pod<T: bytemuck::Pod>(&mut self, v: &[T]) {
        self.len(v.len());
        self.0.extend_from_slice(bytemuck::cast_slice(v));
    }
}

struct Dec<'a> {
    b: &'a [u8],
    at: usize,
}

impl Dec<'_> {
    fn remaining(&self) -> usize {
        self.b.len() - self.at
    }

    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let end = self.at.checked_add(n)?;
        let out = self.b.get(self.at..end)?;
        self.at = end;
        Some(out)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn f32(&mut self) -> Option<f32> {
        self.u32().map(f32::from_bits)
    }

    fn len(&mut self) -> Option<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().ok()?)).ok()
    }

    fn pod<T: bytemuck::Pod>(&mut self) -> Option<Vec<T>> {
        let n = self.len()?;
        let bytes = self.take(n.checked_mul(std::mem::size_of::<T>())?)?;
        Some(bytemuck::pod_collect_to_vec(bytes))
    }
}
