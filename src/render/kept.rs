//! The CPU triangulation `MapView` keeps for each basemap tile after its
//! upload, in a compact form: a 24-byte [`KeptVertex`] of geometry per
//! vertex, and the paint read from the tile's [`PaintPlan`] by op.
//!
//! # Why
//!
//! `MapView`'s `mesh_cache` keeps each tile's triangulation after upload, so
//! a zoom crossing can rewrite the paint in place
//! ([`crate::render::rewrite_paint_attributes`]) or re-tessellate only the
//! ops that changed ([`crate::render::splice_changed_ops`]) instead of the
//! whole tile. On the 92-byte [`Vertex`] that cost 33.0 MB on the dense
//! Shinjuku z14 tile, 2.3 times the tile's GPU bytes, and 498 MB for 20
//! Tokyo z14 tiles, about the whole 512 MB budget.
//!
//! # What is per vertex and what is per op
//!
//! Of the 92-byte vertex, only `position`, `normal`, `line_distance` and
//! `line_progress` vary inside one op (and `is_stroke`, which a fill's
//! globe-pole vertices set to -1 or -2). The colour pair, widths, gaps,
//! `dash_runs` and a stroke's `is_stroke` are the op's paint: tessellation
//! writes the op's values on every vertex of its span, and a paint rewrite
//! writes the new plan's values on every vertex of the span again. So the
//! kept vertex holds the five per-vertex fields (a fill's normal is always
//! zero, so its slot carries the fill's `is_stroke`), and [`rebuild`] makes
//! the 92-byte vertex from it and the op of the plan the mesh's paint comes
//! from.
//!
//! The paint is kept as the op paint runs of the plan ([`PaintRuns`]): the
//! fields [`rebuild`] reads, once per run of ops with the same paint (a
//! layer's ops, mostly), not the plan. Holding the plan kept its geometry
//! alive (9.8 MB on the dense tile) after `MapView`'s `cache` let it go,
//! uncounted by [`KeptMesh::footprint_bytes`].
//!
//! A paint rewrite is then only new runs (one pass over the ops), and a
//! splice moves 24-byte vertices. The GPU split (`render::compact::split_source_with_mask`)
//! reads the rebuilt vertices through [`compact::SplitSource`], so the bodies,
//! lists and paint table it uploads are the bytes the 92-byte mesh gave.
//!
//! # Exact, or not packed
//!
//! [`KeptMesh::pack`] rebuilds every vertex and compares its bytes with the
//! tessellated one. If one differs (a span that does not tile the vertices,
//! a vertex an op's paint does not describe), the tile keeps the 92-byte
//! mesh ([`KeptMesh::Full`]) and every path works as before. A splice packs
//! its replacement the same way, and falls back the same way.

use std::sync::Arc;

use crate::render::compact::{self, SplitSource};
use crate::render::mesh::{OpSpan, SpliceCut, TileMesh, Vertex};
use crate::render::subdivide::Subdivision;
use crate::style::{PaintOp, PaintPlan, Rgba};

/// The per-vertex fields of a [`Vertex`], with their f32 bits.
///
/// For a FILL op's vertex, `normal[0]` holds the vertex's `is_stroke` (0,
/// or the globe-pole markers -1 and -2) and `normal[1]` is 0: a fill
/// vertex's own normal is always zero, and [`rebuild`] puts that zero back.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct KeptVertex {
    pub position: [f32; 2],
    pub normal: [f32; 2],
    pub line_distance: f32,
    pub line_progress: f32,
}

fn rgba(c: &Rgba) -> [f32; 4] {
    [c.r, c.g, c.b, c.a]
}

/// What [`rebuild`] reads of one op: its paint, as the 92-byte vertex
/// carries it.
#[derive(Clone, Copy, Debug)]
pub struct OpPaint {
    kind: OpKind,
    color: [f32; 4],
    color_to: [f32; 4],
    /// `[half_width_px, half_width_px_to, gap_half_px, gap_half_px_to]`.
    widths: [f32; 4],
    dash_runs: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpKind {
    /// `Background` and `Extrusion`: no vertex.
    None,
    Fill,
    Line,
}

impl OpPaint {
    /// `op`'s paint, computed as tessellation and `rewrite_paint_attributes`
    /// write it (`render::mesh::StrokeCtor`, `FillCtor`, `rewrite_one_op`).
    #[must_use]
    pub fn of(op: &PaintOp) -> Self {
        match op {
            PaintOp::Fill { color_from, color_to, .. } => Self {
                kind: OpKind::Fill,
                color: rgba(color_from),
                color_to: rgba(color_to),
                widths: [0.0; 4],
                dash_runs: [0.0; 4],
            },
            PaintOp::Line { color_from, color_to, width_from, width_to, gap_from, gap_to, dash, .. } => Self {
                kind: OpKind::Line,
                color: rgba(color_from),
                color_to: rgba(color_to),
                widths: [width_from / 2.0, width_to / 2.0, gap_from / 2.0, gap_to / 2.0],
                dash_runs: if dash.count == 0 { [0.0; 4] } else { dash.runs },
            },
            PaintOp::Background { .. } | PaintOp::Extrusion { .. } => {
                Self { kind: OpKind::None, color: [0.0; 4], color_to: [0.0; 4], widths: [0.0; 4], dash_runs: [0.0; 4] }
            }
        }
    }

    /// Bit for bit the same paint (so `-0.0` and `0.0`, which the vertex
    /// tells apart, are not merged).
    fn same(&self, other: &Self) -> bool {
        let bits = |p: &Self| {
            let mut out = [0u32; 16];
            for (o, v) in out.iter_mut().zip(p.color.iter().chain(&p.color_to).chain(&p.widths).chain(&p.dash_runs)) {
                *o = v.to_bits();
            }
            out
        };
        self.kind == other.kind && bits(self) == bits(other)
    }

    /// The 92-byte vertex `k` stands for in an op of this paint.
    #[inline]
    #[must_use]
    pub fn vertex(&self, k: &KeptVertex) -> Vertex {
        match self.kind {
            OpKind::Fill => Vertex {
                position: k.position,
                normal: [0.0, 0.0],
                color: self.color,
                is_stroke: k.normal[0],
                half_width_px: 0.0,
                color_to: self.color_to,
                half_width_px_to: 0.0,
                gap_half_px: 0.0,
                gap_half_px_to: 0.0,
                line_distance: k.line_distance,
                dash_runs: [0.0; 4],
                line_progress: k.line_progress,
            },
            OpKind::Line => Vertex {
                position: k.position,
                normal: k.normal,
                color: self.color,
                is_stroke: 1.0,
                half_width_px: self.widths[0],
                color_to: self.color_to,
                half_width_px_to: self.widths[1],
                gap_half_px: self.widths[2],
                gap_half_px_to: self.widths[3],
                line_distance: k.line_distance,
                dash_runs: self.dash_runs,
                line_progress: k.line_progress,
            },
            // No span of these holds a vertex; `pack_vertex` refuses one.
            OpKind::None => <Vertex as bytemuck::Zeroable>::zeroed(),
        }
    }
}

/// A plan's op paints, run-length coded: each run is the first op of a run
/// of ops with the same [`OpPaint`]. What a [`PackedMesh`] keeps instead of
/// the plan.
#[derive(Clone, Debug)]
pub struct PaintRuns {
    ops: usize,
    runs: Vec<(u32, OpPaint)>,
}

impl PaintRuns {
    #[must_use]
    pub fn of(plan: &PaintPlan) -> Self {
        let mut runs: Vec<(u32, OpPaint)> = Vec::new();
        for (i, op) in plan.ops.iter().enumerate() {
            let paint = OpPaint::of(op);
            if !runs.last().is_some_and(|(_, last)| last.same(&paint)) {
                runs.push((i as u32, paint));
            }
        }
        runs.shrink_to_fit();
        Self { ops: plan.ops.len(), runs }
    }

    /// The run of each op, in op order.
    fn run_of_ops(&self) -> impl Iterator<Item = u32> + '_ {
        let mut run = 0usize;
        (0..self.ops as u32).map(move |op| {
            while run + 1 < self.runs.len() && self.runs[run + 1].0 <= op {
                run += 1;
            }
            run as u32
        })
    }

    /// Runs held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Heap bytes, by capacity.
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        crate::render::vec_block_bytes::<(u32, OpPaint)>(self.runs.capacity())
    }
}

/// The 92-byte vertex `k` stands for in op `op`: its geometry and the op's
/// paint ([`OpPaint::vertex`]).
#[inline]
#[must_use]
pub fn rebuild(op: &PaintOp, k: &KeptVertex) -> Vertex {
    OpPaint::of(op).vertex(k)
}

/// `v` as a kept vertex of op `op`, when [`rebuild`] gives `v` back bit for
/// bit.
fn pack_vertex(op: &PaintOp, v: &Vertex) -> Option<KeptVertex> {
    let k = match op {
        PaintOp::Fill { .. } => KeptVertex {
            position: v.position,
            normal: [v.is_stroke, 0.0],
            line_distance: v.line_distance,
            line_progress: v.line_progress,
        },
        PaintOp::Line { .. } => KeptVertex {
            position: v.position,
            normal: v.normal,
            line_distance: v.line_distance,
            line_progress: v.line_progress,
        },
        PaintOp::Background { .. } | PaintOp::Extrusion { .. } => return None,
    };
    (bytemuck::bytes_of(&rebuild(op, &k)) == bytemuck::bytes_of(v)).then_some(k)
}

/// `vertices` packed span by span against `ops` (`spans[i]` is `ops[i]`'s),
/// or `None` when the spans do not tile `vertices` from 0 in order, or a
/// vertex does not round-trip.
fn pack_vertices(vertices: &[Vertex], spans: &[OpSpan], ops: &[PaintOp]) -> Option<Vec<KeptVertex>> {
    if spans.len() != ops.len() {
        return None;
    }
    let mut out = Vec::with_capacity(vertices.len());
    for (span, op) in spans.iter().zip(ops) {
        if span.vertices.start != out.len() || span.vertices.end > vertices.len() {
            return None;
        }
        for v in &vertices[span.vertices.clone()] {
            out.push(pack_vertex(op, v)?);
        }
    }
    (out.len() == vertices.len()).then_some(out)
}

/// A kept triangulation in the compact form: see the module docs.
#[derive(Debug, Clone)]
pub struct PackedMesh {
    vertices: Vec<KeptVertex>,
    indices: Vec<u32>,
    /// The paint of the plan the vertices were last baked or rewritten
    /// with, by op: only what [`rebuild`] reads, so the plan (and its
    /// geometry) is not kept alive here. Counted in
    /// [`KeptMesh::footprint_bytes`].
    paint: PaintRuns,
}

/// The triangulation `MapView`'s `mesh_cache` keeps for a tile after upload.
#[derive(Debug, Clone)]
pub enum KeptMesh {
    /// The compact form: 24 bytes a vertex and the plan.
    Packed(PackedMesh),
    /// The 92-byte mesh, when the compact form would not give it back
    /// exactly (see the module docs), and for an empty mesh.
    Full(TileMesh),
}

impl Default for KeptMesh {
    fn default() -> Self {
        Self::Full(TileMesh::default())
    }
}

impl From<TileMesh> for KeptMesh {
    fn from(mesh: TileMesh) -> Self {
        Self::Full(mesh)
    }
}

impl KeptMesh {
    /// `mesh`, tessellated from `plan` with `spans`, in the compact form
    /// when every vertex round-trips; else `mesh` as it is.
    #[must_use]
    pub fn pack(mesh: TileMesh, spans: &[OpSpan], plan: &Arc<PaintPlan>) -> Self {
        if mesh.vertices.is_empty() {
            return Self::Full(mesh);
        }
        match pack_vertices(&mesh.vertices, spans, &plan.ops) {
            Some(vertices) => {
                let TileMesh { indices, .. } = mesh;
                Self::Packed(PackedMesh { vertices, indices, paint: PaintRuns::of(plan) })
            }
            None => Self::Full(mesh),
        }
    }

    /// The vertices and indices as a browser bake worker sends them
    /// (`render::bake_transfer`); the paint runs stay behind, since the
    /// page rebuilds them from its own plan.
    #[must_use]
    pub fn to_transfer(&self) -> (crate::render::bake_transfer::KeptTransfer, Vec<u32>) {
        use crate::render::bake_transfer::KeptTransfer;
        match self {
            Self::Packed(p) => (KeptTransfer::Packed(p.vertices.clone()), p.indices.clone()),
            Self::Full(m) => (KeptTransfer::Full(m.vertices.clone()), m.indices.clone()),
        }
    }

    /// [`Self::to_transfer`] without the copy, for a worker that drops the
    /// mesh once it is sent.
    #[must_use]
    pub fn into_transfer(self) -> (crate::render::bake_transfer::KeptTransfer, Vec<u32>) {
        use crate::render::bake_transfer::KeptTransfer;
        match self {
            Self::Packed(p) => (KeptTransfer::Packed(p.vertices), p.indices),
            Self::Full(m) => (KeptTransfer::Full(m.vertices), m.indices),
        }
    }

    /// [`Self::to_transfer`]'s output back as a kept mesh, its paint runs
    /// from `plan`: the plan the worker baked with, which the page made
    /// from the same tile and style.
    #[must_use]
    pub fn from_transfer(kept: crate::render::bake_transfer::KeptTransfer, indices: Vec<u32>, plan: &PaintPlan) -> Self {
        use crate::render::bake_transfer::KeptTransfer;
        match kept {
            KeptTransfer::Packed(vertices) => Self::Packed(PackedMesh { vertices, indices, paint: PaintRuns::of(plan) }),
            KeptTransfer::Full(vertices) => Self::Full(TileMesh { vertices, indices }),
        }
    }

    /// Whether the compact form holds it.
    #[must_use]
    pub fn is_packed(&self) -> bool {
        matches!(self, Self::Packed(_))
    }

    #[must_use]
    pub fn indices(&self) -> &[u32] {
        match self {
            Self::Packed(p) => &p.indices,
            Self::Full(m) => &m.indices,
        }
    }

    /// No triangle.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices().is_empty()
    }

    #[must_use]
    pub fn vertex_count(&self) -> usize {
        match self {
            Self::Packed(p) => p.vertices.len(),
            Self::Full(m) => m.vertices.len(),
        }
    }

    /// Heap bytes the triangulation holds, by capacity (as
    /// [`TileMesh::footprint_bytes`]), its paint runs included.
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        match self {
            Self::Packed(p) => {
                crate::render::vec_block_bytes::<KeptVertex>(p.vertices.capacity())
                    + crate::render::vec_block_bytes::<u32>(p.indices.capacity())
                    + p.paint.footprint_bytes()
            }
            Self::Full(m) => m.footprint_bytes(),
        }
    }

    /// Of [`Self::footprint_bytes`], the paint runs (0 for the 92-byte mesh).
    #[must_use]
    pub fn paint_bytes(&self) -> usize {
        match self {
            Self::Packed(p) => p.paint.footprint_bytes(),
            Self::Full(_) => 0,
        }
    }

    /// The 92-byte mesh this stands for. `spans` align with the plan.
    #[must_use]
    pub fn to_tile_mesh(&self, spans: &[OpSpan]) -> TileMesh {
        match self {
            Self::Full(m) => m.clone(),
            Self::Packed(p) => {
                let view = PackedView::new(p, spans);
                TileMesh {
                    vertices: (0..p.vertices.len()).map(|i| view.vertex(i)).collect(),
                    indices: p.indices.clone(),
                }
            }
        }
    }

    /// What the GPU split reads: the compact form through [`PackedView`], or
    /// the 92-byte mesh.
    #[must_use]
    pub fn source<'a>(&'a self, spans: &[OpSpan]) -> KeptSource<'a> {
        match self {
            Self::Packed(p) => KeptSource::Packed(PackedView::new(p, spans)),
            Self::Full(m) => KeptSource::Full(m),
        }
    }

    /// [`crate::render::rewrite_paint_attributes`]: the paint of `plan`,
    /// whose ops have this mesh's geometry. The compact form only takes the
    /// plan's paint runs.
    pub fn rewrite_paint(&mut self, spans: &[OpSpan], plan: &Arc<PaintPlan>) {
        match self {
            Self::Full(m) => crate::render::rewrite_paint_attributes(m, spans, plan),
            Self::Packed(p) => {
                assert_eq!(
                    spans.len(),
                    plan.ops.len(),
                    "ranges must align 1:1 with plan.ops -- rewrite_paint must only be called \
                     with ranges produced by tessellating a plan with the same ops/geometry as `plan`"
                );
                p.paint = PaintRuns::of(plan);
            }
        }
    }

    /// Kept for compatibility: the compact form no longer holds its plan,
    /// so there is nothing to share. A no-op.
    #[deprecated(note = "the kept mesh holds its plan's paint runs, not the plan; nothing to share")]
    pub fn share_equal_plan(&mut self, _plan: &Arc<PaintPlan>) {}

    /// [`crate::render::splice_changed_ops`] followed by the paint of
    /// `new` on every op (`rewrite_paint`): the same triangles, in the
    /// compact form when the replacement packs.
    #[allow(clippy::too_many_arguments)]
    pub fn splice_changed_ops(
        &mut self,
        spans: &mut Vec<OpSpan>,
        old: &PaintPlan,
        new: &Arc<PaintPlan>,
        coord_scale: f32,
        extent: u32,
        subdivision: Subdivision,
    ) -> bool {
        if let Self::Packed(p) = self {
            let Some(cut) = SpliceCut::new(spans, old, new, p.vertices.len(), p.indices.len()) else {
                return false;
            };
            let (replacement, replacement_spans) = cut.tessellate(new, coord_scale, extent, subdivision);
            if let Some(packed) = pack_vertices(&replacement.vertices, &replacement_spans, &new.ops[cut.new_middle()]) {
                cut.apply(&mut p.vertices, &mut p.indices, spans, packed, &replacement.indices, &replacement_spans);
                p.paint = PaintRuns::of(new);
                return true;
            }
            // The replacement does not round-trip: back to the 92-byte mesh
            // (the paint of the plan it was packed against), then as before.
            *self = Self::Full(self.to_tile_mesh(spans));
        }
        let Self::Full(m) = self else { unreachable!("unpacked above") };
        if !crate::render::splice_changed_ops(m, spans, old, new, coord_scale, extent, subdivision) {
            return false;
        }
        crate::render::rewrite_paint_attributes(m, spans, new);
        true
    }
}

/// A [`PackedMesh`] read as 92-byte vertices: each vertex's paint run,
/// found once from the spans, and the run's paint.
pub struct PackedView<'a> {
    mesh: &'a PackedMesh,
    /// Per vertex, its op's run in `mesh.paint`.
    run_of: Vec<u32>,
}

impl<'a> PackedView<'a> {
    fn new(mesh: &'a PackedMesh, spans: &[OpSpan]) -> Self {
        assert_eq!(spans.len(), mesh.paint.ops, "spans align 1:1 with the kept mesh's plan");
        let mut run_of = vec![0u32; mesh.vertices.len()];
        for (span, run) in spans.iter().zip(mesh.paint.run_of_ops()) {
            run_of[span.vertices.clone()].fill(run);
        }
        Self { mesh, run_of }
    }
}

impl SplitSource for PackedView<'_> {
    #[inline]
    fn vertex_count(&self) -> usize {
        self.mesh.vertices.len()
    }
    #[inline]
    fn indices(&self) -> &[u32] {
        &self.mesh.indices
    }
    #[inline]
    fn vertex(&self, i: usize) -> Vertex {
        self.mesh.paint.runs[self.run_of[i] as usize].1.vertex(&self.mesh.vertices[i])
    }
}

/// A basemap tile's GPU split, made from the kept mesh on any thread (the
/// blocking pool, beside the rebake that produced the mesh), so the frame
/// thread only uploads it.
///
/// It is exactly what [`crate::render::gpu::TilePipeline::install_basemap_kept_masked`]
/// would split on the frame thread for the same mesh, spans and ranks
/// ([`KeptMesh::prepare_split`] runs the same calls), and its `split` is
/// what `write_kept_vertex_buffer` would rewrite with: the mask lists are
/// an extra output of the split, never an input to it
/// (`compact::split_tile_mesh_with_mask`), so one split serves both a fresh
/// install and an in-place paint write.
#[derive(Debug, Clone)]
pub struct PreparedSplit {
    pub split: compact::SplitTileMesh,
    pub lists: compact::MaskIndexLists,
}

impl PreparedSplit {
    /// Heap bytes the split holds until it is uploaded (every body and list
    /// is allocated at its exact size, `compact::split_bodies`).
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        let s = &self.split;
        std::mem::size_of_val(&s.legacy.vertices[..])
            + std::mem::size_of_val(&s.legacy.indices[..])
            + s.compact.byte_len()
            + std::mem::size_of_val(&s.strokes[..])
            + s.stroke_indices.bytes().len()
            + std::mem::size_of_val(&s.paints[..])
            + std::mem::size_of_val(&s.stroke_paints[..])
            + std::mem::size_of_val(&s.table_paints[..])
            + std::mem::size_of_val(&s.runs[..])
            + self.lists.compact.iter().chain(&self.lists.legacy).map(|l| 4 * l.len()).sum::<usize>()
    }
}

impl KeptMesh {
    /// The GPU split of this mesh for the dot-mask `ranks` (already gated:
    /// none while no dot layer relocates), as
    /// `TilePipeline::install_basemap_kept_masked` makes it. `None` when that
    /// install would not use a split -- the compact split is off
    /// (`GPUI_MAP_BASEMAP_COMPACT=0`), the tile does not split, or `ranks`
    /// do not align with `spans` -- and the frame thread then installs the
    /// tile as before.
    #[must_use]
    pub fn prepare_split(&self, spans: &[OpSpan], ranks: &crate::overlay::dotgrid::mask_class::MaskRanks) -> Option<PreparedSplit> {
        if !compact::basemap_compact_enabled() {
            return None;
        }
        let strokes = compact::basemap_compact_strokes_enabled();
        let source = self.source(spans);
        if !compact::mask_ranks_align_indices(source.indices().len(), spans, ranks) {
            return None;
        }
        source.split_with_mask(strokes, spans, ranks).map(|(split, lists)| PreparedSplit { split, lists })
    }
}

/// [`KeptMesh::source`].
pub enum KeptSource<'a> {
    Packed(PackedView<'a>),
    Full(&'a TileMesh),
}

impl KeptSource<'_> {
    /// The 92-byte mesh: borrowed, or rebuilt for a caller that needs the
    /// whole vertex slice (a tile that installs unsplit).
    #[must_use]
    pub fn tile_mesh(&self) -> std::borrow::Cow<'_, TileMesh> {
        match self {
            Self::Full(m) => std::borrow::Cow::Borrowed(*m),
            Self::Packed(v) => std::borrow::Cow::Owned(TileMesh {
                vertices: (0..v.vertex_count()).map(|i| v.vertex(i)).collect(),
                indices: v.mesh.indices.clone(),
            }),
        }
    }

    /// [`compact::split_source_with_mask`] on whichever form this is.
    #[must_use]
    pub fn split_with_mask(
        &self,
        strokes: bool,
        spans: &[OpSpan],
        ranks: &crate::overlay::dotgrid::mask_class::MaskRanks,
    ) -> Option<(compact::SplitTileMesh, compact::MaskIndexLists)> {
        match self {
            Self::Full(m) => compact::split_source_with_mask(*m, strokes, spans, ranks),
            Self::Packed(v) => compact::split_source_with_mask(v, strokes, spans, ranks),
        }
    }

    /// [`compact::split_source_with`] on whichever form this is.
    #[must_use]
    pub fn split_with(&self, strokes: bool) -> Option<compact::SplitTileMesh> {
        match self {
            Self::Full(m) => compact::split_source_with(*m, strokes),
            Self::Packed(v) => compact::split_source_with(v, strokes),
        }
    }

    #[must_use]
    pub fn indices(&self) -> &[u32] {
        match self {
            Self::Full(m) => &m.indices,
            Self::Packed(v) => &v.mesh.indices,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::style::DashPattern;
    use geo_types::{Geometry, LineString, Polygon};

    fn plan(width: f32, color: Rgba) -> Arc<PaintPlan> {
        let square = Arc::new(Geometry::Polygon(Polygon::new(
            LineString::from(vec![(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)]),
            vec![],
        )));
        let line = Arc::new(Geometry::LineString(LineString::from(vec![(0, 0), (50, 80), (100, 10)])));
        Arc::new(PaintPlan {
            ops: vec![
                PaintOp::Background { color },
                PaintOp::Fill { color_from: color, color_to: color, geometry: square },
                PaintOp::Line {
                    color_from: color,
                    color_to: Rgba { r: 0.1, g: 0.2, b: 0.3, a: 0.4 },
                    width_from: width,
                    width_to: width * 1.5,
                    gap_from: 0.0,
                    gap_to: 1.0,
                    cap: crate::style::LineCap::Round,
                    join: crate::style::LineJoin::Round,
                    dash: DashPattern::default(),
                    metrics: true,
                    geometry: line,
                },
            ],
        })
    }

    fn tess(plan: &PaintPlan) -> (TileMesh, Vec<OpSpan>) {
        crate::render::tessellate_plan_with_ranges(plan, 4096, crate::render::mesh::COORD_SCALE, Subdivision::NONE)
    }

    #[test]
    fn a_kept_mesh_rebuilds_the_tessellated_vertices_bit_for_bit() {
        let red = Rgba { r: 1.0, g: 0.0, b: 0.0, a: 1.0 };
        let p = plan(3.0, red);
        let (mesh, spans) = tess(&p);
        let kept = KeptMesh::pack(mesh.clone(), &spans, &p);
        assert!(kept.is_packed());
        let back = kept.to_tile_mesh(&spans);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&back.vertices), bytemuck::cast_slice::<_, u8>(&mesh.vertices));
        assert_eq!(back.indices, mesh.indices);
        // The paint runs are per run of ops, not per vertex: left out here,
        // where a three-op plan is most of a tiny mesh.
        assert!((kept.footprint_bytes() - kept.paint_bytes()) * 3 < mesh.footprint_bytes(), "24 + 4n against 92 + 4n bytes");
    }

    /// The compact form keeps the plan's paint, not the plan: the plan and
    /// its geometry go when `MapView`'s `cache` lets them go, and what the
    /// mesh does hold is in its footprint.
    #[test]
    fn a_kept_mesh_does_not_keep_its_plan_alive_and_counts_its_paint() {
        let red = Rgba { r: 1.0, g: 0.0, b: 0.0, a: 1.0 };
        let p = plan(3.0, red);
        let (mesh, spans) = tess(&p);
        let geometry = match &p.ops[1] {
            PaintOp::Fill { geometry, .. } => Arc::downgrade(geometry),
            _ => unreachable!("op 1 is the fill"),
        };
        let kept = KeptMesh::pack(mesh.clone(), &spans, &p);
        let KeptMesh::Packed(packed) = &kept else { panic!("packs") };
        assert_eq!(Arc::strong_count(&p), 1, "the mesh holds no reference to the plan");
        assert_eq!(packed.paint.len(), 3, "background, fill, line: three paints");
        let bare = crate::render::vec_block_bytes::<KeptVertex>(packed.vertices.capacity())
            + crate::render::vec_block_bytes::<u32>(packed.indices.capacity());
        assert_eq!(kept.footprint_bytes(), bare + packed.paint.footprint_bytes());
        assert!(packed.paint.footprint_bytes() > 0);
        drop(p);
        assert!(geometry.upgrade().is_none(), "the plan's geometry is freed with the plan");
        let back = kept.to_tile_mesh(&spans);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&back.vertices), bytemuck::cast_slice::<_, u8>(&mesh.vertices));
    }

    /// Ops of one paint share a run; a paint that differs only in the sign
    /// of a zero does not (the vertex keeps the bits).
    #[test]
    fn equal_op_paints_share_a_run_bit_for_bit() {
        let fill = |r: f32| PaintOp::Fill {
            color_from: Rgba { r, g: 0.0, b: 0.0, a: 1.0 },
            color_to: Rgba { r, g: 0.0, b: 0.0, a: 1.0 },
            geometry: Arc::new(Geometry::Point(geo_types::Point::new(0, 0))),
        };
        let plan = PaintPlan { ops: vec![fill(0.5), fill(0.5), fill(0.0), fill(-0.0), fill(-0.0), fill(0.5)] };
        let runs = PaintRuns::of(&plan);
        assert_eq!(runs.len(), 4);
        assert_eq!(runs.run_of_ops().collect::<Vec<_>>(), vec![0, 0, 1, 2, 2, 3]);
    }

    #[test]
    fn a_kept_paint_rewrite_matches_the_92_byte_rewrite() {
        let red = Rgba { r: 1.0, g: 0.0, b: 0.0, a: 1.0 };
        let blue = Rgba { r: 0.0, g: 0.0, b: 1.0, a: 0.5 };
        let (old, new) = (plan(3.0, red), plan(7.0, blue));
        let (mut mesh, spans) = tess(&old);
        let mut kept = KeptMesh::pack(mesh.clone(), &spans, &old);
        crate::render::rewrite_paint_attributes(&mut mesh, &spans, &new);
        kept.rewrite_paint(&spans, &new);
        assert_eq!(kept.to_tile_mesh(&spans).vertices, mesh.vertices);
    }

    #[test]
    fn a_kept_splice_matches_the_92_byte_splice() {
        let red = Rgba { r: 1.0, g: 0.0, b: 0.0, a: 1.0 };
        let old = plan(3.0, red);
        let mut ops = old.ops.clone();
        ops.remove(1);
        let new = Arc::new(PaintPlan { ops });
        let (mut mesh, mut spans) = tess(&old);
        let mut kept = KeptMesh::pack(mesh.clone(), &spans, &old);
        let mut kept_spans = spans.clone();
        let sub = Subdivision::NONE;
        let scale = crate::render::mesh::COORD_SCALE;
        assert!(crate::render::splice_changed_ops(&mut mesh, &mut spans, &old, &new, scale, 4096, sub));
        crate::render::rewrite_paint_attributes(&mut mesh, &spans, &new);
        assert!(kept.splice_changed_ops(&mut kept_spans, &old, &new, scale, 4096, sub));
        assert!(kept.is_packed());
        assert_eq!(kept_spans, spans);
        let back = kept.to_tile_mesh(&kept_spans);
        assert_eq!(back.vertices, mesh.vertices);
        assert_eq!(back.indices, mesh.indices);
    }

    #[test]
    fn a_vertex_the_paint_does_not_describe_keeps_the_92_byte_mesh() {
        let red = Rgba { r: 1.0, g: 0.0, b: 0.0, a: 1.0 };
        let p = plan(3.0, red);
        let (mut mesh, spans) = tess(&p);
        let at = spans[1].vertices.start;
        mesh.vertices[at].color[0] = 0.5;
        assert!(!KeptMesh::pack(mesh, &spans, &p).is_packed());
    }

    /// The dense Shinjuku z14 tile under Liberty, through the zoom
    /// crossings `MapView` makes on it (14 -> 15 splice, 15 -> 16 and back
    /// paint rewrites, 15 -> 14 splice), and the same data as a z1 tile at
    /// each pole (the globe subdivision's cuts and pole vertices): the kept
    /// mesh packs, and after every step it is the 92-byte mesh vertex for
    /// vertex, with the same spans, and splits to the same GPU bodies.
    #[test]
    fn the_dense_fixture_keeps_compactly_through_every_crossing() {
        let root = env!("CARGO_MANIFEST_DIR");
        let bytes = std::fs::read(format!("{root}/benches/fixtures/shinjuku_z14.pbf")).expect("vendored Shinjuku tile");
        let decoded = crate::mvt::decode(bytes).expect("fixture decodes");
        let style_bytes = std::fs::read(format!("{root}/examples/liberty-style.json")).expect("liberty");
        let style = crate::style_spec::parse_and_compile(&style_bytes).expect("liberty compiles");
        let matched = crate::style::match_tile_static(&decoded, &style);
        let plan_at = |z: u8| Arc::new(crate::style::resolve_plan(&decoded, &style, &matched, z));
        let scale = crate::render::mesh::COORD_SCALE;
        let extent = crate::mvt::MVT_EXTENT;
        let same = |kept: &KeptMesh, kept_spans: &[OpSpan], mesh: &TileMesh, spans: &[OpSpan], step: &str| {
            assert!(kept.is_packed(), "{step}: packed");
            assert_eq!(kept_spans, spans, "{step}: spans");
            let back = kept.to_tile_mesh(kept_spans);
            assert!(
                bytemuck::cast_slice::<_, u8>(&back.vertices) == bytemuck::cast_slice::<_, u8>(&mesh.vertices),
                "{step}: vertices"
            );
            assert_eq!(back.indices, mesh.indices, "{step}: indices");
            let a = compact::split_tile_mesh_with(mesh, true).map(|s| (s.runs.clone(), s.table().texels, s.legacy.vertices));
            let b = kept.source(kept_spans).split_with(true).map(|s| (s.runs.clone(), s.table().texels, s.legacy.vertices));
            assert_eq!(a, b, "{step}: split");
        };

        let tile = crate::geo::TileId { z: 14, x: 14549, y: 6451 };
        let sub = Subdivision::for_tile(tile);
        let plans = [plan_at(14), plan_at(15), plan_at(16)];
        let (mut mesh, mut spans) = crate::render::tessellate_plan_with_ranges(&plans[0], extent, scale, sub);
        let mut kept = KeptMesh::pack(mesh.clone(), &spans, &plans[0]);
        let mut kept_spans = spans.clone();
        same(&kept, &kept_spans, &mesh, &spans, "z14");
        assert!(kept.footprint_bytes() * 2 < mesh.footprint_bytes(), "at least 50 % smaller");
        let (mut rewrites, mut splices) = (0, 0);
        for (a, b) in [(0usize, 1usize), (1, 2), (2, 1), (1, 0)] {
            let (old, new) = (&plans[a], &plans[b]);
            if old == new {
                continue;
            }
            // `map_view::ops_share_geometry_set`: a paint rewrite, else a splice.
            let paint_only = old.ops.len() == new.ops.len()
                && old.ops.iter().zip(&new.ops).all(|(x, y)| match (x, y) {
                    (PaintOp::Background { .. }, PaintOp::Background { .. }) => true,
                    (PaintOp::Fill { geometry: g1, .. }, PaintOp::Fill { geometry: g2, .. }) => g1 == g2,
                    (
                        PaintOp::Line { geometry: g1, cap: c1, join: j1, metrics: m1, .. },
                        PaintOp::Line { geometry: g2, cap: c2, join: j2, metrics: m2, .. },
                    ) => g1 == g2 && c1 == c2 && j1 == j2 && m1 == m2,
                    (PaintOp::Extrusion { geometry: g1, .. }, PaintOp::Extrusion { geometry: g2, .. }) => g1 == g2,
                    _ => false,
                });
            if paint_only {
                crate::render::rewrite_paint_attributes(&mut mesh, &spans, new);
                kept.rewrite_paint(&kept_spans, new);
                rewrites += 1;
            } else {
                assert!(crate::render::splice_changed_ops(&mut mesh, &mut spans, old, new, scale, extent, sub));
                crate::render::rewrite_paint_attributes(&mut mesh, &spans, new);
                assert!(kept.splice_changed_ops(&mut kept_spans, old, new, scale, extent, sub));
                splices += 1;
            }
            same(&kept, &kept_spans, &mesh, &spans, &format!("z{} -> z{}", 14 + a, 14 + b));
        }
        assert!(rewrites >= 1 && splices >= 1, "the fixture crosses with paint and geometry changes: {rewrites} / {splices}");

        for pole in [crate::geo::TileId { z: 1, x: 0, y: 0 }, crate::geo::TileId { z: 1, x: 1, y: 1 }] {
            let sub = Subdivision::for_tile(pole);
            let (mesh, spans) = crate::render::tessellate_plan_with_ranges(&plans[0], extent, scale, sub);
            assert!(mesh.vertices.iter().any(|v| v.is_stroke < 0.0), "pole vertices exist");
            let kept = KeptMesh::pack(mesh.clone(), &spans, &plans[0]);
            same(&kept, &spans, &mesh, &spans, &format!("pole {pole:?}"));
        }
    }

    /// Every byte a split hands the GPU, in a comparable form.
    fn split_bytes(s: &compact::SplitTileMesh) -> Vec<Vec<u8>> {
        let mut out = vec![
            bytemuck::cast_slice(&s.legacy.vertices).to_vec(),
            bytemuck::cast_slice(&s.legacy.indices).to_vec(),
            bytemuck::cast_slice(&s.compact.vertices).to_vec(),
            s.compact.fill.bytes().to_vec(),
            s.compact.outline.bytes().to_vec(),
            bytemuck::cast_slice(&s.strokes).to_vec(),
            s.stroke_indices.bytes().to_vec(),
            bytemuck::cast_slice(&s.table().texels).to_vec(),
        ];
        for r in &s.runs {
            out.push(vec![r.body as u8]);
            out.push(bytemuck::cast_slice(&[r.indices.start, r.indices.end, r.base_vertex]).to_vec());
        }
        out
    }

    /// The split made off the frame thread (`KeptMesh::prepare_split`) is
    /// the one the frame thread made: for a fresh install, the bodies and
    /// the mask lists `split_with_mask` gives; for an in-place paint write,
    /// the bodies `split_with` gives (the lists do not change the bodies).
    /// The dense Shinjuku tile, ranked for the dot mask, through every
    /// crossing of a 14 -> 16 -> 14 sweep.
    #[test]
    fn a_split_prepared_off_the_frame_thread_is_the_frame_threads_split() {
        let root = env!("CARGO_MANIFEST_DIR");
        let bytes = std::fs::read(format!("{root}/benches/fixtures/shinjuku_z14.pbf")).expect("vendored Shinjuku tile");
        let decoded = crate::mvt::decode(bytes).expect("fixture decodes");
        let style_bytes = std::fs::read(format!("{root}/examples/liberty-style.json")).expect("liberty");
        let style = crate::style_spec::parse_and_compile(&style_bytes).expect("liberty compiles");
        let matched = crate::style::match_tile_static_masked(&decoded, &style, true);
        let tile = crate::geo::TileId { z: 14, x: 14549, y: 6451 };
        let sub = Subdivision::for_tile(tile);
        let (scale, extent) = (crate::render::mesh::COORD_SCALE, crate::mvt::MVT_EXTENT);
        let at = |z: u8| {
            let (plan, ranks) = crate::style::resolve_plan_with_mask(&decoded, &style, &matched, z);
            (Arc::new(plan), ranks)
        };
        let steps = [at(14), at(15), at(16), at(15), at(14)];
        assert!(!steps[0].1.ops.is_empty(), "the fixture ranks fills for the mask");
        let (mesh, mut spans) = crate::render::tessellate_plan_with_ranges(&steps[0].0, extent, scale, sub);
        let mut kept = KeptMesh::pack(mesh, &spans, &steps[0].0);
        let none = crate::overlay::dotgrid::mask_class::MaskRanks::default();
        for (i, (plan, ranks)) in steps.iter().enumerate() {
            if i > 0 {
                let old = &steps[i - 1].0;
                if old == plan {
                } else if crate::render::can_splice_changed_ops(old, plan) {
                    assert!(kept.splice_changed_ops(&mut spans, old, plan, scale, extent, sub));
                } else {
                    kept.rewrite_paint(&spans, plan);
                }
            }
            for r in [ranks, &none] {
                let prepared = kept.prepare_split(&spans, r).expect("the tile splits");
                let (split, lists) = kept.source(&spans).split_with_mask(true, &spans, r).expect("splits");
                assert!(split_bytes(&prepared.split) == split_bytes(&split), "step {i}: install bodies");
                assert_eq!(prepared.lists, lists, "step {i}: mask lists");
                let write = kept.source(&spans).split_with(true).expect("splits");
                assert!(split_bytes(&prepared.split) == split_bytes(&write), "step {i}: write bodies");
                assert!(prepared.footprint_bytes() > 0);
            }
        }
    }

    #[test]
    fn the_kept_split_is_the_92_byte_split() {
        let red = Rgba { r: 1.0, g: 0.0, b: 0.0, a: 1.0 };
        let p = plan(3.0, red);
        let (mesh, spans) = tess(&p);
        let kept = KeptMesh::pack(mesh.clone(), &spans, &p);
        let ranks = crate::overlay::dotgrid::mask_class::MaskRanks::default();
        let a = compact::split_tile_mesh_with_mask(&mesh, true, &spans, &ranks).map(|(s, l)| (s.runs.clone(), s.table().texels, l));
        let b = kept.source(&spans).split_with_mask(true, &spans, &ranks).map(|(s, l)| (s.runs.clone(), s.table().texels, l));
        assert_eq!(a, b);
    }
}
