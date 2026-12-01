//! Bytes for each basemap tile, by kind, and the heap peak of baking and
//! installing tiles: the measurement for issue 02 of the engine-perf spec
//! (`agentdocs/spec/engine-perf/issues/02-tile-gpu-memory-and-load-peak.md`).
//!
//! ```text
//! cargo run --release --example tile_bytes [-- --concurrency 1,4,14]
//! cargo run --release --example tile_bytes -- --steps DIR/12_3230_2032.pbf
//! cargo run --release --example tile_bytes -- --cover DIR
//! cargo run --release --example tile_bytes -- --estimate DIR/12_3230_2032.pbf
//! ```
//!
//! `--steps` gives the step table for one `z_x_y.pbf` tile instead of the
//! dense fixture, `--cover` loads a directory of them as a map's first
//! cover (see `cover_load`), and `--estimate` prints the stroke counts the
//! tessellation estimate is fitted to (see `estimate_by_kind`).
//!
//! Offline: the three vendored OpenFreeMap z14 tiles (`benches/fixtures/`)
//! under Liberty (`examples/liberty-style.json`, the `basic_map` style), at
//! display zoom 14, on a headless wgpu device. Each tile goes through the
//! same steps `map_view::bake_tile` and `MapView::paint`'s upload loop run:
//! decode, match, resolve with the dot-mask ranks, symbols, tessellate,
//! extrusions; then `TilePipeline::install_basemap_mesh_masked` and
//! `create_extrusion_buffers`.
//!
//! A counting global allocator gives the heap high-water mark of each step
//! (`peak`, above the heap the step started on) and what the step leaves
//! behind (`kept`). The concurrency rows bake `n` copies of the dense
//! Shinjuku tile on `n` threads at once, as the tokio blocking pool does
//! with every tile of a fresh cover.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use gpui_maps::geo::TileId;

/// `render::mesh::COORD_SCALE`, which is `pub(crate)` (as in `examples/stress_suite.rs`).
const COORD_SCALE: f32 = 1000.0;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            // A realloc that moves holds both blocks for the copy; count
            // the new one before the old one goes. One in place (a large
            // shrink, usually) holds only the larger size.
            let grow = if p == ptr { new_size.saturating_sub(layout.size()) } else { new_size };
            let now = LIVE.fetch_add(grow, Relaxed) + grow;
            PEAK.fetch_max(now, Relaxed);
            LIVE.fetch_sub(grow + layout.size() - new_size, Relaxed);
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs `f`, returning its value, the heap peak above the start, and the
/// heap it left behind.
fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, isize) {
    let start = LIVE.load(Relaxed);
    PEAK.store(start, Relaxed);
    let out = f();
    let peak = PEAK.load(Relaxed) - start;
    let kept = LIVE.load(Relaxed) as isize - start as isize;
    (out, peak, kept)
}

fn mb(b: impl TryInto<u64>) -> String {
    let b = b.try_into().unwrap_or(0);
    format!("{:.2}", b as f64 / 1e6)
}

struct Bake {
    decoded: Arc<gpui_maps::mvt::DecodedTile>,
    tile_match: Arc<gpui_maps::style::TileMatch>,
    plan: Arc<gpui_maps::style::PaintPlan>,
    ranks: gpui_maps::overlay::dotgrid::mask_class::MaskRanks,
    symbols: Arc<gpui_maps::style::SymbolPlan>,
    mesh: gpui_maps::render::TileMesh,
    ranges: Vec<gpui_maps::render::mesh::OpSpan>,
    extrusion: gpui_maps::render::extrusion::ExtrusionMesh,
}

fn bake(bytes: &[u8], style: &gpui_maps::style::Style, tile: TileId) -> Bake {
    let decoded = gpui_maps::mvt::decode(bytes.to_vec()).expect("fixture decodes");
    let tile_match = Arc::new(gpui_maps::style::match_tile_static_masked(&decoded, style, true));
    let (plan, ranks) = gpui_maps::style::resolve_plan_with_mask(&decoded, style, &tile_match, tile.z);
    let plan = Arc::new(plan);
    let symbols = Arc::new(gpui_maps::style::match_tile_symbols(&decoded, style, tile.z, 1.0));
    let (mesh, ranges) = gpui_maps::render::tessellate_plan_with_ranges(
        &plan,
        gpui_maps::mvt::MVT_EXTENT,
        COORD_SCALE,
        gpui_maps::render::subdivide::Subdivision::for_tile(tile),
    );
    let extrusion = gpui_maps::render::extrusion::tessellate_extrusions(&plan);
    Bake { decoded: Arc::new(decoded), tile_match, plan, ranks, symbols, mesh, ranges, extrusion }
}

fn main() {
    let mut concurrency = vec![1usize, 4, 14];
    let mut cover: Option<String> = None;
    let mut steps: Option<String> = None;
    let mut estimate: Option<String> = None;
    let mut split_only = false;
    let mut reuse: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--concurrency" => {
                concurrency = args.next().expect("a list").split(',').map(|n| n.parse().expect("a count")).collect();
            }
            "--cover" => cover = Some(args.next().expect("a directory of z_x_y.pbf tiles")),
            "--steps" => steps = Some(args.next().expect("a z_x_y.pbf tile")),
            "--estimate" => estimate = Some(args.next().expect("a z_x_y.pbf tile")),
            "--split" => split_only = true,
            "--reuse" => reuse = Some(args.next().expect("a directory of z_x_y.pbf tiles")),
            _ => {}
        }
    }
    let root = env!("CARGO_MANIFEST_DIR");
    let style_bytes = std::fs::read(format!("{root}/examples/liberty-style.json")).expect("liberty style");
    let style = Arc::new(gpui_maps::style_spec::parse_and_compile(&style_bytes).expect("liberty compiles"));
    if let Some(path) = estimate {
        estimate_by_kind(&path, &style);
        return;
    }
    if let Some(dir) = cover {
        cover_load(&dir, &style);
        return;
    }
    if let Some(dir) = reuse {
        reuse_replay(&dir, &style);
        return;
    }
    let fixtures = [
        ("singapore", "singapore_z14.pbf", TileId { z: 14, x: 12918, y: 8134 }),
        ("shinjuku", "shinjuku_z14.pbf", TileId { z: 14, x: 14549, y: 6451 }),
        ("manhattan", "manhattan_z14.pbf", TileId { z: 14, x: 4824, y: 6157 }),
    ];
    if split_only {
        split_stats(&fixtures, &style);
        return;
    }
    let ctx = pollster::block_on(gpui_maps::render::GpuContext::new_headless()).expect("headless device");
    let pipeline = gpui_maps::render::TilePipeline::new(&ctx, wgpu::TextureFormat::Rgba8Unorm);

    println!("## GPU bytes per tile, by kind (MB)\n");
    println!(
        "| tile | vertices | legacy vtx | legacy idx | legacy outline | fill vtx | fill idx | stroke vtx | stroke idx | paint table | mask | extrusion | model | total |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut cpu_rows = Vec::new();
    let mut peak_rows = Vec::new();
    for (name, file, tile) in fixtures {
        let bytes = std::fs::read(format!("{root}/benches/fixtures/{file}")).expect("fixture");
        let (b, bake_peak, bake_kept) = measure(|| bake(&bytes, &style, tile));
        let ((buffers, extrusion), install_peak, install_kept) = measure(|| {
            let buffers = pipeline.install_basemap_mesh_masked(&ctx, &b.mesh, &b.ranges, &b.ranks);
            let extrusion = pipeline.create_extrusion_buffers(&ctx, &b.extrusion);
            (buffers, extrusion)
        });
        let k = buffers.bytes_by_kind();
        assert_eq!(k.total(), buffers.device_bytes(), "the breakdown sums to device_bytes");
        let ext = extrusion.as_ref().map_or(0, gpui_maps::render::extrusion_gpu::ExtrusionGpu::device_bytes);
        let model = 240u64;
        println!(
            "| {name} | {} | {} | {}{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            b.mesh.vertices.len(),
            mb(k.legacy_vertex),
            mb(k.legacy_index),
            if k.legacy_index_u16 { " (u16)" } else { " (u32)" },
            mb(k.legacy_outline),
            mb(k.fill_vertex),
            mb(k.fill_index),
            mb(k.stroke_vertex),
            mb(k.stroke_index),
            mb(k.paint_table),
            mb(k.mask),
            mb(ext),
            mb(model),
            mb(k.total() + ext + model),
        );
        let vtx = std::mem::size_of::<gpui_maps::render::Vertex>();
        let kept = gpui_maps::render::kept::KeptMesh::pack(b.mesh.clone(), &b.ranges, &b.plan);
        cpu_rows.push(format!(
            "| {name} | {} | {} / {} | {} / {} | {}{} | {} | {} | {} | {} | {} |",
            mb(b.decoded.footprint_bytes()),
            mb(b.mesh.vertices.len() * vtx),
            mb(b.mesh.vertices.capacity() * vtx),
            mb(b.mesh.indices.len() * 4),
            mb(b.mesh.indices.capacity() * 4),
            mb(kept.footprint_bytes()),
            if kept.is_packed() { "" } else { " (not packed)" },
            mb(b.ranges.capacity() * std::mem::size_of::<gpui_maps::render::mesh::OpSpan>()),
            mb(b.tile_match.footprint_bytes()),
            mb(b.plan.footprint_bytes()),
            mb(b.symbols.footprint_bytes()),
            mb(b.extrusion.upload_bytes()),
        ));
        peak_rows.push(format!(
            "| {name} | {} | {} | {} | {} |",
            mb(bake_peak),
            mb(bake_kept.max(0)),
            mb(install_peak),
            mb(install_kept.max(0)),
        ));
        drop((buffers, extrusion, b));
    }
    println!("\n## CPU bytes kept per tile (MB): mesh is used / capacity\n");
    println!("| tile | decoded | mesh vertices | mesh indices | kept mesh | op spans | match | plan | symbols | extrusion mesh |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for r in cpu_rows {
        println!("{r}");
    }
    println!("\n## Heap peak above start, and heap kept, per step (MB)\n");
    println!("| tile | bake peak | bake kept | install peak | install kept |");
    println!("|---|---|---|---|---|");
    for r in peak_rows {
        println!("{r}");
    }

    // `--steps Z_X_Y.pbf`: the step table for that tile instead.
    let (dense, tile) = match &steps {
        Some(path) => {
            let stem = std::path::Path::new(path).file_stem().expect("a z_x_y.pbf name").to_string_lossy().into_owned();
            let n: Vec<u32> = stem.split('_').map(|n| n.parse().expect("z_x_y")).collect();
            (std::fs::read(path).expect("tile"), TileId { z: n[0] as u8, x: n[1], y: n[2] })
        }
        None => (
            std::fs::read(format!("{root}/benches/fixtures/shinjuku_z14.pbf")).expect("fixture"),
            TileId { z: 14, x: 14549, y: 6451 },
        ),
    };
    let dense = Arc::new(dense);
    println!("\n## Bake and install steps of the dense tile: heap peak and kept (MB)\n");
    println!("| step | peak | kept |");
    println!("|---|---|---|");
    let row = |name: &str, peak: usize, kept: isize| println!("| {name} | {} | {} |", mb(peak), mb(kept.max(0)));
    let (decoded, p, k) = measure(|| gpui_maps::mvt::decode(dense.to_vec()).expect("decodes"));
    row("decode", p, k);
    let (tile_match, p, k) = measure(|| gpui_maps::style::match_tile_static_masked(&decoded, &style, true));
    row("match", p, k);
    let ((plan, ranks), p, k) = measure(|| gpui_maps::style::resolve_plan_with_mask(&decoded, &style, &tile_match, tile.z));
    row("resolve", p, k);
    let (_symbols, p, k) = measure(|| gpui_maps::style::match_tile_symbols(&decoded, &style, tile.z, 1.0));
    row("symbols", p, k);
    let ((mesh, ranges), p, k) = measure(|| {
        gpui_maps::render::tessellate_plan_with_ranges(
            &plan,
            gpui_maps::mvt::MVT_EXTENT,
            COORD_SCALE,
            gpui_maps::render::subdivide::Subdivision::for_tile(tile),
        )
    });
    row("tessellate", p, k);
    // `MapView` keeps the mesh in the compact form (`render::kept`): the
    // pack runs on the pool right after the tessellation, with the 92-byte
    // mesh moved in and dropped (here a copy made outside the step).
    let copy = mesh.clone();
    let plan_arc = Arc::new(plan.clone());
    let (kept, p, k) = measure(|| gpui_maps::render::kept::KeptMesh::pack(copy, &ranges, &plan_arc));
    row("pack (the 92-byte mesh moved in)", p, k);
    drop((kept, plan_arc));
    let (extrusion, p, k) = measure(|| gpui_maps::render::extrusion::tessellate_extrusions(&plan));
    row("extrusions", p, k);
    let (split, p, k) = measure(|| gpui_maps::render::compact::split_tile_mesh_with_mask(&mesh, true, &ranges, &ranks));
    row("install: split", p, k);
    drop(split);
    // The split's content, hashed: equal across two builds means the
    // bodies, lists, paints and runs the GPU gets are byte-identical.
    for (name, file, tile) in fixtures {
        let bytes = std::fs::read(format!("{root}/benches/fixtures/{file}")).expect("fixture");
        let b = bake(&bytes, &style, tile);
        for strokes in [true, false] {
            let digest = gpui_maps::render::compact::split_tile_mesh_with_mask(&b.mesh, strokes, &b.ranges, &b.ranks)
                .map(|(s, lists)| split_digest(&s, &lists));
            println!("split digest {name} strokes={strokes}: {digest:016x?}");
        }
    }
    let (buffers, p, k) = measure(|| pipeline.install_basemap_mesh_masked(&ctx, &mesh, &ranges, &ranks));
    row("install: split + upload", p, k);
    let (ext, p, k) = measure(|| pipeline.create_extrusion_buffers(&ctx, &extrusion));
    row("install: extrusion upload", p, k);
    drop((buffers, ext, mesh, ranges, extrusion, plan, ranks, tile_match, decoded));
    println!("\n## Concurrent bakes of the dense tile: heap peak and kept (MB)\n");
    println!("| threads | peak | kept | peak / kept |");
    println!("|---|---|---|---|");
    for n in concurrency {
        let (bakes, peak, kept) = measure(|| {
            let handles: Vec<_> = (0..n)
                .map(|_| {
                    let dense = Arc::clone(&dense);
                    let style = Arc::clone(&style);
                    std::thread::spawn(move || bake(&dense, &style, tile))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("bake")).collect::<Vec<_>>()
        });
        println!("| {n} | {} | {} | {:.2} |", mb(peak), mb(kept.max(0)), peak as f64 / kept.max(1) as f64);
        drop(bakes);
    }
}

/// `--cover DIR`: a headless stand-in for a map's first cover. Every
/// `z_x_y.pbf` tile in `DIR` is baked on its own thread at once (the tokio
/// blocking pool runs a fresh cover's bakes that way), then installed one
/// after another on this thread (`MapView::paint`'s upload loop), and
/// everything is kept, as the caches keep it. Prints the heap and RSS
/// peaks against what is held one second after the last install.
fn cover_load(dir: &str, style: &Arc<gpui_maps::style::Style>) {
    let mut tiles: Vec<(TileId, Vec<u8>)> = std::fs::read_dir(dir)
        .expect("cover directory")
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let stem = name.strip_suffix(".pbf")?;
            let mut it = stem.split('_').map(|n| n.parse::<u32>());
            let (z, x, y) = (it.next()?.ok()?, it.next()?.ok()?, it.next()?.ok()?);
            Some((TileId { z: z as u8, x, y }, std::fs::read(e.path()).ok()?))
        })
        .collect();
    tiles.sort_by_key(|(t, _)| (t.x, t.y));
    let ctx = pollster::block_on(gpui_maps::render::GpuContext::new_headless()).expect("headless device");
    let pipeline = gpui_maps::render::TilePipeline::new(&ctx, wgpu::TextureFormat::Rgba8Unorm);
    let rss_peak = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sampler = {
        let (rss_peak, stop) = (Arc::clone(&rss_peak), Arc::clone(&stop));
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                rss_peak.fetch_max(gpui_maps::render::rss_bytes() as usize, Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        })
    };
    let rss_start = gpui_maps::render::rss_bytes();
    let heap_start = LIVE.load(Relaxed);
    PEAK.store(heap_start, Relaxed);
    let started = std::time::Instant::now();
    let bakes: Vec<(TileId, Bake)> = std::thread::scope(|s| {
        let handles: Vec<_> = tiles
            .iter()
            .map(|(tile, bytes)| {
                let style = Arc::clone(style);
                let tile = *tile;
                s.spawn(move || (tile, bake(bytes, &style, tile)))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("bake")).collect()
    });
    let baked_ms = started.elapsed().as_secs_f64() * 1e3;
    let heap_after_bake = LIVE.load(Relaxed);
    let bake_peak = PEAK.load(Relaxed) - heap_start;
    let mut install_peak = 0usize;
    let mut installed = Vec::new();
    let mut gpu = 0u64;
    for (_, b) in &bakes {
        let before = LIVE.load(Relaxed);
        PEAK.store(before, Relaxed);
        let buffers = pipeline.install_basemap_mesh_masked(&ctx, &b.mesh, &b.ranges, &b.ranks);
        install_peak = install_peak.max(PEAK.load(Relaxed) - before);
        let extrusion = pipeline.create_extrusion_buffers(&ctx, &b.extrusion);
        gpu += buffers.device_bytes() + extrusion.as_ref().map_or(0, gpui_maps::render::extrusion_gpu::ExtrusionGpu::device_bytes);
        installed.push((buffers, extrusion));
    }
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).ok();
    let total_ms = started.elapsed().as_secs_f64() * 1e3;
    let heap_peak = bake_peak.max(heap_after_bake - heap_start + install_peak);
    std::thread::sleep(std::time::Duration::from_secs(1));
    stop.store(true, Relaxed);
    sampler.join().ok();
    let heap_kept = LIVE.load(Relaxed) - heap_start;
    let rss_settled = gpui_maps::render::rss_bytes();
    let rss_peak = rss_peak.load(Relaxed) as u64;
    println!(
        "cover {} tiles: bake {baked_ms:.0} ms, all installed {total_ms:.0} ms | heap: peak {} MB (bakes {} MB, largest install +{} MB), after bakes {} MB, kept {} MB, peak/kept {:.2} | rss: start {} MB, peak {} MB, settled {} MB, peak/settled {:.2} | gpu {} MB",
        tiles.len(),
        mb(heap_peak),
        mb(bake_peak),
        mb(install_peak),
        mb(heap_after_bake - heap_start),
        mb(heap_kept),
        heap_peak as f64 / heap_kept.max(1) as f64,
        mb(rss_start),
        mb(rss_peak),
        mb(rss_settled),
        rss_peak as f64 / rss_settled.max(1) as f64,
        mb(gpu),
    );
    drop((installed, bakes));
}

/// FNV-1a over everything a split hands the GPU.
fn split_digest(s: &gpui_maps::render::compact::SplitTileMesh, lists: &gpui_maps::render::compact::MaskIndexLists) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
        }
        h = (h ^ b.len() as u64).wrapping_mul(0x100_0000_01b3);
    };
    eat(bytemuck::cast_slice(&s.legacy.vertices));
    eat(bytemuck::cast_slice(&s.legacy.indices));
    eat(bytemuck::cast_slice(&s.compact.vertices));
    eat(s.compact.fill.bytes());
    eat(&[s.compact.fill.format() == wgpu::IndexFormat::Uint16].map(u8::from));
    eat(s.compact.outline.bytes());
    eat(bytemuck::cast_slice(&s.strokes));
    eat(s.stroke_indices.bytes());
    eat(&[s.stroke_indices.format() == wgpu::IndexFormat::Uint16].map(u8::from));
    for (from, to) in &s.paints {
        eat(bytemuck::cast_slice(&[from.r, from.g, from.b, from.a, to.r, to.g, to.b, to.a]));
    }
    for p in &s.stroke_paints {
        eat(bytemuck::cast_slice(&[p.color, p.color_to, p.widths]));
    }
    for p in &s.table_paints {
        eat(bytemuck::cast_slice(&[p.color, p.color_to, p.widths, p.dash_runs]));
        eat(bytemuck::cast_slice(&[p.is_stroke]));
    }
    for r in &s.runs {
        eat(&[r.body as u8]);
        eat(bytemuck::cast_slice(&[r.indices.start, r.indices.end, r.base_vertex]));
    }
    for l in lists.compact.iter().chain(&lists.legacy) {
        eat(bytemuck::cast_slice(l));
    }
    for w in lists.compact_windows.iter().chain(&lists.legacy_windows).flatten() {
        eat(bytemuck::cast_slice(&[w.base_vertex, w.first]));
    }
    eat(bytemuck::cast_slice(&s.table().texels));
    h
}

/// `tile_bytes --estimate Z_X_Y.pbf`: per line cap and join, the lines,
/// input points and the vertices and indices lyon makes of them -- what
/// `render::mesh`'s stroke estimate is fitted to. With
/// `GPUI_MAP_PROBE_ESTIMATE=1` (and `--features probe`) each tessellation
/// also prints its estimate.
fn estimate_by_kind(path: &str, style: &gpui_maps::style::Style) {
    use gpui_maps::style::PaintOp;
    let stem = std::path::Path::new(path).file_stem().expect("name").to_string_lossy().into_owned();
    let n: Vec<u32> = stem.split('_').map(|n| n.parse().expect("z_x_y")).collect();
    let tile = TileId { z: n[0] as u8, x: n[1], y: n[2] };
    let b = bake(&std::fs::read(path).expect("tile"), style, tile);
    use gpui_maps::style::{LineCap, LineJoin};
    for cap in [LineCap::Butt, LineCap::Round, LineCap::Square] {
        for join in [LineJoin::Round, LineJoin::Miter, LineJoin::Bevel] {
            let ops: Vec<PaintOp> = b
                .plan
                .ops
                .iter()
                .filter(|o| matches!(o, PaintOp::Line { cap: c, join: j, .. } if *c == cap && *j == join))
                .filter(|o| matches!(o, PaintOp::Line { geometry, .. } if matches!(&**geometry, geo_types::Geometry::LineString(_) | geo_types::Geometry::MultiLineString(_))))
                .cloned()
                .collect();
            if ops.is_empty() {
                continue;
            }
            let (mut lines, mut points) = (0usize, 0usize);
            for o in &ops {
                if let PaintOp::Line { geometry, .. } = o {
                    match &**geometry {
                        geo_types::Geometry::LineString(l) => {
                            lines += 1;
                            points += l.0.len();
                        }
                        geo_types::Geometry::MultiLineString(ml) => {
                            for l in &ml.0 {
                                lines += 1;
                                points += l.0.len();
                            }
                        }
                        _ => {}
                    }
                }
            }
            let plan = gpui_maps::style::PaintPlan { ops };
            let (mesh, _) = gpui_maps::render::tessellate_plan_with_ranges(
                &plan,
                gpui_maps::mvt::MVT_EXTENT,
                COORD_SCALE,
                gpui_maps::render::subdivide::Subdivision::for_tile(tile),
            );
            println!("fit {cap:?} {join:?} lines {lines} points {points} vertices {} indices {}", mesh.vertices.len(), mesh.indices.len());
        }
    }
}

/// `tile_bytes --split`: per fixture, the draw calls a split tile issues:
/// its runs (one draw each) by body, and the dot mask's list windows (one
/// draw each), with each body's vertex count.
fn split_stats(fixtures: &[(&str, &str, TileId)], style: &gpui_maps::style::Style) {
    let root = env!("CARGO_MANIFEST_DIR");
    println!("| tile | tile draws | fill / stroke / rest runs | mask draws (lists) | fill / stroke / rest vertices | window copies |");
    println!("|---|---|---|---|---|---|");
    for &(name, file, tile) in fixtures {
        let bytes = std::fs::read(format!("{root}/benches/fixtures/{file}")).expect("fixture");
        let b = bake(&bytes, style, tile);
        let (s, lists) =
            gpui_maps::render::compact::split_tile_mesh_with_mask(&b.mesh, true, &b.ranges, &b.ranks).expect("splits");
        use gpui_maps::render::compact::RunBody;
        let count = |body: RunBody| s.runs.iter().filter(|r| r.body == body).count();
        let mask_draws: usize = lists
            .compact_windows
            .iter()
            .chain(&lists.legacy_windows)
            .map(Vec::len)
            .sum();
        let mask_lists = lists.compact.iter().chain(&lists.legacy).filter(|l| !l.is_empty()).count();
        // Vertices the split copied into a later window: its vertices
        // against the distinct source vertices its triangles use.
        let mut used = vec![false; b.mesh.vertices.len()];
        for &i in &b.mesh.indices {
            used[i as usize] = true;
        }
        let distinct = used.iter().filter(|&&u| u).count();
        let copies = s.compact.vertices.len() + s.strokes.len() + s.legacy.vertices.len() - distinct;
        println!(
            "| {name} | {} | {} / {} / {} | {mask_draws} ({mask_lists}) | {} / {} / {} | {copies} |",
            s.runs.len(),
            count(RunBody::Fill),
            count(RunBody::Stroke),
            count(RunBody::Legacy),
            s.compact.vertices.len(),
            s.strokes.len(),
            s.legacy.vertices.len(),
        );
    }
}

/// `map_view::ops_share_geometry_set`, which is private: the test a rebake
/// passes to keep the resident CPU mesh and rewrite only its paint.
fn ops_share_geometry_set(old: &[gpui_maps::style::PaintOp], new: &[gpui_maps::style::PaintOp]) -> bool {
    use gpui_maps::style::PaintOp;
    old.len() == new.len()
        && old.iter().zip(new).all(|(a, b)| match (a, b) {
            (PaintOp::Background { .. }, PaintOp::Background { .. }) => true,
            (PaintOp::Fill { geometry: g1, .. }, PaintOp::Fill { geometry: g2, .. }) => g1 == g2,
            (
                PaintOp::Line { geometry: g1, cap: c1, join: j1, metrics: m1, .. },
                PaintOp::Line { geometry: g2, cap: c2, join: j2, metrics: m2, .. },
            ) => g1 == g2 && c1 == c2 && j1 == j2 && m1 == m2,
            (
                PaintOp::Extrusion { group: g1, row: r1, geometry: a },
                PaintOp::Extrusion { group: g2, row: r2, geometry: b },
            ) => g1 == g2 && a == b && r1.same_shape(r2),
            _ => false,
        })
}

/// `tile_bytes --reuse DIR`: how a zoom sweep uses the CPU mesh
/// `mesh_cache` keeps after upload, replayed tile by tile on real tiles
/// (`DIR`: `z_x_y.pbf`; OpenFreeMap tops out at z14, so z15 and z16 draw
/// the z14 tiles overzoomed). For each tile and each display-zoom crossing
/// its source stays drawn across (z14 -> 15 -> 16, and back), the
/// outcome `map_view::rebake_tile` picks from the two plans -- unchanged,
/// paint-only rewrite or splice (both read the CPU mesh), or a whole
/// re-tessellation -- and what each costs, for the 92-byte `TileMesh` and
/// for the compact `render::kept::KeptMesh` `mesh_cache` keeps now: the
/// pool's rewrite or splice (on a copy made outside the timing), and the
/// frame thread's split of the result for the GPU. The split of both forms
/// is hashed (`split_digest`): equal means the GPU gets the same bytes. So
/// is the split made off the frame thread (`KeptMesh::prepare_split`).
/// Unmasked, as `basic_map`. Times are the median of 5.
fn reuse_replay(dir: &str, style: &gpui_maps::style::Style) {
    use gpui_maps::render::kept::KeptMesh;
    let mut tiles: Vec<(TileId, Vec<u8>)> = std::fs::read_dir(dir)
        .expect("tile directory")
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let stem = name.strip_suffix(".pbf")?;
            let mut it = stem.split('_').map(|n| n.parse::<u32>());
            let (z, x, y) = (it.next()?.ok()?, it.next()?.ok()?, it.next()?.ok()?);
            Some((TileId { z: z as u8, x, y }, std::fs::read(e.path()).ok()?))
        })
        .collect();
    tiles.sort_by_key(|(t, _)| (t.z, t.x, t.y));
    let median_ms = |f: &mut dyn FnMut()| {
        let mut v: Vec<f64> = (0..5)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    // A rewrite or splice timed on `copies` made before the clock starts.
    let median_on_copies = |make: &dyn Fn() -> Box<dyn FnMut()>| {
        let mut runs: Vec<Box<dyn FnMut()>> = (0..5).map(|_| make()).collect();
        let mut v: Vec<f64> = runs
            .iter_mut()
            .map(|f| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    let vtx = std::mem::size_of::<gpui_maps::render::Vertex>();
    println!("| tile | 92 B mesh MB | kept MB | packed | tessellate ms | pack ms | crossing | outcome | 92 B pool ms | kept pool ms | 92 B split ms | kept split ms | same GPU bytes |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let (mut full_total, mut kept_total, mut tiles_z14) = (0usize, 0usize, 0usize);
    let mut resident: Vec<(gpui_maps::render::TileMesh, Vec<gpui_maps::render::mesh::OpSpan>, Arc<gpui_maps::style::PaintPlan>)> = Vec::new();
    for (tile, bytes) in &tiles {
        let decoded = gpui_maps::mvt::decode(bytes.clone()).expect("tile decodes");
        let matched = gpui_maps::style::match_tile_static_masked(&decoded, style, false);
        let zooms: Vec<u8> = if tile.z >= 14 { vec![tile.z, tile.z + 1, tile.z + 2] } else { vec![tile.z] };
        let resolved: Vec<_> =
            zooms.iter().map(|&z| gpui_maps::style::resolve_plan_with_mask(&decoded, style, &matched, z)).collect();
        let plans: Vec<Arc<gpui_maps::style::PaintPlan>> = resolved.iter().map(|(p, _)| Arc::new(p.clone())).collect();
        let ranks: Vec<_> = resolved.into_iter().map(|(_, r)| r).collect();
        let sub = gpui_maps::render::subdivide::Subdivision::for_tile(*tile);
        let tess = |plan: &gpui_maps::style::PaintPlan| {
            gpui_maps::render::tessellate_plan_with_ranges(plan, gpui_maps::mvt::MVT_EXTENT, COORD_SCALE, sub)
        };
        let (mesh, ranges) = tess(&plans[0]);
        let mesh_bytes = mesh.vertices.len() * vtx + 4 * mesh.indices.len();
        let kept = KeptMesh::pack(mesh.clone(), &ranges, &plans[0]);
        let kept_bytes = kept.footprint_bytes();
        let tess_ms = median_ms(&mut || {
            std::hint::black_box(tess(&plans[0]));
        });
        let pack_ms = median_on_copies(&|| {
            let (m, r, p) = (mesh.clone(), ranges.clone(), Arc::clone(&plans[0]));
            Box::new(move || {
                std::hint::black_box(KeptMesh::pack(m.clone(), &r, &p));
            })
        });
        let name = format!("{}/{}/{}", tile.z, tile.x, tile.y);
        let packed = if kept.is_packed() { "yes" } else { "no" };
        if zooms.len() == 1 {
            println!(
                "| {name} | {} | {} | {packed} | {tess_ms:.1} | {pack_ms:.1} | {}: a new source zoom | none | - | - | - | - | - |",
                mb(mesh_bytes),
                mb(kept_bytes),
                tile.z
            );
            continue;
        }
        full_total += mesh_bytes;
        kept_total += kept_bytes;
        tiles_z14 += 1;
        resident.push((mesh.clone(), ranges.clone(), Arc::clone(&plans[0])));
        for (a, b) in [(0usize, 1usize), (1, 2), (2, 1), (1, 0)] {
            let (old, new) = (&plans[a], &plans[b]);
            // Both forms of the mesh as `mesh_cache` holds it at zoom `a`.
            let (m0, r0) = tess(old);
            let k0 = KeptMesh::pack(m0.clone(), &r0, old);
            let (outcome, full_ms, kept_ms, full_after, kept_after) = if old == new {
                ("unchanged", 0.0, 0.0, (m0.clone(), r0.clone()), (k0.clone(), r0.clone()))
            } else if ops_share_geometry_set(&old.ops, &new.ops) {
                let full_ms = median_on_copies(&|| {
                    let (mut m, r, new) = (m0.clone(), r0.clone(), Arc::clone(new));
                    Box::new(move || gpui_maps::render::rewrite_paint_attributes(&mut m, &r, &new))
                });
                let kept_ms = median_on_copies(&|| {
                    let (mut k, r, new) = (k0.clone(), r0.clone(), Arc::clone(new));
                    Box::new(move || k.rewrite_paint(&r, &new))
                });
                let mut m = m0.clone();
                gpui_maps::render::rewrite_paint_attributes(&mut m, &r0, new);
                let mut k = k0.clone();
                k.rewrite_paint(&r0, new);
                ("paint rewrite", full_ms, kept_ms, (m, r0.clone()), (k, r0.clone()))
            } else if gpui_maps::render::can_splice_changed_ops(old, new) {
                let splice_full = |m: &mut gpui_maps::render::TileMesh, r: &mut Vec<gpui_maps::render::mesh::OpSpan>| {
                    gpui_maps::render::splice_changed_ops(m, r, old, new, COORD_SCALE, gpui_maps::mvt::MVT_EXTENT, sub);
                    gpui_maps::render::rewrite_paint_attributes(m, r, new);
                };
                let splice_kept = |k: &mut KeptMesh, r: &mut Vec<gpui_maps::render::mesh::OpSpan>| {
                    k.splice_changed_ops(r, old, new, COORD_SCALE, gpui_maps::mvt::MVT_EXTENT, sub);
                };
                let mut copies_full: Vec<_> = (0..5).map(|_| (m0.clone(), r0.clone())).collect();
                let mut copies_kept: Vec<_> = (0..5).map(|_| (k0.clone(), r0.clone())).collect();
                let mut tf: Vec<f64> = copies_full
                    .iter_mut()
                    .map(|(m, r)| {
                        let t = std::time::Instant::now();
                        splice_full(m, r);
                        t.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                let mut tk: Vec<f64> = copies_kept
                    .iter_mut()
                    .map(|(k, r)| {
                        let t = std::time::Instant::now();
                        splice_kept(k, r);
                        t.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                tf.sort_by(f64::total_cmp);
                tk.sort_by(f64::total_cmp);
                let full_after = copies_full.swap_remove(0);
                let kept_after = copies_kept.swap_remove(0);
                ("splice", tf[2], tk[2], full_after, kept_after)
            } else {
                ("re-tessellate", f64::NAN, f64::NAN, tess(new), {
                    let (m, r) = tess(new);
                    (KeptMesh::pack(m, &r, new), r)
                })
            };
            // The frame thread's split of the result, both forms, and
            // whether they hand the GPU the same bytes.
            let (fm, fr) = &full_after;
            let (km, kr) = &kept_after;
            let rk = &ranks[b];
            let full_split_ms = median_ms(&mut || {
                std::hint::black_box(gpui_maps::render::compact::split_tile_mesh_with_mask(fm, true, fr, rk));
            });
            let kept_split_ms = median_ms(&mut || {
                std::hint::black_box(km.source(kr).split_with_mask(true, kr, rk));
            });
            let df = gpui_maps::render::compact::split_tile_mesh_with_mask(fm, true, fr, rk).map(|(s, l)| split_digest(&s, &l));
            let dk = km.source(kr).split_with_mask(true, kr, rk).map(|(s, l)| split_digest(&s, &l));
            // The split `MapView` now makes on the pool beside the rebake
            // (`KeptMesh::prepare_split`, issue 07): the same bytes.
            let dp = km.prepare_split(kr, rk).map(|p| split_digest(&p.split, &p.lists));
            let same = df == dk && dk == dp && fr == kr;
            println!(
                "| {name} | {} | {} | {packed} | {tess_ms:.1} | {pack_ms:.1} | {} -> {} | {outcome} | {full_ms:.2} | {kept_ms:.2} | {full_split_ms:.1} | {kept_split_ms:.1} | {} |",
                mb(mesh_bytes),
                mb(kept_bytes),
                zooms[a],
                zooms[b],
                if same { "yes" } else { "NO" },
            );
            assert!(same, "{name} {} -> {}: the kept mesh must split to the 92-byte mesh's bytes", zooms[a], zooms[b]);
        }
    }
    println!("\n{tiles_z14} z14 tiles: 92-byte mesh {} MB, kept mesh {} MB", mb(full_total), mb(kept_total));
    // The kept mesh holds its plan's paint runs, not the plan: before, it
    // held the plan (`Arc`), uncounted, alive as long as the mesh.
    let runs: usize = resident.iter().map(|(m, r, p)| KeptMesh::pack(m.clone(), r, p).paint_bytes()).sum();
    let plans: usize = resident.iter().map(|(_, _, p)| p.footprint_bytes()).sum();
    println!(
        "kept meshes' paint runs {} MB (counted in kept mesh); the plans they no longer keep alive {} MB",
        mb(runs),
        mb(plans)
    );
    // The heap the resident tiles' triangulations hold, each form alone
    // (the counting allocator), with their spans.
    let (full_held, _, full_kept) = measure(|| {
        resident.iter().map(|(m, r, _)| (m.clone(), r.clone())).collect::<Vec<_>>()
    });
    let (kept_held, _, kept_kept) = measure(|| {
        resident.iter().map(|(m, r, p)| (KeptMesh::pack(m.clone(), r, p), r.clone())).collect::<Vec<_>>()
    });
    println!(
        "heap held by the {} resident meshes and their spans: 92-byte {} MB, kept {} MB",
        resident.len(),
        mb(full_kept.max(0)),
        mb(kept_kept.max(0)),
    );
    drop((full_held, kept_held));
}
