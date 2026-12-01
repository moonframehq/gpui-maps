//! A scripted zoom sweep on a headless `MapView`: the measurement for
//! issue 07 of the engine-perf spec
//! (`agentdocs/spec/engine-perf/issues/07-tile-split-off-the-frame-thread.md`).
//!
//! ```text
//! cargo run --release --features probe --example zoom_sweep -- [--tiles DIR] [--out PREFIX]
//! ```
//!
//! Liberty (the `basic_map` style) around Tokyo Station, 1280x800 at 1x.
//! The map settles at z13, then the camera zooms 13 -> 16 and back to 13 at
//! 0.025 levels a frame, a frame every 16 ms
//! ([`MapView::render_offscreen`], the same pass a window paint runs), with
//! a dwell of 30 frames at z16. After the sweep the map renders until
//! settled, and the last frame is written as `PREFIX-final.png`.
//!
//! Tiles come from `DIR/z_x_y.pbf`; a tile the directory lacks is fetched
//! from OpenFreeMap's dated planet path (immutable) and saved there, so a
//! second run reads the same bytes offline.
//!
//! Prints, over the sweep frames: the frame CPU time (`zoom_probe`'s
//! `cpu_ms`, the paint) at p50/p95/p99/max, the frames over 16.7 ms, the
//! part of the long frames that was the mesh upload (where the split ran),
//! the main-thread work charged between frames, and the basemap cover per
//! frame (own tile, ancestor stand-in, hole).

#[cfg(not(feature = "probe"))]
fn main() {
    eprintln!("zoom_sweep needs --features probe (the frame probe)");
    std::process::exit(2);
}

#[cfg(feature = "probe")]
fn main() {
    sweep::run();
}

#[cfg(feature = "probe")]
mod sweep {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use gpui::{App, AppContext};
    use gpui_maps::geo::TileId;
    use gpui_maps::map_view::{MapView, OffscreenFrame};
    use gpui_maps::render::zoom_probe;
    use gpui_maps::tile_source::TileSource;

    const AT: (f64, f64) = (139.7671, 35.6812);
    const STEP: f64 = 0.025;
    const DWELL: usize = 30;

    struct DirSource {
        dir: PathBuf,
        http: gpui_maps::tile_source::http::HttpTileSource,
    }

    #[async_trait::async_trait]
    impl TileSource for DirSource {
        async fn fetch(&self, tile: TileId) -> anyhow::Result<Option<Vec<u8>>> {
            let path = self.dir.join(format!("{}_{}_{}.pbf", tile.z, tile.x, tile.y));
            if let Ok(bytes) = std::fs::read(&path) {
                return Ok(Some(bytes));
            }
            let fetched = self.http.fetch(tile).await?;
            if let Some(bytes) = &fetched {
                let _ = std::fs::write(&path, bytes);
            }
            Ok(fetched)
        }
        fn max_zoom(&self) -> u8 {
            gpui_maps::basemap::OPENFREEMAP_PLANET_MAX_ZOOM
        }
    }

    fn quantile(values: &[f64], q: f64) -> f64 {
        if values.is_empty() {
            return 0.0;
        }
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * q).round() as usize]
    }

    /// `SWEEP_Z0` (default 13) to `SWEEP_Z0 + 3` and back.
    fn z0() -> f64 {
        std::env::var("SWEEP_Z0").ok().and_then(|v| v.parse().ok()).unwrap_or(13.0)
    }

    fn path() -> Vec<f64> {
        let z0 = z0();
        let mut zooms = Vec::new();
        let n = (3.0 / STEP).round() as usize;
        zooms.extend((0..=n).map(|i| z0 + i as f64 * STEP));
        zooms.extend(std::iter::repeat_n(z0 + 3.0, DWELL));
        zooms.extend((0..=n).map(|i| z0 + 3.0 - i as f64 * STEP));
        zooms
    }

    pub fn run() {
        let mut args = std::env::args().skip(1);
        let (mut dir, mut out) = (PathBuf::from("tokyo-tiles"), String::from("sweep"));
        let (mut w, mut h) = (1280u32, 800u32);
        // `--scale S`: the device pixel ratio (w x h stay physical pixels);
        // `--pitch DEG`: a pitched camera. Both for the label warm's keys
        // (engine-perf issue 09 review, finding 2).
        let (mut scale, mut pitch_deg) = (1.0f32, 0.0f32);
        // `--routes N`: N synthetic vehicle routes drawn the way a fleet-planning
        // page draws them (casing + core lines, direction arrows,
        // numbered stop pins).
        let mut routes = 0usize;
        while let Some(a) = args.next() {
            match a.as_str() {
                "--tiles" => dir = PathBuf::from(args.next().expect("--tiles DIR")),
                "--out" => out = args.next().expect("--out PREFIX"),
                "--size" => {
                    let v = args.next().expect("--size WxH");
                    let (a, b) = v.split_once('x').expect("WxH");
                    (w, h) = (a.parse().expect("width"), b.parse().expect("height"));
                }
                "--scale" => scale = args.next().expect("--scale S").parse().expect("scale"),
                "--pitch" => pitch_deg = args.next().expect("--pitch DEG").parse().expect("pitch"),
                "--routes" => routes = args.next().expect("--routes N").parse().expect("routes"),
                other => panic!("unknown argument {other}"),
            }
        }
        std::fs::create_dir_all(&dir).expect("tile directory");
        let bytes = std::fs::read("examples/liberty-style.json").expect("run from the repository root");
        let style = gpui_maps::style_spec::parse_and_compile(&bytes).expect("compile Liberty");
        let source: Arc<dyn TileSource> = Arc::new(DirSource {
            dir,
            http: gpui_maps::tile_source::http::HttpTileSource::new(
                gpui_maps::basemap::OPENFREEMAP_PLANET_TILE_URL,
                gpui_maps::basemap::OPENFREEMAP_PLANET_MAX_ZOOM,
                "OpenFreeMap",
            ),
        });
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("a tokio runtime");
        let handle = runtime.handle().clone();
        let frame = OffscreenFrame { width_px: w, height_px: h, scale };
        println!("zoom sweep: Liberty, Tokyo Station, {w}x{h} at {scale}x, pitch {pitch_deg} deg, z13 -> 16 -> 13 at {STEP} a frame, {routes} routes");
        let mut init = Some((style, source));

        gpui_platform::application().run(move |cx: &mut App| {
            let (style, source) = init.take().expect("once");
            let map = cx.new(|_| {
                let mut map = MapView::new(AT.0, AT.1, z0(), f64::from(w) / f64::from(scale), f64::from(h) / f64::from(scale), style, source, handle);
                if pitch_deg != 0.0 {
                    map.jump_to(gpui_maps::camera_control::CameraTarget { pitch: Some(pitch_deg.to_radians()), ..Default::default() });
                }
                map
            });
            if routes > 0 {
                map.update(cx, |m, cx| fleet::push(m, routes, cx));
            }
            let executor = cx.background_executor().clone();
            cx.spawn(async move |cx| {
                let tick = || executor.timer(Duration::from_millis(16));
                // Settle at z13 (tiles, prefetch), then 30 quiet frames.
                let started = Instant::now();
                let mut settled_run = 0;
                while settled_run < 30 && started.elapsed() < Duration::from_secs(60) {
                    tick().await;
                    let settled = map
                        .update(cx, |m, cx| m.render_offscreen(frame, cx).map(|r| r.settled).unwrap_or(false));
                    settled_run = if settled { settled_run + 1 } else { 0 };
                }
                println!("settled at z13 after {:.1} s", started.elapsed().as_secs_f64());

                zoom_probe::start("sweep");
                let mut wall = Vec::new();
                for z in path() {
                    tick().await;
                    zoom_probe::note_zoom(z);
                    let t0 = Instant::now();
                    map.update(cx, |m, cx| {
                        m.set_camera(AT.0, AT.1, z);
                        let _ = m.render_offscreen(frame, cx);
                    });
                    wall.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                zoom_probe::stop();
                let (_, frames) = zoom_probe::snapshot();
                report(&frames, &wall);

                // After the sweep: settle, then the final frame.
                let started = Instant::now();
                let mut settled_run = 0;
                let mut last = None;
                while settled_run < 30 && started.elapsed() < Duration::from_secs(60) {
                    tick().await;
                    let r = map.update(cx, |m, cx| m.render_offscreen(frame, cx).ok());
                    settled_run = if r.as_ref().is_some_and(|r| r.settled) { settled_run + 1 } else { 0 };
                    last = r;
                }
                if let Some(r) = last {
                    let f = r.grab.read().expect("read back");
                    let h = f.rgba.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
                    let png = format!("{out}-final.png");
                    image::RgbaImage::from_raw(f.width, f.height, f.rgba).expect("rgba").save(&png).expect("write png");
                    println!("final frame: {png} fnv {h:016x} (settled after {:.1} s)", started.elapsed().as_secs_f64());
                }
                cx.update(|cx| cx.quit());
            })
            .detach();
        });
        std::mem::forget(runtime);
    }

    /// A synthetic fleet, drawn the way a fleet-planning page draws
    /// one: every
    /// route's casing on the default source, its core on `routes` with
    /// direction arrows declared (spacing 300 px, no overlap, from z13), and
    /// one numbered, outlined pin per stop.
    mod fleet {
        use gpui_maps::map_view::MapView;
        use gpui_maps::overlay::{FeatureId, FeatureInput, FeaturePaint, GeometryInput, IconAnchor, TextFit};
        use gpui_maps::style::{Rgba, ZoomValue};

        const VERTICES: usize = 700;
        const STOPS: usize = 25;

        fn ramp(a: f32, b: f32) -> ZoomValue<f32> {
            ZoomValue::interpolated(vec![(8, a), (18, b)])
        }

        /// Deterministic: route `i` is a Manhattan-style walk from a point
        /// on a ring around Tokyo Station, ~20 m a step.
        pub fn routes(n: usize) -> Vec<(Vec<[f64; 2]>, Rgba)> {
            let mut seed = 0x2545_f491_4f6c_dd1du64;
            let mut rnd = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64
            };
            (0..n)
                .map(|i| {
                    let a = i as f64 / n as f64 * std::f64::consts::TAU;
                    let (mut lon, mut lat) = (super::AT.0 + 0.04 * a.cos(), super::AT.1 + 0.03 * a.sin());
                    let mut dir = (rnd() * 4.0) as u8;
                    let mut line = Vec::with_capacity(VERTICES);
                    for _ in 0..VERTICES {
                        line.push([lon, lat]);
                        if rnd() < 0.08 {
                            dir = (dir + if rnd() < 0.5 { 1 } else { 3 }) % 4;
                        }
                        let step = 0.0002;
                        match dir {
                            0 => lon += step,
                            1 => lat += step * 0.8,
                            2 => lon -= step,
                            _ => lat -= step * 0.8,
                        }
                    }
                    let hue = i as f32 / n as f32;
                    let colour = Rgba { r: 0.5 + 0.5 * (hue * std::f32::consts::TAU).sin(), g: 0.5 + 0.5 * (hue * std::f32::consts::TAU + 2.1).sin(), b: 0.5 + 0.5 * (hue * std::f32::consts::TAU + 4.2).sin(), a: 1.0 };
                    (line, colour)
                })
                .collect()
        }

        pub fn install_images(map: &mut MapView) {
            // A 24x32 pin and a 16x16 chevron, plain RGBA.
            let pin = image::RgbaImage::from_fn(24, 32, |x, y| {
                let (dx, dy) = (x as f32 - 11.5, y as f32 - 11.5);
                let inside = dx * dx + dy * dy < 132.0 || (y >= 12 && (x as f32 - 11.5).abs() < (32.0 - y as f32) * 0.55);
                if inside { image::Rgba([255, 255, 255, 255]) } else { image::Rgba([0, 0, 0, 0]) }
            });
            map.add_image("bench-pin", pin, 1.0, false);
            let arrow = image::RgbaImage::from_fn(16, 16, |x, y| {
                let on = (x as i32 - (8 - (y as i32 - 8).abs())).abs() < 3 && x > 2;
                if on { image::Rgba([255, 255, 255, 255]) } else { image::Rgba([0, 0, 0, 0]) }
            });
            map.add_image("bench-arrow", arrow, 1.0, false);
        }

        pub fn push(map: &mut MapView, n: usize, cx: &mut gpui::Context<MapView>) {
            install_images(map);
            let layout = serde_json::json!({
                "symbol-placement": "line",
                "symbol-spacing": 300,
                "icon-image": "bench-arrow",
                "icon-rotation-alignment": "map",
                "icon-allow-overlap": false,
                "minzoom": 13,
            });
            map.declare_source_symbols("routes", Some(layout.as_object().expect("object"))).expect("arrows declared");
            let fleet = routes(n);
            let parts: Vec<[&[[f64; 2]]; 1]> = fleet.iter().map(|(l, _)| [l.as_slice()]).collect();
            let dark = |c: Rgba| Rgba { r: c.r * 0.5, g: c.g * 0.5, b: c.b * 0.5, a: 1.0 };
            let casings: Vec<FeatureInput<'_>> = fleet
                .iter()
                .zip(&parts)
                .enumerate()
                .map(|(i, ((_, c), p))| FeatureInput {
                    id: Some(FeatureId::String(format!("{i}:casing"))),
                    geometry: GeometryInput::Line(p),
                    paint: FeaturePaint { line_color: dark(*c), line_width: ramp(4.0, 12.0), ..Default::default() },
                })
                .collect();
            let mut rest: Vec<FeatureInput<'_>> = fleet
                .iter()
                .zip(&parts)
                .enumerate()
                .map(|(i, ((_, c), p))| FeatureInput {
                    id: Some(FeatureId::String(format!("{i}:core"))),
                    geometry: GeometryInput::Line(p),
                    paint: FeaturePaint { line_color: *c, line_width: ramp(2.0, 8.0), ..Default::default() },
                })
                .collect();
            for (i, (line, c)) in fleet.iter().enumerate() {
                for s in 0..STOPS {
                    let at = &line[s * (line.len() - 1) / (STOPS - 1)];
                    rest.push(FeatureInput {
                        id: Some(FeatureId::String(format!("{i}:stop:{s}"))),
                        geometry: GeometryInput::Point(std::slice::from_ref(at)),
                        paint: FeaturePaint {
                            icon_image: Some("bench-pin".to_string()),
                            icon_color: Rgba { r: 1.0, g: 1.0, b: 1.0, a: 1.0 },
                            icon_halo_color: *c,
                            icon_halo_width: 2.0,
                            icon_anchor: IconAnchor::Bottom,
                            icon_text_fit: TextFit::Both,
                            icon_allow_overlap: true,
                            text_allow_overlap: true,
                            text_field: Some(format!("{}", s + 1)),
                            text_color: Rgba { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
                            text_size: 12.0,
                            text_halo_width: 0.0,
                            circle_radius: 0.0,
                            ..Default::default()
                        },
                    });
                }
            }
            map.set_features_from(&casings, cx).expect("casings");
            map.set_source_from("routes", &rest, cx).expect("routes");
            let vertices: usize = fleet.iter().map(|(l, _)| l.len()).sum();
            println!("fleet: {n} routes, {vertices} vertices each drawn twice, {} stop pins", n * STOPS);
        }
    }

    fn report(frames: &[zoom_probe::FrameRow], wall: &[f64]) {
        let cpu: Vec<f64> = frames.iter().map(|f| f.cpu_ms).collect();
        let phase = |f: &zoom_probe::FrameRow, name: &str| f.phase_ms.iter().filter(|(n, _)| *n == name).map(|p| p.1).sum::<f64>();
        // Only the timed installs: other `extra` names carry counts.
        let extra = |f: &zoom_probe::FrameRow| f.extra_ms.iter().filter(|p| p.0.starts_with("install_")).map(|p| p.1).sum::<f64>();
        let long: Vec<&zoom_probe::FrameRow> = frames.iter().filter(|f| f.cpu_ms > 16.7).collect();
        let upload_long: f64 = long.iter().map(|f| phase(f, "mesh_upload")).sum();
        let upload: Vec<f64> = frames.iter().map(|f| phase(f, "mesh_upload")).collect();
        println!(
            "mesh_upload over the sweep: sum {:.1} ms, max {:.2} ms, frames over 4 ms {}",
            upload.iter().sum::<f64>(),
            quantile(&upload, 1.0),
            upload.iter().filter(|&&u| u > 4.0).count()
        );
        let cpu_long: f64 = long.iter().map(|f| f.cpu_ms).sum();
        let count = |f: &zoom_probe::FrameRow, name: &str| f.counts.iter().filter(|(n, _)| *n == name).map(|c| c.1).sum::<u32>();
        println!(
            "sweep: {} frames | cpu p50 {:.2} p95 {:.2} p99 {:.2} max {:.2} ms | {} over 16.7 ms, {} over 33.3 | wall p95 {:.2} max {:.2} ms",
            cpu.len(),
            quantile(&cpu, 0.5),
            quantile(&cpu, 0.95),
            quantile(&cpu, 0.99),
            quantile(&cpu, 1.0),
            long.len(),
            cpu.iter().filter(|&&c| c > 33.3).count(),
            quantile(wall, 0.95),
            quantile(wall, 1.0),
        );
        println!(
            "long frames: {cpu_long:.1} ms in all, mesh_upload {upload_long:.1} ms ({:.0} %); between-frame main-thread work max {:.2} ms, sum {:.1} ms",
            if cpu_long > 0.0 { 100.0 * upload_long / cpu_long } else { 0.0 },
            frames.iter().map(extra).fold(0.0, f64::max),
            frames.iter().map(extra).sum::<f64>(),
        );
        let off = |f: &zoom_probe::FrameRow| f.extra_ms.iter().filter(|p| p.0.starts_with("off_")).map(|p| p.1).sum::<f64>();
        let browser: Vec<f64> = frames.iter().map(|f| f.cpu_ms + off(f)).collect();
        let mut off_by: Vec<(&str, f64, f64)> = Vec::new();
        for f in frames {
            for (n, ms) in f.extra_ms.iter().filter(|p| p.0.starts_with("off_")) {
                match off_by.iter_mut().find(|p| p.0 == *n) {
                    Some(p) => {
                        p.1 += *ms;
                        p.2 = p.2.max(*ms);
                    }
                    None => off_by.push((n, *ms, *ms)),
                }
            }
        }
        println!(
            "worker work a browser runs on the page thread: {} | browser-frame estimate (cpu + that) p95 {:.2} max {:.2} ms, {} over 16.7 ms",
            if off_by.is_empty() { "none".to_string() } else { off_by.iter().map(|(n, sum, max)| format!("{n} sum {sum:.1} max {max:.2} ms")).collect::<Vec<_>>().join(", ") },
            quantile(&browser, 0.95),
            quantile(&browser, 1.0),
            browser.iter().filter(|&&c| c > 16.7).count(),
        );
        let (own, anc, hole): (u32, u32, u32) =
            frames.iter().fold((0, 0, 0), |a, f| (a.0 + f.basemap.own, a.1 + f.basemap.ancestor, a.2 + f.basemap.hole));
        println!(
            "basemap cover over the sweep (tile-frames): own {own}, ancestor stand-in {anc}, hole {hole}; frames with a hole {}, with a stand-in {}",
            frames.iter().filter(|f| f.basemap.hole > 0).count(),
            frames.iter().filter(|f| f.basemap.ancestor > 0).count(),
        );
        let mut phases: Vec<(&str, f64)> = Vec::new();
        for f in frames {
            for (n, ms) in &f.phase_ms {
                match phases.iter_mut().find(|p| p.0 == *n) {
                    Some(p) => p.1 = p.1.max(*ms),
                    None => phases.push((n, *ms)),
                }
            }
        }
        phases.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("max per phase: {}", phases.iter().take(6).map(|(n, ms)| format!("{n} {ms:.2}")).collect::<Vec<_>>().join(", "));
        let shaped: Vec<u32> = frames.iter().map(|f| count(f, "label_shaped")).collect();
        let worst = shaped.iter().enumerate().max_by_key(|(_, n)| **n);
        let collect: Vec<f64> = frames.iter().map(|f| phase(f, "symbol_collect")).collect();
        println!(
            "labels shaped in the label pass over the sweep: {} in all, {} at most in a frame (z {:.3}); symbol_collect max {:.2} ms, frames over 4 ms {}",
            shaped.iter().sum::<u32>(),
            worst.map_or(0, |w| *w.1),
            worst.map_or(0.0, |w| frames[w.0].zoom),
            quantile(&collect, 1.0),
            collect.iter().filter(|&&c| c > 4.0).count(),
        );
        let uploaded: u32 = frames.iter().map(|f| count(f, "mesh_uploaded")).sum();
        let deferred: u32 = frames.iter().map(|f| count(f, "mesh_upload_deferred")).sum();
        println!("mesh_uploaded {uploaded}, frames with an upload deferred {deferred}");
        if std::env::var_os("SWEEP_WARM_TRACE").is_some() {
            for (i, f) in frames.iter().enumerate() {
                let x = |n: &str| f.extra_ms.iter().filter(|p| p.0 == n).map(|p| p.1).sum::<f64>();
                println!(
                    "  frame {i}: z {:.3} cpu {:.2} warm {:.2} ms shaped {:.0} | collect shaped {} plans warm {}",
                    f.zoom,
                    f.cpu_ms,
                    x("label_warm"),
                    x("label_warm_shaped"),
                    count(f, "label_shaped"),
                    count(f, "symbol_plan_warm")
                );
            }
        }
        let long_ms: f64 = std::env::var("SWEEP_LONG_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(16.7);
        for (i, f) in frames.iter().enumerate().filter(|(_, f)| f.cpu_ms > long_ms) {
            println!(
                "  long frame {i}: z {:.3} cpu {:.2} ms, mesh_upload {:.2} ms, uploads {}, extra {:.2} ms | {}",
                f.zoom,
                f.cpu_ms,
                phase(f, "mesh_upload"),
                count(f, "mesh_uploaded"),
                extra(f),
                f.phase_ms.iter().take(3).map(|(n, ms)| format!("{n} {ms:.1}")).collect::<Vec<_>>().join(", ")
            );
            if std::env::var_os("SWEEP_LABEL_DETAIL").is_some() {
                let mut ph = f.phase_ms.clone();
                ph.sort_by(|a, b| b.1.total_cmp(&a.1));
                println!("    phases: {}", ph.iter().filter(|p| p.1 > 0.2).map(|(n, ms)| format!("{n} {ms:.2}")).collect::<Vec<_>>().join(", "));
                println!(
                    "    label extras: {}",
                    f.extra_ms.iter().filter(|p| p.0.starts_with("in_") || p.0.starts_with("text")).map(|(n, ms)| format!("{n} {ms:.2}")).collect::<Vec<_>>().join(", ")
                );
                println!("    counts: {}", f.counts.iter().map(|(n, c)| format!("{n} {c}")).collect::<Vec<_>>().join(", "));
            }
        }
    }
}
