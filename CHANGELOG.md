<!--
This file becomes the repository's root CHANGELOG.md at the cut
(scripts/split-lib-transform.py moves it).
-->

# Changelog

All notable changes to SWAT Maps for GPUI are recorded here. The crates
follow [Semantic Versioning](https://semver.org); while they are on `0.x`, a
minor version may break the API (see `docs/versioning.md`).

## 0.9.1

Draggable features, and a full Mapbox GL Draw analogue for drawing and
editing geofences and routes (`gpui_maps::draw`, the opt-in cargo feature
`draw`). Every change adds API; nothing in 0.9.0 changed.

- **Draggable features.** `MapView::set_source_draggable(name, true)` lets
  the user drag that source's features (an origin or destination pin, a
  waypoint). A press on one no longer pans the map; past the click
  tolerance the map emits `FeatureDragEvent::DragStart`, then `Drag` on
  every move and `DragEnd` on release, each with the `lon_lat` the feature would
  sit at (a Point keeps where it was grabbed). The host moves the feature
  itself. The cursor is an open hand over a draggable feature and a closed
  one while dragging. `FeatureDragEvent` is a new event type beside
  `FeatureEvent`, so existing hosts are unaffected.
- **Drawing and editing (`gpui_maps::draw`, cargo feature `draw`).**
  `MapDraw` draws and edits points, lines and polygons on a `MapView`, as
  Mapbox GL Draw does: draw modes with a line to the cursor, finish on
  double-click, Enter or the closing vertex; select a shape to move it,
  drag its vertices, add one at a midpoint, delete a vertex or the shape.
  It edits every GeoJSON geometry but a GeometryCollection: polygons keep
  their holes, and MultiPoint, MultiLineString and MultiPolygon load and
  edit (lines and rings vertex by vertex, by `CoordPath`; a MultiPoint
  moves whole). It emits `DrawEvent` (`Create`,
  `Update`, `Delete`, `SelectionChange`, `ModeChange`) and reads and writes
  GeoJSON. Off by default: `features = ["draw"]`.
- **Draw: GL Draw's select modes and events.** `DrawMode::SimpleSelect`
  (Shift+click to add or remove, Shift+drag box select, drag to move the
  whole selection) and `DrawMode::DirectSelect` (several vertices selected
  and dragged together). `trash`, `delete`, `delete_all`, `combine`,
  `uncombine`, `select`, `direct_select`, `selected`, `selected_points`.
  Events: `Update { features, action }` (`Move` or `ChangeCoordinates`),
  `Delete(Vec)`, `Combine`, `Uncombine`, `SelectionChange { features,
  points }`, `Actionable`.
- **Draw: the rest of GL Draw's API and its options.** `continue_line`
  (extend a line from either end), `add` (Feature, FeatureCollection or
  geometry), `get`, `set` (replace the collection), `set_feature_property`,
  `feature_ids_at` (with `click_buffer`), and `DrawOptions` via
  `MapDraw::with_options` (`keybindings`, `box_select`, `click_buffer`,
  `default_mode`, `suppress_api_events`).
- **Draw: static and custom modes.** `DrawMode::Static` draws and edits
  nothing. `MapDraw::add_mode` registers a `draw::CustomMode` (GL Draw's
  `modes`: `on_setup`, `on_stop`, `on_click`, `on_double_click`,
  `on_pointer_move`, `on_key`, `on_trash`, `display`, `cursor`), which acts
  through a `ModeApi` (add, delete, fresh ids, mode switch, events) and
  draws its own `DisplayFeature`s; a click on one is
  `DrawTarget::Custom`.
- **Draw: controls and styles.** `draw::DrawControls`, GL Draw's control
  bar as a gpui view, with vector icons drawn in code (no image assets;
  `ControlsOptions::labels` adds the names) for Line, Polygon, Point,
  Delete, Combine, Uncombine (
  the active tool highlighted, actions greyed out by `Actionable`;
  `ControlsOptions` picks the buttons and a row or column). Over the map
  on macOS it needs `MapView::set_chrome_above_map(true)`.
  `draw::DrawStyle` in `DrawOptions::style` sets colours, widths and
  radii; `user_properties` lets an unselected feature's own paint
  properties colour it (GL Draw's `userProperties`).
- `MapView::screen_point_unclipped`: `screen_point` without the viewport
  test, for hit-testing a shape whose vertices are partly off-screen.
- `MapView::set_box_select`: a Shift+drag emits `MapPointerEvent::Box`
  instead of tilting; `MapPointerEvent::Click` and `DoubleClick` carry
  `shift`.
- `MapView::set_source_immediate`: a small source bakes inside the push,
  so it draws and hit-tests in the next frame (edit handles, a pin being
  dragged).
- `MapPointerEvent` (`Click`, `DoubleClick`, `Move`) anywhere on the map,
  on with `MapView::set_pointer_events`; `set_double_click_zoom`;
  `set_map_cursor`.

## 0.9.0

`MapView` in the browser, and a faster engine on every platform.

- **`MapView` runs in the browser** (WebAssembly), inside a gpui web app:
  the same view and API as on the desktop. Tiles come over the browser's
  fetch, tasks run on the page's event loop, and the GPU is requested
  asynchronously, on WebGPU with a WebGL2 fallback. The new `exec` module
  (`RuntimeHandle`, `spawn_blocking`, `Instant`, `SystemTime`) is the one
  place that differs: tokio on the desktop, the page in the browser. In the
  browser, `TileSource` is `async_trait(?Send)`.
- **Labels:** text halos are drawn in one pass (a visible change: halos are
  slightly smoother and bounded in width). Labels for the next zoom level
  are shaped before the camera reaches it, and shape-cache hits allocate
  nothing.
- **Tiles:** a tile's mesh takes less memory on the CPU (24-byte geometry,
  a 28-byte vertex, u16 index windows) with the same GPU bytes and the
  same pixels. Basemap tiles are split on the worker pool and only uploaded
  on the frame thread.
- **Browser:** tiles are baked and decoded across frames to a measured
  frame deadline, the next zoom level is prefetched, the nearest tiles are
  evicted last, and road names no longer wait for the sprite sheet.
- **Fixes:** a mesh with more than 65,535 vertices no longer overflows u16
  indices; a rebake that panicked or keeps failing no longer strands its
  tile or retries every frame; a halo-id starvation and a face-memo
  overflow in the label pass.
  A source of many world-covering polygons (`[-180,-90]..[180,90]`) no
  longer exhausts memory (in the browser, an abort with `capacity
  overflow`): a fill triangle over more than 128 x 128 subdivision cells
  is split on a coarser grid, and one bake stops splitting after about
  46 MB of added vertices; the rest is drawn unsplit.
- `MapView::screen_point(lon, lat)`: where a place is drawn, on the globe
  or the flat map, for anchoring a popup to it; `None` when it is hidden or
  off the view.
- `CameraEvent::Moved`: emitted after a frame is painted with a new camera
  (pan, zoom, rotation, animation, resize), so a host can move its popups
  with the map.
- `FeaturePaint::max_zoom` (`max-zoom` in GeoJSON properties): an
  overlay symbol is hidden from that zoom up, as `min_zoom` hides it below.
  Together they swap one symbol for another by zoom, for example small
  dots for a zoomed-out fleet and numbered stop pins closer in. A hidden
  symbol is no longer hit by `feature_at`. **Breaking:** a `FeaturePaint`
  struct literal without `..Default::default()` must now name `max_zoom`.
- Faster labels with many identical overlay symbols (a fleet's stop pins):
  the fade-in and the clipping of labels behind pins now take linear time.
- Browser bake workers: `bake_pool::set_bake_workers(base_url, count)`
  moves the expensive half of a basemap tile bake (triangulation and the
  GPU split) onto Web Workers, so the page keeps drawing while new tiles
  arrive. The worker files are built from `web-bake-worker/` (`build.sh`)
  and served from `base_url`. The worker compiles the style JSON: give it
  with `set_style_json`, `set_style_document` or, for a style compiled by
  the host, `MapView::set_bake_style_json`. Without the JSON, without
  workers, or natively, tiles bake as before. A style edited after its
  JSON was given is detected, and its tiles bake on the page.
  At a zoom-level crossing, a tile whose paint changes also takes a
  worker's new mesh, so the page no longer rewrites and re-splits it, and
  so does a tile whose mesh was evicted and is needed again. The page
  keeps up to 32 MB of recent tile bytes for this.
- In the browser, a burst of tile work no longer stalls one frame: the
  page runs it in slices of at most 8 ms between frames.
- In the browser, `MapView::set_present_in_scene(false)` draws the map
  into a WebGPU canvas of its own under gpui's, instead of copying every
  frame back from the GPU and into gpui's atlas. gpui's canvas is made
  transparent, so the host's elements still draw over the map; the host
  must leave the map's area unpainted, and call `set_hidden` when it stops
  showing the map. In a browser this call did nothing before. It needs a
  WebGPU device for the map, a browser with
  `GPUCanvasContext.getConfiguration`, and a gpui whose web canvas can be
  transparent: gpui-pre-web 0.3.12 ignores `set_background_appearance`,
  and gpui-pre-wgpu 0.3.12 never picks a premultiplied canvas on WebGPU.
  Without all of these the map keeps drawing as an image in gpui's scene,
  as before, and says why once on the console.

Known limitations in the browser: labels use the bundled Noto Sans Latin
only (no system fonts), so CJK and Thai labels do not draw yet; tile decoding
still runs on the page's main thread, in slices between frames, so a zoom
that loads many tiles at once takes longer to fill in.

## 0.8.1

For hosts that draw their own pins, lines and buttons over the map.

- `MapView::set_present_in_scene`: on macOS, the map is drawn as an image
  in gpui's scene, under what the host draws in the same bounds, instead of
  in its own `CAMetalLayer`. Clipping and z-order come from gpui; the cost is
  a read-back per frame, as on Linux and Windows, where this is the only
  path.
- `MapView::set_chrome_left_inset`: keeps the brand mark clear of the left
  edge, as `set_chrome_right_inset` keeps the credits clear of the right.

## 0.8.0 — the first public release

The first open-source release of the engine and its format crates, under
MIT OR Apache-2.0. Built on gpui-pre `=0.3.12`, the gpui that gpui-kit 0.9.1
links. Versions of `gpui-maps` before 0.8.0 were internal and never
published; the format crates and `gpui-agentic-http` start at 0.1.0.

- `gpui-maps`: the GPU vector-map engine for GPUI. MVT over HTTP,
  PMTiles, MBTiles and raster tiles; MapLibre / Mapbox GL style JSON (style
  spec v8) with expressions; six keyless basemaps over OpenFreeMap; a globe
  that blends into flat Mercator, with atmosphere and sky; `fill-extrusion`
  buildings, overlay extrusion and glTF models; GeoJSON, CSV, FlatGeobuf,
  GeoParquet and Cloud-Optimised GeoTIFF overlays with picking; arcs,
  animated trips, heatmaps, hexagon and grid binning and dot density;
  turn-by-turn route following; map stories rendered to video.
- `swat-maps-doc`: the map document format.
- `swat-maps-dash`: the dashboard format and its SQL compiler.
- `swat-maps-stac`: STAC catalogue reading.
- `gpui-agentic-http`: a local-only, self-describing HTTP surface for
  driving and inspecting a gpui app.
- The web (wasm) and iOS shells, the Swift embedding, and the examples.
