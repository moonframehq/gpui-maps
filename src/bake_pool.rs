//! Browser bake workers: the mesh half of a basemap tile bake runs on Web
//! Workers instead of the page's only thread (`agentdocs/spec/web-bake-workers`).
//!
//! A host starts the pool once with [`set_bake_workers`], giving the URL of
//! the folder that holds the worker files (`bake-worker.js` and the
//! `gpui-maps-bake-worker` crate's wasm-bindgen output). Each worker gets
//! the style JSON once per style and then one message per tile: the tile's
//! bytes, its id, the bake zoom and the mask flag. It answers with
//! `render::bake_transfer` bytes, which the page turns back into a
//! `BakedTile` (`map_view::bake_tile_from_transfer`).
//!
//! Every failure bakes in place, as before the pool: no pool, a style the
//! page has no JSON for (a host that gave a compiled `Style`), a worker
//! that fails to load or traps, or bytes the page cannot read.
//!
//! The pool is one per page (the page has one thread), shared by every
//! `MapView` on it. Natively there is no pool: [`set_bake_workers`] returns
//! `false` and the native bake already runs on tokio's blocking pool.

use std::sync::Arc;

/// The style a worker bakes with: its JSON, and a key from its content,
/// so a worker compiles each style once however many maps use it.
#[derive(Clone, Debug)]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub struct StyleSource {
    pub(crate) key: u64,
    pub(crate) json: Arc<[u8]>,
}

impl StyleSource {
    /// A source for `json`, keyed by its content. The key fits in 53
    /// bits: it crosses to the worker as a JS number.
    #[must_use]
    pub fn new(json: &[u8]) -> Self {
        let key = crate::render::label_fade::fade_id(0xb7, json) & ((1 << 53) - 1);
        Self { key, json: Arc::from(json) }
    }
}

/// Starts `count` bake workers (at least 1, at most 8) from `base_url`, the
/// folder URL that serves `bake-worker.js`, and replaces any earlier pool.
/// `count` 0 stops the pool: tiles bake in place again. Returns whether a
/// pool is running. Always `false` natively.
pub fn set_bake_workers(base_url: &str, count: usize) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        web::start(base_url, count)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (base_url, count);
        false
    }
}

/// Whether a pool is running that can take a job.
#[must_use]
pub fn bake_workers_running() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        web::running()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        false
    }
}

/// Whether tiles of `style` go to a worker: a pool runs, and the style
/// was not banned ([`note_style_mismatch`]).
#[cfg(target_arch = "wasm32")]
pub(crate) fn takes(style: &StyleSource) -> bool {
    bake_workers_running() && !mismatched(style)
}

/// Bakes the mesh half of `bytes` on a worker, or `None` when the worker
/// failed or gave nothing back: the caller then bakes in place.
#[cfg(target_arch = "wasm32")]
pub(crate) async fn bake(
    style: &StyleSource,
    bytes: &[u8],
    tile: crate::geo::TileId,
    bake_zoom: u8,
    masked: bool,
) -> Option<Vec<u8>> {
    web::bake(style, bytes, tile, bake_zoom, masked).await
}

/// What happened to basemap tiles on the page, for [`bake_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BakeStats {
    /// The page took the worker's mesh.
    pub from_worker: u64,
    /// The worker's plan was not the page's: baked on the page.
    pub digest_mismatch: u64,
    /// The worker gave nothing back (no pool, failed, style refused):
    /// baked on the page.
    pub worker_failed: u64,
    /// Baked on the page without asking a worker: no pool, no style JSON,
    /// or a banned style.
    pub in_place: u64,
    /// Basemap meshes the frame split for the GPU itself, because no
    /// prepared split came with them (any bake path, not only workers).
    pub frame_splits: u64,
    /// Zoom-crossing rebakes whose paint change took a worker's whole new
    /// mesh instead of a paint rewrite or splice and GPU split on the page.
    pub rebake_from_worker: u64,
    /// Zoom-crossing rebakes whose worker plan was not the page's: edited
    /// on the page as before.
    pub rebake_mismatch: u64,
    /// Meshes re-seeded for a tile whose plan stayed cached after its mesh
    /// was evicted, taken from a worker instead of tessellated on the page.
    pub seed_from_worker: u64,
}

static STATS: std::sync::Mutex<BakeStats> =
    std::sync::Mutex::new(BakeStats {
    from_worker: 0,
    digest_mismatch: 0,
    worker_failed: 0,
    in_place: 0,
    frame_splits: 0,
    rebake_from_worker: 0,
    rebake_mismatch: 0,
    seed_from_worker: 0,
});

/// The counts so far: how many basemap tiles took a worker's mesh, and
/// why the rest baked on the page. A host can show it in its debug state.
#[must_use]
pub fn bake_stats() -> BakeStats {
    *STATS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Counts one tile's outcome. On the page, the counts go to the console
/// while workers run: at 64, 128 and 256 tiles, then every 1,024.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) fn note(outcome: fn(&mut BakeStats) -> &mut u64) {
    let mut stats = STATS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    *outcome(&mut stats) += 1;
    let total = stats.from_worker + stats.digest_mismatch + stats.worker_failed + stats.in_place;
    let due = if total <= 256 { total.is_multiple_of(64) } else { total.is_multiple_of(1024) };
    if due && bake_workers_running() {
        crate::exec::warn(&format!("gpui-maps bake: {:?}", *stats));
    }
}

/// Counts a frame-thread GPU split ([`BakeStats::frame_splits`]).
pub(crate) fn note_frame_split() {
    STATS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).frame_splits += 1;
}

/// Counts a zoom-crossing rebake outcome ([`BakeStats::rebake_from_worker`],
/// [`BakeStats::rebake_mismatch`]). Not logged: the tile count [`note`]
/// logs at does not move on a rebake.
#[cfg(target_arch = "wasm32")]
pub(crate) fn note_rebake(outcome: fn(&mut BakeStats) -> &mut u64) {
    *outcome(&mut STATS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)) += 1;
}

/// The raw bytes of recently fetched basemap tiles, kept on the page for a
/// zoom-crossing rebake on a worker (`MapView::spawn_queued_rebakes`): the
/// decode consumes the fetched bytes, and a worker bakes from bytes. Keyed
/// by the source's identity (`MapView::source_identity`) and the tile, and
/// kept with the decoded tile's `mvt::DecodedTile::data_hash`: the identity
/// is unique within one view only, so a reader takes the bytes only when
/// the hash is its resident tile's. The least recently kept or read go
/// past [`TILE_BYTES_BUDGET`].
#[cfg(target_arch = "wasm32")]
pub(crate) mod tile_bytes {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::sync::Arc;

    use crate::geo::TileId;

    /// About a hundred dense vector tiles.
    pub(crate) const TILE_BYTES_BUDGET: usize = 32 << 20;

    type Key = ((usize, u64), TileId);

    #[derive(Default)]
    struct Kept {
        /// Bytes, their decoded `data_hash`, last use.
        entries: HashMap<Key, (Arc<[u8]>, u64, u64)>,
        bytes: usize,
        tick: u64,
    }

    thread_local! {
        static KEPT: RefCell<Kept> = RefCell::new(Kept::default());
    }

    pub(crate) fn keep(source: (usize, u64), tile: TileId, bytes: Arc<[u8]>, data_hash: u64) {
        KEPT.with_borrow_mut(|kept| {
            kept.tick += 1;
            let tick = kept.tick;
            let len = bytes.len();
            if let Some((old, ..)) = kept.entries.insert((source, tile), (bytes, data_hash, tick)) {
                kept.bytes -= old.len();
            }
            kept.bytes += len;
            while kept.bytes > TILE_BYTES_BUDGET && kept.entries.len() > 1 {
                let Some(oldest) = kept.entries.iter().min_by_key(|(_, (.., t))| *t).map(|(k, _)| *k) else { break };
                if let Some((gone, ..)) = kept.entries.remove(&oldest) {
                    kept.bytes -= gone.len();
                }
            }
        });
    }

    /// The bytes kept for `tile`, if they decoded to `data_hash`.
    pub(crate) fn get(source: (usize, u64), tile: TileId, data_hash: u64) -> Option<Arc<[u8]>> {
        KEPT.with_borrow_mut(|kept| {
            kept.tick += 1;
            let tick = kept.tick;
            let (bytes, hash, last) = kept.entries.get_mut(&(source, tile))?;
            if *hash != data_hash {
                return None;
            }
            *last = tick;
            Some(Arc::clone(bytes))
        })
    }
}

/// Keys of styles whose worker plan was not the page's plan.
static MISMATCHED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// Records that a worker baked another plan than the page's for `style`:
/// the host edited the compiled style after giving its JSON. That style's
/// tiles bake in place from now on.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) fn note_style_mismatch(style: &StyleSource) {
    ban(style.key, "the style changed after its JSON was given");
}

/// Stops sending tiles of the style `key` to the workers.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn ban(key: u64, why: &str) {
    let mut keys = MISMATCHED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !keys.contains(&key) {
        keys.push(key);
        crate::exec::warn(&format!("gpui-maps: {why}; its tiles bake on the page"));
    }
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn mismatched(style: &StyleSource) -> bool {
    MISMATCHED.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains(&style.key)
}

#[cfg(target_arch = "wasm32")]
mod web {
    use std::cell::RefCell;
    use std::collections::{HashMap, VecDeque};

    use tokio::sync::oneshot;
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen::{JsCast, JsValue};

    use super::StyleSource;

    /// Jobs a worker holds at once: two, so it never waits on a message
    /// round trip between tiles; the rest queue on the page. (A job whose
    /// caller has gone would be dropped there, but on the page a task is
    /// never cancelled, so in practice every queued tile bakes.)
    const PER_WORKER: usize = 2;

    /// Styles a worker keeps compiled, oldest dropped first. The worker
    /// (`web-bake-worker/src/lib.rs`) keeps the same number the same way.
    const STYLES_PER_WORKER: usize = 4;

    /// How long a job may wait for its answer before its worker counts as
    /// dead (a wasm fetch that never settles, a bake that never ends).
    /// Long enough for the first job, which waits for the worker's wasm.
    const JOB_DEADLINE_MS: i32 = 20_000;

    struct Worker {
        js: web_sys::Worker,
        /// The styles this worker was sent, oldest first: what it holds.
        styles: Vec<u64>,
        busy: usize,
        dead: bool,
        _on_message: Closure<dyn FnMut(web_sys::MessageEvent)>,
        _on_error: Closure<dyn FnMut(web_sys::Event)>,
    }

    struct Job {
        style: StyleSource,
        bytes: js_sys::Uint8Array,
        tile: crate::geo::TileId,
        bake_zoom: u8,
        masked: bool,
        tx: oneshot::Sender<Option<Vec<u8>>>,
    }

    #[derive(Default)]
    struct Pool {
        /// Bumped by each [`start`], so a message from a replaced pool's
        /// worker is ignored.
        generation: u32,
        workers: Vec<Worker>,
        queue: VecDeque<Job>,
        /// Sent jobs by id: the worker, the style key, the caller.
        waiting: HashMap<u32, (usize, u64, oneshot::Sender<Option<Vec<u8>>>)>,
        next_id: u32,
    }

    thread_local! {
        static POOL: RefCell<Pool> = RefCell::new(Pool::default());
    }

    pub(super) fn running() -> bool {
        POOL.with(|p| p.borrow().workers.iter().any(|w| !w.dead))
    }

    pub(super) fn start(base_url: &str, count: usize) -> bool {
        let generation = POOL.with(|p| {
            let mut pool = p.borrow_mut();
            for w in pool.workers.drain(..) {
                // Detached first, so a message already queued for the page
                // does not call a dropped closure.
                w.js.set_onmessage(None);
                w.js.set_onerror(None);
                w.js.terminate();
            }
            for (_, (_, _, tx)) in pool.waiting.drain() {
                let _ = tx.send(None);
            }
            for job in pool.queue.drain(..) {
                let _ = job.tx.send(None);
            }
            pool.generation = pool.generation.wrapping_add(1);
            pool.generation
        });
        if count == 0 {
            return false;
        }
        let url = format!("{}/bake-worker.js", base_url.trim_end_matches('/'));
        let options = web_sys::WorkerOptions::new();
        options.set_type(web_sys::WorkerType::Module);
        let mut workers = Vec::new();
        for index in 0..count.min(8) {
            let js = match web_sys::Worker::new_with_options(&url, &options) {
                Ok(js) => js,
                Err(e) => {
                    crate::exec::warn(&format!("gpui-maps: bake worker {url} did not start ({e:?}); tiles bake on the page"));
                    break;
                }
            };
            let on_message = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |event: web_sys::MessageEvent| {
                on_message(generation, index, &event.data());
            });
            js.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
            // A worker whose script does not load fires a plain `Event`, not
            // an `ErrorEvent`: its `message` is read loosely, never called.
            let on_error = Closure::<dyn FnMut(web_sys::Event)>::new(move |event: web_sys::Event| {
                event.prevent_default();
                let message = js_sys::Reflect::get(&event, &JsValue::from_str("message"))
                    .ok()
                    .and_then(|m| m.as_string())
                    .unwrap_or_else(|| "it did not load".to_string());
                crate::exec::warn(&format!("gpui-maps: bake worker failed ({message}); tiles bake on the page"));
                worker_died(generation, index);
            });
            js.set_onerror(Some(on_error.as_ref().unchecked_ref()));
            workers.push(Worker { js, styles: Vec::new(), busy: 0, dead: false, _on_message: on_message, _on_error: on_error });
        }
        let started = !workers.is_empty();
        POOL.with(|p| p.borrow_mut().workers = workers);
        started
    }

    pub(super) async fn bake(
        style: &StyleSource,
        bytes: &[u8],
        tile: crate::geo::TileId,
        bake_zoom: u8,
        masked: bool,
    ) -> Option<Vec<u8>> {
        if !running() {
            return None;
        }
        let (tx, rx) = oneshot::channel();
        let job =
            Job { style: style.clone(), bytes: js_sys::Uint8Array::from(bytes), tile, bake_zoom, masked, tx };
        POOL.with(|p| {
            let mut pool = p.borrow_mut();
            pool.queue.push_back(job);
            pump(&mut pool);
        });
        rx.await.ok().flatten()
    }

    /// Hands queued jobs to workers with room, least busy first. A job
    /// whose caller has gone (the tile is no longer wanted) is dropped.
    fn pump(pool: &mut Pool) {
        while let Some(job) = pool.queue.pop_front() {
            if job.tx.is_closed() {
                continue;
            }
            let Some(index) = (0..pool.workers.len())
                .filter(|&i| !pool.workers[i].dead && pool.workers[i].busy < PER_WORKER)
                .min_by_key(|&i| pool.workers[i].busy)
            else {
                if pool.workers.iter().all(|w| w.dead) {
                    let _ = job.tx.send(None);
                    continue;
                }
                pool.queue.push_front(job);
                return;
            };
            let id = pool.next_id;
            pool.next_id = pool.next_id.wrapping_add(1);
            let worker = &mut pool.workers[index];
            let message = js_sys::Object::new();
            let set = |k: &str, v: &JsValue| {
                let _ = js_sys::Reflect::set(&message, &JsValue::from_str(k), v);
            };
            set("id", &JsValue::from(id));
            set("styleKey", &JsValue::from(job.style.key as f64));
            let transfer = js_sys::Array::new();
            if !worker.styles.contains(&job.style.key) {
                let json = js_sys::Uint8Array::from(&job.style.json[..]);
                transfer.push(&json.buffer());
                set("style", &json);
                if worker.styles.len() == STYLES_PER_WORKER {
                    worker.styles.remove(0);
                }
                worker.styles.push(job.style.key);
            }
            transfer.push(&job.bytes.buffer());
            set("bytes", &job.bytes);
            set("z", &JsValue::from(job.tile.z));
            set("x", &JsValue::from(job.tile.x));
            set("y", &JsValue::from(job.tile.y));
            set("bakeZoom", &JsValue::from(job.bake_zoom));
            set("masked", &JsValue::from(job.masked));
            if worker.js.post_message_with_transfer(&message, &transfer).is_err() {
                worker.dead = true;
                worker.styles.clear();
                let _ = job.tx.send(None);
                continue;
            }
            worker.busy += 1;
            pool.waiting.insert(id, (index, job.style.key, job.tx));
            let generation = pool.generation;
            wasm_bindgen_futures::spawn_local(async move {
                crate::exec::sleep_ms(JOB_DEADLINE_MS).await;
                expire(generation, id);
            });
        }
    }

    /// A job still unanswered at its deadline: its worker counts as dead.
    fn expire(generation: u32, id: u32) {
        let index = POOL.with(|p| {
            let pool = p.borrow();
            (pool.generation == generation).then(|| pool.waiting.get(&id).map(|(index, _, _)| *index)).flatten()
        });
        if let Some(index) = index {
            crate::exec::warn("gpui-maps: a bake worker did not answer in time; tiles bake on the page");
            worker_died(generation, index);
        }
    }

    fn on_message(generation: u32, index: usize, data: &JsValue) {
        let get = |k: &str| js_sys::Reflect::get(data, &JsValue::from_str(k)).unwrap_or(JsValue::UNDEFINED);
        let Some(id) = get("id").as_f64() else { return };
        let dead = get("dead").is_truthy();
        let style_failed = get("styleFailed").is_truthy();
        let style_missing = get("styleMissing").is_truthy();
        POOL.with(|p| {
            let mut pool = p.borrow_mut();
            if pool.generation != generation {
                return;
            }
            if let Some((_, key, tx)) = pool.waiting.remove(&(id as u32)) {
                if style_failed {
                    // The worker could not compile this JSON: no tile of
                    // it goes to a worker again.
                    super::ban(key, "a bake worker could not compile the style");
                }
                if style_missing {
                    // Dropped by the worker: sent again with the next job.
                    if let Some(w) = pool.workers.get_mut(index) {
                        w.styles.retain(|k| *k != key);
                    }
                }
                // Copied out only for a live job of this pool.
                let out = get("out").dyn_into::<js_sys::Uint8Array>().ok().map(|a| a.to_vec());
                let _ = tx.send(out);
            }
            if let Some(w) = pool.workers.get_mut(index) {
                w.busy = w.busy.saturating_sub(1);
                if dead {
                    w.dead = true;
                    w.styles.clear();
                    w.js.terminate();
                }
            }
            if dead {
                fail_worker_jobs(&mut pool, index);
            }
            pump(&mut pool);
        });
    }

    fn worker_died(generation: u32, index: usize) {
        POOL.with(|p| {
            let mut pool = p.borrow_mut();
            if pool.generation != generation {
                return;
            }
            if let Some(w) = pool.workers.get_mut(index) {
                w.dead = true;
                w.styles.clear();
                w.js.terminate();
            }
            fail_worker_jobs(&mut pool, index);
            pump(&mut pool);
        });
    }

    /// Answers `None` (bake in place) to every job a dead worker held.
    fn fail_worker_jobs(pool: &mut Pool, index: usize) {
        let ids: Vec<u32> = pool.waiting.iter().filter(|(_, (w, _, _))| *w == index).map(|(id, _)| *id).collect();
        for id in ids {
            if let Some((_, _, tx)) = pool.waiting.remove(&id) {
                let _ = tx.send(None);
            }
        }
    }
}
