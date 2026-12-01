//! The web shell's per-frame bake deadline: how long a frame may spend
//! decoding and baking tiles, decided between units of work.
//!
//! The browser build has no worker, so tile decode and bake share the main
//! thread with the frame they delay (`web/src/app.rs`, `MapApp::bake_some`).
//! Issue 08 of the engine-perf spec cut the bake into units and polled a
//! fixed 12 ms budget between them, with one install a frame and nothing
//! baked after it. That removed the long frames but left time on the table:
//! a frame that installs a tile ends at 2-5 ms of a 16.7 ms interval, and
//! the fixed budget does not know whether the draw after it costs 1 ms or
//! 10.
//!
//! [`BakeClock`] replaces the fixed budget with a deadline built from what
//! this page measured on its own recent frames:
//!
//! ```text
//!   stop before a unit when
//!     now + unit(stage) + after(kind) > tick start + frame + still bonus
//! ```
//!
//! - `frame`: the display interval, a low percentile of the recent
//!   `requestAnimationFrame` deltas (16.7 ms at 60 Hz, 8.3 ms at 120 Hz).
//! - `after(kind)`: the work that follows the bake in the same tick (frame
//!   plan, overlays, the draw and its label pass), the largest of the recent
//!   frames of the same kind: a plain frame, a frame that installed a tile,
//!   the first install of a zoom bucket (its labels lay out from scratch),
//!   or the frame that crosses a zoom bucket.
//! - `unit(stage)`: a high percentile (p90) of the largest unit of the
//!   stage in each of its recent frames, floored at half the stage's seed.
//!   A split chunk is about a millisecond; one lyon fill or one building
//!   can be 6-7 ms. So the margin is large only where the large units are,
//!   and one oversized unit (a 20 ms op) does not hold every later frame
//!   to one unit: it leaves the percentile once the stage has run in ten
//!   frames.
//! - `still bonus`: added when the camera has not moved for a few frames,
//!   where a slightly long frame shows nothing moving late.
//!
//! The first unit of a frame always runs, as before, so every frame makes
//! progress. And every frame may spend a minimum of work
//! ([`FrameDeadline::fits_with_floor`]: 30 % of the display interval, 2.5
//! to 4 ms) on units whatever their margin, as long as the post-bake work
//! still fits, so a large margin at 120 Hz (8.3 ms frames) does not leave
//! one unit a frame. Pure: the caller passes the clock readings in.

use std::collections::VecDeque;

/// What kind of unit the bake is about to run. Each kind keeps its own
/// largest-recent-unit margin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitKind {
    /// One MVT layer, or a decoder's fingerprint.
    Decode,
    /// `match_tile_static` or `resolve_plan`.
    Match,
    /// One op of `PlanTessellation`.
    Tessellate,
    /// `match_tile_symbols`.
    Symbols,
    /// One feature of `ExtrusionTessellation`.
    Extrude,
    /// One chunk of `compact::SplitJob`.
    Split,
    /// The install of a finished tile.
    Upload,
    /// One raster tile's image decode (10-30 ms on the web): its own kind,
    /// so it never sets the vector decode's margin.
    Raster,
}

/// How many [`UnitKind`]s there are: the length of per-kind arrays.
pub const UNIT_KINDS: usize = 8;

const ALL_UNIT_KINDS: [UnitKind; UNIT_KINDS] = [
    UnitKind::Decode,
    UnitKind::Match,
    UnitKind::Tessellate,
    UnitKind::Symbols,
    UnitKind::Extrude,
    UnitKind::Split,
    UnitKind::Upload,
    UnitKind::Raster,
];

impl UnitKind {
    fn index(self) -> usize {
        self as usize
    }

    /// The margin before any unit of this kind has been seen: the web
    /// build's measured worst on the Tokyo zoom sweep (2026-11-19, issue 08).
    fn seed_ms(self) -> f64 {
        match self {
            UnitKind::Decode => 4.0,
            UnitKind::Match => 3.0,
            UnitKind::Tessellate => 7.0,
            UnitKind::Symbols => 2.0,
            UnitKind::Extrude => 7.0,
            UnitKind::Split => 2.0,
            UnitKind::Upload => 1.5,
            UnitKind::Raster => 8.0,
        }
    }
}

/// What follows the bake in this tick, for the `after` term. Ordered: a
/// frame is the largest kind of what happened in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FrameKind {
    /// Nothing installed, same zoom bucket as the last frame.
    Plain,
    /// At least one tile installed: the label pass re-lays out (2-5 ms).
    Install,
    /// The first install since the zoom bucket changed: its labels are laid
    /// out from scratch (10-14 ms on Tokyo).
    FirstInstall,
    /// The frame that crosses a zoom bucket: the label pass lays out the new
    /// bucket (14-15 ms on Tokyo).
    Crossing,
}

const FRAME_KINDS: usize = 4;

impl FrameKind {
    fn index(self) -> usize {
        self as usize
    }

    fn seed_ms(self) -> f64 {
        match self {
            FrameKind::Plain => 3.0,
            FrameKind::Install => 6.0,
            FrameKind::FirstInstall => 12.0,
            FrameKind::Crossing => 15.0,
        }
    }

    /// How many recent frames of this kind the `after` estimate looks at.
    fn window(self) -> usize {
        match self {
            FrameKind::Plain => 8,
            FrameKind::Install => 4,
            FrameKind::FirstInstall | FrameKind::Crossing => 2,
        }
    }
}

/// The display interval before enough frames were seen to measure it.
pub const DEFAULT_FRAME_MS: f64 = 1000.0 / 60.0;

/// rAF deltas kept for the display interval.
const INTERVAL_WINDOW: usize = 32;

/// Frames of each unit kind kept for its margin: the largest unit of the
/// kind in each of the last this-many frames that ran one.
const UNIT_WINDOW: usize = 16;

/// The percentile of [`UNIT_WINDOW`] the margin reads. A max let one
/// oversized unit (a 20 ms tessellation op) pin the margin for about 35
/// frames, and with it every later frame to a single unit; p90 drops one
/// outlier once the window holds ten frames, and still follows a stage
/// whose large units are more than one in ten.
const UNIT_QUANTILE: f64 = 0.9;

/// The minimum work of a frame, as a fraction of the display interval,
/// clamped to [`MIN_WORK_MS`]: see [`FrameDeadline::fits_with_floor`].
const MIN_WORK_OF_FRAME: f64 = 0.3;
const MIN_WORK_MS: (f64, f64) = (2.5, 4.0);

/// A unit margin never falls below this fraction of its seed: the units of
/// a stage are not all alike (a tile of small ops followed by one roof), so
/// a run of small units must not talk the margin down to nothing.
const UNIT_FLOOR_OF_SEED: f64 = 0.5;

/// The smallest unit sample [`BakeClock::record_unit`] keeps. A unit this
/// short is either not a unit (closed right after it was opened) or so
/// small that the margin's floor (half the seed, 0.75 ms or more) already
/// covers it, so dropping it can only keep a margin higher, never lower.
pub const MIN_UNIT_SAMPLE_MS: f64 = 0.05;

/// Frames the camera must have held still before [`BakeClock::still_bonus_ms`]
/// applies.
const STILL_FRAMES: u32 = 4;

/// The tuning knobs, with the shipped values in `Default`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakeClockTuning {
    /// Added to the deadline when the camera has held still for
    /// [`STILL_FRAMES`] frames.
    pub still_bonus_ms: f64,
    /// Most tiles installed in one frame.
    pub max_installs: u32,
}

impl Default for BakeClockTuning {
    fn default() -> Self {
        Self { still_bonus_ms: 4.0, max_installs: 2 }
    }
}

/// The page's recent frame history, and the deadline it gives a frame.
#[derive(Clone, Debug)]
pub struct BakeClock {
    pub tuning: BakeClockTuning,
    intervals: VecDeque<f64>,
    after: [VecDeque<f64>; FRAME_KINDS],
    units: [VecDeque<f64>; UNIT_KINDS],
    still_frames: u32,
}

impl Default for BakeClock {
    fn default() -> Self {
        Self::new(BakeClockTuning::default())
    }
}

impl BakeClock {
    pub fn new(tuning: BakeClockTuning) -> Self {
        Self {
            tuning,
            intervals: VecDeque::with_capacity(INTERVAL_WINDOW),
            after: Default::default(),
            units: Default::default(),
            still_frames: 0,
        }
    }

    /// One rAF delta. Zero (the first frame) and anything over a second (a
    /// hidden tab) say nothing about the display and are skipped.
    pub fn record_interval(&mut self, ms: f64) {
        if !(ms > 0.0 && ms < 1000.0) {
            return;
        }
        if self.intervals.len() == INTERVAL_WINDOW {
            self.intervals.pop_front();
        }
        self.intervals.push_back(ms);
    }

    /// The display interval: the 25th percentile of the recent rAF deltas,
    /// so frames the bake itself made long do not stretch it. Clamped to
    /// 120-30 Hz.
    pub fn frame_ms(&self) -> f64 {
        if self.intervals.len() < 8 {
            return DEFAULT_FRAME_MS;
        }
        let mut sorted: Vec<f64> = self.intervals.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 4].clamp(1000.0 / 120.0 - 0.5, 1000.0 / 30.0 + 0.5)
    }

    /// The largest recent post-bake time of a frame of `kind`, or its seed.
    pub fn after_ms(&self, kind: FrameKind) -> f64 {
        let w = &self.after[kind.index()];
        if w.is_empty() {
            kind.seed_ms()
        } else {
            w.iter().copied().fold(0.0, f64::max)
        }
    }

    /// The margin for one more unit of `kind`: its seed before any frame ran
    /// one, else the [`UNIT_QUANTILE`] of the recent frames' largest units
    /// (nearest rank), never below half the seed.
    pub fn unit_ms(&self, kind: UnitKind) -> f64 {
        let w = &self.units[kind.index()];
        if w.is_empty() {
            return kind.seed_ms();
        }
        let mut sorted: Vec<f64> = w.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let rank = ((UNIT_QUANTILE * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
        sorted[rank - 1].max(kind.seed_ms() * UNIT_FLOOR_OF_SEED)
    }

    /// The minimum work a frame may do whatever the unit margins
    /// ([`FrameDeadline::fits_with_floor`]).
    pub fn min_work_ms(&self) -> f64 {
        (self.frame_ms() * MIN_WORK_OF_FRAME).clamp(MIN_WORK_MS.0, MIN_WORK_MS.1)
    }

    /// The bonus [`BakeClockTuning::still_bonus_ms`] when the camera has held still long enough.
    pub fn still_bonus_ms(&self) -> f64 {
        if self.still_frames >= STILL_FRAMES {
            self.tuning.still_bonus_ms
        } else {
            0.0
        }
    }

    /// The frame's deadline, in the same clock as `tick_start_ms`, before
    /// the unit and after-bake margins: the frame should be over by then.
    pub fn frame_end_ms(&self, tick_start_ms: f64) -> f64 {
        tick_start_ms + self.frame_ms() + self.still_bonus_ms()
    }

    /// This frame's deadline and margins, copied out so the bake can poll
    /// them while it holds the app mutably.
    pub fn deadline(&self, tick_start_ms: f64) -> FrameDeadline {
        let mut after = [0.0; FRAME_KINDS];
        for k in [FrameKind::Plain, FrameKind::Install, FrameKind::FirstInstall, FrameKind::Crossing] {
            after[k.index()] = self.after_ms(k);
        }
        let mut unit = [0.0; UNIT_KINDS];
        for k in ALL_UNIT_KINDS {
            unit[k.index()] = self.unit_ms(k);
        }
        FrameDeadline { end_ms: self.frame_end_ms(tick_start_ms), unit, after, min_work_ms: self.min_work_ms() }
    }

    /// The largest unit of `kind` one frame ran. Not recorded under
    /// [`MIN_UNIT_SAMPLE_MS`] (a frame that ran none of the kind, or a
    /// unit closed with nothing in it): such samples would fill the window
    /// and talk the margin down to its floor, so that a 25 ms raster decode
    /// would be judged against a 4 ms margin.
    pub fn record_unit(&mut self, kind: UnitKind, ms: f64) {
        if ms.is_nan() || ms < MIN_UNIT_SAMPLE_MS {
            return;
        }
        let w = &mut self.units[kind.index()];
        if w.len() == UNIT_WINDOW {
            w.pop_front();
        }
        w.push_back(ms);
    }

    /// Whether this frame's camera moved since the last frame. Called at the
    /// start of a frame, before [`Self::deadline`], so the first frame of a
    /// move never gets the still bonus.
    pub fn note_camera(&mut self, moved: bool) {
        self.still_frames = if moved { 0 } else { self.still_frames.saturating_add(1) };
    }

    /// The end of a frame: the post-bake work it did (`None` for a frame
    /// that did not draw, which says nothing about the draw), and of what
    /// kind.
    pub fn end_frame(&mut self, kind: FrameKind, after_ms: Option<f64>) {
        if let Some(after_ms) = after_ms {
            let w = &mut self.after[kind.index()];
            if w.len() == kind.window() {
                w.pop_front();
            }
            w.push_back(after_ms.max(0.0));
        }
    }
}

/// One frame's deadline and margins ([`BakeClock::deadline`]).
#[derive(Clone, Copy, Debug)]
pub struct FrameDeadline {
    /// When the frame should be over, after the bake and the draw.
    pub end_ms: f64,
    unit: [f64; UNIT_KINDS],
    after: [f64; FRAME_KINDS],
    min_work_ms: f64,
}

impl FrameDeadline {
    /// No deadline: every unit fits (the hidden-tab pump).
    pub const UNBOUNDED: FrameDeadline =
        FrameDeadline { end_ms: f64::INFINITY, unit: [0.0; UNIT_KINDS], after: [0.0; FRAME_KINDS], min_work_ms: 0.0 };

    /// Whether a unit of `unit` may start at `now_ms` in a frame whose
    /// post-bake work will be of kind `after`.
    pub fn fits(&self, now_ms: f64, unit: UnitKind, after: FrameKind) -> bool {
        now_ms + self.unit[unit.index()] + self.after[after.index()] <= self.end_ms
    }

    /// [`Self::fits`], or the frame has done less than its minimum work
    /// since `work_started_ms` (the frame's decode and bake together) and
    /// the stage's lowest margin (half its seed, the floor of
    /// [`BakeClock::unit_ms`]) and the post-bake work still fit. The
    /// minimum ignores the LEARNED unit margin: with a 7 ms margin, or a
    /// 20 ms one after an outlier, and an 8.3 ms frame (120 Hz) `fits` alone
    /// allows one unit a frame, and a stage of 0.2 ms ops would crawl.
    ///
    /// The cost is the overrun bound. Under `fits` a frame ends late by at
    /// most the excess of its last unit over that unit's margin. A unit
    /// started under the minimum is weighed only against the stage's lowest
    /// margin, so the frame can end late by that unit's length less that
    /// margin, which is larger whenever the learned margin is; and units
    /// keep starting under the minimum until `min_work_ms` of work is done,
    /// so the bake can run up to `min_work_ms` past where `fits` alone
    /// would have stopped it, plus its last unit. The floor still never
    /// starts a unit whose stage's lowest margin and the draw do not fit in
    /// what is left of the frame.
    pub fn fits_with_floor(&self, work_started_ms: f64, now_ms: f64, unit: UnitKind, after: FrameKind) -> bool {
        self.fits(now_ms, unit, after)
            || (now_ms - work_started_ms < self.min_work_ms
                && now_ms + unit.seed_ms() * UNIT_FLOOR_OF_SEED + self.after[after.index()] <= self.end_ms)
    }
}

/// One frame's unit clock for a stage of the web bake (`web/src/app.rs`,
/// `FramePoll`): which kind of unit is running, since when, and the
/// largest unit of each kind this frame closed.
///
/// A poll ([`Self::next`]) closes the unit in progress and opens one of the
/// next kind. When the deadline then refuses that unit
/// ([`Self::refused`]), no unit is open: the time until the next poll, or
/// until [`Self::finish`], is the bookkeeping of a stop, not a unit, and
/// closing it would feed a near-zero sample into the margins.
#[derive(Debug)]
pub struct UnitTimer {
    running: std::cell::Cell<UnitKind>,
    last_ms: std::cell::Cell<f64>,
    open: std::cell::Cell<bool>,
    unit_max: std::cell::Cell<f64>,
    units: std::cell::Cell<[f64; UNIT_KINDS]>,
}

impl UnitTimer {
    /// A clock whose first unit, of `kind`, starts at `now_ms`. The first
    /// unit of a frame is never refused, so it is open.
    pub fn new(kind: UnitKind, now_ms: f64) -> Self {
        Self {
            running: std::cell::Cell::new(kind),
            last_ms: std::cell::Cell::new(now_ms),
            open: std::cell::Cell::new(true),
            unit_max: std::cell::Cell::new(0.0),
            units: std::cell::Cell::new([0.0; UNIT_KINDS]),
        }
    }

    /// Restarts the open unit as `kind` at `now_ms`, without closing
    /// anything: the frame's first unit of a stage, set before it runs.
    pub fn start(&self, kind: UnitKind, now_ms: f64) {
        self.running.set(kind);
        self.last_ms.set(now_ms);
        self.open.set(true);
    }

    /// Renames the open unit (its start stays): a first unit that turned
    /// out to be of another kind.
    pub fn rename(&self, kind: UnitKind) {
        self.running.set(kind);
        self.open.set(true);
    }

    fn close(&self, now_ms: f64) {
        if !self.open.get() {
            return;
        }
        let ms = now_ms - self.last_ms.get();
        self.unit_max.set(self.unit_max.get().max(ms));
        let mut units = self.units.get();
        let i = self.running.get().index();
        units[i] = units[i].max(ms);
        self.units.set(units);
    }

    /// A poll at `now_ms`: closes the open unit and opens one of `next`.
    pub fn next(&self, next: UnitKind, now_ms: f64) {
        self.close(now_ms);
        self.running.set(next);
        self.last_ms.set(now_ms);
        self.open.set(true);
    }

    /// The deadline refused the unit [`Self::next`] just opened: it never
    /// runs, so it is not closed.
    pub fn refused(&self) {
        self.open.set(false);
    }

    /// The longest unit closed so far, of any kind.
    pub fn unit_max(&self) -> f64 {
        self.unit_max.get()
    }

    /// Closes the open unit, if any, at `now_ms`; returns the largest unit
    /// of each kind.
    pub fn finish(&self, now_ms: f64) -> [f64; UNIT_KINDS] {
        self.close(now_ms);
        self.open.set(false);
        self.units.get()
    }
}

/// Bakes set aside with their progress, at most `cap`, the oldest dropped
/// first: a prefetch bake that gave way to a cover tile waits here for its
/// tile's turn instead of starting over (`web/src/app.rs`,
/// `MapApp::bake_some`).
#[derive(Debug)]
pub struct Parked<T> {
    items: Vec<T>,
    cap: usize,
}

impl<T> Parked<T> {
    pub fn new(cap: usize) -> Self {
        Self { items: Vec::with_capacity(cap), cap }
    }

    /// Parks `item`; past `cap` the oldest goes.
    pub fn park(&mut self, item: T) {
        if self.cap == 0 {
            return;
        }
        if self.items.len() == self.cap {
            self.items.remove(0);
        }
        self.items.push(item);
    }

    /// The first parked item `pred` picks, taken out.
    pub fn take(&mut self, pred: impl Fn(&T) -> bool) -> Option<T> {
        let i = self.items.iter().position(pred)?;
        Some(self.items.remove(i))
    }

    /// Whether any parked item satisfies `pred`.
    pub fn any(&self, pred: impl Fn(&T) -> bool) -> bool {
        self.items.iter().any(pred)
    }

    /// Keeps only the items `keep` says are still wanted.
    pub fn retain(&mut self, keep: impl FnMut(&T) -> bool) {
        self.items.retain(keep);
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_display_interval_ignores_long_frames_and_starts_at_60_hz() {
        let mut c = BakeClock::default();
        assert_eq!(c.frame_ms(), DEFAULT_FRAME_MS);
        for i in 0..32 {
            c.record_interval(if i % 4 == 0 { 25.0 } else { 16.7 });
        }
        assert!((c.frame_ms() - 16.7).abs() < 1e-9);
        c.record_interval(0.0);
        c.record_interval(5000.0);
        assert!((c.frame_ms() - 16.7).abs() < 1e-9);
        for _ in 0..32 {
            c.record_interval(8.33);
        }
        assert!((c.frame_ms() - 8.33).abs() < 1e-9);
    }

    #[test]
    fn the_after_term_is_the_largest_recent_frame_of_its_kind() {
        let mut c = BakeClock::default();
        assert_eq!(c.after_ms(FrameKind::Plain), 3.0);
        c.end_frame(FrameKind::Plain, Some(2.0));
        c.end_frame(FrameKind::Plain, Some(1.0));
        c.end_frame(FrameKind::Plain, None);
        assert_eq!(c.after_ms(FrameKind::Plain), 2.0);
        for _ in 0..8 {
            c.end_frame(FrameKind::Plain, Some(1.0));
        }
        assert_eq!(c.after_ms(FrameKind::Plain), 1.0, "the 2 ms frame left the window");
        assert_eq!(c.after_ms(FrameKind::Crossing), 15.0, "other kinds keep their seed");
    }

    #[test]
    fn a_large_unit_widens_its_own_margin_until_small_ones_outvote_it() {
        let mut c = BakeClock::default();
        c.record_unit(UnitKind::Split, 6.0);
        assert_eq!(c.unit_ms(UnitKind::Split), 6.0);
        assert_eq!(c.unit_ms(UnitKind::Upload), 1.5, "other kinds keep their seed");
        c.record_unit(UnitKind::Split, 0.0);
        c.record_unit(UnitKind::Split, 0.01);
        assert_eq!(c.unit_ms(UnitKind::Split), 6.0, "a frame that ran no unit, or a near-empty one, says nothing");
        for _ in 0..8 {
            c.record_unit(UnitKind::Split, 0.4);
        }
        assert_eq!(c.unit_ms(UnitKind::Split), 6.0, "one in nine frames: still in the p90");
        c.record_unit(UnitKind::Split, 0.4);
        assert_eq!(c.unit_ms(UnitKind::Split), 1.0, "one in ten: out, and the floor is half the 2 ms seed");
        for _ in 0..2 {
            c.record_unit(UnitKind::Split, 5.0);
        }
        assert_eq!(c.unit_ms(UnitKind::Split), 5.0, "two large frames in twelve are followed");
    }

    #[test]
    fn a_raster_decode_does_not_set_the_vector_decode_margin() {
        let mut c = BakeClock::default();
        c.record_unit(UnitKind::Raster, 25.0);
        assert_eq!(c.unit_ms(UnitKind::Decode), 4.0);
        assert_eq!(c.unit_ms(UnitKind::Raster), 25.0);
    }

    /// Simulates frames of `frame_ms` that run small units of `small_ms`
    /// after one oversized `big_ms` unit, the way `web/src/app.rs` polls the
    /// deadline (`FramePoll::stop_before`): the first unit of a frame always
    /// runs, the rest while `fits_with_floor` says so. Returns the units
    /// each frame ran after the oversized one.
    fn units_per_frame(frame_ms: f64, big_ms: f64, small_ms: f64, frames: usize) -> Vec<usize> {
        let mut c = BakeClock::default();
        let mut t = 0.0;
        let after_ms = 2.0;
        for _ in 0..32 {
            c.record_interval(frame_ms);
        }
        for _ in 0..8 {
            c.end_frame(FrameKind::Plain, Some(after_ms));
        }
        // The frame with the oversized unit.
        c.record_unit(UnitKind::Tessellate, big_ms);
        c.end_frame(FrameKind::Plain, Some(after_ms));
        let mut counts = Vec::new();
        for _ in 0..frames {
            t += frame_ms;
            let d = c.deadline(t);
            let mut now = t;
            let mut ran = 0;
            loop {
                if ran > 0 && !d.fits_with_floor(t, now, UnitKind::Tessellate, FrameKind::Plain) {
                    break;
                }
                now += small_ms;
                ran += 1;
                assert!(ran < 10_000);
            }
            counts.push(ran);
            c.record_unit(UnitKind::Tessellate, small_ms);
            c.end_frame(FrameKind::Plain, Some(after_ms));
        }
        counts
    }

    #[test]
    fn one_oversized_unit_does_not_collapse_later_frames_to_one_unit() {
        for frame_ms in [1000.0 / 60.0, 1000.0 / 120.0] {
            let counts = units_per_frame(frame_ms, 20.0, 0.25, 40);
            // At least the minimum work (2.5 ms at 120 Hz) every frame, even
            // while the 20 ms unit is the margin.
            assert!(counts.iter().all(|&n| n >= 10), "{frame_ms:.1} ms frames: {counts:?}");
            // And once small units outvote it, the deadline itself: at 120 Hz
            // 8.3 - 2 ms of draw - the 3.5 ms tessellation floor.
            let settled = counts[20..].iter().min().copied().unwrap_or(0);
            let room = frame_ms - 2.0 - 3.5;
            assert!(settled as f64 >= (room / 0.25).floor(), "{frame_ms:.1} ms frames: {counts:?}");
        }
    }

    #[test]
    fn the_minimum_work_never_starts_a_unit_the_draw_has_no_room_for() {
        let mut c = BakeClock::default();
        for _ in 0..32 {
            c.record_interval(1000.0 / 120.0);
        }
        // A crossing plans for its 15 ms label pass: past an 8.3 ms frame
        // already, so only the frame's first unit runs.
        let d = c.deadline(0.0);
        assert!((c.min_work_ms() - 2.5).abs() < 1e-9);
        assert!(!d.fits_with_floor(0.0, 0.1, UnitKind::Split, FrameKind::Crossing));
        assert!(d.fits_with_floor(0.0, 0.1, UnitKind::Extrude, FrameKind::Plain), "7 ms margin, inside the minimum");
        assert!(!d.fits_with_floor(0.0, 2.6, UnitKind::Extrude, FrameKind::Plain), "past the minimum");
        assert!(FrameDeadline::UNBOUNDED.fits_with_floor(0.0, 1e12, UnitKind::Raster, FrameKind::Crossing));
    }

    /// Review round 2, finding 4: a refused unit never ran, so it is not
    /// closed, and the time after a refusal is not a unit. Before, the
    /// refusal's near-zero "unit" went into the margin's window, and a run
    /// of them pulled the raster margin to its floor.
    #[test]
    fn a_refused_unit_is_not_closed_and_feeds_no_sample() {
        let t = UnitTimer::new(UnitKind::Decode, 0.0);
        t.next(UnitKind::Raster, 3.0); // the decode ran 3 ms, a raster is asked for
        t.refused();
        t.next(UnitKind::Decode, 3.01); // the next arrival: a vector decode, accepted
        let units = t.finish(4.01);
        assert_eq!(units[UnitKind::Raster.index()], 0.0, "the refused raster decode did not run");
        assert!((units[UnitKind::Decode.index()] - 3.0).abs() < 1e-9);
        assert!((t.unit_max() - 3.0).abs() < 1e-9, "the gap after the refusal is no unit");

        // A refusal, then the end of the call: nothing closed after it.
        let t = UnitTimer::new(UnitKind::Match, 0.0);
        t.next(UnitKind::Raster, 2.0);
        t.refused();
        let units = t.finish(2.001);
        assert_eq!(units[UnitKind::Raster.index()], 0.0);
        assert!((units[UnitKind::Match.index()] - 2.0).abs() < 1e-9);

        // Sixteen frames that refused a raster decode leave its margin
        // where the real decodes put it.
        let mut c = BakeClock::default();
        c.record_unit(UnitKind::Raster, 25.0);
        c.record_unit(UnitKind::Raster, 22.0);
        for _ in 0..16 {
            let t = UnitTimer::new(UnitKind::Decode, 0.0);
            t.next(UnitKind::Raster, 1.0);
            t.refused();
            let units = t.finish(1.002);
            c.record_unit(UnitKind::Raster, units[UnitKind::Raster.index()]);
            // And what a refusal used to close: a few microseconds.
            c.record_unit(UnitKind::Raster, 0.002);
        }
        assert_eq!(c.unit_ms(UnitKind::Raster), 25.0, "no phantom samples talked the margin down");
    }

    /// Review round 2, finding 5: the minimum work still weighs the stage's
    /// lowest margin, so it never starts a unit that cannot fit even at
    /// that margin; the round-1 starvation test above still holds.
    #[test]
    fn the_minimum_work_weighs_the_stage_floor_margin() {
        let mut c = BakeClock::default();
        for _ in 0..32 {
            c.record_interval(1000.0 / 120.0);
        }
        for _ in 0..8 {
            c.end_frame(FrameKind::Plain, Some(2.0));
        }
        c.record_unit(UnitKind::Tessellate, 20.0);
        let d = c.deadline(0.0);
        // 8.33 ms frame, 2 ms draw, 3.5 ms tessellation floor: the last
        // start under the minimum is 2.83 ms, and the minimum is 2.5 ms.
        assert!(d.fits_with_floor(0.0, 2.4, UnitKind::Tessellate, FrameKind::Plain));
        // A raster decode (4 ms floor) has less room: its last start is 2.33.
        assert!(d.fits_with_floor(0.0, 2.3, UnitKind::Raster, FrameKind::Plain));
        assert!(!d.fits_with_floor(0.0, 2.4, UnitKind::Raster, FrameKind::Plain));
        // An install's 6 ms draw leaves no room for a 3.5 ms unit at all.
        assert!(!d.fits_with_floor(0.0, 0.1, UnitKind::Tessellate, FrameKind::Install));
    }

    #[test]
    fn parked_items_are_bounded_and_taken_by_predicate() {
        let mut p = Parked::new(2);
        p.park(1);
        p.park(2);
        p.park(3);
        assert_eq!(p.len(), 2, "the oldest went");
        assert_eq!(p.take(|&x| x == 1), None);
        assert_eq!(p.take(|&x| x == 3), Some(3));
        p.park(4);
        p.retain(|&x| x != 2);
        assert_eq!(p.take(|_| true), Some(4));
        assert!(p.is_empty());
        let mut none = Parked::new(0);
        none.park(1);
        assert!(none.is_empty());
    }

    #[test]
    fn a_unit_fits_only_with_room_for_itself_and_the_draw() {
        let mut c = BakeClock::default();
        for _ in 0..8 {
            c.end_frame(FrameKind::Plain, Some(2.0));
        }
        let d = c.deadline(100.0);
        let end = d.end_ms;
        assert!((end - (100.0 + DEFAULT_FRAME_MS)).abs() < 1e-9, "moving camera: no bonus");
        // The split margin (its 2 ms seed: no split ran yet) plus the 2 ms
        // draw: the last start.
        let last = end - c.unit_ms(UnitKind::Split) - 2.0;
        assert_eq!(c.unit_ms(UnitKind::Split), 2.0);
        assert!(d.fits(last, UnitKind::Split, FrameKind::Plain));
        assert!(!d.fits(last + 0.1, UnitKind::Split, FrameKind::Plain));
        // An install's draw is longer: 6 ms seed.
        assert!(!d.fits(last, UnitKind::Split, FrameKind::Install));
        assert!(FrameDeadline::UNBOUNDED.fits(1e12, UnitKind::Extrude, FrameKind::Crossing));
        assert!(FrameKind::Crossing > FrameKind::FirstInstall && FrameKind::FirstInstall > FrameKind::Install);
    }

    #[test]
    fn a_still_camera_gets_the_bonus_after_a_few_frames() {
        let mut c = BakeClock::default();
        c.note_camera(true);
        for _ in 0..STILL_FRAMES - 1 {
            c.note_camera(false);
            assert_eq!(c.still_bonus_ms(), 0.0);
        }
        c.note_camera(false);
        assert_eq!(c.still_bonus_ms(), c.tuning.still_bonus_ms);
        c.note_camera(true);
        assert_eq!(c.still_bonus_ms(), 0.0, "the first frame of a move");
    }
}
