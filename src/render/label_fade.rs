//! Opacity fade-in for labels and symbols that arrive after the frame that
//! first wanted them.
//!
//! The label pipeline admits new labels under per-frame budgets (shaping and
//! SDF rasters in `symbol_collect`, glyph rasters for glyphon in
//! `render::text_glyph_budget`), so at a zoom-bucket crossing the new set
//! lands over one to several frames. Drawn at full opacity on arrival, each
//! batch pops. MapLibre fades every symbol's opacity towards its placement
//! target over `fadeDuration` (300 ms by default) with the frame clock
//! (`src/symbol/placement.ts`, `updateOpacities` / `OpacityState`,
//! BSD-3-Clause, (c) MapLibre contributors); this is the same idea for the
//! draw lists this engine builds.
//!
//! # Identity
//!
//! MapLibre keys a symbol's opacity by its cross-tile id. The draw lists
//! here carry no id, so a symbol is matched to last frame's by a content
//! hash (the label's text and face, not its size, so a bucket crossing
//! that re-shapes it does not re-fade it; an icon's atlas rectangle) and
//! then the NEAREST last-frame position with that hash, within a tolerance.
//! Two road shields with the same number swap opacities if they swap
//! places; both are steady, so both stay at 1.
//!
//! One hash can hold thousands of symbols: every stop pin of a fleet is
//! the same sprite, every "1" the same glyph. A hash with more than
//! [`GRID_MIN_SLOTS`] slots gets a grid of its slots' positions (last frame's, for those not yet matched this frame), built
//! on the frame's first nearest search for that hash (a frame whose tags
//! all match builds none), so the nearest-match search walks the cells around the
//! symbol instead of every slot. The answer is the same slot the full scan
//! picks (nearest, then lowest index); without the grid, 2,500 identical
//! pins cost 6M distance checks a frame (3.5 ms native).
//!
//! An overlay point symbol's icon and label also carry a tag, its
//! feature's index in its source mixed with the source
//! (`symbol_pass::overlay_fade_tag`); a line-placed overlay symbol, its
//! anchor's world position (`symbol_pass::line_symbol_fade_tag`).
//! The slot last drawn with the same hash and tag is the match, wherever
//! it moved, found in one lookup; a tag last frame did not draw is a new
//! symbol. Neither searches. The nearest search runs only for a tag last
//! frame drew on more than one slot (two features at one anchor point),
//! which identifies nothing, and for a [`SOFT_TAG`] last frame did not
//! draw: an arrow's anchor moves when its line is laid out again.
//!
//! # Rules
//!
//! - A symbol matched to last frame's continues from its opacity, rising
//!   `dt / duration` a frame until it reaches 1. A steady symbol is at 1 and
//!   stays there.
//! - A new symbol starts from one frame's worth of rise, not from 1.
//! - The first frame this state ever sees starts everything at 1: the fade
//!   is for late arrivals, not the map's first paint (and a one-frame
//!   capture must not come out blank).
//! - A symbol that stops being drawn keeps its opacity, decaying at the same
//!   rate, so a one- or two-frame gap resumes where it was rather than
//!   restarting from 0. It is not drawn while absent: fading OUT would need
//!   last frame's screen position, which is stale the moment the camera
//!   moves.
//! - [`LabelFade::end_frame`] says whether any drawn symbol is still below
//!   1, which is exactly when another frame must be requested. Once every
//!   fade has finished it says no, so a still map stops redrawing.

use std::collections::HashMap;

use crate::symbol_pass::LabelHashing as Hashing;

/// How long a new symbol takes to reach full opacity, in seconds.
///
/// MapLibre's default `fadeDuration` is 300 ms. Shorter here because the
/// budgets already add one to several frames of latency before the fade
/// starts; 200 ms keeps arrival-to-opaque near MapLibre's total.
pub(crate) const LABEL_FADE_SECONDS: f64 = 0.2;

/// The longest step one frame advances a fade by. A map idle for seconds
/// and then panned must not jump a new label straight to opaque.
const MAX_FRAME_STEP_SECONDS: f64 = 1.0 / 30.0;

#[derive(Clone, Copy)]
struct Slot {
    x: f32,
    y: f32,
    opacity: f32,
    /// Matched (and so drawn) this frame.
    drawn: bool,
    /// The tag it was last drawn with, see the module doc.
    tag: Option<u64>,
}

/// Per-symbol fade state, carried from frame to frame.
pub(crate) struct LabelFade {
    duration_s: f64,
    last_now_s: Option<f64>,
    /// `dt / duration` for the frame in progress.
    step: f32,
    first_frame: bool,
    /// Match radius, in the same pixels as the positions given.
    tolerance: f32,
    slots: HashMap<u64, Vec<Slot>, Hashing>,
    /// Per hash with more than [`GRID_MIN_SLOTS`] slots: slot indices by
    /// [`GRID_CELL_PX`] cell of the slot's position, built on the frame's
    /// first nearest search for that hash ([`Grid::frame`]). The undrawn
    /// slots are still at last frame's positions then; a slot matched
    /// this frame is skipped anyway, and a slot pushed this frame is
    /// drawn, so neither needs the grid. Kept across frames for its
    /// allocations.
    grids: HashMap<u64, Grid, Hashing>,
    /// Counts frames, for [`Grid::frame`].
    frame: u64,
    /// Tests: every nearest search scans, never the grid.
    #[cfg(test)]
    force_scan: bool,
    /// `(hash, tag)` -> slot index, rebuilt in `begin_frame`.
    tagged: HashMap<(u64, u64), u32, Hashing>,
    animating: bool,
}

/// One hash's grid, see [`LabelFade::grids`].
#[derive(Default)]
struct Grid {
    /// The frame it was built in; older is stale.
    frame: u64,
    cells: HashMap<(i32, i32), Vec<u32>, Hashing>,
}

impl Grid {
    /// Rebuilds the cells from `slots`, reusing the cell vectors.
    fn rebuild(&mut self, frame: u64, slots: &[Slot]) {
        self.frame = frame;
        // Cells left empty by symbols that moved away: dropped once they
        // outnumber the slots, so a long pan does not grow the map.
        if self.cells.len() > 4 * slots.len() + 64 {
            self.cells.clear();
        } else {
            self.cells.values_mut().for_each(Vec::clear);
        }
        for (index, slot) in slots.iter().enumerate() {
            self.cells.entry(grid_cell(slot.x, slot.y)).or_default().push(index as u32);
        }
    }
}

/// Set in a tag that may not survive its symbol's re-layout (a route
/// arrow's anchor position, `symbol_pass::line_symbol_fade_tag`): when
/// last frame did not draw it, or this frame took its slot, the symbol
/// takes the nearest search instead of starting as new, so a zoom
/// crossing's new anchors keep the opacity of the arrows they replace.
pub(crate) const SOFT_TAG: u64 = 1 << 63;

/// A hash with more slots than this is searched through a grid.
const GRID_MIN_SLOTS: usize = 16;
/// The grid's cell, in physical pixels.
const GRID_CELL_PX: f32 = 32.0;

fn grid_cell(x: f32, y: f32) -> (i32, i32) {
    // Clamped so the ring walk's `cx + r` cannot overflow.
    let c = |v: f32| (v / GRID_CELL_PX).floor().clamp(-1e6, 1e6) as i32;
    (c(x), c(y))
}

impl Default for LabelFade {
    fn default() -> Self {
        Self::new(LABEL_FADE_SECONDS)
    }
}

impl LabelFade {
    pub(crate) fn new(duration_s: f64) -> Self {
        Self {
            duration_s: duration_s.max(1e-3),
            last_now_s: None,
            step: 1.0,
            first_frame: true,
            tolerance: 128.0,
            slots: HashMap::default(),
            grids: HashMap::default(),
            frame: 0,
            #[cfg(test)]
            force_scan: false,
            tagged: HashMap::default(),
            animating: false,
        }
    }

    /// Starts a frame at `now_s` (any monotonic clock, in seconds).
    /// `tolerance_px` is how far a symbol may move between two frames and
    /// still be the same symbol.
    pub(crate) fn begin_frame(&mut self, now_s: f64, tolerance_px: f32) {
        self.first_frame = self.last_now_s.is_none();
        let dt = self.last_now_s.map_or(0.0, |last| (now_s - last).clamp(0.0, MAX_FRAME_STEP_SECONDS));
        self.last_now_s = Some(now_s);
        self.step = (dt / self.duration_s) as f32;
        self.tolerance = tolerance_px.max(1.0);
        self.animating = false;
        // Absent last frame: decay; gone: forget.
        for slots in self.slots.values_mut() {
            for slot in slots.iter_mut() {
                if !slot.drawn {
                    slot.opacity -= self.step;
                }
                slot.drawn = false;
            }
            slots.retain(|slot| slot.opacity > 0.0);
        }
        self.slots.retain(|_, slots| !slots.is_empty());
        self.frame += 1;
        let slots = &self.slots;
        self.grids.retain(|id, _| slots.get(id).is_some_and(|s| s.len() > GRID_MIN_SLOTS));
        self.tagged.clear();
        for (&id, slots) in &self.slots {
            for (index, slot) in slots.iter().enumerate() {
                if let Some(tag) = slot.tag {
                    // A tag on two slots (two features at one point, or a
                    // duplicate within a frame) is ambiguous: `u32::MAX` marks
                    // it, and those symbols take the nearest search.
                    self.tagged
                        .entry((id, tag))
                        .and_modify(|at| *at = u32::MAX)
                        .or_insert(index as u32);
                }
            }
        }
    }

    /// The opacity to draw the symbol `id` at `(x, y)` with this frame, in
    /// `0.0..=1.0`. Call once per drawn symbol, between `begin_frame` and
    /// `end_frame`.
    pub(crate) fn opacity(&mut self, id: u64, x: f32, y: f32) -> f32 {
        self.opacity_tagged(id, None, x, y)
    }

    /// [`Self::opacity`] for a symbol with a stable tag (see the module
    /// doc): last frame's slot with the same tag decides, see there. A tag
    /// with [`SOFT_TAG`] set falls back to the nearest search when last
    /// frame did not draw it, or another symbol took its slot this frame.
    pub(crate) fn opacity_tagged(&mut self, id: u64, tag: Option<u64>, x: f32, y: f32) -> f32 {
        let first_frame = self.first_frame;
        let step = self.step;
        let tolerance_sq = self.tolerance * self.tolerance;
        let scan_only = self.scan_only();
        let slots = self.slots.entry(id).or_default();
        // A unique tag is the match wherever its slot moved: a fast zoom
        // moves a pin far from the cursor past the tolerance in one frame.
        // Anything but an ambiguous tag or an undrawn soft one ends here,
        // matched or new, so a tagged symbol never takes another tag's
        // slot by position: that
        // symbol would then miss its own and search in turn, a cascade
        // through a cluster of identical pins (0.3 ms a frame natively,
        // 3.4 ms at worst, for 2,400 pins on a fast zoom).
        // A soft tag whose slot is gone or already taken this frame (a new
        // anchor took it by position) searches too, as untagged arrows did.
        let soft = tag.is_some_and(|tag| tag & SOFT_TAG != 0);
        let by_tag = match tag.map(|tag| self.tagged.get(&(id, tag))) {
            None | Some(Some(&u32::MAX)) => None,
            Some(found) => {
                let hit = found.map(|&index| index as usize).filter(|&index| {
                    x.is_finite() && y.is_finite() && slots.get(index).is_some_and(|slot| !slot.drawn)
                });
                if hit.is_none() && soft { None } else { Some(hit) }
            }
        };
        let nearest = match by_tag {
            Some(by_tag) => by_tag,
            None if slots.len() > GRID_MIN_SLOTS && !scan_only => {
                let grid = self.grids.entry(id).or_default();
                if grid.frame != self.frame {
                    grid.rebuild(self.frame, slots);
                }
                nearest_in_grid(slots, &grid.cells, x, y, self.tolerance)
            }
            None => slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| !slot.drawn)
                .map(|(index, slot)| (index, (slot.x - x).powi(2) + (slot.y - y).powi(2)))
                .filter(|(_, d2)| *d2 <= tolerance_sq)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(index, _)| index),
        };
        let opacity = match nearest {
            Some(index) => {
                let slot = &mut slots[index];
                slot.opacity = (slot.opacity.max(0.0) + step).min(1.0);
                slot.x = x;
                slot.y = y;
                slot.drawn = true;
                slot.tag = tag;
                slot.opacity
            }
            None => {
                let opacity = if first_frame { 1.0 } else { step.clamp(0.0, 1.0) };
                slots.push(Slot { x, y, opacity, drawn: true, tag });
                opacity
            }
        };
        if opacity < 1.0 {
            self.animating = true;
        }
        opacity
    }

    #[cfg(test)]
    fn scan_only(&self) -> bool {
        self.force_scan
    }

    #[cfg(not(test))]
    #[inline]
    fn scan_only(&self) -> bool {
        false
    }

    /// Ends the frame. True while any symbol drawn this frame is still
    /// fading in, so the caller must request another frame.
    pub(crate) fn end_frame(&mut self) -> bool {
        self.animating
    }
}

/// How often a fade-only redraw may actually be requested, in seconds.
///
/// A 200 ms fade needs about 12 frames at 60 fps to reach 1. Measured on the
/// DC/LA census sweeps (2026-09-26): with nothing capping it, the zoom-out
/// legs drew 3,450-3,500 frames against 2,570-2,620 before the fade existed,
/// at "about 120 fps instead of 55-75" -- every `LabelFade::end_frame` tick
/// woke a `window.request_animation_frame`/`request_redraw` unconditionally,
/// so a ProMotion display's 120 Hz cadence (or a browser tab's own rAF rate)
/// drew the fade twice as often as it needed to. [`FadeRedrawScheduler`]
/// admits at most one such request every this-many seconds, independent of
/// how fast the host offers to redraw.
/// The undrawn slot nearest `(x, y)` within `tolerance`, lowest index on
/// a tie: what the full scan in `LabelFade::opacity` returns, found by
/// walking the grid's cells in rings of growing Chebyshev distance. A cell
/// in ring `r + 1` is at least `r` cells from the point, so once the best
/// match is that close no further ring can beat it.
fn nearest_in_grid(slots: &[Slot], grid: &HashMap<(i32, i32), Vec<u32>, Hashing>, x: f32, y: f32, tolerance: f32) -> Option<usize> {
    let tolerance_sq = tolerance * tolerance;
    let (cx, cy) = grid_cell(x, y);
    let rings = (tolerance / GRID_CELL_PX).ceil() as i32 + 1;
    let mut best: Option<(f32, usize)> = None;
    for r in 0..=rings {
        for gy in cy - r..=cy + r {
            for gx in cx - r..=cx + r {
                if (gx - cx).abs() != r && (gy - cy).abs() != r {
                    continue;
                }
                let Some(cell) = grid.get(&(gx, gy)) else { continue };
                for &index in cell {
                    let index = index as usize;
                    let slot = &slots[index];
                    if slot.drawn {
                        continue;
                    }
                    let d2 = (slot.x - x).powi(2) + (slot.y - y).powi(2);
                    // Written so NaN fails, as the scan's `d2 <= tol` does.
                    if !(d2 <= tolerance_sq) {
                        continue;
                    }
                    let better = match best {
                        None => true,
                        Some((bd, bi)) => d2 < bd || (d2 == bd && index < bi),
                    };
                    if better {
                        best = Some((d2, index));
                    }
                }
            }
        }
        if let Some((bd, _)) = best {
            let reach = r as f32 * GRID_CELL_PX;
            if bd < reach * reach {
                break;
            }
        }
    }
    best.map(|(_, index)| index)
}

pub(crate) const MIN_REDRAW_INTERVAL_SECONDS: f64 = 1.0 / 60.0;

/// Caps how often a shell actually asks for another frame while a fade is
/// the ONLY reason to redraw.
///
/// [`LabelFade::end_frame`] says whether a fade is still running; a caller
/// with no other pending reason to redraw (no gesture, no bake backlog, no
/// network arrival) asks this whether to act on that THIS tick. Any other
/// redraw trigger bypasses this scheduler entirely -- it only throttles the
/// fade's own requests, never a real one.
pub(crate) struct FadeRedrawScheduler {
    last_requested_s: Option<f64>,
}

impl Default for FadeRedrawScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl FadeRedrawScheduler {
    pub(crate) fn new() -> Self {
        Self { last_requested_s: None }
    }

    /// `now_s`: the same monotonic clock passed to [`LabelFade::begin_frame`].
    /// `fade_animating`: this frame's [`LabelFade::end_frame`] result.
    ///
    /// Returns whether the caller should actually request another frame now.
    /// Once the fade stops animating this resets, so a fresh fade starting
    /// later is not held back by the last one's timing.
    pub(crate) fn should_request_redraw(&mut self, now_s: f64, fade_animating: bool) -> bool {
        if !fade_animating {
            self.last_requested_s = None;
            return false;
        }
        // A small epsilon so a driver ticking at EXACTLY the interval (a
        // display genuinely locked to 60 Hz) is not starved by float error.
        let due = self
            .last_requested_s
            .is_none_or(|last| now_s - last >= MIN_REDRAW_INTERVAL_SECONDS - 1e-9);
        if due {
            self.last_requested_s = Some(now_s);
        }
        due
    }
}

/// What an on-demand frame loop must do after a frame, given this frame's
/// [`LabelFade::end_frame`] result. See [`FadeRedrawScheduler::follow_up`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FadeFollowUp {
    /// No symbol is fading: ask for nothing.
    Idle,
    /// Ask for the next frame now.
    RedrawNow,
    /// The cap turned this frame's request down: wake at `at_s` (the same
    /// clock as `now_s`) and draw then. A loop that dropped this instead
    /// would leave every fading label frozen part-way to opaque until an
    /// unrelated redraw -- which on a still map never comes.
    WakeAt(f64),
}

impl FadeRedrawScheduler {
    /// [`Self::should_request_redraw`], plus the wake a turned-down request
    /// is owed. The native and iOS shells keep their own timers for this
    /// (`MapView::paint`'s delayed wake, `fade_wake_at`); the web shell's
    /// `requestAnimationFrame` loop only draws when `needs_redraw` is set,
    /// so it needs the deadline too, and this is where it comes from.
    pub(crate) fn follow_up(&mut self, now_s: f64, fade_animating: bool) -> FadeFollowUp {
        if !fade_animating {
            self.should_request_redraw(now_s, false);
            FadeFollowUp::Idle
        } else if self.should_request_redraw(now_s, true) {
            FadeFollowUp::RedrawNow
        } else {
            let last = self.last_requested_s.unwrap_or(now_s);
            FadeFollowUp::WakeAt(last + MIN_REDRAW_INTERVAL_SECONDS)
        }
    }
}

/// A stable 64-bit id for a symbol's content: hash of `parts` under a
/// `kind` tag, so a label and an icon never share an id.
pub(crate) fn fade_id<T: std::hash::Hash + ?Sized>(kind: u8, parts: &T) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = FadeHasher::default();
    kind.hash(&mut hasher);
    parts.hash(&mut hasher);
    hasher.finish()
}

/// The hasher behind [`fade_id`], whose output is an IDENTITY (two
/// symbols with one id share slots), not just a bucket. Fast like
/// `symbol_pass::LabelHasher`, which every drawn symbol pays for each
/// frame (SipHash was a visible share of the browser profile with a fleet
/// on the map), but each word is folded high-into-low before the next:
/// plain add-multiply let words that differ only in their high bits (an
/// atlas rectangle's f32 bits, two labels differing at bytes 7 and 15)
/// collide deterministically.
#[derive(Default)]
struct FadeHasher(u64);

impl FadeHasher {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;

    #[inline]
    fn add(&mut self, word: u64) {
        let m = u128::from(self.0 ^ word) * u128::from(Self::K);
        self.0 = (m as u64) ^ ((m >> 64) as u64);
    }
}

impl std::hash::Hasher for FadeHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.add(bytes.len() as u64);
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.add(u64::from_le_bytes(*word));
        }
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(last));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ (h >> 33)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: f64 = 1.0 / 60.0;

    /// A map already drawing one steady label "a" at (100, 100).
    fn warmed() -> (LabelFade, f64) {
        let mut fade = LabelFade::new(0.2);
        let mut now = 10.0;
        fade.begin_frame(now, 64.0);
        assert_eq!(fade.opacity(1, 100.0, 100.0), 1.0, "the first frame is not faded");
        assert!(!fade.end_frame());
        now += FRAME;
        (fade, now)
    }

    #[test]
    fn a_new_label_rises_monotonically_to_one_and_redraws_stop_after_the_fade() {
        let (mut fade, mut now) = warmed();
        let mut seen = Vec::new();
        let mut redraw_frames = 0;
        for _ in 0..40 {
            fade.begin_frame(now, 64.0);
            assert_eq!(fade.opacity(1, 100.0, 100.0), 1.0, "a steady label stays at 1");
            seen.push(fade.opacity(2, 400.0, 300.0));
            if fade.end_frame() {
                redraw_frames += 1;
            }
            now += FRAME;
        }
        assert!(seen[0] > 0.0 && seen[0] < 0.2, "starts near 0, not at 1: {}", seen[0]);
        assert!(seen.windows(2).all(|w| w[1] >= w[0]), "monotonic: {seen:?}");
        assert_eq!(*seen.last().unwrap(), 1.0);
        // 0.2 s at 60 fps is 12 frames; the frames after that ask for nothing.
        assert!((11..=12).contains(&redraw_frames), "{redraw_frames}: {seen:?}");
        let reached = seen.iter().position(|o| *o >= 1.0).unwrap();
        assert!((10..=12).contains(&reached), "reached 1 at frame {reached}");
    }

    #[test]
    fn a_label_that_moves_with_the_camera_keeps_its_opacity() {
        let (mut fade, mut now) = warmed();
        for frame in 0..30 {
            fade.begin_frame(now, 64.0);
            // Drifts 20 px a frame, like a zoom gesture near the edge.
            assert_eq!(fade.opacity(1, 100.0 + 20.0 * frame as f32, 100.0), 1.0);
            assert!(!fade.end_frame());
            now += FRAME;
        }
    }

    #[test]
    fn a_short_gap_resumes_instead_of_restarting() {
        let (mut fade, mut now) = warmed();
        fade.begin_frame(now, 64.0);
        assert!(!fade.end_frame(), "label 1 absent for one frame");
        now += FRAME;
        fade.begin_frame(now, 64.0);
        let back = fade.opacity(1, 100.0, 100.0);
        assert!(back > 0.85, "resumed near where it was: {back}");
    }

    #[test]
    fn a_same_text_label_far_away_is_a_new_label() {
        let (mut fade, now) = warmed();
        fade.begin_frame(now, 64.0);
        assert_eq!(fade.opacity(1, 100.0, 100.0), 1.0);
        assert!(fade.opacity(1, 900.0, 100.0) < 0.2);
        assert!(fade.end_frame());
    }

    #[test]
    fn an_idle_gap_does_not_skip_the_fade() {
        let (mut fade, now) = warmed();
        fade.begin_frame(now + 30.0, 64.0);
        let first = fade.opacity(2, 10.0, 10.0);
        assert!(first < 0.2, "{first}");
    }

    /// Driven at 120 Hz (a ProMotion display, or a browser tab's own rAF
    /// rate), the scheduler must still cap actual redraw requests to about
    /// 60 fps and stop entirely once the fade reaches 1 -- the regression
    /// measured on the DC/LA census sweeps (see this module's own doc on
    /// `MIN_REDRAW_INTERVAL_SECONDS`).
    #[test]
    fn fade_redraws_are_capped_and_stop_after_completion() {
        let (mut fade, mut now) = warmed();
        let mut gate = FadeRedrawScheduler::new();
        const FRAME_120HZ: f64 = 1.0 / 120.0;

        let mut requested = 0usize;
        let mut completed = false;
        for _ in 0..80 {
            fade.begin_frame(now, 64.0);
            let opacity = fade.opacity(2, 400.0, 300.0);
            let animating = fade.end_frame();
            let due = gate.should_request_redraw(now, animating);
            if completed {
                assert!(!due, "a redraw was requested after the fade finished");
            } else if due {
                requested += 1;
            }
            if opacity >= 1.0 {
                completed = true;
            }
            now += FRAME_120HZ;
        }

        assert!((1..=15).contains(&requested), "{requested} redraw requests for one fade");
    }

    #[test]
    fn no_fade_means_no_redraw_request() {
        let mut gate = FadeRedrawScheduler::new();
        assert!(!gate.should_request_redraw(0.0, false));
        assert!(!gate.should_request_redraw(1.0, false));
    }

    /// A display ticking faster than the cap (120 Hz) has every other
    /// frame's request turned down. Each one must come back as a wake, never
    /// as nothing: a loop that draws only on request would otherwise stop
    /// with the labels half faded in (seen on the web viewer as place names
    /// left ghosted under data layers).
    #[test]
    fn a_turned_down_fade_request_is_owed_a_wake_never_dropped() {
        let mut gate = FadeRedrawScheduler::new();
        let tick = 1.0 / 120.0;
        assert_eq!(gate.follow_up(10.0, true), FadeFollowUp::RedrawNow);
        match gate.follow_up(10.0 + tick, true) {
            FadeFollowUp::WakeAt(at) => {
                assert!(at > 10.0 + tick, "the wake is after this frame");
                assert!((at - (10.0 + MIN_REDRAW_INTERVAL_SECONDS)).abs() < 1e-9, "at the cap's interval: {at}");
                assert_eq!(gate.follow_up(at, true), FadeFollowUp::RedrawNow, "and the frame drawn then is admitted");
            }
            other => panic!("a fading frame turned down by the cap must be owed a wake, got {other:?}"),
        }
        assert_eq!(gate.follow_up(11.0, false), FadeFollowUp::Idle, "a finished fade asks for nothing");
        assert_eq!(gate.follow_up(11.0 + tick, true), FadeFollowUp::RedrawNow, "a later fade starts fresh");
    }

    /// The whole loop: a fade drawn only when the gate asks (now or at a
    /// wake) reaches full opacity even with a host offering frames at 120 Hz.
    #[test]
    fn a_fade_driven_only_by_its_own_requests_finishes() {
        let (mut fade, mut now) = warmed();
        let mut gate = FadeRedrawScheduler::new();
        fade.begin_frame(now, 64.0);
        fade.opacity(1, 100.0, 100.0);
        let mut opacity = fade.opacity(2, 300.0, 300.0);
        let mut follow = gate.follow_up(now, fade.end_frame());
        let mut frames = 0;
        while follow != FadeFollowUp::Idle {
            frames += 1;
            assert!(frames < 200, "the fade never finished");
            // Host ticks at 120 Hz; draw only when asked.
            now += 1.0 / 120.0;
            let due = match follow {
                FadeFollowUp::RedrawNow => true,
                FadeFollowUp::WakeAt(at) => now >= at - 1e-9,
                FadeFollowUp::Idle => false,
            };
            if !due {
                continue;
            }
            fade.begin_frame(now, 64.0);
            fade.opacity(1, 100.0, 100.0);
            opacity = fade.opacity(2, 300.0, 300.0);
            follow = gate.follow_up(now, fade.end_frame());
        }
        assert_eq!(opacity, 1.0, "the new label ends fully opaque");
    }

    /// The grid path (one hash, many slots: a fleet's identical stop pins)
    /// gives every symbol the opacity the full scan gives it, frame after
    /// frame, while the pins drift, vanish and appear.
    #[test]
    fn the_grid_search_matches_the_full_scan_for_thousands_of_identical_symbols() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut points: Vec<(f32, f32)> = (0..3000).map(|_| (rnd() * 1280.0, rnd() * 800.0)).collect();
        // Exact duplicates, to exercise the lowest-index tie rule.
        points.extend_from_within(..50);
        let (mut grid, mut scan) = (LabelFade::new(0.2), LabelFade::new(0.2));
        scan.force_scan = true;
        let mut now = 1.0;
        for frame in 0..12 {
            grid.begin_frame(now, 128.0);
            scan.begin_frame(now, 128.0);
            for (i, &(x, y)) in points.iter().enumerate() {
                if (i + frame) % 7 == 0 {
                    continue;
                }
                assert_eq!(grid.opacity(42, x, y), scan.opacity(42, x, y), "frame {frame}, symbol {i}");
            }
            assert_eq!(grid.end_frame(), scan.end_frame());
            for p in &mut points {
                p.0 += (rnd() - 0.5) * 40.0;
                p.1 += (rnd() - 0.5) * 40.0;
            }
            now += FRAME;
        }
        assert!(grid.slots[&42].len() > GRID_MIN_SLOTS, "the grid path ran");
        assert!(grid.grids.contains_key(&42) && scan.grids.is_empty());
    }

    /// A tag drawn on two slots identifies neither: both symbols keep their
    /// own slot by position, and a symbol appearing between them still
    /// fades in instead of taking one of their slots.
    #[test]
    fn an_ambiguous_tag_falls_back_to_the_nearest_slot() {
        let mut fade = LabelFade::new(0.2);
        let mut now = 10.0;
        for _ in 0..30 {
            fade.begin_frame(now, 64.0);
            assert_eq!(fade.opacity_tagged(5, Some(7), 100.0, 100.0), 1.0);
            assert_eq!(fade.opacity_tagged(5, Some(7), 150.0, 100.0), 1.0);
            fade.end_frame();
            now += FRAME;
        }
        for frame in 0..3 {
            fade.begin_frame(now, 64.0);
            assert_eq!(fade.opacity_tagged(5, Some(7), 100.0, 100.0), 1.0, "frame {frame}: A keeps its own slot");
            assert_eq!(fade.opacity_tagged(5, Some(7), 150.0, 100.0), 1.0, "frame {frame}: B keeps its own slot");
            let c = fade.opacity_tagged(5, Some(9), 125.0, 100.0);
            assert!(c < 1.0, "frame {frame}: the new symbol fades in, at {c}");
            fade.end_frame();
            now += FRAME;
        }
    }

    /// A tagged symbol takes its own slot even when another slot of the
    /// same hash is nearer (a pin passing a pin while zooming).
    #[test]
    fn a_tagged_symbol_keeps_its_own_slot_when_another_is_nearer() {
        let mut fade = LabelFade::new(0.2);
        let mut now = 10.0;
        fade.begin_frame(now, 64.0);
        fade.opacity_tagged(5, Some(1), 100.0, 100.0);
        fade.end_frame();
        now += FRAME;
        // Tag 2 appears next to tag 1: it starts low.
        fade.begin_frame(now, 64.0);
        assert_eq!(fade.opacity_tagged(5, Some(1), 100.0, 100.0), 1.0);
        let low = fade.opacity_tagged(5, Some(2), 110.0, 100.0);
        assert!(low < 0.2);
        fade.end_frame();
        now += FRAME;
        // They cross: 2 is now nearer 1's old place, and still continues
        // from its own opacity.
        fade.begin_frame(now, 64.0);
        let two = fade.opacity_tagged(5, Some(2), 101.0, 100.0);
        assert!(two > low && two < 0.5, "continues its own fade: {two}");
        assert_eq!(fade.opacity_tagged(5, Some(1), 109.0, 100.0), 1.0);
    }

    /// A fast zoom moves a pin far from the cursor past the tolerance in one
    /// frame: its tag still finds its slot, so it stays opaque and nothing
    /// searches.
    #[test]
    fn a_tagged_symbol_far_past_the_tolerance_keeps_its_slot() {
        let mut fade = LabelFade::new(0.2);
        let mut now = 10.0;
        for frame in 0..3 {
            fade.begin_frame(now, 64.0);
            for i in 0..40u64 {
                let x = i as f32 * 4.0 + frame as f32 * 500.0;
                assert_eq!(fade.opacity_tagged(5, Some(i), x, 0.0), 1.0, "frame {frame}, pin {i}");
            }
            fade.end_frame();
            now += FRAME;
        }
        assert!(fade.grids.is_empty(), "no search ran");
        assert_eq!(fade.slots[&5].len(), 40);
    }

    /// A tag last frame did not draw is a new symbol: it fades in, and does
    /// not take the slot of a tagged symbol that is late this frame, which
    /// then still finds its own.
    #[test]
    fn a_new_tag_never_takes_another_tag_s_slot() {
        let mut fade = LabelFade::new(0.2);
        let mut now = 10.0;
        for _ in 0..30 {
            fade.begin_frame(now, 64.0);
            fade.opacity_tagged(5, Some(1), 100.0, 100.0);
            fade.end_frame();
            now += FRAME;
        }
        fade.begin_frame(now, 64.0);
        let new = fade.opacity_tagged(5, Some(2), 101.0, 100.0);
        assert!(new < 0.2, "the new tag fades in: {new}");
        assert_eq!(fade.opacity_tagged(5, Some(1), 100.0, 100.0), 1.0, "tag 1 keeps its slot");
    }

    /// Arrows laid out again (a zoom crossing) all get new soft tags at new
    /// anchors: each takes the nearest old arrow's opacity instead of
    /// fading in from nothing.
    #[test]
    fn re_laid_out_arrows_with_soft_tags_keep_their_opacity() {
        let mut fade = LabelFade::new(0.2);
        let mut now = 10.0;
        for _ in 0..30 {
            fade.begin_frame(now, 64.0);
            for i in 0..40u64 {
                fade.opacity_tagged(9, Some(SOFT_TAG | i), i as f32 * 50.0, 0.0);
            }
            fade.end_frame();
            now += FRAME;
        }
        // Twice the anchors at half the spacing, none at an old point.
        fade.begin_frame(now, 64.0);
        let kept = (0..80u64)
            .filter(|&i| fade.opacity_tagged(9, Some(SOFT_TAG | (1_000 + i)), i as f32 * 25.0 + 3.0, 0.0) == 1.0)
            .count();
        assert_eq!(kept, 40, "every old arrow's opacity carries to a new one");
    }

    /// A frame whose many identical symbols all keep their tagged slots
    /// builds no grid: the fleet's pins cost one lookup each.
    #[test]
    fn tagged_symbols_build_no_grid() {
        let mut fade = LabelFade::new(0.2);
        let mut now = 1.0;
        for frame in 0..3 {
            fade.begin_frame(now, 128.0);
            for i in 0..2400u64 {
                let x = (i % 60) as f32 * 20.0 + frame as f32;
                fade.opacity_tagged(7, Some(i), x, (i / 60) as f32 * 20.0);
            }
            fade.end_frame();
            now += FRAME;
        }
        // No frame searches: the first one's tags are all new.
        assert!(fade.grids.values().all(|g| g.frame < fade.frame), "no grid built after the first frame");
        assert_eq!(fade.slots[&7].len(), 2400);
    }

    /// A NaN position never matches a slot, on the grid path as on the scan.
    #[test]
    fn a_nan_position_matches_nothing_on_the_grid_path() {
        let mut fade = LabelFade::new(0.2);
        let mut now = 10.0;
        fade.begin_frame(now, 64.0);
        for i in 0..40 {
            fade.opacity(3, i as f32 * 3.0, 0.0);
        }
        fade.end_frame();
        now += FRAME;
        fade.begin_frame(now, 64.0);
        let nan = fade.opacity(3, f32::NAN, f32::NAN);
        assert!(fade.grids.contains_key(&3), "the grid path runs");
        assert!(nan < 1.0, "a NaN symbol is new, not matched: {nan}");
        assert_eq!(fade.opacity(3, 0.0, 0.0), 1.0, "the slot at the origin is still its own");
    }

    /// Fade ids are identities: inputs that defeat a plain add-multiply
    /// hash (labels differing at bytes 7 and 15, atlas rectangles whose
    /// f32 bits differ only high up) get distinct ids.
    #[test]
    fn fade_ids_do_not_collide_on_structured_inputs() {
        for (a, b) in [("Route 71 Stop A0", "Route 72 Stop Ak"), ("Depot Wa Gate 01", "Depot Wn Gate 00")] {
            assert_ne!(fade_id(0, &(a, 1u32)), fade_id(0, &(b, 1u32)), "{a} / {b}");
        }
        let mut seen = std::collections::HashSet::new();
        for row in 0..64u32 {
            for col in 0..64u32 {
                let (u0, v0) = (col as f32 / 64.0, row as f32 / 64.0);
                let (u1, v1) = ((col + 1) as f32 / 64.0, (row + 1) as f32 / 64.0);
                let id = fade_id(1, &[u0.to_bits(), v0.to_bits(), u1.to_bits(), v1.to_bits()]);
                assert!(seen.insert(id), "rect {col},{row} collides");
            }
        }
        for row in 0..256u32 {
            for col in 0..256u32 {
                let id = fade_id(2, &[(col * 8) as f32, (row * 8) as f32, (col * 8 + 8) as f32, (row * 8 + 8) as f32].map(f32::to_bits));
                assert!(seen.insert(id), "pixel rect {col},{row} collides");
            }
        }
    }
}
