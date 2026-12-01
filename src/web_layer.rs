//! The map in a canvas of its own under gpui's, in a browser: no read-back.
//!
//! By default a browser map reaches the screen as an image in gpui's scene
//! (`offscreen_presenter`): each frame is drawn into a texture, copied back
//! to the CPU, and uploaded again into gpui's atlas. That is two copies of
//! every frame's pixels (8 MB at 1280x800, 32 MB at twice that) and a frame
//! or two of latency.
//!
//! This layer is the browser's counterpart of the macOS `MapLayer` in its
//! chrome-above placement: the map presents straight into a WebGPU canvas
//! placed UNDER gpui's canvas (gpui's lifted to `z-index: 1`, the map at 0, no pointer events), and gpui's
//! canvas is made transparent, so the browser composites the two and every
//! gpui element still draws over the map.
//!
//! It needs three things, and the map falls back to the image path when one
//! is missing (`MapView::start_web_layer`):
//!
//! - **The host asks for it** (`MapView::set_present_in_scene(false)`) and
//!   leaves the map's area unpainted: anything gpui paints there, a pane's
//!   background included, covers the map.
//! - **gpui's canvas can be transparent.** gpui-pre-web 0.3.12 ignores
//!   `set_background_appearance`; a build that honours it is needed. The
//!   layer checks the canvas itself (`canvas_is_premultiplied`) rather than
//!   trusting the request.
//! - **The map's GPU is WebGPU.** A WebGL2 context belongs to one canvas, so
//!   a map whose GPU fell back to WebGL2 keeps the image path.

use std::cell::{Cell, RefCell};

use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use wasm_bindgen::{JsCast, JsValue};

/// A clipping `div` holding the map's canvas, under gpui's canvas, and the
/// `wgpu::Surface` made from that canvas.
pub struct MapLayer {
    /// Clips the canvas to gpui's content mask (a scroll container, a card)
    /// and rounds its corners; carries the backdrop colour.
    clip: web_sys::HtmlElement,
    canvas: web_sys::HtmlCanvasElement,
    surface: wgpu::Surface<'static>,
    hidden_by_host: Cell<bool>,
    /// The CSS last written, so a still frame writes nothing.
    placed: RefCell<Option<Placement>>,
}

/// Where the clip and the canvas sit, in CSS pixels.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Placement {
    /// The clip, in page coordinates: `(left, top, width, height)`.
    clip: (f32, f32, f32, f32),
    /// The canvas inside the clip: `(left, top, width, height)`.
    map: (f32, f32, f32, f32),
}

/// gpui's own canvas, from the window's raw handle.
fn gpui_canvas(window: &gpui::Window) -> anyhow::Result<web_sys::HtmlCanvasElement> {
    let handle = HasWindowHandle::window_handle(window).map_err(|e| anyhow::anyhow!("no window handle: {e}"))?;
    let RawWindowHandle::WebCanvas(canvas) = handle.as_raw() else {
        anyhow::bail!("gpui-maps: expected a web canvas window handle in a browser");
    };
    // SAFETY: gpui-pre-web hands out a pointer to the `JsValue` of its
    // canvas, which lives as long as the window; we are inside a paint, on
    // the page's only thread, and clone the value rather than keep the
    // pointer.
    let value: &JsValue = unsafe { canvas.obj.cast::<JsValue>().as_ref() };
    value.clone().dyn_into::<web_sys::HtmlCanvasElement>().map_err(|_| anyhow::anyhow!("gpui's window is not a canvas"))
}

/// Whether gpui's canvas is configured premultiplied, so what is under it
/// shows where gpui draws nothing. Read from the WebGPU context itself
/// (`GPUCanvasContext.getConfiguration`), so an unpatched gpui that ignored
/// the request, a WebGL2 canvas, or a browser without `getConfiguration`
/// all read as `false`.
pub(crate) fn canvas_is_premultiplied(window: &gpui::Window) -> bool {
    let Ok(canvas) = gpui_canvas(window) else { return false };
    let Ok(Some(context)) = canvas.get_context("webgpu") else { return false };
    let Ok(get_configuration) = js_sys::Reflect::get(&context, &"getConfiguration".into()) else { return false };
    let Some(get_configuration) = get_configuration.dyn_ref::<js_sys::Function>() else { return false };
    let Ok(configuration) = get_configuration.call0(&context) else { return false };
    if configuration.is_null() || configuration.is_undefined() {
        return false;
    }
    js_sys::Reflect::get(&configuration, &"alphaMode".into())
        .ok()
        .and_then(|mode| mode.as_string())
        .is_some_and(|mode| mode == "premultiplied")
}

impl MapLayer {
    /// The clip and canvas, inserted under gpui's canvas, and the surface on
    /// `instance` (the one the map's adapter came from). Hidden until the
    /// first `sync_frame` places it.
    pub fn new(window: &gpui::Window, instance: &wgpu::Instance) -> anyhow::Result<Self> {
        let gpui = gpui_canvas(window)?;
        let document = gpui.owner_document().ok_or_else(|| anyhow::anyhow!("gpui's canvas has no document"))?;
        let element = |tag: &str| {
            document.create_element(tag).map_err(|e| anyhow::anyhow!("could not create a {tag}: {e:?}"))
        };
        let clip: web_sys::HtmlElement =
            element("div")?.dyn_into().map_err(|_| anyhow::anyhow!("a div is not an HtmlElement"))?;
        let canvas: web_sys::HtmlCanvasElement =
            element("canvas")?.dyn_into().map_err(|_| anyhow::anyhow!("a canvas is not a canvas"))?;
        let set = |style: &web_sys::CssStyleDeclaration, rules: &[(&str, &str)]| {
            for (property, value) in rules {
                let _ = style.set_property(property, value);
            }
        };
        // Under gpui's canvas, and over the page's background: gpui's canvas
        // is lifted (`position: relative`, which keeps its layout, at
        // `z-index: 1`) and the map sits at 0. A negative z-index is not
        // enough: when `html` has a background, `body`'s own background
        // paints over negative layers, and the map vanished under it.
        set(&gpui.style(), &[("position", "relative"), ("z-index", "1")]);
        set(
            &clip.style(),
            &[
                ("position", "absolute"),
                ("z-index", "0"),
                ("overflow", "hidden"),
                ("pointer-events", "none"),
                ("display", "none"),
                ("left", "0px"),
                ("top", "0px"),
            ],
        );
        set(&canvas.style(), &[("position", "absolute"), ("display", "block"), ("pointer-events", "none")]);
        clip.append_child(&canvas).map_err(|e| anyhow::anyhow!("could not nest the map canvas: {e:?}"))?;
        let parent = gpui.parent_node().ok_or_else(|| anyhow::anyhow!("gpui's canvas is not in the page"))?;
        parent.insert_before(&clip, Some(&gpui)).map_err(|e| anyhow::anyhow!("could not place the map canvas: {e:?}"))?;
        let surface = match instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone())) {
            Ok(surface) => surface,
            Err(err) => {
                clip.remove();
                anyhow::bail!("no surface on the map canvas: {err}");
            }
        };
        Ok(Self { clip, canvas, surface, hidden_by_host: Cell::new(false), placed: RefCell::new(None) })
    }

    pub fn surface(&self) -> &wgpu::Surface<'static> {
        &self.surface
    }

    /// `(r, g, b, a)`, sRGB 0..1, behind the map: what shows before the
    /// first frame and outside a rounded map's corners.
    pub fn set_backdrop_color(&self, red: f32, green: f32, blue: f32, alpha: f32) {
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let colour = format!("rgba({}, {}, {}, {})", byte(red), byte(green), byte(blue), alpha.clamp(0.0, 1.0));
        let _ = self.clip.style().set_property("background-color", &colour);
    }

    /// Rounds the map's corners, in CSS pixels: gpui's own clipping does
    /// not reach a canvas it does not draw.
    pub fn set_corner_radius(&self, radius: f64) {
        let _ = self.clip.style().set_property("border-radius", &format!("{radius}px"));
    }

    /// Takes the map off the page without dropping its GPU state: an element
    /// gpui no longer renders is not painted, but this canvas is in the
    /// page, not in gpui's scene, and would keep its last frame on screen.
    pub fn set_hidden(&self, hidden: bool) {
        self.hidden_by_host.set(hidden);
        if hidden {
            let _ = self.clip.style().set_property("display", "none");
            *self.placed.borrow_mut() = None;
        }
    }

    /// Places the canvas over `bounds` (the element's bounds in gpui's
    /// window), clipped to gpui's content mask. Called on every paint,
    /// skipped frames included; writes CSS only when something moved.
    pub fn sync_frame(&self, bounds: gpui::Bounds<gpui::Pixels>, window: &gpui::Window) {
        if self.hidden_by_host.get() {
            return;
        }
        let mask = window.content_mask().bounds;
        let rect = |b: gpui::Bounds<gpui::Pixels>| {
            (f32::from(b.origin.x), f32::from(b.origin.y), f32::from(b.size.width), f32::from(b.size.height))
        };
        // Where gpui's canvas is on the page: the layer is positioned in
        // page coordinates, gpui's bounds are relative to its canvas.
        let origin = gpui_canvas(window).ok().map(|canvas| {
            let r = canvas.get_bounding_client_rect();
            let (scroll_x, scroll_y) = web_sys::window()
                .map(|w| (w.scroll_x().unwrap_or(0.0), w.scroll_y().unwrap_or(0.0)))
                .unwrap_or((0.0, 0.0));
            ((r.left() + scroll_x) as f32, (r.top() + scroll_y) as f32)
        });
        let placement = origin.and_then(|origin| place(rect(bounds), rect(mask), origin));
        if *self.placed.borrow() == placement {
            return;
        }
        let px = |v: f32| format!("{v}px");
        match placement {
            Some(Placement { clip, map }) => {
                let style = self.clip.style();
                let _ = style.set_property("left", &px(clip.0));
                let _ = style.set_property("top", &px(clip.1));
                let _ = style.set_property("width", &px(clip.2));
                let _ = style.set_property("height", &px(clip.3));
                let _ = style.set_property("display", "block");
                let style = self.canvas.style();
                let _ = style.set_property("left", &px(map.0));
                let _ = style.set_property("top", &px(map.1));
                let _ = style.set_property("width", &px(map.2));
                let _ = style.set_property("height", &px(map.3));
            }
            None => {
                let _ = self.clip.style().set_property("display", "none");
            }
        }
        *self.placed.borrow_mut() = placement;
    }
}

/// The clip (the element's bounds cut to the mask, moved to page
/// coordinates by `origin`) and the canvas inside it. `None` when nothing
/// of the map is visible.
fn place(bounds: (f32, f32, f32, f32), mask: (f32, f32, f32, f32), origin: (f32, f32)) -> Option<Placement> {
    let left = bounds.0.max(mask.0);
    let top = bounds.1.max(mask.1);
    let right = (bounds.0 + bounds.2).min(mask.0 + mask.2);
    let bottom = (bounds.1 + bounds.3).min(mask.1 + mask.3);
    if right <= left || bottom <= top {
        return None;
    }
    Some(Placement {
        clip: (origin.0 + left, origin.1 + top, right - left, bottom - top),
        map: (bounds.0 - left, bounds.1 - top, bounds.2, bounds.3),
    })
}

/// Takes the clip and canvas out of the page: a dropped `MapView` must not
/// leave its last frame under gpui's canvas.
impl Drop for MapLayer {
    fn drop(&mut self) {
        self.clip.remove();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_map_inside_its_mask_is_placed_whole() {
        let placed = place((10.0, 20.0, 300.0, 200.0), (0.0, 0.0, 800.0, 600.0), (5.0, 7.0)).unwrap();
        assert_eq!(placed.clip, (15.0, 27.0, 300.0, 200.0));
        assert_eq!(placed.map, (0.0, 0.0, 300.0, 200.0));
    }

    #[test]
    fn a_map_scrolled_under_its_mask_is_clipped_and_shifted() {
        let placed = place((0.0, -50.0, 300.0, 200.0), (0.0, 0.0, 800.0, 100.0), (0.0, 0.0)).unwrap();
        assert_eq!(placed.clip, (0.0, 0.0, 300.0, 100.0));
        assert_eq!(placed.map, (0.0, -50.0, 300.0, 200.0));
    }

    #[test]
    fn a_map_outside_its_mask_is_not_placed() {
        assert_eq!(place((0.0, 500.0, 300.0, 200.0), (0.0, 0.0, 800.0, 400.0), (0.0, 0.0)), None);
    }
}
