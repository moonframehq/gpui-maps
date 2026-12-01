//! One frame as the map drew it, read back from its own surface.
//!
//! [`crate::map_view::MapView::grab_next_frame`] asks for the next frame;
//! `paint` copies that frame's colour texture into a buffer just before it
//! submits, and hands the buffer over as a [`FrameGrab`]. The caller reads
//! it on its own thread ([`FrameGrab::read`]), so the UI thread never waits
//! on the GPU.
//!
//! The same opt-in that MapLibre GL JS makes with `preserveDrawingBuffer`
//! (`src/ui/map.ts`, off by default): a surface that can be copied from
//! (`COPY_SRC`) can cost the compositor a little, so a map configures its
//! surface that way only after the first grab is asked for. Everything the
//! map draws is in it -- basemap, overlays, dots, flows -- and nothing the
//! host draws over the map (gpui panels, the logo) is.

/// How long [`FrameGrab::read_bgra_async`] polls for the copy before it
/// gives the frame up (a lost device or context never finishes it).
#[cfg(target_arch = "wasm32")]
const READ_ASYNC_DEADLINE: std::time::Duration = std::time::Duration::from_secs(5);

/// What [`FrameGrab::read_bgra_async`]'s map callback hands its loop: the
/// result once it has run, and the waker of the loop's wait.
#[cfg(target_arch = "wasm32")]
#[derive(Default)]
struct MapSlot {
    result: Option<Result<(), wgpu::BufferAsyncError>>,
    waker: Option<std::task::Waker>,
}

/// A frame copied off the surface, not yet read.
pub struct FrameGrab {
    device: wgpu::Device,
    buffer: crate::render::alloc::TrackedBuffer,
    width: u32,
    height: u32,
    bytes_per_row: u32,
    bgra: bool,
}

/// A frame as straight RGBA8, row-major, opaque.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrabbedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Whether frames in `format` can be grabbed, and if so whether its bytes
/// are BGRA (swapped on read).
#[must_use]
pub fn grab_layout(format: wgpu::TextureFormat) -> Option<bool> {
    use wgpu::TextureFormat as F;
    match format {
        F::Bgra8Unorm | F::Bgra8UnormSrgb => Some(true),
        F::Rgba8Unorm | F::Rgba8UnormSrgb => Some(false),
        _ => None,
    }
}

/// Records the copy of `texture` into `encoder`. `None` when the texture
/// cannot be copied from or its format is not 8-bit RGBA/BGRA.
#[must_use]
pub fn encode(ctx: &crate::render::GpuContext, encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) -> Option<FrameGrab> {
    if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        return None;
    }
    let bgra = grab_layout(texture.format())?;
    let (width, height) = (texture.width(), texture.height());
    let bytes_per_row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = crate::render::alloc::TrackedBuffer::new(
        &ctx.device,
        &wgpu::BufferDescriptor {
            label: Some("frame-grab"),
            size: u64::from(bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        },
    );
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(height) },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    Some(FrameGrab { device: ctx.device.clone(), buffer, width, height, bytes_per_row, bgra })
}

impl FrameGrab {
    /// The frame's pixels. Blocks until the GPU has finished the copy, so
    /// call it off the UI thread.
    ///
    /// # Errors
    /// When the buffer cannot be mapped.
    pub fn read(self) -> Result<GrabbedFrame, String> {
        let (width, height) = (self.width, self.height);
        let swap = self.bgra;
        let rgba = self.read_bytes(swap)?;
        Ok(GrabbedFrame { width, height, rgba })
    }

    /// The frame's pixels as BGRA8, opaque -- the order gpui's
    /// `RenderImage` holds them in, so a frame shown through gpui needs no
    /// second pass over its bytes. Blocks like [`Self::read`].
    ///
    /// # Errors
    /// When the buffer cannot be mapped.
    pub fn read_bgra(self) -> Result<(u32, u32, Vec<u8>), String> {
        let (width, height) = (self.width, self.height);
        let swap = !self.bgra;
        Ok((width, height, self.read_bytes(swap)?))
    }

    /// [`Self::read_bgra`] in a browser, where a blocking `device.poll`
    /// never sees the callback: non-blocking polls with a macrotask yield
    /// between them, resuming at once when the map callback runs.
    #[cfg(target_arch = "wasm32")]
    pub async fn read_bgra_async(self) -> Result<(u32, u32, Vec<u8>), String> {
        let (width, height) = (self.width, self.height);
        let swap = !self.bgra;
        let slice = self.buffer.slice(..);
        // The page has one thread: the callback fills a shared slot that the
        // loop below reads, and wakes the loop if it is waiting.
        let slot: std::rc::Rc<std::cell::RefCell<MapSlot>> = Default::default();
        let filled = slot.clone();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let waker = {
                let mut slot = filled.borrow_mut();
                slot.result = Some(result);
                slot.waker.take()
            };
            if let Some(waker) = waker {
                waker.wake();
            }
        });
        // WebGPU resolves the map on the event loop by itself, but wgpu's
        // WebGL2 backend fires the callback only inside a `poll`, and only
        // once the GL fence has signalled, which it does not do within the
        // event-loop turn that submitted the copy. So poll, yield a
        // macrotask, and poll again until the callback has run; on WebGPU
        // the callback's wake ends the wait without the timer. The deadline
        // turns a lost device into an error (the caller drops the frame and
        // draws the next) instead of a map that never shows another frame.
        let started = crate::timing::Instant::now();
        let mapped = loop {
            let _ = self.device.poll(wgpu::PollType::Poll);
            if let Some(mapped) = slot.borrow_mut().result.take() {
                break mapped;
            }
            if started.elapsed() >= READ_ASYNC_DEADLINE {
                return Err(format!("the GPU did not finish the copy in {} s", READ_ASYNC_DEADLINE.as_secs()));
            }
            let mut timer = std::pin::pin!(crate::exec::sleep_ms(1));
            std::future::poll_fn(|cx| {
                {
                    let mut waiting = slot.borrow_mut();
                    if waiting.result.is_some() {
                        return std::task::Poll::Ready(());
                    }
                    waiting.waker = Some(cx.waker().clone());
                }
                std::future::Future::poll(timer.as_mut(), cx)
            })
            .await;
        };
        mapped.map_err(|e| format!("the copy could not be read: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("the copy could not be read: {e}"))?;
        let bytes = unpad(&data, self.width, self.height, self.bytes_per_row, swap);
        drop(data);
        self.buffer.unmap();
        Ok((width, height, bytes))
    }

    /// Maps the copy and unpads it, swapping R and B when `swap`.
    fn read_bytes(self, swap: bool) -> Result<Vec<u8>, String> {
        let slice = self.buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("the GPU did not finish the copy: {e}"))?;
        rx.recv().map_err(|_| "the copy was dropped".to_string())?.map_err(|e| format!("the copy could not be read: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("the copy could not be read: {e}"))?;
        let bytes = unpad(&data, self.width, self.height, self.bytes_per_row, swap);
        drop(data);
        self.buffer.unmap();
        Ok(bytes)
    }
}

/// Drops each row's padding, swaps BGRA to RGBA and makes every pixel
/// opaque (the surface is premultiplied; a picture has no backdrop).
#[must_use]
pub fn unpad(data: &[u8], width: u32, height: u32, bytes_per_row: u32, bgra: bool) -> Vec<u8> {
    let row = width as usize * 4;
    if row == 0 {
        return Vec::new();
    }
    let mut out = vec![0u8; row * height as usize];
    // One 32-bit word a pixel: a byte-wise loop was a visible share of the
    // browser frame (the map is read back every frame there).
    for (src, dst) in data.chunks(bytes_per_row as usize).zip(out.chunks_exact_mut(row)) {
        for (s, d) in src[..row].as_chunks::<4>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
            let px = u32::from_le_bytes(*s);
            let px = if bgra { (px & 0x0000_ff00) | (px >> 16 & 0xff) | (px & 0xff) << 16 } else { px };
            *d = (px | 0xff00_0000).to_le_bytes();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpad_drops_row_padding_swaps_bgra_and_makes_pixels_opaque() {
        // Two pixels a row, padded to 12 bytes, two rows.
        let data = [1, 2, 3, 0, 4, 5, 6, 7, 9, 9, 9, 9, 10, 20, 30, 40, 50, 60, 70, 80, 9, 9, 9, 9];
        assert_eq!(unpad(&data, 2, 2, 12, true), [3, 2, 1, 255, 6, 5, 4, 255, 30, 20, 10, 255, 70, 60, 50, 255]);
        assert_eq!(unpad(&data, 2, 2, 12, false), [1, 2, 3, 255, 4, 5, 6, 255, 10, 20, 30, 255, 50, 60, 70, 255]);
    }

    #[test]
    fn only_eight_bit_colour_formats_are_grabbed() {
        assert_eq!(grab_layout(wgpu::TextureFormat::Bgra8UnormSrgb), Some(true));
        assert_eq!(grab_layout(wgpu::TextureFormat::Rgba8Unorm), Some(false));
        assert_eq!(grab_layout(wgpu::TextureFormat::Rgba16Float), None);
    }
}
