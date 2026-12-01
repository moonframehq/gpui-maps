//! Image resizing and mip chains for story images. Pure `image` work, so the
//! browser build has it too (`media`, which reads files and URLs, is native-only).

/// `img` resized to `w x h` with alpha premultiplied during the filter (no
/// dark fringe where a transparent pixel's colour would bleed in). An
/// opaque image skips the round trip: premultiplying it is the identity.
pub(crate) fn resize_rgba(img: &image::RgbaImage, w: u32, h: u32, filter: image::imageops::FilterType) -> image::RgbaImage {
    if img.pixels().all(|p| p.0[3] == 255) {
        return image::imageops::resize(img, w, h, filter);
    }
    let mut linear = image::DynamicImage::ImageRgba8(img.clone()).to_rgba32f();
    for p in linear.pixels_mut() {
        let [r, g, b, a] = p.0;
        p.0 = [r * a, g * a, b * a, a];
    }
    let mut out = image::imageops::resize(&linear, w, h, filter);
    for p in out.pixels_mut() {
        let [r, g, b, a] = p.0;
        let a = a.clamp(0.0, 1.0);
        p.0 = if a > 0.0 { [(r / a).clamp(0.0, 1.0), (g / a).clamp(0.0, 1.0), (b / a).clamp(0.0, 1.0), a] } else { [0.0; 4] };
    }
    image::DynamicImage::ImageRgba32F(out).to_rgba8()
}

/// `img` and each half-size level below it down to 1 x 1 (a box-like
/// Triangle filter, premultiplied): the mip chain a story image is
/// uploaded with, so a 4x minification samples an average, not every
/// fourth pixel.
#[must_use]
pub(crate) fn mip_chain(img: &image::RgbaImage) -> Vec<image::RgbaImage> {
    let mut levels = vec![img.clone()];
    while let Some(last) = levels.last() {
        let (w, h) = last.dimensions();
        if w <= 1 && h <= 1 {
            break;
        }
        let next = resize_rgba(last, (w / 2).max(1), (h / 2).max(1), image::imageops::FilterType::Triangle);
        levels.push(next);
    }
    levels
}
