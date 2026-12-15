// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
use brush_render::AlphaMode;
use brush_vfs::BrushVfs;
use image::{DynamicImage, GrayImage, ImageBuffer};
use std::{
    io::{self, Cursor},
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::io::AsyncReadExt;

#[derive(Clone, Debug)]
pub struct LoadImage {
    vfs: Arc<BrushVfs>,
    path: PathBuf,
    mask_path: Option<PathBuf>,
    max_resolution: u32,
    alpha_mode: AlphaMode,
    invert_mask: bool,
    scale: f32,
}

impl PartialEq for LoadImage {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
            && self.mask_path == other.mask_path
            && self.invert_mask == other.invert_mask
            && self.max_resolution == other.max_resolution
            && self.scale == other.scale
    }
}

impl LoadImage {
    pub fn new(
        vfs: Arc<BrushVfs>,
        path: PathBuf,
        mask_path: Option<PathBuf>,
        max_resolution: u32,
        override_alpha_mode: Option<AlphaMode>,
        invert_mask: bool,
    ) -> Self {
        let alpha_mode = override_alpha_mode.unwrap_or_else(|| {
            if mask_path.is_some() {
                AlphaMode::Masked
            } else {
                AlphaMode::Transparent
            }
        });

        Self {
            vfs,
            path,
            mask_path,
            max_resolution,
            alpha_mode,
            invert_mask,
            scale: 1.0,
        }
    }

    pub async fn load(&self) -> image::ImageResult<DynamicImage> {
        let mut img_bytes = vec![];
        self.vfs
            .reader_at_path(&self.path)
            .await?
            .read_to_end(&mut img_bytes)
            .await?;
        // In the browser, let the browser decode and shrink the photo: it does
        // that natively and off the main thread, which is far faster than
        // decoding in wasm. Falls back to the Rust decoder when that fails.
        #[cfg(target_family = "wasm")]
        let browser_img =
            browser_decode::decode(&img_bytes, |w, h| self.output_size(w, h)).await;
        #[cfg(not(target_family = "wasm"))]
        let browser_img: Option<DynamicImage> = None;

        let already_sized = browser_img.is_some();
        let mut img = match browser_img {
            Some(img) => img,
            None => decode_with_cap(&img_bytes, &self.path, self.max_resolution)?,
        };

        // Copy over mask.
        if let Some(mask_path) = &self.mask_path {
            // Add in alpha channel if needed to the image to copy the mask into.
            let mut masked_img = img.into_rgba8();
            let mut mask_bytes = vec![];
            self.vfs
                .reader_at_path(mask_path)
                .await?
                .read_to_end(&mut mask_bytes)
                .await?;
            let mask_img = image::load_from_memory(&mask_bytes)?;

            // Only one channel of the mask ever reaches the alpha channel, so
            // reduce it to 8bpp before doing any work on it. A grayscale mask
            // (the usual case) then costs no conversion at all, and the resize
            // below runs over one channel instead of three or four.
            let mut mask = if mask_img.color().has_alpha() {
                let rgba = mask_img.into_rgba8();
                let (w, h) = rgba.dimensions();
                let alpha = rgba.pixels().map(|p| p[3]).collect();
                GrayImage::from_raw(w, h, alpha).expect("one byte per pixel")
            } else {
                mask_img.into_luma8()
            };

            // Resize mask image if needed. This is allowed to squash the mask.
            if mask.dimensions() != masked_img.dimensions() {
                mask = image::imageops::resize(
                    &mask,
                    masked_img.width(),
                    masked_img.height(),
                    image::imageops::FilterType::Triangle,
                );
            }

            for (pixel, mask_pixel) in masked_img.pixels_mut().zip(mask.pixels()) {
                pixel[3] = if self.invert_mask {
                    255 - mask_pixel[0]
                } else {
                    mask_pixel[0]
                };
            }

            img = masked_img.into();
        }

        if already_sized {
            return Ok(img);
        }

        let (new_w, new_h) = self.output_size(img.width(), img.height());
        if (new_w, new_h) != (img.width(), img.height()) {
            // In the browser decoding runs on the main thread, and Lanczos3
            // made resizing the slowest part of the first pass over the
            // dataset. Triangle is several times faster and visually close
            // when shrinking photos.
            #[cfg(target_family = "wasm")]
            let filter = image::imageops::FilterType::Triangle;
            #[cfg(not(target_family = "wasm"))]
            let filter = image::imageops::FilterType::Lanczos3;
            Ok(img.resize_exact(new_w, new_h, filter))
        } else {
            Ok(img)
        }
    }

    /// Size `load()` produces for a source of size `w`x`h`.
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        let scale = self.output_scale(w, h);
        if scale < 1.0 {
            (
                (w as f32 * scale).max(1.0) as u32,
                (h as f32 * scale).max(1.0) as u32,
            )
        } else {
            (w, h)
        }
    }

    /// Factor `load()` applies to a source of size `w`x`h`: the long edge is
    /// capped to `max_resolution` and multiplied by `scale`.
    fn output_scale(&self, w: u32, h: u32) -> f32 {
        let max = self.max_resolution;
        let cap = max as f32 / w.max(h).max(max) as f32;
        (cap * self.scale).min(1.0)
    }

    /// Read just the image dimensions from the file header, without decoding
    /// the pixels. Much cheaper than `load()` when only the size is needed
    /// (e.g. formats that carry intrinsics but not image dimensions).
    ///
    /// Reads the file in chunks and stops as soon as the header parses, so for
    /// typical formats only the first chunk is fetched rather than the whole
    /// (potentially many-MB) file. A truncated prefix only ever fails to parse
    /// (the dimension fields are reported once fully present), so a partial
    /// buffer can't yield wrong dimensions.
    pub async fn dimensions(&self) -> image::ImageResult<(u32, u32)> {
        let mut reader = self.vfs.reader_at_path(&self.path).await?;
        let dims = brush_vfs::read_until_parsed(&mut reader, 64 * 1024, |bytes| {
            image::ImageReader::new(Cursor::new(bytes))
                .with_guessed_format()
                .ok()
                .and_then(|r| r.into_dimensions().ok())
        })
        .await?;
        dims.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("could not determine image dimensions for {:?}", self.path),
            )
            .into()
        })
    }

    pub fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
    }

    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    pub fn with_max_resolution(mut self, max_resolution: u32) -> Self {
        self.max_resolution = max_resolution;
        self
    }

    pub fn img_name(&self) -> String {
        Path::new(&self.path)
            .file_name()
            .expect("No file name for eval view.")
            .to_string_lossy()
            .to_string()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Decode `bytes`, hinting `jpeg-decoder`'s IDCT scaler to land at or just
/// above `max_resolution` on the long edge for JPEG inputs — that cuts decode
/// cost by ~4-16× on oversized source images. Falls back to `image` for
/// non-JPEG files and for JPEG pixel formats we don't unpack directly.
fn decode_with_cap(
    bytes: &[u8],
    path: &Path,
    max_resolution: u32,
) -> image::ImageResult<DynamicImage> {
    let is_jpeg = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"));
    if is_jpeg && let Some(img) = decode_jpeg_scaled(bytes, max_resolution) {
        return Ok(img);
    }
    let mut reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    reader.no_limits();
    reader.decode()
}

fn decode_jpeg_scaled(bytes: &[u8], max_resolution: u32) -> Option<DynamicImage> {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(bytes));
    let target = max_resolution.min(u16::MAX as u32) as u16;
    decoder.scale(target, target).ok()?;
    let pixels = decoder.decode().ok()?;
    let info = decoder.info()?;
    let w = info.width as u32;
    let h = info.height as u32;
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageRgb8)
        }
        jpeg_decoder::PixelFormat::L8 => {
            ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageLuma8)
        }
        // CMYK32 / L16 are rare in photogrammetry data; fall back to image crate.
        _ => None,
    }
}

/// Decoding through the browser's own image decoder (`createImageBitmap`).
#[cfg(target_family = "wasm")]
mod browser_decode {
    use image::{DynamicImage, ImageBuffer, ImageDecoder, metadata::Orientation};
    use std::io::Cursor;
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;

    /// Decode `bytes` and resize to `size(w, h)`. Returns `None` whenever the
    /// result might differ from the Rust decoder (alpha, EXIF rotation, ...)
    /// so the caller can fall back to it.
    pub async fn decode(
        bytes: &[u8],
        size: impl Fn(u32, u32) -> (u32, u32),
    ) -> Option<DynamicImage> {
        // Read the header only: size, alpha and EXIF orientation.
        let mut decoder = image::ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .ok()?
            .into_decoder()
            .ok()?;
        let (src_w, src_h) = decoder.dimensions();
        // The browser applies EXIF rotation and premultiplies alpha; the Rust
        // path does neither, so leave those images to it.
        if decoder.color_type().has_alpha()
            || !matches!(decoder.orientation().ok()?, Orientation::NoTransforms)
        {
            return None;
        }
        drop(decoder);
        let (w, h) = size(src_w, src_h);

        let array = js_sys::Array::of1(&js_sys::Uint8Array::from(bytes));
        let blob = web_sys::Blob::new_with_u8_array_sequence(&array).ok()?;
        let opts = web_sys::ImageBitmapOptions::new();
        opts.set_color_space_conversion(web_sys::ColorSpaceConversion::None);
        opts.set_premultiply_alpha(web_sys::PremultiplyAlpha::None);
        if (w, h) != (src_w, src_h) {
            opts.set_resize_width(w);
            opts.set_resize_height(h);
            opts.set_resize_quality(web_sys::ResizeQuality::High);
        }

        let global = js_sys::global();
        let promise = if let Some(window) = global.dyn_ref::<web_sys::Window>() {
            window
                .create_image_bitmap_with_blob_and_image_bitmap_options(&blob, &opts)
                .ok()?
        } else {
            global
                .dyn_ref::<web_sys::WorkerGlobalScope>()?
                .create_image_bitmap_with_blob_and_image_bitmap_options(&blob, &opts)
                .ok()?
        };
        let bitmap: web_sys::ImageBitmap = JsFuture::from(promise).await.ok()?.dyn_into().ok()?;
        if (bitmap.width(), bitmap.height()) != (w, h) {
            bitmap.close();
            return None;
        }

        let canvas = web_sys::OffscreenCanvas::new(w, h).ok()?;
        let ctx: web_sys::OffscreenCanvasRenderingContext2d =
            canvas.get_context("2d").ok()??.dyn_into().ok()?;
        let drawn = ctx.draw_image_with_image_bitmap(&bitmap, 0.0, 0.0);
        bitmap.close();
        drawn.ok()?;
        let rgba = ctx
            .get_image_data(0.0, 0.0, w as f64, h as f64)
            .ok()?
            .data()
            .0;
        let rgba = ImageBuffer::from_raw(w, h, rgba)?;
        Some(DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba).into_rgb8()))
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::LoadImage;
    use brush_vfs::BrushVfs;
    use image::{DynamicImage, GrayImage, Rgb, RgbImage, RgbaImage};
    use std::sync::Arc;

    /// Write an image + mask pair to a temp dir and load them back.
    async fn load_with_mask(mask: DynamicImage, invert: bool) -> RgbaImage {
        let dir = tempfile::tempdir().expect("temp dir");
        RgbImage::from_pixel(4, 2, Rgb([10, 20, 30]))
            .save(dir.path().join("img.png"))
            .expect("save image");
        mask.save(dir.path().join("mask.png")).expect("save mask");

        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.expect("vfs"));
        LoadImage::new(
            vfs,
            "img.png".into(),
            Some("mask.png".into()),
            1920,
            None,
            invert,
        )
        .load()
        .await
        .expect("load image")
        .into_rgba8()
    }

    #[tokio::test]
    async fn mask_becomes_alpha() {
        let mask = GrayImage::from_raw(4, 2, (0..8).map(|i| i * 30).collect()).expect("mask");
        let img = load_with_mask(mask.into(), false).await;
        let alpha: Vec<u8> = img.pixels().map(|p| p[3]).collect();
        assert_eq!(alpha, (0..8).map(|i| i * 30).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn inverted_mask_flips_alpha() {
        let mask = GrayImage::from_raw(4, 2, (0..8).map(|i| i * 30).collect()).expect("mask");
        let img = load_with_mask(mask.into(), true).await;
        let alpha: Vec<u8> = img.pixels().map(|p| p[3]).collect();
        assert_eq!(alpha, (0..8).map(|i| 255 - i * 30).collect::<Vec<_>>());
    }
}
