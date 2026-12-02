//! Image handling with Pillow's semantics, for the two places the Python gateway used PIL:
//!
//! * sanitize `_clean_image`: decode, flatten transparency onto white, convert to RGB, downscale to the pixel
//!   cap with LANCZOS, re-encode (PNG for lossless sources, else JPEG q95 4:4:4).
//! * ocr `_to_data_url`: convert to RGB (no flattening), downscale to a long edge, PNG.
//!
//! The five web formats (PNG, JPEG, GIF, WebP, BMP) are decoded natively here. Pillow's mode rules are
//! reproduced (which PNGs count as transparent, 16-bit samples truncated to their high byte, `I;16` clipped to
//! 255), and the resampler and the masked paste are exact ports of Pillow's C code (Resample.c, Paste.c), so
//! lossless inputs give pixel-identical output. Any other format is handed to the Python sidecar, which runs
//! the original PIL code, so acceptance matches Pillow for every format it knows.

use std::io::Cursor;

use image::{DynamicImage, ImageFormat, ImageReader, RgbImage};

/// Pillow's Image.MAX_IMAGE_PIXELS as set by gateway/sanitize.py; open() raises above twice this.
pub const MAX_IMAGE_PIXELS: u64 = 60_000_000;

#[derive(Debug)]
pub enum ImgError {
    /// Pillow could not open/load it ("unreadable image").
    Unreadable,
    /// Not one of the natively handled formats: ask the sidecar (PIL).
    Foreign,
    /// Pillow would raise something other than a decode error (HTTP 500 in the Python gateway).
    Internal(String),
}

/// The PIL format name for the natively handled formats, by Pillow's own magic-number checks.
pub fn sniff(raw: &[u8]) -> Option<(&'static str, ImageFormat)> {
    if raw.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(("PNG", ImageFormat::Png))
    } else if raw.starts_with(b"\xFF\xD8\xFF") {
        Some(("JPEG", ImageFormat::Jpeg))
    } else if raw.starts_with(b"GIF87a") || raw.starts_with(b"GIF89a") {
        Some(("GIF", ImageFormat::Gif))
    } else if raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WEBP" {
        Some(("WEBP", ImageFormat::WebP))
    } else if raw.starts_with(b"BM") {
        Some(("BMP", ImageFormat::Bmp))
    } else {
        None
    }
}

/// PNG header facts that decide Pillow's mode: (bit depth, colour type, has tRNS).
fn png_info(raw: &[u8]) -> Option<(u8, u8, bool)> {
    if raw.len() < 33 || &raw[12..16] != b"IHDR" {
        return None;
    }
    let (depth, ctype) = (raw[24], raw[25]);
    let mut pos = 8usize;
    let mut trns = false;
    while pos + 8 <= raw.len() {
        let len = u32::from_be_bytes(raw[pos..pos + 4].try_into().ok()?) as usize;
        let kind = &raw[pos + 4..pos + 8];
        if kind == b"IDAT" || kind == b"IEND" {
            break;
        }
        if kind == b"tRNS" {
            trns = true;
        }
        pos = pos.checked_add(12)?.checked_add(len)?;
    }
    Some((depth, ctype, trns))
}

/// Decode a natively handled image (Pillow: Image.open + load). Applies the decompression-bomb limit.
fn decode(raw: &[u8], fmt: ImageFormat) -> Result<DynamicImage, ImgError> {
    let reader = ImageReader::with_format(Cursor::new(raw), fmt);
    let (w, h) = reader.into_dimensions().map_err(|_| ImgError::Unreadable)?;
    if (w.max(1) as u64) * (h.max(1) as u64) > 2 * MAX_IMAGE_PIXELS {
        return Err(ImgError::Unreadable); // DecompressionBombError
    }
    let mut reader = ImageReader::with_format(Cursor::new(raw), fmt);
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(2 * 1024 * 1024 * 1024);
    reader.limits(limits);
    reader.decode().map_err(|_| ImgError::Unreadable)
}

fn hi(v: u16) -> u8 {
    (v >> 8) as u8
}

/// Pillow's `convert("RGB")` of the decoded image (alpha dropped, never composited).
fn to_rgb_plain(img: &DynamicImage, png: Option<(u8, u8, bool)>) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    match img {
        // 16-bit greyscale PNG is mode "I;16" in Pillow; converting to RGB clips at 255.
        DynamicImage::ImageLuma16(b) => RgbImage::from_fn(w, h, |x, y| {
            let v = b.get_pixel(x, y)[0].min(255) as u8;
            image::Rgb([v, v, v])
        }),
        DynamicImage::ImageLumaA16(b) => {
            let i16 = matches!(png, Some((16, 0, _))); // grey + tRNS: still "I;16" in Pillow
            RgbImage::from_fn(w, h, |x, y| {
                let s = b.get_pixel(x, y)[0];
                let v = if i16 { s.min(255) as u8 } else { hi(s) };
                image::Rgb([v, v, v])
            })
        }
        DynamicImage::ImageRgb16(b) => RgbImage::from_fn(w, h, |x, y| {
            let p = b.get_pixel(x, y);
            image::Rgb([hi(p[0]), hi(p[1]), hi(p[2])])
        }),
        DynamicImage::ImageRgba16(b) => RgbImage::from_fn(w, h, |x, y| {
            let p = b.get_pixel(x, y);
            image::Rgb([hi(p[0]), hi(p[1]), hi(p[2])])
        }),
        other => other.to_rgb8(),
    }
}

/// Pillow's RGBA view (8-bit) for flattening.
fn to_rgba8_pil(img: &DynamicImage) -> image::RgbaImage {
    let (w, h) = (img.width(), img.height());
    match img {
        DynamicImage::ImageLumaA16(b) => image::RgbaImage::from_fn(w, h, |x, y| {
            let p = b.get_pixel(x, y);
            image::Rgba([hi(p[0]), hi(p[0]), hi(p[0]), hi(p[1])])
        }),
        DynamicImage::ImageRgba16(b) => image::RgbaImage::from_fn(w, h, |x, y| {
            let p = b.get_pixel(x, y);
            image::Rgba([hi(p[0]), hi(p[1]), hi(p[2]), hi(p[3])])
        }),
        other => other.to_rgba8(),
    }
}

/// `bg = Image.new("RGB", size, "white"); bg.paste(rgba, mask=alpha)` (Paste.c paste_mask_L).
fn flatten_on_white(rgba: &image::RgbaImage) -> RgbImage {
    let div255 = |a: u32| {
        let t = a + 128;
        ((t >> 8) + t) >> 8
    };
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let p = rgba.get_pixel(x, y);
        let a = p[3] as u32;
        let blend = |c: u8| div255(255 * (255 - a) + c as u32 * a) as u8;
        image::Rgb([blend(p[0]), blend(p[1]), blend(p[2])])
    })
}

/// Whether Pillow flattens: `mode in (RGBA, LA) or (mode == P and "transparency" in info)`.
fn pil_flattens(fmt: &str, img: &DynamicImage, png: Option<(u8, u8, bool)>) -> bool {
    match fmt {
        "PNG" => match png {
            Some((_, 4, _)) | Some((_, 6, _)) => true,
            Some((_, 3, trns)) => trns,
            _ => false, // grey/RGB + tRNS stay L/I;16/RGB with info["transparency"]: not flattened
        },
        "JPEG" => false,
        // GIF frames are P (transparency index -> alpha 0); WebP/BMP are RGBA exactly when they carry alpha.
        _ => img.color().has_alpha(),
    }
}

// ------------------------------------------------------------------ Pillow's resampler (Resample.c), LANCZOS
const PRECISION_BITS: u32 = 32 - 8 - 2;

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
}

fn lanczos(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>, // (min, count)
    kk: Vec<i32>,
}

fn precompute_coeffs(in_size: usize, in0: f64, in1: f64, out_size: usize) -> Coeffs {
    let scale = (in1 - in0) / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = 3.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut pre = vec![0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = in0 + (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5) as i64; // C (int) cast: truncation
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        xmax -= xmin;
        let k = &mut pre[xx * ksize..(xx + 1) * ksize];
        let mut ww = 0.0;
        for x in 0..xmax.max(0) as usize {
            let w = lanczos(((x as i64 + xmin) as f64 - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for v in k.iter_mut().take(xmax.max(0) as usize) {
            if ww != 0.0 {
                *v /= ww;
            }
        }
        bounds.push((xmin as usize, xmax.max(0) as usize));
    }
    let one = (1u32 << PRECISION_BITS) as f64;
    let kk = pre.iter().map(|&p| if p < 0.0 { (-0.5 + p * one) as i32 } else { (0.5 + p * one) as i32 }).collect();
    Coeffs { ksize, bounds, kk }
}

fn clip8(v: i32) -> u8 {
    if v >= (1 << PRECISION_BITS << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION_BITS) as u8
    }
}

/// `img.resize((w, h), Image.LANCZOS)` for RGB, bit-exact with Pillow.
pub fn resize_lanczos(src: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (iw, ih) = (src.width() as usize, src.height() as usize);
    let (ow, oh) = (w as usize, h as usize);
    let need_h = ow != iw;
    let need_v = oh != ih;
    let ch = precompute_coeffs(iw, 0.0, iw as f64, ow);
    let mut cv = precompute_coeffs(ih, 0.0, ih as f64, oh);
    let ybox_first = cv.bounds[0].0;
    let ybox_last = cv.bounds[oh - 1].0 + cv.bounds[oh - 1].1;
    let s = src.as_raw();
    let half = 1i32 << (PRECISION_BITS - 1);

    // horizontal pass over the rows the vertical pass needs
    let (tmp, tw, th): (Vec<u8>, usize, usize) = if need_h {
        for b in cv.bounds.iter_mut() {
            b.0 -= ybox_first;
        }
        let th = ybox_last - ybox_first;
        let mut out = vec![0u8; ow * th * 3];
        for yy in 0..th {
            let row = &s[(yy + ybox_first) * iw * 3..(yy + ybox_first + 1) * iw * 3];
            for xx in 0..ow {
                let (xmin, xn) = ch.bounds[xx];
                let k = &ch.kk[xx * ch.ksize..];
                let (mut s0, mut s1, mut s2) = (half, half, half);
                for x in 0..xn {
                    let p = &row[(x + xmin) * 3..];
                    s0 += p[0] as i32 * k[x];
                    s1 += p[1] as i32 * k[x];
                    s2 += p[2] as i32 * k[x];
                }
                let o = &mut out[(yy * ow + xx) * 3..];
                o[0] = clip8(s0);
                o[1] = clip8(s1);
                o[2] = clip8(s2);
            }
        }
        (out, ow, th)
    } else {
        (s.clone(), iw, ih)
    };
    if !need_v {
        return RgbImage::from_raw(tw as u32, th as u32, tmp).expect("buffer size");
    }
    let mut out = vec![0u8; tw * oh * 3];
    for yy in 0..oh {
        let (ymin, yn) = cv.bounds[yy];
        let k = &cv.kk[yy * cv.ksize..];
        for xx in 0..tw {
            let (mut s0, mut s1, mut s2) = (half, half, half);
            for y in 0..yn {
                let p = &tmp[((y + ymin) * tw + xx) * 3..];
                s0 += p[0] as i32 * k[y];
                s1 += p[1] as i32 * k[y];
                s2 += p[2] as i32 * k[y];
            }
            let o = &mut out[(yy * tw + xx) * 3..];
            o[0] = clip8(s0);
            o[1] = clip8(s1);
            o[2] = clip8(s2);
        }
    }
    RgbImage::from_raw(tw as u32, oh as u32, out).expect("buffer size")
}

// ------------------------------------------------------------------ encoders
fn b64(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(data)
}

pub fn encode_png(img: &RgbImage, best: bool) -> Result<Vec<u8>, ImgError> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder;
    let mut buf = Vec::new();
    let (c, f) = if best { (CompressionType::Best, FilterType::Adaptive) } else { (CompressionType::Default, FilterType::Adaptive) };
    PngEncoder::new_with_quality(&mut buf, c, f)
        .write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)
        .map_err(|e| ImgError::Internal(format!("PNG encode: {e}")))?;
    Ok(buf)
}

fn encode_jpeg(img: &RgbImage) -> Result<Vec<u8>, ImgError> {
    if img.width() > 65_500 || img.height() > 65_500 {
        return Err(ImgError::Internal("encoder error -2 when writing image file".into())); // libjpeg's limit
    }
    let mut buf = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 95)
        .encode_image(img)
        .map_err(|e| ImgError::Internal(format!("JPEG encode: {e}")))?;
    Ok(buf)
}

// ------------------------------------------------------------------ the two PIL call sites
/// sanitize._clean_image after base64 decoding and the byte-size check.
pub fn clean_image(raw: &[u8], max_image_bytes: i64, max_px: i64) -> Result<String, ImgError> {
    let (fmt_name, fmt) = sniff(raw).ok_or(ImgError::Foreign)?;
    let png = if fmt_name == "PNG" { png_info(raw) } else { None };
    let img = decode(raw, fmt)?;
    let mut rgb = if pil_flattens(fmt_name, &img, png) {
        flatten_on_white(&to_rgba8_pil(&img))
    } else {
        to_rgb_plain(&img, png)
    };
    drop(img);
    let (w, h) = (rgb.width() as i64, rgb.height() as i64);
    if w * h > max_px {
        let scale = (max_px as f64 / (w * h) as f64).powf(0.5);
        let nw = ((w as f64 * scale) as i64).max(1) as u32;
        let nh = ((h as f64 * scale) as i64).max(1) as u32;
        rgb = resize_lanczos(&rgb, nw, nh);
    }
    if matches!(fmt_name, "PNG" | "WEBP" | "GIF" | "BMP") {
        let png = encode_png(&rgb, true)?;
        if png.len() as i64 <= max_image_bytes.min(8_000_000) {
            return Ok(format!("data:image/png;base64,{}", b64(&png)));
        }
    }
    Ok(format!("data:image/jpeg;base64,{}", b64(&encode_jpeg(&rgb)?)))
}

/// Image.open + load + ocr._to_data_url input conversion (`convert("RGB")`, no flattening).
pub fn decode_rgb(raw: &[u8]) -> Result<RgbImage, ImgError> {
    let (fmt_name, fmt) = sniff(raw).ok_or(ImgError::Foreign)?;
    let png = if fmt_name == "PNG" { png_info(raw) } else { None };
    let img = decode(raw, fmt)?;
    Ok(to_rgb_plain(&img, png))
}

/// ocr._to_data_url for an RGB image.
pub fn to_data_url(img: RgbImage, long_edge: i64) -> Result<String, ImgError> {
    let (w, h) = (img.width(), img.height());
    let s = long_edge as f64 / w.max(h) as f64;
    let img = if s < 1.0 {
        let (nw, nh) = ((w as f64 * s) as u32, (h as f64 * s) as u32);
        if nw == 0 || nh == 0 {
            return Err(ImgError::Internal("height and width must be > 0".into()));
        }
        resize_lanczos(&img, nw, nh)
    } else {
        img
    };
    Ok(format!("data:image/png;base64,{}", b64(&encode_png(&img, false)?)))
}

/// `base64.b64decode(s, validate=True)` (CPython binascii strict mode). Err = binascii.Error.
pub fn b64decode_strict(s: &[u8]) -> Result<Vec<u8>, ()> {
    fn val(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    if s.first() == Some(&b'=') {
        return Err(()); // leading padding
    }
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut quad, mut left, mut pads, mut padding) = (0u8, 0u8, 0u8, false);
    for (i, &c) in s.iter().enumerate() {
        if c == b'=' {
            padding = true;
            if quad == 0 {
                return Err(()); // excess padding
            }
            if quad >= 2 {
                pads += 1;
                if quad + pads >= 4 {
                    return if i + 1 < s.len() { Err(()) } else { Ok(out) };
                }
            }
            continue;
        }
        let v = val(c).ok_or(())?;
        if padding {
            return Err(()); // discontinuous padding
        }
        pads = 0;
        match quad {
            0 => {
                quad = 1;
                left = v;
            }
            1 => {
                quad = 2;
                out.push((left << 2) | (v >> 4));
                left = v & 0x0f;
            }
            2 => {
                quad = 3;
                out.push((left << 4) | (v >> 2));
                left = v & 0x03;
            }
            _ => {
                quad = 0;
                out.push((left << 6) | v);
                left = 0;
            }
        }
    }
    if quad != 0 {
        return Err(());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_base64_like_cpython() {
        // (input, decodes?) as checked against base64.b64decode(x, validate=True) on CPython 3.12
        for (s, ok) in [
            ("", true), ("YQ==", true), ("YWI=", true), ("YWJj", true), ("YQ", false), ("YQ=", false),
            ("YQ===", false), ("=YQ=", false), ("YQ==YQ==", false), ("Y Q==", false), ("YQ\n==", false),
            ("Y", false), ("YW=I", false), ("YR==", true), ("YWJjZA==", true),
        ] {
            assert_eq!(b64decode_strict(s.as_bytes()).is_ok(), ok, "{s:?}");
        }
        assert_eq!(b64decode_strict(b"YWJj").unwrap(), b"abc");
    }

    #[test]
    fn lanczos_shapes() {
        let src = RgbImage::from_fn(50, 30, |x, y| image::Rgb([(x * 5) as u8, (y * 8) as u8, 77]));
        let out = resize_lanczos(&src, 20, 12);
        assert_eq!((out.width(), out.height()), (20, 12));
        assert_eq!(out.get_pixel(5, 5)[2], 77); // a flat channel stays flat
    }
}
