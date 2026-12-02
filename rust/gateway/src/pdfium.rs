//! PDFium, loaded at runtime from the libpdfium.so that ships inside pypdfium2 (envs/gateway), so text
//! extraction and rendering are the same library build the Python gateway used. The calls mirror pypdfium2:
//! PdfDocument(bytes) = FPDF_LoadMemDocument64 (+ page count check), PdfTextPage.get_text_range() =
//! FPDFText_GetText over the "active" char range, PdfPage.render(scale) = BGR bitmap of
//! ceil(w*scale) x ceil(h*scale), filled white, FPDF_RenderPageBitmap with FPDF_ANNOT.
//!
//! PDFium is not thread-safe: every call goes through one process-wide mutex.

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_ushort, c_void, CString};
use std::sync::{Mutex, OnceLock};

type Doc = *mut c_void;
type Page = *mut c_void;
type TextPage = *mut c_void;
type Bitmap = *mut c_void;

#[repr(C)]
struct LibraryConfig {
    version: c_int,
    user_font_paths: *const *const c_char,
    isolate: *mut c_void,
    v8_embedder_slot: c_uint,
}

struct Api {
    load_mem_document64: unsafe extern "C" fn(*const c_void, usize, *const c_char) -> Doc,
    get_page_count: unsafe extern "C" fn(Doc) -> c_int,
    get_last_error: unsafe extern "C" fn() -> c_ulong,
    close_document: unsafe extern "C" fn(Doc),
    load_page: unsafe extern "C" fn(Doc, c_int) -> Page,
    close_page: unsafe extern "C" fn(Page),
    page_width: unsafe extern "C" fn(Page) -> f32,
    page_height: unsafe extern "C" fn(Page) -> f32,
    text_load_page: unsafe extern "C" fn(Page) -> TextPage,
    text_close_page: unsafe extern "C" fn(TextPage),
    text_count_chars: unsafe extern "C" fn(TextPage) -> c_int,
    text_index_from_char: unsafe extern "C" fn(TextPage, c_int) -> c_int,
    text_get_text: unsafe extern "C" fn(TextPage, c_int, c_int, *mut c_ushort) -> c_int,
    bitmap_create_ex: unsafe extern "C" fn(c_int, c_int, c_int, *mut c_void, c_int) -> Bitmap,
    bitmap_fill_rect: unsafe extern "C" fn(Bitmap, c_int, c_int, c_int, c_int, c_ulong) -> c_int,
    bitmap_destroy: unsafe extern "C" fn(Bitmap),
    render_page_bitmap: unsafe extern "C" fn(Bitmap, Page, c_int, c_int, c_int, c_int, c_int, c_int),
}

// SAFETY: the function pointers are plain C symbols; all use is serialized by LOCK.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static LOCK: Mutex<()> = Mutex::new(());

const FPDF_BITMAP_BGR: c_int = 2;
const FPDF_ANNOT: c_int = 0x01;

/// Where pypdfium2 keeps its library: $PDFIUM_LIB, else envs/gateway/lib/python3*/site-packages/pypdfium2_raw.
pub fn library_path() -> std::path::PathBuf {
    if let Some(p) = std::env::var_os("PDFIUM_LIB") {
        return p.into();
    }
    let lib = llm_common::root().join("envs/gateway/lib");
    if let Ok(rd) = std::fs::read_dir(&lib) {
        let mut dirs: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| {
            p.file_name().and_then(|n| n.to_str()).map(|n| n.starts_with("python3")).unwrap_or(false)
        }).collect();
        dirs.sort();
        for d in dirs.into_iter().rev() {
            let p = d.join("site-packages/pypdfium2_raw/libpdfium.so");
            if p.exists() {
                return p;
            }
        }
    }
    lib.join("python3.12/site-packages/pypdfium2_raw/libpdfium.so")
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).expect("symbol name");
    let p = libc::dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("libpdfium: missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

fn load() -> Result<Api, String> {
    let path = library_path();
    let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: dlopen/dlsym of a trusted library from our own venv; symbols have the declared C signatures
    // (pypdfium2_raw/bindings.py, generated from the same library's headers).
    unsafe {
        let h = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if h.is_null() {
            return Err(format!("cannot load {}", path.display()));
        }
        let init: unsafe extern "C" fn(*const LibraryConfig) = sym(h, "FPDF_InitLibraryWithConfig")?;
        let api = Api {
            load_mem_document64: sym(h, "FPDF_LoadMemDocument64")?,
            get_page_count: sym(h, "FPDF_GetPageCount")?,
            get_last_error: sym(h, "FPDF_GetLastError")?,
            close_document: sym(h, "FPDF_CloseDocument")?,
            load_page: sym(h, "FPDF_LoadPage")?,
            close_page: sym(h, "FPDF_ClosePage")?,
            page_width: sym(h, "FPDF_GetPageWidthF")?,
            page_height: sym(h, "FPDF_GetPageHeightF")?,
            text_load_page: sym(h, "FPDFText_LoadPage")?,
            text_close_page: sym(h, "FPDFText_ClosePage")?,
            text_count_chars: sym(h, "FPDFText_CountChars")?,
            text_index_from_char: sym(h, "FPDFText_GetTextIndexFromCharIndex")?,
            text_get_text: sym(h, "FPDFText_GetText")?,
            bitmap_create_ex: sym(h, "FPDFBitmap_CreateEx")?,
            bitmap_fill_rect: sym(h, "FPDFBitmap_FillRect")?,
            bitmap_destroy: sym(h, "FPDFBitmap_Destroy")?,
            render_page_bitmap: sym(h, "FPDF_RenderPageBitmap")?,
        };
        let cfg = LibraryConfig { version: 2, user_font_paths: std::ptr::null(), isolate: std::ptr::null_mut(), v8_embedder_slot: 0 };
        init(&cfg);
        Ok(api)
    }
}

fn api() -> Result<&'static Api, String> {
    API.get_or_init(load).as_ref().map_err(|e| e.clone())
}

/// Load the library now (startup check); the error, if any, is reported again on every PDF.
pub fn preload() -> Result<(), String> {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    api().map(|_| ())
}

/// An open document. The bytes stay alive as long as PDFium may read them.
pub struct Document {
    raw: Doc,
    _data: Vec<u8>,
}

// SAFETY: only touched under LOCK.
unsafe impl Send for Document {}
unsafe impl Sync for Document {}

impl Drop for Document {
    fn drop(&mut self) {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(a) = api() {
            // SAFETY: raw came from FPDF_LoadMemDocument64 and is closed once.
            unsafe { (a.close_document)(self.raw) }
        }
    }
}

const ERRORS: [&str; 7] = ["Success", "Unknown error", "File access error", "Data format error", "Incorrect password error", "Unsupported security scheme error", "Page not found or content error"];

impl Document {
    /// pypdfium2.PdfDocument(data). Err = PdfiumError.
    pub fn open(data: Vec<u8>) -> Result<Document, String> {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let a = api()?;
        // SAFETY: data outlives the document (moved into it); no password.
        unsafe {
            let raw = (a.load_mem_document64)(data.as_ptr() as *const c_void, data.len(), std::ptr::null());
            if (a.get_page_count)(raw) < 1 {
                let code = (a.get_last_error)();
                if !raw.is_null() {
                    (a.close_document)(raw);
                }
                let what = ERRORS.get(code as usize).copied().unwrap_or("None");
                return Err(format!("Failed to load document (PDFium: {what})."));
            }
            Ok(Document { raw, _data: data })
        }
    }

    pub fn page_count(&self) -> usize {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: valid document.
        api().map(|a| unsafe { (a.get_page_count)(self.raw) }.max(0) as usize).unwrap_or(0)
    }

    fn with_page<T>(&self, i: usize, f: impl FnOnce(&Api, Page) -> Result<T, String>) -> Result<T, String> {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let a = api()?;
        // SAFETY: valid document; the page is closed before returning.
        unsafe {
            let page = (a.load_page)(self.raw, i as c_int);
            if page.is_null() {
                return Err("Failed to load page.".into());
            }
            let r = f(a, page);
            (a.close_page)(page);
            r
        }
    }

    /// `pdf[i].get_textpage().get_text_range()` (UTF-16LE, errors="ignore").
    pub fn page_text(&self, i: usize) -> Result<String, String> {
        self.with_page(i, |a, page| unsafe {
            let tp = (a.text_load_page)(page);
            if tp.is_null() {
                return Err("Failed to load text page.".into());
            }
            let r = (|| {
                let n = (a.text_count_chars)(tp);
                if n == -1 {
                    return Err("Failed to get character count.".to_string());
                }
                // _get_active_text_range(0, n-1)
                let (mut c_start, mut c_end) = (0 as c_int, n - 1);
                let (mut lp, mut rp) = (0, 0);
                let (t_start, t_end) = loop {
                    if c_start > c_end {
                        return Ok(String::new());
                    }
                    let ts = (a.text_index_from_char)(tp, c_start);
                    if ts == -1 {
                        c_start += 1;
                        lp += 1;
                        continue;
                    }
                    let te = (a.text_index_from_char)(tp, c_end);
                    if te == -1 {
                        c_end -= 1;
                        rp += 1;
                        continue;
                    }
                    break (ts, te);
                };
                let index = lp;
                let count = n - lp - rp;
                let in_count = (t_end + 2 - t_start).max(1) as usize;
                let mut buf = vec![0u16; in_count];
                let out = (a.text_get_text)(tp, index, count, buf.as_mut_ptr());
                let out = (out.max(1) as usize - 1).min(in_count);
                Ok(char::decode_utf16(buf[..out].iter().copied()).filter_map(|c| c.ok()).collect())
            })();
            (a.text_close_page)(tp);
            r
        })
    }

    /// Page size in PDF points, as Python floats of the C floats.
    pub fn page_size(&self, i: usize) -> Result<(f64, f64), String> {
        self.with_page(i, |a, page| unsafe { Ok(((a.page_width)(page) as f64, (a.page_height)(page) as f64)) })
    }

    /// `page.render(scale=scale).to_pil()` as an RGB image.
    pub fn render_rgb(&self, i: usize, scale: f64) -> Result<image::RgbImage, String> {
        self.with_page(i, |a, page| unsafe {
            let w = ((a.page_width)(page) as f64 * scale).ceil() as i64;
            let h = ((a.page_height)(page) as f64 * scale).ceil() as i64;
            if w < 1 || h < 1 {
                return Err("Crop exceeds page dimensions".into());
            }
            let stride = (w * 3) as usize;
            let mut buf = vec![0u8; stride * h as usize];
            let bm = (a.bitmap_create_ex)(w as c_int, h as c_int, FPDF_BITMAP_BGR, buf.as_mut_ptr() as *mut c_void, stride as c_int);
            if bm.is_null() {
                return Err("Failed to create bitmap.".into());
            }
            if (a.bitmap_fill_rect)(bm, 0, 0, w as c_int, h as c_int, 0xFFFF_FFFF) == 0 {
                (a.bitmap_destroy)(bm);
                return Err("Failed to fill bitmap rectangle.".into());
            }
            (a.render_page_bitmap)(bm, page, 0, 0, w as c_int, h as c_int, 0, FPDF_ANNOT);
            (a.bitmap_destroy)(bm);
            for px in buf.chunks_exact_mut(3) {
                px.swap(0, 2); // BGR -> RGB
            }
            image::RgbImage::from_raw(w as u32, h as u32, buf).ok_or_else(|| "bitmap size".to_string())
        })
    }
}
