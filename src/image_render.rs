//! Inline terminal image renderer for Markdown (`![alt](src)`).
//!
//! Supports two pixel backends plus a plain-text fallback:
//! - **Kitty Graphics Protocol Unicode placeholders (`U=1`, `U+10EEEE`)**:
//!   native full-resolution pixel rendering in Kitty and Ghostty. Because the
//!   visible image lives in ordinary text cells, scrolling, gutter alignment,
//!   History/Share/Editor/Projects tabs, split panes, and partial clipping all
//!   work without orphaned pixel overlays. Image payloads (`a=t` + `a=p,U=1`)
//!   are queued once per `(image, cols, rows)` and flushed to stdout right
//!   before drawing (`flush_pending`), keeping APC sequences out of line
//!   wrapping and width measurement.
//! - **24-bit Unicode half-blocks (`▀`)**: universal fallback for terminals
//!   without Kitty Unicode placeholders (Ptyxis, GNOME Terminal, WezTerm,
//!   Alacritty, tmux, SSH from non-Kitty terminals).
//! - **Text badge**: used for remote `http(s)://` URLs (never auto-fetched
//!   during rendering), missing/unreadable files, or `S0MA_IMAGES=off`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::imageops::FilterType;
use image::{ImageFormat, ImageReader, Limits, RgbaImage};
use unicode_width::UnicodeWidthChar;

const RESET: &str = "\x1b[0m";
const DECO: &str = "90";
const LINK: &str = "4;94";

/// Maximum encoded file / data-URI size we will read for inline rendering.
const MAX_IMAGE_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum decoded dimension accepted by the decoder.
const MAX_DECODED_DIM: u32 = 8192;
/// Maximum decoded memory allocation accepted by the decoder.
const MAX_DECODED_ALLOC: u64 = 128 * 1024 * 1024;
/// Maximum pixels sent to Kitty (downscaled if larger so uploads stay fast).
const MAX_KITTY_PX_W: u32 = 1280;
const MAX_KITTY_PX_H: u32 = 960;
/// Original PNG files below this size and pixel limit are sent verbatim.
const RAW_PNG_PASSTHROUGH_BYTES: usize = 512 * 1024;
/// Maximum inline cell dimensions so a single image never swallows the screen.
const MAX_INLINE_COLS: u32 = 64;
const MAX_INLINE_ROWS: u32 = 22;
/// Maximum cached decoded images and Kitty placements kept in memory.
const MAX_CACHED_IMAGES: usize = 32;
const MAX_PLACEMENTS: usize = 64;
/// Kitty Graphics Protocol base64 chunk size (must be a multiple of 4, <= 4096).
const KITTY_CHUNK_BYTES: usize = 4096;
/// Dark neutral background used to composite semi-transparent pixels in half-block mode.
const HALFBLOCK_BG: [u8; 3] = [18, 18, 22];

/// Kitty Unicode placeholder character (Plane 16 Private Use Area).
pub const PLACEHOLDER: char = '\u{10EEEE}';

/// First 79 combining diacritics from Kitty's `gen/rowcolumn-diacritics.txt`,
/// indexed 0..78 for encoding row/column coordinates on `U+10EEEE` cells.
const DIACRITICS: [char; 79] = [
    '\u{0305}', '\u{030D}', '\u{030E}', '\u{0310}', '\u{0312}', '\u{033D}', '\u{033E}', '\u{033F}',
    '\u{0346}', '\u{034A}', '\u{034B}', '\u{034C}', '\u{0350}', '\u{0351}', '\u{0352}', '\u{0357}',
    '\u{035B}', '\u{0363}', '\u{0364}', '\u{0365}', '\u{0366}', '\u{0367}', '\u{0368}', '\u{0369}',
    '\u{036A}', '\u{036B}', '\u{036C}', '\u{036D}', '\u{036E}', '\u{036F}', '\u{0483}', '\u{0484}',
    '\u{0485}', '\u{0486}', '\u{0487}', '\u{0592}', '\u{0593}', '\u{0594}', '\u{0595}', '\u{0597}',
    '\u{0598}', '\u{0599}', '\u{059C}', '\u{059D}', '\u{059E}', '\u{059F}', '\u{05A0}', '\u{05A1}',
    '\u{05A8}', '\u{05A9}', '\u{05AB}', '\u{05AC}', '\u{05AF}', '\u{05C4}', '\u{0610}', '\u{0611}',
    '\u{0612}', '\u{0613}', '\u{0614}', '\u{0615}', '\u{0616}', '\u{0617}', '\u{0657}', '\u{0658}',
    '\u{0659}', '\u{065A}', '\u{065B}', '\u{065D}', '\u{065E}', '\u{06D6}', '\u{06D7}', '\u{06D8}',
    '\u{06D9}', '\u{06DA}', '\u{06DB}', '\u{06DC}', '\u{06DF}', '\u{06E0}', '\u{06E1}',
];

/// How inline markdown images are rendered in this terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    /// Native pixels via Kitty Graphics Protocol Unicode placeholders (`U=1`).
    Kitty,
    /// Universal 24-bit truecolor Unicode half-blocks (`▀`).
    HalfBlocks,
    /// Styled text badge only (no pixels).
    Text,
}

/// Detect the active rendering mode from the terminal environment (and
/// optional `S0MA_IMAGES=kitty|blocks|off` override).
pub fn detect_mode() -> RenderMode {
    if cfg!(test) {
        return match std::env::var("S0MA_IMAGES").ok().as_deref().map(str::trim) {
            Some(v) if !v.is_empty() => detect_mode_from(|key| std::env::var(key).ok()),
            _ => RenderMode::HalfBlocks,
        };
    }
    detect_mode_from(|key| std::env::var(key).ok())
}

fn detect_mode_from(get: impl Fn(&str) -> Option<String>) -> RenderMode {
    if let Some(raw) = get("S0MA_IMAGES") {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" | "text" | "false" => return RenderMode::Text,
            "kitty" | "graphics" | "kgp" => return RenderMode::Kitty,
            "blocks" | "halfblocks" | "halfblock" | "unicode" | "ansi" => {
                return RenderMode::HalfBlocks;
            }
            _ => {}
        }
    }
    // Raw Kitty APC sequences are swallowed by tmux unless passthrough is enabled;
    // half-blocks always render cleanly inside tmux.
    if get("TMUX").is_some_and(|v| !v.trim().is_empty()) {
        return RenderMode::HalfBlocks;
    }
    if get("KITTY_WINDOW_ID").is_some_and(|v| !v.trim().is_empty()) {
        return RenderMode::Kitty;
    }
    if get("TERM").is_some_and(|v| v.to_ascii_lowercase().contains("kitty")) {
        return RenderMode::Kitty;
    }
    if get("TERM_PROGRAM").is_some_and(|v| v.eq_ignore_ascii_case("ghostty"))
        || get("GHOSTTY_RESOURCES_DIR").is_some_and(|v| !v.trim().is_empty())
    {
        return RenderMode::Kitty;
    }
    RenderMode::HalfBlocks
}

/// Flush any queued Kitty graphics APC commands (image uploads, virtual
/// placements, and cache evictions) into `writer` before drawing placeholder
/// text rows. Fast no-op when nothing is queued.
pub fn flush_pending(writer: &mut impl Write) -> io::Result<()> {
    let bytes = take_pending_apc();
    if !bytes.is_empty() {
        writer.write_all(&bytes)?;
    }
    Ok(())
}

/// Drain the queued Kitty APC bytes (used by `flush_pending` and tests).
pub fn take_pending_apc() -> Vec<u8> {
    let mut state = cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    std::mem::take(&mut state.pending_apc)
}

/// Render a markdown image `![alt](src)` as a self-contained block of styled
/// terminal lines fitted to `max_columns` (or a compact single-line badge when
/// the image cannot be loaded, is remote, or `S0MA_IMAGES=off`).
///
/// The returned string never ends with a trailing newline; callers add block
/// spacing around it.
pub fn render_block(
    alt: &str,
    src: &str,
    max_columns: Option<usize>,
    base_dir: Option<&Path>,
) -> String {
    render_block_with_mode(alt, src, max_columns, base_dir, detect_mode())
}

/// Same as [`render_block`], with an explicit [`RenderMode`] (for tests).
pub fn render_block_with_mode(
    alt: &str,
    src: &str,
    max_columns: Option<usize>,
    base_dir: Option<&Path>,
    mode: RenderMode,
) -> String {
    let src_trimmed = src.trim();
    if mode == RenderMode::Text || src_trimmed.is_empty() {
        return fallback_badge(alt, src_trimmed);
    }

    let Some(loaded) = load_cached(src_trimmed, base_dir) else {
        return fallback_badge(alt, src_trimmed);
    };

    // Leave the final column unused (same margin as tables) so lines never trigger
    // terminal auto-wrap or WordWrap splits.
    let avail_cols = max_columns
        .map(|cols| cols.saturating_sub(1))
        .unwrap_or(MAX_INLINE_COLS as usize)
        .clamp(1, MAX_INLINE_COLS as usize) as u32;
    let avail_rows = MAX_INLINE_ROWS.min(DIACRITICS.len() as u32);
    let (cell_w, cell_h) = cell_pixel_size();
    let (cols, rows) = fit_grid(
        loaded.px_width,
        loaded.px_height,
        avail_cols,
        avail_rows,
        cell_w,
        cell_h,
        mode,
    );

    let header = image_header(alt, src_trimmed, loaded.px_width, loaded.px_height, avail_cols as usize);
    let body = match mode {
        RenderMode::Kitty => render_kitty_grid(&loaded, cols, rows),
        RenderMode::HalfBlocks => render_half_blocks(&loaded.rgba, cols, rows),
        RenderMode::Text => return fallback_badge(alt, src_trimmed),
    };

    format!("{header}\n{body}")
}

/// Compact single-line representation for table cells, missing files, remote
/// URLs, or `S0MA_IMAGES=off`.
pub fn fallback_badge(alt: &str, src: &str) -> String {
    let alt = alt.trim();
    let src = src.trim();
    if src.starts_with("data:") {
        return if !alt.is_empty() {
            format!("\x1b[0;{DECO}m[image: \x1b[0;{LINK}m{alt}\x1b[0;{DECO}m]{RESET}")
        } else {
            format!("\x1b[0;{DECO}m[image]{RESET}")
        };
    }
    if !alt.is_empty() && alt != src {
        format!("\x1b[0;{DECO}m[image: \x1b[0;{LINK}m{alt}\x1b[0;{DECO}m] ({src}){RESET}")
    } else if !src.is_empty() {
        format!("\x1b[0;{DECO}m[image: \x1b[0;{LINK}m{src}\x1b[0;{DECO}m]{RESET}")
    } else {
        format!("\x1b[0;{DECO}m[image]{RESET}")
    }
}

fn image_header(alt: &str, src: &str, px_w: u32, px_h: u32, max_cols: usize) -> String {
    let label = if !alt.trim().is_empty() {
        alt.trim().to_string()
    } else if src.starts_with("data:") {
        "embedded".to_string()
    } else {
        Path::new(src)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| src.to_string())
    };
    let dims = format!(" · {px_w}×{px_h}");
    let prefix = "[image] ";
    let budget = max_cols.saturating_sub(prefix.len() + dims.chars().count()).max(4);
    let clipped = clip_chars(&label, budget);
    format!("\x1b[0;{DECO}m{prefix}{clipped}{dims}{RESET}")
}

fn clip_chars(text: &str, max_width: usize) -> String {
    let mut out = String::new();
    let mut width = 0;
    let mut truncated = false;
    for c in text.chars() {
        let w = c.width().unwrap_or(0);
        if width + w > max_width {
            truncated = true;
            break;
        }
        out.push(c);
        width += w;
    }
    if truncated {
        while !out.is_empty() && width + 1 > max_width {
            if let Some(last) = out.pop() {
                width = width.saturating_sub(last.width().unwrap_or(0));
            }
        }
        out.push('…');
    }
    out
}

// ----------------------------------------------------------------------
// Aspect ratio & cell geometry
// ----------------------------------------------------------------------

fn cell_pixel_size() -> (f64, f64) {
    #[cfg(all(unix, not(test)))]
    {
        let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
        if rc == 0 && ws.ws_col > 0 && ws.ws_row > 0 && ws.ws_xpixel > 0 && ws.ws_ypixel > 0 {
            let cw = f64::from(ws.ws_xpixel) / f64::from(ws.ws_col);
            let ch = f64::from(ws.ws_ypixel) / f64::from(ws.ws_row);
            if (4.0..=64.0).contains(&cw) && (6.0..=128.0).contains(&ch) {
                return (cw, ch);
            }
        }
    }
    (8.0, 16.0)
}

fn fit_grid(
    px_w: u32,
    px_h: u32,
    avail_cols: u32,
    avail_rows: u32,
    cell_w: f64,
    cell_h: f64,
    mode: RenderMode,
) -> (u32, u32) {
    let pw = px_w.max(1) as f64;
    let ph = px_h.max(1) as f64;
    let max_natural_cols = match mode {
        // Never upscale tiny icons beyond their native pixel size in Kitty.
        RenderMode::Kitty => (pw / cell_w).ceil().max(1.0),
        // In half-block mode each cell is 1 pixel wide, so allow up to 1:1 cells.
        RenderMode::HalfBlocks => pw,
        RenderMode::Text => 1.0,
    };
    let mut cols = max_natural_cols.min(avail_cols as f64);
    let mut rows = cols * (ph / pw) * (cell_w / cell_h);
    if rows > avail_rows as f64 {
        rows = avail_rows as f64;
        cols = rows * (pw / ph) * (cell_h / cell_w);
    }
    (
        (cols.round() as u32).clamp(1, avail_cols.max(1)),
        (rows.round() as u32).clamp(1, avail_rows.max(1)),
    )
}

// ----------------------------------------------------------------------
// Kitty Unicode placeholder encoding
// ----------------------------------------------------------------------

fn render_kitty_grid(loaded: &LoadedImage, cols: u32, rows: u32) -> String {
    let id = ensure_kitty_placement(loaded, cols, rows);
    let r = (id >> 16) & 0xFF;
    let g = (id >> 8) & 0xFF;
    let b = id & 0xFF;
    let fg = format!("\x1b[38;2;{r};{g};{b}m");
    let col0 = DIACRITICS[0];

    let mut out = String::with_capacity((rows as usize) * (cols as usize * 4 + 32));
    for row in 0..rows {
        if row > 0 {
            out.push('\n');
        }
        out.push_str(&fg);
        let row_diac = DIACRITICS[(row as usize).min(DIACRITICS.len() - 1)];
        out.push(PLACEHOLDER);
        out.push(row_diac);
        out.push(col0);
        for _ in 1..cols {
            out.push(PLACEHOLDER);
        }
        out.push_str(RESET);
    }
    out
}

fn ensure_kitty_placement(loaded: &LoadedImage, cols: u32, rows: u32) -> u32 {
    let placement_key = (loaded.key.clone(), cols, rows);
    {
        let state = cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(&id) = state.placements.get(&placement_key) {
            return id;
        }
    }

    // Prepare PNG bytes outside the cache lock so resizing/encoding never stalls draws.
    let png_bytes = match &loaded.raw_png {
        Some(raw) => Arc::clone(raw),
        None => Arc::new(encode_kitty_png(&loaded.rgba)),
    };
    let b64 = STANDARD.encode(png_bytes.as_slice());

    let mut state = cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(&id) = state.placements.get(&placement_key) {
        return id;
    }

    // Evict oldest placement when full and tell Kitty to drop its texture.
    while state.placement_order.len() >= MAX_PLACEMENTS {
        if let Some(oldest) = state.placement_order.pop_front()
            && let Some(old_id) = state.placements.remove(&oldest)
        {
            state.queued_ids.remove(&old_id);
            let _ = write!(state.pending_apc, "\x1b_Ga=d,d=i,i={old_id},q=2\x1b\\");
        }
    }

    let id = next_image_id();
    state.placements.insert(placement_key.clone(), id);
    state.placement_order.push_back(placement_key);
    if state.queued_ids.insert(id) {
        append_kitty_upload(&mut state.pending_apc, id, &b64, cols, rows);
    }
    id
}

fn next_image_id() -> u32 {
    static NEXT_ID: AtomicU32 = AtomicU32::new(1);
    loop {
        let current = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        // Kitty 24-bit foreground RGB encodes 1..=0x00FF_FFFF (0 is invalid).
        let id = (current % 0x00FF_FFFE) + 1;
        if id != 0 {
            return id;
        }
    }
}

fn encode_kitty_png(rgba: &RgbaImage) -> Vec<u8> {
    let (w, h) = rgba.dimensions();
    let scaled = if w > MAX_KITTY_PX_W || h > MAX_KITTY_PX_H {
        let scale = (MAX_KITTY_PX_W as f64 / w as f64).min(MAX_KITTY_PX_H as f64 / h as f64);
        let nw = ((w as f64 * scale).round() as u32).max(1);
        let nh = ((h as f64 * scale).round() as u32).max(1);
        image::imageops::resize(rgba, nw, nh, FilterType::Triangle)
    } else {
        rgba.clone()
    };
    let mut buf = Cursor::new(Vec::new());
    if scaled.write_to(&mut buf, ImageFormat::Png).is_ok() {
        buf.into_inner()
    } else {
        Vec::new()
    }
}

fn append_kitty_upload(out: &mut Vec<u8>, id: u32, b64: &str, cols: u32, rows: u32) {
    if b64.is_empty() {
        return;
    }
    let bytes = b64.as_bytes();
    if bytes.len() <= KITTY_CHUNK_BYTES {
        let _ = write!(out, "\x1b_Ga=t,f=100,i={id},q=2;{b64}\x1b\\");
    } else {
        let mut offset = 0;
        let mut first = true;
        while offset < bytes.len() {
            let end = (offset + KITTY_CHUNK_BYTES).min(bytes.len());
            let more = u8::from(end < bytes.len());
            let chunk = &b64[offset..end];
            if first {
                let _ = write!(out, "\x1b_Ga=t,f=100,i={id},q=2,m={more};{chunk}\x1b\\");
                first = false;
            } else {
                let _ = write!(out, "\x1b_Gm={more},q=2;{chunk}\x1b\\");
            }
            offset = end;
        }
    }
    // Create the virtual placement (`U=1`) sized to `cols × rows` cells.
    let _ = write!(out, "\x1b_Ga=p,U=1,i={id},c={cols},r={rows},q=2\x1b\\");
}

// ----------------------------------------------------------------------
// 24-bit Unicode half-block fallback
// ----------------------------------------------------------------------

fn render_half_blocks(rgba: &RgbaImage, cols: u32, rows: u32) -> String {
    let target_w = cols.max(1);
    let target_h = (rows.max(1) * 2).max(2);
    let resized = image::imageops::resize(rgba, target_w, target_h, FilterType::Triangle);

    let mut out = String::with_capacity((rows as usize) * (cols as usize * 24 + 8));
    for row in 0..rows {
        if row > 0 {
            out.push('\n');
        }
        let mut prev_top: Option<[u8; 3]> = None;
        let mut prev_bot: Option<[u8; 3]> = None;
        let y_top = row * 2;
        let y_bot = y_top + 1;
        for x in 0..target_w {
            let top = composite_bg(resized.get_pixel(x, y_top).0);
            let bot = composite_bg(resized.get_pixel(x, y_bot).0);
            if prev_top != Some(top) || prev_bot != Some(bot) {
                use std::fmt::Write as _;
                let _ = write!(
                    out,
                    "\x1b[38;2;{};{};{};48;2;{};{};{}m",
                    top[0], top[1], top[2], bot[0], bot[1], bot[2]
                );
                prev_top = Some(top);
                prev_bot = Some(bot);
            }
            out.push('▀');
        }
        out.push_str(RESET);
    }
    out
}

fn composite_bg(px: [u8; 4]) -> [u8; 3] {
    let a = u16::from(px[3]);
    if a == 255 {
        return [px[0], px[1], px[2]];
    }
    let inv = 255 - a;
    [
        ((u16::from(px[0]) * a + u16::from(HALFBLOCK_BG[0]) * inv) / 255) as u8,
        ((u16::from(px[1]) * a + u16::from(HALFBLOCK_BG[1]) * inv) / 255) as u8,
        ((u16::from(px[2]) * a + u16::from(HALFBLOCK_BG[2]) * inv) / 255) as u8,
    ]
}

// ----------------------------------------------------------------------
// Image source resolution, decoding, and caching
// ----------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ImageKey {
    File {
        path: PathBuf,
        len: u64,
        modified: Option<SystemTime>,
    },
    DataUri(u64),
}

struct LoadedImage {
    key: ImageKey,
    px_width: u32,
    px_height: u32,
    rgba: RgbaImage,
    /// Original PNG bytes when already small enough to transmit verbatim to Kitty.
    raw_png: Option<Arc<Vec<u8>>>,
}

#[derive(Default)]
struct ImageCache {
    images: HashMap<ImageKey, Arc<LoadedImage>>,
    image_order: VecDeque<ImageKey>,
    placements: HashMap<(ImageKey, u32, u32), u32>,
    placement_order: VecDeque<(ImageKey, u32, u32)>,
    queued_ids: HashSet<u32>,
    pending_apc: Vec<u8>,
}

fn cache() -> &'static Mutex<ImageCache> {
    static CACHE: OnceLock<Mutex<ImageCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ImageCache::default()))
}

fn load_cached(src: &str, base_dir: Option<&Path>) -> Option<Arc<LoadedImage>> {
    // Never auto-fetch remote http(s) URLs during synchronous terminal rendering.
    if src.starts_with("http://") || src.starts_with("https://") {
        return None;
    }

    if let Some(rest) = src.strip_prefix("data:") {
        return load_data_uri(rest);
    }

    let path = resolve_local_path(src, base_dir)?;
    let canonical = std::fs::canonicalize(&path).unwrap_or(path);
    let meta = std::fs::metadata(&canonical).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_IMAGE_FILE_BYTES {
        return None;
    }
    let key = ImageKey::File {
        path: canonical.clone(),
        len: meta.len(),
        modified: meta.modified().ok(),
    };

    if let Some(hit) = get_cached(&key) {
        return Some(hit);
    }

    let bytes = std::fs::read(&canonical).ok()?;
    let loaded = decode_image(key.clone(), &bytes)?;
    Some(insert_cached(key, loaded))
}

fn load_data_uri(rest: &str) -> Option<Arc<LoadedImage>> {
    let (meta, payload) = rest.split_once(',')?;
    if !meta.to_ascii_lowercase().starts_with("image/") || !meta.to_ascii_lowercase().contains(";base64") {
        return None;
    }
    if payload.len() as u64 > MAX_IMAGE_FILE_BYTES * 4 / 3 + 16 {
        return None;
    }
    let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = STANDARD.decode(cleaned.as_bytes()).ok()?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_IMAGE_FILE_BYTES {
        return None;
    }
    let key = ImageKey::DataUri(crate::util::fnv1a64(&bytes));
    if let Some(hit) = get_cached(&key) {
        return Some(hit);
    }
    let loaded = decode_image(key.clone(), &bytes)?;
    Some(insert_cached(key, loaded))
}

fn decode_image(key: ImageKey, bytes: &[u8]) -> Option<LoadedImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format().ok()?;
    let format = reader.format();
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODED_DIM);
    limits.max_image_height = Some(MAX_DECODED_DIM);
    limits.max_alloc = Some(MAX_DECODED_ALLOC);
    reader.limits(limits);

    let dynamic = reader.decode().ok()?;
    let px_width = dynamic.width();
    let px_height = dynamic.height();
    if px_width == 0 || px_height == 0 {
        return None;
    }

    let raw_png = if format == Some(ImageFormat::Png)
        && bytes.len() <= RAW_PNG_PASSTHROUGH_BYTES
        && px_width <= MAX_KITTY_PX_W
        && px_height <= MAX_KITTY_PX_H
    {
        Some(Arc::new(bytes.to_vec()))
    } else {
        None
    };

    // Keep cached RGBA bounded in memory while keeping crisp detail for both
    // Kitty re-encoding and half-block downsampling.
    let rgba = if px_width > MAX_KITTY_PX_W || px_height > MAX_KITTY_PX_H {
        let scale = (MAX_KITTY_PX_W as f64 / px_width as f64)
            .min(MAX_KITTY_PX_H as f64 / px_height as f64);
        let nw = ((px_width as f64 * scale).round() as u32).max(1);
        let nh = ((px_height as f64 * scale).round() as u32).max(1);
        dynamic.resize_exact(nw, nh, FilterType::Triangle).to_rgba8()
    } else {
        dynamic.to_rgba8()
    };

    Some(LoadedImage { key, px_width, px_height, rgba, raw_png })
}

fn get_cached(key: &ImageKey) -> Option<Arc<LoadedImage>> {
    let state = cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    state.images.get(key).cloned()
}

fn insert_cached(key: ImageKey, loaded: LoadedImage) -> Arc<LoadedImage> {
    let arc = Arc::new(loaded);
    let mut state = cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if !state.images.contains_key(&key) {
        while state.image_order.len() >= MAX_CACHED_IMAGES {
            if let Some(oldest) = state.image_order.pop_front() {
                state.images.remove(&oldest);
            }
        }
        state.image_order.push_back(key.clone());
    }
    state.images.insert(key, Arc::clone(&arc));
    arc
}

fn resolve_local_path(src: &str, base_dir: Option<&Path>) -> Option<PathBuf> {
    let decoded = if let Some(rest) = src.strip_prefix("file://") {
        let rest = rest.strip_prefix("localhost").unwrap_or(rest);
        percent_decode(rest)
    } else {
        src.to_string()
    };

    let expanded = if let Some(rest) = decoded.strip_prefix("~/") {
        match std::env::var_os("HOME") {
            Some(home) => PathBuf::from(home).join(rest),
            None => PathBuf::from(&decoded),
        }
    } else {
        PathBuf::from(&decoded)
    };

    if expanded.is_absolute() {
        if expanded.is_file() {
            return Some(expanded);
        }
        // VM-side `/share/...` paths mirror to the host shared folder (`~/s0ma-share`).
        if let Some(rest) = decoded.strip_prefix("/share/") {
            let mirrored = crate::share::receive_dir().join(rest);
            if mirrored.is_file() {
                return Some(mirrored);
            }
        }
        return None;
    }

    if let Some(base) = base_dir {
        let candidate = base.join(&expanded);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let in_share = crate::share::receive_dir().join(&expanded);
    if in_share.is_file() {
        return Some(in_share);
    }
    if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join(&expanded);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_png_bytes(w: u32, h: u32) -> Vec<u8> {
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let r = if x < w / 2 { 220 } else { 40 };
                let g = if y < h / 2 { 180 } else { 60 };
                let b = 120;
                img.put_pixel(x, y, image::Rgba([r, g, b, 255]));
            }
        }
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn mode_detection_handles_kitty_ghostty_tmux_and_overrides() {
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        assert_eq!(detect_mode_from(env(&[("S0MA_IMAGES", "off")])), RenderMode::Text);
        assert_eq!(detect_mode_from(env(&[("S0MA_IMAGES", "kitty")])), RenderMode::Kitty);
        assert_eq!(detect_mode_from(env(&[("S0MA_IMAGES", "blocks")])), RenderMode::HalfBlocks);
        assert_eq!(detect_mode_from(env(&[("KITTY_WINDOW_ID", "1")])), RenderMode::Kitty);
        assert_eq!(detect_mode_from(env(&[("TERM", "xterm-kitty")])), RenderMode::Kitty);
        assert_eq!(detect_mode_from(env(&[("TERM_PROGRAM", "ghostty")])), RenderMode::Kitty);
        assert_eq!(detect_mode_from(env(&[("KITTY_WINDOW_ID", "1"), ("TMUX", "/tmp/tmux")])), RenderMode::HalfBlocks);
        assert_eq!(detect_mode_from(env(&[("TERM", "xterm-256color")])), RenderMode::HalfBlocks);
    }

    #[test]
    fn half_block_render_produces_colored_rows_within_width() {
        let png = sample_png_bytes(16, 12);
        let uri = format!("data:image/png;base64,{}", STANDARD.encode(&png));
        let rendered = render_block_with_mode("demo", &uri, Some(24), None, RenderMode::HalfBlocks);
        let lines: Vec<&str> = rendered.lines().collect();
        assert!(lines.len() >= 2, "{rendered:?}");
        assert!(lines[0].contains("[image] demo · 16×12"), "{:?}", lines[0]);
        for row in &lines[1..] {
            assert!(row.contains('▀'), "expected half-block glyph in {row:?}");
            assert!(row.ends_with(RESET), "row should reset style: {row:?}");
        }
    }

    #[test]
    fn kitty_render_emits_placeholders_and_queues_virtual_placement_apc() {
        let _ = take_pending_apc();
        let png = sample_png_bytes(64, 32);
        let uri = format!("data:image/png;base64,{}", STANDARD.encode(&png));
        let rendered = render_block_with_mode("chart", &uri, Some(40), None, RenderMode::Kitty);
        let lines: Vec<&str> = rendered.lines().collect();
        assert!(lines[0].contains("[image] chart · 64×32"), "{:?}", lines[0]);
        assert!(lines.len() >= 3, "expected header + placeholder rows: {rendered:?}");
        // Placeholder rows use U+10EEEE with row/col diacritics and contain NO APC bytes.
        assert!(!rendered.contains("\x1b_G"), "APC must go via pending queue, not row text");
        for (idx, row) in lines[1..].iter().enumerate() {
            assert!(row.contains(PLACEHOLDER), "row {idx} missing U+10EEEE: {row:?}");
            assert!(row.contains(DIACRITICS[idx]), "row {idx} missing row diacritic: {row:?}");
            assert!(row.ends_with(RESET), "row {idx} missing reset: {row:?}");
        }
        let apc = String::from_utf8(take_pending_apc()).unwrap();
        assert!(apc.contains("\x1b_Ga=t,f=100,i="), "missing transmit APC: {apc:?}");
        assert!(apc.contains("a=p,U=1,i="), "missing virtual placement APC: {apc:?}");
        assert!(apc.contains(",q=2"), "missing quiet flag q=2: {apc:?}");

        // Second render at the same dimensions reuses the cached placement (no duplicate upload).
        let again = render_block_with_mode("chart", &uri, Some(40), None, RenderMode::Kitty);
        assert_eq!(rendered, again);
        assert!(take_pending_apc().is_empty(), "should not re-upload cached placement");
    }

    #[test]
    fn remote_urls_and_missing_files_fall_back_to_badge() {
        let remote = render_block_with_mode("logo", "https://example.com/logo.png", Some(80), None, RenderMode::Kitty);
        assert!(remote.contains("[image:") && remote.contains("logo") && remote.contains("https://example.com/logo.png"));
        let missing = render_block_with_mode("nope", "/nonexistent/path/img.png", Some(80), None, RenderMode::HalfBlocks);
        assert!(missing.contains("[image:") && missing.contains("nope"));
    }

    #[test]
    fn aspect_ratio_preserves_image_proportions() {
        // 1600x900 (16:9) on 8x16 cells in 64x22 box -> 64x18 cells (512x288 px = 16:9).
        assert_eq!(fit_grid(1600, 900, 64, 22, 8.0, 16.0, RenderMode::Kitty), (64, 18));
        // 600x1200 (1:2 portrait) on 8x16 cells -> capped at 22 rows -> 22 cols (176x352 = 1:2).
        assert_eq!(fit_grid(600, 1200, 64, 22, 8.0, 16.0, RenderMode::Kitty), (22, 22));
        // Tiny 32x32 icon stays native 4x2 cells in Kitty instead of blowing up to 64 cols.
        assert_eq!(fit_grid(32, 32, 64, 22, 8.0, 16.0, RenderMode::Kitty), (4, 2));
    }

    #[test]
    fn placeholder_cell_has_single_column_width() {
        assert_eq!(PLACEHOLDER.width(), Some(1));
        for d in DIACRITICS {
            assert_eq!(d.width(), Some(0), "diacritic U+{:04X} must be zero-width", d as u32);
        }
    }
}
