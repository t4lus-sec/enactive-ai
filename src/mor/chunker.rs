//! Format extraction and profile-aware chunking (`prose`, `code`, `reference`)
//! for MoR (Mixture of RAG).

use super::manifest::{ChunkConfig, ChunkProfile};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Command;

/// Hard per-file size limit (16 MiB).
pub const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Minimum body bytes retained after subtracting contextual header from embedding window.
const MIN_BODY_BYTES: usize = 300;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkDraft {
    pub ordinal: usize,
    pub heading_path: String,
    pub symbol: String,
    pub start_line: usize,
    pub end_line: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub text: String,
    pub text_sha256: String,
    /// Full contextual string passed to the embedder (`[domain] header\n\nbody`).
    pub embed_text: String,
}

#[derive(Debug, Clone)]
pub struct ExtractedDoc {
    pub title: String,
    pub format: String,
    pub text: String,
}

/// Directories skipped unconditionally during code/corpus tree walks.
pub fn is_ignored_dir(name: &str, in_project_tree: bool) -> bool {
    if in_project_tree && matches!(name, ".trash" | ".s0ma" | ".folder") {
        return true;
    }
    if !in_project_tree && matches!(name, "_sleep" | "_system") {
        return false;
    }
    name.starts_with('.')
        || matches!(
            name,
            "node_modules" | "__pycache__" | "target" | "dist" | "build" | "vendor" | ".git" | ".venv" | "venv"
        )
}

/// Files skipped in `code` profile or binary artifacts.
pub fn is_ignored_file(name: &str, profile: ChunkProfile) -> bool {
    if name.starts_with('.') {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "cargo.lock" | "package-lock.json" | "yarn.lock" | "pnpm-lock.yaml" | "poetry.lock"
    ) && profile == ChunkProfile::Code
    {
        return true;
    }
    let ext = Path::new(&lower)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    matches!(
        ext,
        "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "bmp"
            | "ico"
            | "svg"
            | "mp3"
            | "mp4"
            | "wav"
            | "ogg"
            | "webm"
            | "zip"
            | "tar"
            | "gz"
            | "zst"
            | "xz"
            | "7z"
            | "rar"
            | "exe"
            | "dll"
            | "so"
            | "dylib"
            | "o"
            | "a"
            | "wasm"
            | "sqlite"
            | "sqlite3"
            | "db"
            | "pyc"
            | "class"
            | "ttf"
            | "otf"
            | "woff"
            | "woff2"
    )
}

/// Extract readable UTF-8 text from a file on disk. Returns `Ok(None)` when
/// skipped cleanly (binary or unsupported) and `Err` on hard I/O errors.
pub fn extract_file(path: &Path, rel_path: &str, bytes: &[u8]) -> Result<Option<ExtractedDoc>, String> {
    if bytes.is_empty() {
        return Ok(None);
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let default_title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(rel_path)
        .to_string();

    if ext == "pdf" {
        return extract_pdf(path, default_title);
    }

    // Reject binary files (NUL byte in first 8 KiB).
    let probe_len = bytes.len().min(8192);
    if bytes[..probe_len].contains(&0) {
        return Ok(None);
    }

    let raw = String::from_utf8_lossy(bytes).replace("\r\n", "\n").replace('\r', "\n");
    if raw.trim().is_empty() {
        return Ok(None);
    }

    match ext.as_str() {
        "md" | "mdx" | "markdown" => {
            let title = first_markdown_heading(&raw).unwrap_or(default_title);
            Ok(Some(ExtractedDoc { title, format: "markdown".into(), text: raw }))
        }
        "html" | "htm" => {
            let text = strip_html(&raw);
            if text.trim().is_empty() {
                return Ok(None);
            }
            Ok(Some(ExtractedDoc { title: default_title, format: "html".into(), text }))
        }
        "board" | "audit" => {
            let text = extract_project_log(&raw, &ext);
            if text.trim().is_empty() {
                return Ok(None);
            }
            Ok(Some(ExtractedDoc { title: default_title, format: ext, text }))
        }
        "json" | "jsonl" | "yaml" | "yml" | "toml" => Ok(Some(ExtractedDoc {
            title: default_title,
            format: ext,
            text: raw,
        })),
        "rs" | "py" | "ts" | "tsx" | "js" | "jsx" | "sol" | "go" | "c" | "cc" | "cpp" | "h"
        | "hpp" | "java" | "kt" | "rb" | "sh" | "bash" | "zsh" | "sql" | "zig" | "swift"
        | "cs" | "php" | "lua" | "tla" => Ok(Some(ExtractedDoc {
            title: rel_path.to_string(),
            format: format!("code:{ext}"),
            text: raw,
        })),
        _ => Ok(Some(ExtractedDoc {
            title: default_title,
            format: "text".into(),
            text: raw,
        })),
    }
}

fn extract_pdf(path: &Path, title: String) -> Result<Option<ExtractedDoc>, String> {
    let output = match Command::new("pdftotext").arg("-nopgbrk").arg(path).arg("-").output() {
        Ok(out) => out,
        Err(_) => return Ok(None), // pdftotext not installed; skip cleanly
    };
    if !output.status.success() {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    if text.trim().is_empty() {
        return Ok(None);
    }
    Ok(Some(ExtractedDoc { title, format: "pdf".into(), text }))
}

fn first_markdown_heading(text: &str) -> Option<String> {
    for line in text.lines().take(30) {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("# ") {
            let t = rest.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn strip_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut in_tag = false;
    let mut skip_tag: Option<&'static str> = None;
    let lower = html.to_ascii_lowercase();
    let bytes = html.as_bytes();
    let lbytes = lower.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if let Some(end_tag) = skip_tag {
            if lbytes[i..].starts_with(end_tag.as_bytes()) {
                i += end_tag.len();
                skip_tag = None;
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'<' {
            if lbytes[i..].starts_with(b"<script") {
                skip_tag = Some("</script>");
                i += 7;
                continue;
            }
            if lbytes[i..].starts_with(b"<style") {
                skip_tag = Some("</style>");
                i += 6;
                continue;
            }
            if lbytes[i..].starts_with(b"<p")
                || lbytes[i..].starts_with(b"<br")
                || lbytes[i..].starts_with(b"<div")
                || lbytes[i..].starts_with(b"<li")
                || lbytes[i..].starts_with(b"<h1")
                || lbytes[i..].starts_with(b"<h2")
                || lbytes[i..].starts_with(b"<h3")
            {
                out.push('\n');
            }
            in_tag = true;
            i += 1;
            continue;
        }
        if bytes[i] == b'>' {
            in_tag = false;
            i += 1;
            continue;
        }
        if !in_tag {
            let ch = html[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        } else {
            i += 1;
        }
    }
    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
}

/// Render a `.board` or `.audit` JSONL log into readable text for project RAG indexing.
fn extract_project_log(raw: &str, kind: &str) -> String {
    let mut out = String::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        let Some(obj) = val.as_object() else { continue };
        let op = obj.get("op").or_else(|| obj.get("type")).and_then(|v| v.as_str()).unwrap_or(kind);
        let mut parts = Vec::new();
        for key in ["name", "title", "question", "text", "summary", "body", "note", "claim", "verdict", "status", "reason"] {
            if let Some(s) = obj.get(key).and_then(|v| v.as_str()) {
                let s = s.trim();
                if !s.is_empty() {
                    parts.push(format!("{key}: {s}"));
                }
            }
        }
        if !parts.is_empty() {
            out.push_str(&format!("[{op}] {}\n", parts.join(" | ")));
        }
    }
    out
}

/// Chunk an extracted document according to the domain's profile and config.
pub fn chunk_document(
    domain: &str,
    rel_path: &str,
    doc: &ExtractedDoc,
    profile: ChunkProfile,
    config: &ChunkConfig,
) -> Vec<ChunkDraft> {
    let chunk_bytes = config.chunk_bytes.max(MIN_BODY_BYTES);
    let overlap_bytes = config.overlap_bytes.min(chunk_bytes / 2);
    let max_header = config.max_header_bytes.clamp(40, 300);

    let effective_profile = if doc.format.starts_with("code:") {
        ChunkProfile::Code
    } else {
        profile
    };

    match effective_profile {
        ChunkProfile::Code => chunk_code(domain, rel_path, &doc.text, chunk_bytes, overlap_bytes, max_header),
        ChunkProfile::Prose | ChunkProfile::Reference => {
            chunk_prose(domain, &doc.title, &doc.text, chunk_bytes, overlap_bytes, max_header)
        }
    }
}

struct LineSpan<'a> {
    line_no: usize,
    start_byte: usize,
    end_byte: usize,
    text: &'a str,
}

fn index_lines(text: &str) -> Vec<LineSpan<'_>> {
    let mut lines = Vec::new();
    let mut offset = 0usize;
    for (idx, piece) in text.split_inclusive('\n').enumerate() {
        let len = piece.len();
        lines.push(LineSpan {
            line_no: idx + 1,
            start_byte: offset,
            end_byte: offset + len,
            text: piece,
        });
        offset += len;
    }
    if lines.is_empty() && !text.is_empty() {
        lines.push(LineSpan {
            line_no: 1,
            start_byte: 0,
            end_byte: text.len(),
            text,
        });
    }
    lines
}

fn chunk_prose(
    domain: &str,
    title: &str,
    text: &str,
    chunk_bytes: usize,
    overlap_bytes: usize,
    max_header: usize,
) -> Vec<ChunkDraft> {
    let lines = index_lines(text);
    if lines.is_empty() {
        return Vec::new();
    }

    // Track Markdown heading hierarchy (# .. ####) so every chunk inherits its section breadcrumb.
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut sections: Vec<(String, usize, usize)> = Vec::new(); // (heading_path, start_line_idx, end_line_idx)
    let mut sec_start = 0usize;
    let mut current_heading = String::new();
    let mut in_fence = false;

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.text.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && let Some((level, heading)) = parse_md_heading(trimmed) {
            if idx > sec_start {
                sections.push((current_heading.clone(), sec_start, idx));
            }
            while stack.last().is_some_and(|(l, _)| *l >= level) {
                stack.pop();
            }
            stack.push((level, heading));
            current_heading = stack.iter().map(|(_, h)| h.as_str()).collect::<Vec<_>>().join(" > ");
            sec_start = idx;
        }
    }
    if sec_start < lines.len() {
        sections.push((current_heading, sec_start, lines.len()));
    }

    let mut out = Vec::new();
    for (heading, start_i, end_i) in sections {
        split_line_range(
            &lines[start_i..end_i],
            chunk_bytes,
            overlap_bytes,
            |piece_lines| {
                let body: String = piece_lines.iter().map(|l| l.text).collect();
                if body.trim().is_empty() {
                    return;
                }
                let start_line = piece_lines.first().unwrap().line_no;
                let end_line = piece_lines.last().unwrap().line_no;
                let start_byte = piece_lines.first().unwrap().start_byte;
                let end_byte = piece_lines.last().unwrap().end_byte;
                let header = format_header(
                    domain,
                    title,
                    if heading.is_empty() { None } else { Some(heading.as_str()) },
                    max_header,
                );
                let embed_text = format!("{header}\n\n{}", body.trim());
                let ordinal = out.len();
                out.push(ChunkDraft {
                    ordinal,
                    heading_path: heading.clone(),
                    symbol: String::new(),
                    start_line,
                    end_line,
                    start_byte,
                    end_byte,
                    text_sha256: sha256_hex(&body),
                    text: body,
                    embed_text,
                });
            },
        );
    }
    out
}

fn chunk_code(
    domain: &str,
    rel_path: &str,
    text: &str,
    chunk_bytes: usize,
    overlap_bytes: usize,
    max_header: usize,
) -> Vec<ChunkDraft> {
    let lines = index_lines(text);
    if lines.is_empty() {
        return Vec::new();
    }

    // Group code by top-level symbol boundaries (fn/struct/impl/contract/class/def/etc.).
    let mut blocks: Vec<(String, usize, usize)> = Vec::new();
    let mut block_start = 0usize;
    let mut current_symbol = String::new();

    for (idx, line) in lines.iter().enumerate() {
        if let Some(sym) = detect_code_symbol(line.text) {
            if idx > block_start {
                blocks.push((current_symbol.clone(), block_start, idx));
            }
            current_symbol = sym;
            block_start = idx;
        }
    }
    if block_start < lines.len() {
        blocks.push((current_symbol, block_start, lines.len()));
    }

    // Merge tiny adjacent blocks up to chunk_bytes so small functions stay grouped cleanly.
    let mut merged: Vec<(String, usize, usize)> = Vec::new();
    for (sym, s, e) in blocks {
        let len_bytes: usize = lines[s..e].iter().map(|l| l.text.len()).sum();
        if let Some(last) = merged.last_mut() {
            let last_bytes: usize = lines[last.1..last.2].iter().map(|l| l.text.len()).sum();
            if last_bytes + len_bytes <= chunk_bytes {
                if last.0.is_empty() {
                    last.0 = sym;
                } else if !sym.is_empty() && !last.0.contains(&sym) && last.0.len() < 64 {
                    last.0.push_str(", ");
                    last.0.push_str(&sym);
                }
                last.2 = e;
                continue;
            }
        }
        merged.push((sym, s, e));
    }

    let mut out = Vec::new();
    for (symbol, start_i, end_i) in merged {
        split_line_range(
            &lines[start_i..end_i],
            chunk_bytes,
            overlap_bytes,
            |piece_lines| {
                let body: String = piece_lines.iter().map(|l| l.text).collect();
                if body.trim().is_empty() {
                    return;
                }
                let start_line = piece_lines.first().unwrap().line_no;
                let end_line = piece_lines.last().unwrap().line_no;
                let start_byte = piece_lines.first().unwrap().start_byte;
                let end_byte = piece_lines.last().unwrap().end_byte;
                let loc = if symbol.is_empty() {
                    format!("L{start_line}-L{end_line}")
                } else {
                    format!("{symbol} L{start_line}-L{end_line}")
                };
                let header = format_header(domain, rel_path, Some(&loc), max_header);
                let embed_text = format!("{header}\n\n{}", body.trim());
                let ordinal = out.len();
                out.push(ChunkDraft {
                    ordinal,
                    heading_path: rel_path.to_string(),
                    symbol: symbol.clone(),
                    start_line,
                    end_line,
                    start_byte,
                    end_byte,
                    text_sha256: sha256_hex(&body),
                    text: body,
                    embed_text,
                });
            },
        );
    }
    out
}

fn split_line_range<'a>(
    lines: &'a [LineSpan<'a>],
    chunk_bytes: usize,
    overlap_bytes: usize,
    mut emit: impl FnMut(&'a [LineSpan<'a>]),
) {
    let mut start = 0usize;
    while start < lines.len() {
        let mut end = start;
        let mut bytes = 0usize;
        let mut last_blank = None;
        while end < lines.len() {
            let len = lines[end].text.len();
            if end > start && bytes + len > chunk_bytes {
                break;
            }
            if lines[end].text.trim().is_empty() && bytes >= chunk_bytes / 2 {
                last_blank = Some(end + 1);
            }
            bytes += len;
            end += 1;
        }
        // Prefer breaking at a paragraph boundary when it doesn't leave a tiny sliver.
        let cut = if end < lines.len() {
            last_blank.unwrap_or(end)
        } else {
            end
        };
        let cut = cut.max(start + 1);
        emit(&lines[start..cut]);
        if cut >= lines.len() {
            break;
        }
        // Step back by `overlap_bytes` along line boundaries.
        let mut next_start = cut;
        let mut back = 0usize;
        while next_start > start + 1 && back + lines[next_start - 1].text.len() <= overlap_bytes {
            next_start -= 1;
            back += lines[next_start].text.len();
        }
        start = next_start;
    }
}

fn parse_md_heading(trimmed: &str) -> Option<(usize, String)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=4).contains(&hashes) {
        return None;
    }
    let rest = trimmed[hashes..].strip_prefix(' ')?.trim().trim_end_matches('#').trim();
    (!rest.is_empty()).then(|| (hashes, rest.to_string()))
}

fn detect_code_symbol(line: &str) -> Option<String> {
    // Only top-level or 1-indent declarations to avoid splitting every nested closure.
    let indent = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
    if indent > 4 {
        return None;
    }
    let trimmed = line.trim();
    if trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with('*') {
        return None;
    }
    let stripped = trimmed
        .strip_prefix("pub(crate) ")
        .or_else(|| trimmed.strip_prefix("pub(super) "))
        .or_else(|| trimmed.strip_prefix("pub "))
        .or_else(|| trimmed.strip_prefix("export default "))
        .or_else(|| trimmed.strip_prefix("export "))
        .unwrap_or(trimmed);
    let stripped = stripped
        .strip_prefix("async ")
        .or_else(|| stripped.strip_prefix("unsafe "))
        .unwrap_or(stripped);
    for kw in [
        "fn ",
        "struct ",
        "enum ",
        "trait ",
        "impl ",
        "impl<",
        "mod ",
        "def ",
        "class ",
        "function ",
        "interface ",
        "contract ",
        "library ",
        "func ",
        "type ",
    ] {
        if let Some(rest) = stripped.strip_prefix(kw) {
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || matches!(c, '_' | ':' | '<' | '>'))
                .take(48)
                .collect();
            if !ident.is_empty() {
                return Some(format!("{}{ident}", kw.trim()));
            }
        }
    }
    None
}

fn format_header(domain: &str, title: &str, sub: Option<&str>, max_bytes: usize) -> String {
    let raw = match sub {
        Some(sub) if !sub.is_empty() => format!("[{domain}] {title} | {sub}"),
        _ => format!("[{domain}] {title}"),
    };
    truncate_utf8(&raw, max_bytes)
}

pub fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

pub fn sha256_hex(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
