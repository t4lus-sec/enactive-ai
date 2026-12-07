//! Harness-level guard blocking tool calls and tool outputs that reference
//! any paused or closed job name (in any form) or any project/board associated
//! with a paused or closed job.
//!
//! Error messages produced here never echo the matched job or project name.

use serde_json::Value;

pub const BLOCKED_TOOL_CALL_ERROR: &str =
    "blocked by harness: tool call references a paused or closed job or its project";
pub const BLOCKED_TOOL_OUTPUT_ERROR: &str =
    "blocked by harness: tool output references a paused or closed job or its project";
pub const REDACTED_CALL_ARGS: &str = r#"{"_blocked":"redacted by harness"}"#;

pub fn blocked_tool_call_json() -> String {
    serde_json::json!({
        "ok": false,
        "blocked": true,
        "error": BLOCKED_TOOL_CALL_ERROR,
    })
    .to_string()
}

pub fn blocked_tool_output_json() -> String {
    serde_json::json!({
        "ok": false,
        "blocked": true,
        "error": BLOCKED_TOOL_OUTPUT_ERROR,
    })
    .to_string()
}

struct Target {
    norm: String,
    spaced: String,
    compact: String,
    short: bool,
}

impl Target {
    fn new(raw: &str) -> Option<Self> {
        let norm = normalize_text(raw);
        let spaced = collapse_separators(&norm);
        let compact: String = norm.chars().filter(|c| c.is_alphanumeric()).collect();
        if norm.is_empty() && compact.is_empty() {
            return None;
        }
        let key_len = if compact.is_empty() {
            norm.chars().count()
        } else {
            compact.chars().count()
        };
        Some(Self {
            norm,
            spaced,
            compact,
            short: key_len <= 2,
        })
    }
}

/// Check whether `texts` (e.g. a tool name + arguments, or a tool output)
/// contains any blocked job name in any form, or any path/file reference to a
/// blocked project, board, or MoR domain belonging to a paused/closed job.
pub fn blocks_any(
    texts: &[&str],
    blocked_jobs: &[String],
    blocked_projects: &[String],
    blocked_boards: &[String],
    blocked_mor_domains: &[String],
) -> bool {
    if blocked_jobs.is_empty()
        && blocked_projects.is_empty()
        && blocked_boards.is_empty()
        && blocked_mor_domains.is_empty()
    {
        return false;
    }
    let job_targets: Vec<Target> = blocked_jobs
        .iter()
        .filter_map(|name| Target::new(name))
        .collect();
    let project_targets: Vec<Target> = blocked_projects
        .iter()
        .filter_map(|name| Target::new(name))
        .collect();
    let board_targets: Vec<Target> = blocked_boards
        .iter()
        .filter_map(|name| Target::new(name))
        .collect();
    let mor_targets: Vec<Target> = blocked_mor_domains
        .iter()
        .filter_map(|name| Target::new(name))
        .collect();
    if job_targets.is_empty()
        && project_targets.is_empty()
        && board_targets.is_empty()
        && mor_targets.is_empty()
    {
        return false;
    }

    for text in texts {
        if text.is_empty() {
            continue;
        }
        let candidates = extract_candidates(text);
        for candidate in &candidates {
            if matches_any_job(candidate, &job_targets) {
                return true;
            }
            if matches_any_project_or_board(candidate, &project_targets, &board_targets) {
                return true;
            }
            if matches_any_mor_domain(candidate, &mor_targets) {
                return true;
            }
        }
    }
    false
}

/// Collect raw text plus decoded variants (JSON strings, escape sequences,
/// URL encoding, hex runs, base64 runs) for inspection.
fn extract_candidates(text: &str) -> Vec<String> {
    let mut seeds = vec![text.to_owned()];
    // If the text is JSON (e.g. tool call arguments or JSON tool output),
    // extract all string leaves so JSON escapes like `\u0061` are decoded cleanly.
    let trimmed = text.trim();
    if (trimmed.starts_with('{') || trimmed.starts_with('[') || trimmed.starts_with('"'))
        && let Ok(value) = serde_json::from_str::<Value>(trimmed)
    {
        collect_json_strings(&value, &mut seeds);
    }

    let mut out = Vec::with_capacity(seeds.len() * 3);
    for seed in seeds {
        push_variants(&seed, 0, &mut out);
    }
    out
}

fn collect_json_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) if !s.is_empty() => out.push(s.clone()),
        Value::Array(items) => {
            for item in items {
                collect_json_strings(item, out);
            }
        }
        Value::Object(map) => {
            for (key, val) in map {
                if !key.is_empty() {
                    out.push(key.clone());
                }
                collect_json_strings(val, out);
            }
        }
        _ => {}
    }
}

fn push_variants(text: &str, depth: u8, out: &mut Vec<String>) {
    if text.is_empty() {
        return;
    }
    out.push(text.to_owned());

    // Shell quote/backslash-stripped form: catches `ac'm'e`, `ac""me`, `a\c\m\e`.
    if text.contains(['\'', '"', '`', '\\']) {
        let unquoted: String = text
            .chars()
            .filter(|c| !matches!(c, '\'' | '"' | '`' | '\\'))
            .collect();
        if !unquoted.is_empty() && unquoted != text {
            out.push(unquoted);
        }
    }

    if depth >= 2 {
        return;
    }

    // Escape sequences (\uXXXX, \u{...}, \xXX, \OOO, HTML entities).
    if let Some(decoded) = decode_escapes(text)
        && decoded != text
    {
        push_variants(&decoded, depth + 1, out);
    }

    // URL percent-decoding (single and double encoding via depth).
    if text.contains('%')
        && let Some(decoded) = decode_percent(text)
        && decoded != text
    {
        push_variants(&decoded, depth + 1, out);
    }

    // Only scan for embedded hex and base64 blobs at top level (or after one
    // decode pass like JSON string extraction) to avoid exponential blowup.
    if depth <= 1 {
        for decoded in decode_hex_runs(text) {
            push_variants(&decoded, 2, out);
        }
        for decoded in decode_base64_runs(text) {
            push_variants(&decoded, 2, out);
        }
    }
}

/// Normalize Unicode: remove zero-width/invisible/soft-hyphen/bidi/combining
/// marks, fold fullwidth ASCII, common Latin accents, and Cyrillic/Greek
/// confusable homoglyphs, and lowercase.
pub fn normalize_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        if is_ignorable_char(c) {
            continue;
        }
        let folded = fold_char(c);
        for lower in folded.to_lowercase() {
            if let Some(ascii) = fold_latin_and_homoglyph(lower) {
                out.push_str(ascii);
            } else {
                out.push(lower);
            }
        }
    }
    out
}

fn is_ignorable_char(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}' // soft hyphen
        | '\u{034F}' // combining grapheme joiner
        | '\u{061C}' // Arabic letter mark
        | '\u{180E}' // Mongolian vowel separator
        | '\u{200B}'..='\u{200F}' // ZWSP, ZWNJ, ZWJ, LRM, RLM
        | '\u{202A}'..='\u{202E}' // bidi embedding/override
        | '\u{2060}'..='\u{206F}' // word joiner, invisible ops, bidi isolates
        | '\u{FEFF}' // BOM / ZWNBSP
        | '\u{0300}'..='\u{036F}' // combining diacritical marks
        | '\u{1AB0}'..='\u{1AFF}' // combining diacritical marks extended
        | '\u{1DC0}'..='\u{1DFF}' // combining diacritical marks supplement
        | '\u{20D0}'..='\u{20FF}' // combining marks for symbols
        | '\u{FE00}'..='\u{FE0F}' // variation selectors
        | '\u{FE20}'..='\u{FE2F}' // combining half marks
    )
}

fn fold_char(c: char) -> char {
    match c {
        '\u{3000}' => ' ',
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        _ => c,
    }
}

fn fold_latin_and_homoglyph(c: char) -> Option<&'static str> {
    Some(match c {
        // Latin accented vowels & consonants
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => "a",
        'æ' => "ae",
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => "c",
        'ď' | 'đ' => "d",
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => "e",
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => "g",
        'ĥ' | 'ħ' => "h",
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => "i",
        'ĵ' => "j",
        'ķ' => "k",
        'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' => "l",
        'ñ' | 'ń' | 'ņ' | 'ň' => "n",
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => "o",
        'œ' => "oe",
        'ŕ' | 'ŗ' | 'ř' => "r",
        'ś' | 'ŝ' | 'ş' | 'š' => "s",
        'ß' => "ss",
        'ţ' | 'ť' | 'ŧ' => "t",
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => "u",
        'ŵ' => "w",
        'ý' | 'ÿ' | 'ŷ' => "y",
        'ź' | 'ż' | 'ž' => "z",
        // Cyrillic confusables (lowercased)
        'а' => "a",
        'в' => "b",
        'с' => "c",
        'е' | 'ё' => "e",
        'н' => "h",
        'і' | 'ї' => "i",
        'ј' => "j",
        'к' => "k",
        'м' => "m",
        'о' => "o",
        'р' => "p",
        'ѕ' => "s",
        'т' => "t",
        'у' => "y",
        'х' => "x",
        // Greek confusables (lowercased)
        'α' | 'ά' => "a",
        'β' => "b",
        'ε' | 'έ' => "e",
        'η' | 'ή' => "n",
        'ι' | 'ί' | 'ϊ' => "i",
        'κ' => "k",
        'μ' => "m",
        'ν' => "v",
        'ο' | 'ό' => "o",
        'ρ' => "p",
        'τ' => "t",
        'υ' | 'ύ' => "u",
        'χ' => "x",
        _ => return None,
    })
}

fn collapse_separators(norm: &str) -> String {
    let mut out = String::with_capacity(norm.len());
    let mut last_space = true;
    for c in norm.chars() {
        if c.is_alphanumeric() {
            out.push(c);
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn matches_any_job(candidate: &str, targets: &[Target]) -> bool {
    let norm = normalize_text(candidate);
    if norm.is_empty() {
        return false;
    }
    let spaced = collapse_separators(&norm);
    let spaced_tokens: Vec<&str> = spaced.split(' ').filter(|t| !t.is_empty()).collect();
    let ws_compact_tokens: Vec<String> = norm
        .split_whitespace()
        .map(|tok| {
            tok.chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
        })
        .filter(|tok| !tok.is_empty())
        .collect();

    for target in targets {
        if matches_job_target(&norm, &spaced, &spaced_tokens, &ws_compact_tokens, target) {
            return true;
        }
    }
    false
}

fn matches_job_target(
    norm: &str,
    spaced: &str,
    spaced_tokens: &[&str],
    ws_compact_tokens: &[String],
    target: &Target,
) -> bool {
    if target.short {
        // Short job names (1-2 chars): require token boundaries so normal words
        // or JSON keys never false-positive, while still catching `ab`, `a-b`,
        // `a b`, `a.b`, `/ab/`, `"ab"`, etc.
        if !target.norm.is_empty() && contains_bounded(norm, &target.norm) {
            return true;
        }
        if !target.spaced.is_empty() && contains_spaced_phrase(spaced, &target.spaced) {
            return true;
        }
        if !target.compact.is_empty() {
            if ws_compact_tokens.iter().any(|tok| tok == &target.compact) {
                return true;
            }
            if matches_token_join(spaced_tokens, &target.compact) {
                return true;
            }
        }
        return false;
    }

    // Standard job names (3+ alphanumeric chars):
    // 1. Direct normalized substring (catches `acme`, `acmecorp`, `my_acme_dir`).
    if !target.norm.is_empty() && norm.contains(&target.norm) {
        return true;
    }
    // 2. Separator-normalized phrase (catches `client-x` vs `client_x` vs `client x`).
    if !target.spaced.is_empty() && spaced.contains(&target.spaced) {
        return true;
    }
    // 3. Intra-whitespace-token compact form (catches `a.c.m.e`, `a-c-m-e`,
    //    `a_c_m_e`, `ac/me`, `clientx` vs `client-x`, without merging unrelated
    //    adjacent words like `"mac menu"`).
    if !target.compact.is_empty() {
        if ws_compact_tokens
            .iter()
            .any(|tok| tok.contains(&target.compact))
        {
            return true;
        }
        // 4. Word-boundary-anchored consecutive token join (catches `a c m e`,
        //    `ac me`, `'ac' + 'me'`, without false-matching `"mac menu"`).
        if matches_token_join(spaced_tokens, &target.compact) {
            return true;
        }
    }
    false
}

fn contains_bounded(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = haystack[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        start = abs + needle.chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn contains_spaced_phrase(spaced: &str, phrase: &str) -> bool {
    contains_bounded(spaced, phrase)
}

/// True when some contiguous slice of `tokens[i..=j]` concatenates to `target`.
fn matches_token_join(tokens: &[&str], target: &str) -> bool {
    if target.is_empty() {
        return false;
    }
    for start in 0..tokens.len() {
        let mut rest = target;
        for token in &tokens[start..] {
            if let Some(after) = rest.strip_prefix(token) {
                rest = after;
                if rest.is_empty() {
                    return true;
                }
            } else {
                break;
            }
        }
    }
    false
}

/// Match path or share references to a project or board owned by a paused or
/// closed job (even when the project/board name differs from the job name).
fn matches_any_project_or_board(candidate: &str, projects: &[Target], boards: &[Target]) -> bool {
    if projects.is_empty() && boards.is_empty() {
        return false;
    }
    let norm = normalize_text(candidate).replace('\\', "/");
    let spaced = collapse_separators(&norm);
    let mentions_share = norm.contains("/share")
        || norm.contains("s0ma-share")
        || norm.contains("s0ma_share")
        || contains_bounded(&norm, "projects");

    for project in projects {
        if project.norm.is_empty() {
            continue;
        }
        // `projects/<P>` or `projects/.s0ma/history/<P>`
        let proj_path = format!("projects/{}", project.norm);
        let hist_path = format!("history/{}", project.norm);
        if contains_path_prefix(&norm, &proj_path) || contains_path_prefix(&norm, &hist_path) {
            return true;
        }
        // `<P>/` path segment (e.g. `cat billing/notes.md` after cd) for 3+ char names
        if !project.short {
            let dir_seg = format!("{}/", project.norm);
            if contains_dir_segment(&norm, &dir_seg) {
                return true;
            }
        }
        // Mentioning `/share`, `s0ma-share`, or `projects` alongside the project name
        if mentions_share
            && (contains_bounded(&norm, &project.norm)
                || (!project.spaced.is_empty() && contains_spaced_phrase(&spaced, &project.spaced)))
        {
            return true;
        }
    }

    for board in boards {
        if board.norm.is_empty() {
            continue;
        }
        let board_path = format!("boards/{}", board.norm);
        if contains_path_prefix(&norm, &board_path) {
            return true;
        }
        for ext in [".md", ".board", ".audit"] {
            let file_ref = format!("{}{ext}", board.norm);
            if contains_path_prefix(&norm, &file_ref) {
                return true;
            }
        }
        if mentions_share && contains_bounded(&norm, &board.norm) {
            return true;
        }
    }
    false
}

/// Match path, share, or MoR tool references to a MoR domain owned by a paused
/// or closed job.
fn matches_any_mor_domain(candidate: &str, domains: &[Target]) -> bool {
    if domains.is_empty() {
        return false;
    }
    let norm = normalize_text(candidate).replace('\\', "/");
    let spaced = collapse_separators(&norm);
    let mentions_mor_or_share = norm.contains("/share")
        || norm.contains("s0ma-share")
        || norm.contains("s0ma_share")
        || contains_bounded(&norm, "rag")
        || contains_bounded(&norm, "mor")
        || norm.contains("mor_");

    for dom in domains {
        if dom.norm.is_empty() {
            continue;
        }
        let rag_path = format!("rag/{}", dom.norm);
        let mor_path = format!("mor/{}", dom.norm);
        if contains_path_prefix(&norm, &rag_path) || contains_path_prefix(&norm, &mor_path) {
            return true;
        }
        if !dom.short {
            let dir_seg = format!("{}/", dom.norm);
            if contains_dir_segment(&norm, &dir_seg) {
                return true;
            }
        }
        if mentions_mor_or_share
            && (contains_bounded(&norm, &dom.norm)
                || (!dom.spaced.is_empty() && contains_spaced_phrase(&spaced, &dom.spaced)))
        {
            return true;
        }
    }
    false
}

/// True if `haystack` contains `needle` preceded by start/non-alnum and
/// followed by end/non-alnum (or `/`, `.`).
fn contains_path_prefix(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = haystack[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_' && c != '-');
        if before_ok && after_ok {
            return true;
        }
        start = abs + needle.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// True if `haystack` contains `<name>/` preceded by start or non-alphanumeric
/// (excluding `-`/`_`), so `my-billing/` does not match `billing/`.
fn contains_dir_segment(haystack: &str, dir_seg: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(dir_seg) {
        let abs = start + pos;
        let before_ok = haystack[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_' && c != '-');
        if before_ok {
            return true;
        }
        start = abs + dir_seg.chars().next().map_or(1, char::len_utf8);
    }
    false
}

// ------------------------------------------------------------------ decoders

/// Decode `\uXXXX` (with surrogate pairs), `\u{...}`, `\xXX`, `\OOO` octal,
/// and HTML numeric/named entities (`&#97;`, `&#x61;`, `&amp;`, etc.).
fn decode_escapes(input: &str) -> Option<String> {
    if !input.contains('\\') && !input.contains('&') {
        return None;
    }
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut changed = false;

    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'u' | b'U' => {
                    if i + 2 < bytes.len() && bytes[i + 2] == b'{' {
                        if let Some(close) = input[i + 3..].find('}') {
                            let hex = &input[i + 3..i + 3 + close];
                            if (1..=6).contains(&hex.len())
                                && let Ok(code) = u32::from_str_radix(hex, 16)
                                && let Some(ch) = char::from_u32(code)
                            {
                                out.push(ch);
                                i = i + 3 + close + 1;
                                changed = true;
                                continue;
                            }
                        }
                    } else if i + 6 <= bytes.len()
                        && let Some(hex) = input.get(i + 2..i + 6)
                        && hex.bytes().all(|b| b.is_ascii_hexdigit())
                        && let Ok(code) = u16::from_str_radix(hex, 16)
                    {
                        // Handle UTF-16 surrogate pairs `\uD800..\uDBFF\uDC00..\uDFFF`.
                        if (0xD800..=0xDBFF).contains(&code)
                            && i + 12 <= bytes.len()
                            && &bytes[i + 6..i + 8] == b"\\u"
                            && let Some(low_hex) = input.get(i + 8..i + 12)
                            && low_hex.bytes().all(|b| b.is_ascii_hexdigit())
                            && let Ok(low) = u16::from_str_radix(low_hex, 16)
                            && (0xDC00..=0xDFFF).contains(&low)
                        {
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                                i += 12;
                                changed = true;
                                continue;
                            }
                        }
                        if let Some(ch) = char::from_u32(u32::from(code)) {
                            out.push(ch);
                            i += 6;
                            changed = true;
                            continue;
                        }
                    }
                }
                b'x' | b'X' if i + 4 <= bytes.len() => {
                    if let Some(hex) = input.get(i + 2..i + 4)
                        && hex.bytes().all(|b| b.is_ascii_hexdigit())
                        && let Ok(val) = u8::from_str_radix(hex, 16)
                        && (0x20..=0x7E).contains(&val)
                    {
                        out.push(val as char);
                        i += 4;
                        changed = true;
                        continue;
                    }
                }
                b'0'..=b'3' => {
                    let end = (i + 4).min(bytes.len());
                    let oct_end = (i + 1..end)
                        .take_while(|&j| (b'0'..=b'7').contains(&bytes[j]))
                        .last();
                    if let Some(last) = oct_end
                        && last >= i + 2
                        && let Some(oct) = input.get(i + 1..=last)
                        && let Ok(val) = u32::from_str_radix(oct, 8)
                        && (0x20..=0x7E).contains(&val)
                    {
                        out.push(val as u8 as char);
                        i = last + 1;
                        changed = true;
                        continue;
                    }
                }
                _ => {}
            }
        } else if bytes[i] == b'&'
            && let Some(rel_semi) = input[i + 1..].find(';').filter(|&d| d <= 10)
        {
            let entity = &input[i + 1..i + 1 + rel_semi];
            let decoded_char = if let Some(hex) = entity
                .strip_prefix("#x")
                .or_else(|| entity.strip_prefix("#X"))
            {
                u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
            } else if let Some(dec) = entity.strip_prefix('#') {
                dec.parse::<u32>().ok().and_then(char::from_u32)
            } else {
                match entity {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ => None,
                }
            };
            if let Some(ch) = decoded_char {
                out.push(ch);
                i += rel_semi + 2;
                changed = true;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    changed.then_some(out)
}

/// URL percent-decoding (`%XX`), preserving non-UTF8 sequences safely.
fn decode_percent(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut changed = false;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            changed = true;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    if !changed {
        return None;
    }
    Some(String::from_utf8_lossy(&out).into_owned())
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode contiguous hex runs (e.g. `61636d65`, `0x61636d65`) and
/// separator-delimited hex byte sequences (`61 63 6d 65`, `61:63:6d:65`).
fn decode_hex_runs(input: &str) -> Vec<String> {
    let mut results = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    // 1. Contiguous hex runs of even length >= 4.
    while i < bytes.len() {
        if bytes[i].is_ascii_hexdigit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            let slice = &bytes[start..i];
            if slice.len() >= 4 && slice.len().is_multiple_of(2) && slice.len() <= 8192 {
                // Avoid decoding pure decimal years like `2026` as 2-byte hex unless
                // length >= 6 or a hex letter is present.
                let has_alpha = slice.iter().any(|b| b.is_ascii_alphabetic());
                if (slice.len() >= 6 || has_alpha)
                    && let Some(decoded) = decode_hex_slice(slice)
                {
                    results.push(decoded);
                }
            }
        } else {
            i += 1;
        }
    }

    // 2. Separated 2-hex-digit sequences (`61 63 6d 65`, `61:63:6d:65`, `0x61 0x63 ...`).
    let mut byte_run: Vec<u8> = Vec::new();
    for raw_tok in input.split([' ', '\t', '\n', '\r', ':', ',', ';']) {
        let tok = raw_tok
            .trim()
            .strip_prefix("0x")
            .or_else(|| raw_tok.trim().strip_prefix("0X"))
            .unwrap_or(raw_tok.trim());
        if tok.len() == 2
            && let (Some(hi), Some(lo)) = (hex_val(tok.as_bytes()[0]), hex_val(tok.as_bytes()[1]))
        {
            byte_run.push((hi << 4) | lo);
        } else {
            if byte_run.len() >= 2
                && let Some(text) = printable_utf8(&byte_run)
            {
                results.push(text);
            }
            byte_run.clear();
        }
    }
    if byte_run.len() >= 2
        && let Some(text) = printable_utf8(&byte_run)
    {
        results.push(text);
    }

    results
}

fn decode_hex_slice(slice: &[u8]) -> Option<String> {
    let mut decoded = Vec::with_capacity(slice.len() / 2);
    for pair in slice.as_chunks::<2>().0 {
        let hi = hex_val(pair[0])?;
        let lo = hex_val(pair[1])?;
        decoded.push((hi << 4) | lo);
    }
    printable_utf8(&decoded)
}

/// Decode base64 runs (standard and URL-safe, padded or unpadded, including
/// whitespace-wrapped blocks).
fn decode_base64_runs(input: &str) -> Vec<String> {
    let mut results = Vec::new();
    let bytes = input.as_bytes();
    let is_b64 = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'-' | b'_' | b'=');

    // 1. Individual base64 tokens.
    let mut i = 0;
    while i < bytes.len() {
        if is_b64(bytes[i]) {
            let start = i;
            while i < bytes.len() && is_b64(bytes[i]) {
                i += 1;
            }
            let slice = &bytes[start..i];
            if slice.len() >= 4
                && slice.len() <= 32_768
                && let Some(decoded) = decode_b64_bytes(slice)
            {
                results.push(decoded);
            }
        } else {
            i += 1;
        }
    }

    // 2. Multi-line wrapped base64 blocks (e.g. `base64` command output).
    if input.contains('\n') {
        let mut block = Vec::new();
        let mut lines_in_block = 0usize;
        for line in input.lines() {
            let trimmed = line.trim();
            if trimmed.len() >= 4
                && trimmed.bytes().all(is_b64)
                && block.len() + trimmed.len() <= 32_768
            {
                block.extend_from_slice(trimmed.as_bytes());
                lines_in_block += 1;
            } else {
                if lines_in_block >= 2
                    && let Some(decoded) = decode_b64_bytes(&block)
                {
                    results.push(decoded);
                }
                block.clear();
                lines_in_block = 0;
            }
        }
        if lines_in_block >= 2
            && let Some(decoded) = decode_b64_bytes(&block)
        {
            results.push(decoded);
        }
    }

    results
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

fn decode_b64_bytes(slice: &[u8]) -> Option<String> {
    let has_padding = slice.ends_with(b"=");
    let trimmed = slice
        .strip_suffix(b"==")
        .or_else(|| slice.strip_suffix(b"="))
        .unwrap_or(slice);
    if trimmed.len() < 3 || trimmed.len() % 4 == 1 || trimmed.contains(&b'=') {
        return None;
    }
    let mut out = Vec::with_capacity((trimmed.len() * 3) / 4);
    let (chunks, rem) = trimmed.as_chunks::<4>();
    for chunk in chunks {
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let c = b64_val(chunk[2])?;
        let d = b64_val(chunk[3])?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
    }
    match rem.len() {
        0 => {}
        2 => {
            let a = b64_val(rem[0])?;
            let b = b64_val(rem[1])?;
            out.push((a << 2) | (b >> 4));
        }
        3 => {
            let a = b64_val(rem[0])?;
            let b = b64_val(rem[1])?;
            let c = b64_val(rem[2])?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        }
        _ => return None,
    }
    // Require either explicit `=` padding or >= 3 decoded bytes so short plain
    // English 3-letter words like `abs` don't decode as random 2-byte strings.
    if !has_padding && out.len() < 3 {
        return None;
    }
    printable_utf8(&out)
}

fn printable_utf8(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() || bytes.contains(&0) {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    let mut total = 0usize;
    let mut alnum = 0usize;
    for c in text.chars() {
        if c.is_control() && !matches!(c, '\n' | '\r' | '\t') {
            return None;
        }
        total += 1;
        if c.is_alphanumeric() {
            alnum += 1;
        }
    }
    if total == 0 || alnum == 0 {
        return None;
    }
    Some(text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_job_names_in_all_encoded_and_obfuscated_forms() {
        let jobs = vec!["acme".to_string(), "client-x".to_string()];
        let none: Vec<String> = Vec::new();

        let variants = [
            // Case and direct substrings
            "acme",
            "ACME",
            "AcMe",
            "acmecorp",
            "/tmp/acme_notes.txt",
            // Separator variants for `client-x`
            "client-x",
            "CLIENT_X",
            "client.x",
            "client x",
            "client/x",
            "clientx",
            // Zero-width, BOM, soft-hyphen, combining marks
            "a\u{200b}c\u{feff}m\u{00ad}e",
            "a\u{0301}cme",
            // Fullwidth ASCII and Latin accents
            "\u{ff41}\u{ff43}\u{ff4d}\u{ff45}",
            "áçmé",
            // Cyrillic and Greek homoglyphs
            "\u{0430}\u{0441}\u{043c}e", // асме
            "\u{03b1}cme",               // αcme
            // Shell quoting and escaping
            "cat ac'm'e.txt",
            "cat ac\"\"me.txt",
            "cat a\\c\\m\\e.txt",
            "python3 -c \"print('a'+'c'+'m'+'e')\"",
            "python3 -c \"print('ac' + 'me')\"",
            "python3 -c \"print(''.join(['a', 'c', 'm', 'e']))\"",
            // Spaced and punctuated letters
            "echo a c m e",
            "echo a-c-m-e",
            "echo a.c.m.e",
            "echo a_c_m_e",
            "echo ac me",
            // JSON / Unicode / hex / octal / HTML escapes
            r#"{"command":"echo \u0061\u0063\u006d\u0065"}"#,
            r#"python3 -c 'print("\u0061\u0063\u006d\u0065")'"#,
            r#"printf '\u{61}\u{63}\u{6d}\u{65}'"#,
            r#"printf '\x61\x63\x6d\x65'"#,
            r#"printf '\141\143\155\145'"#,
            "&#97;&#99;&#109;&#101;",
            "&#x61;&#x63;&#x6d;&#x65;",
            // Single & double URL percent-encoding
            "https://example.com/%61%63%6d%65/report",
            "https://example.com/%2561%2563%256d%2565/report",
            // Hex runs (contiguous & separated)
            "echo 61636d65 | xxd -r -p",
            "bytes: 61 63 6d 65",
            "bytes: 61:63:6d:65",
            "bytes: 0x61 0x63 0x6d 0x65",
            // Base64 (standard padded, unpadded, URL-safe, embedded, multi-line)
            "echo YWNtZQ== | base64 -d",
            "echo YWNtZQ | base64 -d",
            "token Y2xpZW50LXg here",
            "payload c2VjcmV0IGFjbWUgZGF0YQ== done",
            "c2Vj\ncmV0\nIGFj\nbWUg\nZGF0\nYQ==",
        ];

        for variant in variants {
            assert!(
                blocks_any(&[variant], &jobs, &none, &none, &none),
                "expected blocked for variant: {variant:?}"
            );
        }
    }

    #[test]
    fn short_job_names_are_bounded_and_avoid_false_positives() {
        let jobs = vec!["ab".to_string(), "acme".to_string()];
        let none: Vec<String> = Vec::new();

        for hit in [
            "ab",
            "AB",
            "a-b",
            "a b",
            "/ab/file",
            "echo YWI= | base64 -d",
        ] {
            assert!(
                blocks_any(&[hit], &jobs, &none, &none, &none),
                "expected hit: {hit:?}"
            );
        }

        for benign in [
            "mac menu is ready",
            "about this table",
            r#"{"command":"ls -la /tmp && echo hello world"}"#,
            "2026-11-30 cargo test --release",
            "abs(x) + fabs(y)",
        ] {
            assert!(
                !blocks_any(&[benign], &jobs, &none, &none, &none),
                "false positive on: {benign:?}"
            );
        }
    }

    #[test]
    fn blocks_linked_project_and_board_paths_distinct_from_job_name() {
        let jobs = vec!["alpha".to_string()];
        let projects = vec!["billing".to_string()];
        let boards = vec!["invoice-audit".to_string()];
        let mor = vec!["proj-billing".to_string()];

        for hit in [
            "cat /share/projects/billing/index.md",
            "ls projects/billing",
            "cat projects/.s0ma/history/billing/notes.md",
            "cat billing/notes.md",
            "ls ~/s0ma-share && echo billing",
            "cat /share/boards/invoice-audit.md",
            "cat invoice-audit.board",
            "projects/%62%69%6c%6c%69%6e%67/index.md",
            "cat /share/rag/proj-billing/notes.md",
            r#"{"domain":"proj-billing","query":"test"} mor_search"#,
        ] {
            assert!(
                blocks_any(&[hit], &jobs, &projects, &boards, &mor),
                "expected blocked project/board/mor path: {hit:?}"
            );
        }

        for benign in [
            "echo customer billing question",
            "cat my-billing/readme.md",
            "ls /tmp/ordinary",
        ] {
            assert!(
                !blocks_any(&[benign], &jobs, &projects, &boards, &mor),
                "false positive on benign text: {benign:?}"
            );
        }
    }

    #[test]
    fn error_messages_never_leak_blocked_names() {
        let call_err = blocked_tool_call_json();
        let out_err = blocked_tool_output_json();
        assert!(!call_err.contains("acme") && !out_err.contains("acme"));
        assert!(call_err.contains("\"blocked\":true"));
        assert!(out_err.contains("\"blocked\":true"));
    }
}
