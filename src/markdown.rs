//! Streaming Markdown → ANSI renderer for the transcript.
//!
//! Model output arrives a few tokens at a time and is written straight to the
//! terminal at the agent's saved output cursor, so this renderer can never go back
//! and restyle text it has already emitted. Instead it holds back only the
//! characters that are still ambiguous:
//!
//! - the first few characters of a line, until it's clear whether the line is
//!   a heading, bullet, quote, rule, code fence or table row;
//! - a run of `*`, `_` or `~`, until the next character says whether it
//!   opens, closes or is literal;
//! - a `[link](url)`, until the `)` arrives (or it turns out not to be a link);
//! - table rows, until the table ends, because columns can't be aligned
//!   before every row is known.
//!
//! Tables are laid out to fit the terminal width the caller sets (see
//! `set_width`): columns shrink, widest first, and long cells wrap within
//! their column, so a wide table never spills past the edge and breaks its
//! borders. On a screen too narrow for that, each row is shown as a record.
//!
//! Everything else streams through immediately.
//!
//! Input MUST already have passed through `terminal::safe_text`. This module
//! only ever adds SGR colour/style sequences of its own, so the guarantee that
//! model text cannot move the cursor or erase output still holds.

use unicode_width::UnicodeWidthChar;

const RESET: &str = "\x1b[0m";

// Styles, as SGR parameter lists (without the leading "0;").
const BODY: &str = "37";
// CRT phosphor green (#33FF33) as 24-bit colour, so terminal themes can't
// remap it the way they remap the 16 basic colours.
const HEADING: &str = "1;38;2;51;255;51";
const HEADING_1: &str = "1;4;38;2;51;255;51";
const QUOTE: &str = "3;90";
const CODE: &str = "36";
const DECO: &str = "90";
const BULLET: &str = "1;96";
const LINK: &str = "4;94";

/// A fenced block as it is written here, for finding one again in rendered
/// text (`transcript/code.rs`): the style the lines of its frame begin with,
/// the style of its code, and the frame's two ends.
pub(crate) const FRAME_SGR: &str = "\x1b[0;90m";
pub(crate) const CODE_SGR: &str = "\x1b[0;36m";
pub(crate) const FRAME_TOP: &str = "┌─";
pub(crate) const FRAME_END: &str = "└─";

/// A table kept as written in a stream's output (`keeping_tables`): its
/// lines between these two, with `TABLE_ROW` between one line and the next.
/// Control characters, which text made safe never holds.
const TABLE_OPEN: char = '\x02';
const TABLE_CLOSE: char = '\x03';
const TABLE_ROW: char = '\x1e';
/// An image kept as written in a stream's output (`keeping_tables`):
/// `IMAGE_OPEN`, alt text, `IMAGE_SEP`, source path/URL, `IMAGE_CLOSE`.
/// Expanded at draw time in `lay_tables` for the drawing terminal's width
/// and graphics capability.
const IMAGE_OPEN: char = '\x04';
const IMAGE_CLOSE: char = '\x05';
const IMAGE_SEP: char = '\x1f';

const MAX_MARKER: usize = 16;
const MAX_LINK_TEXT: usize = 256;
const MAX_LINK_URL: usize = 1024;
const MAX_IMAGE_DATA_URL: usize = 256 * 1024;
const RULE_WIDTH: usize = 40;
/// A column is never narrower than this (or its content, if shorter).
const MIN_COLUMN: usize = 5;
/// A column gets room for its longest word, so wrapping never splits words,
/// unless that word is longer than this (a URL, a hash), which is broken.
/// A table that cannot give every column that much is shown as records.
const MAX_UNBROKEN_WORD: usize = 15;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LineKind {
    Body,
    Heading(u8),
    Quote,
    FenceInfo,
    Code,
    /// The remainder of a closing-fence line; dropped.
    Hidden,
}

enum Link {
    None,
    /// Saw `!`, waiting to see whether `[` follows.
    Bang,
    Text { text: String, image: bool },
    /// Saw `]`, waiting to see whether `(` follows.
    Bracket { text: String, image: bool },
    Url { text: String, url: String, image: bool },
}

pub struct MarkdownStream {
    out: String,
    current_style: String,

    inline_only: bool,
    finishing: bool,

    // Line-start classification buffer.
    at_line_start: bool,
    indent: String,
    marker: String,

    line_kind: LineKind,
    fence: Option<(char, usize)>,

    // Inline state.
    bold: bool,
    italic: bool,
    strike: bool,
    code: bool,
    escape: bool,
    delim: Option<(char, usize)>,
    prev: Option<char>,
    link: Link,
    /// Something has already been written on the current output line.
    line_dirty: bool,
    /// Just emitted an inline image block ending in `\n`: absorb one immediate
    /// newline (or separator space) from the source so no extra blank line appears.
    after_block: bool,

    // Table buffering.
    table: Vec<String>,
    table_row: Option<String>,

    /// Terminal columns tables and images must fit in; `None` lays them out
    /// at their natural/default width.
    width: Option<usize>,
    /// Optional base directory for resolving relative image paths.
    base_dir: Option<std::path::PathBuf>,
    /// Whether anything has been output since the stream (re)started.
    emitted: bool,
    /// Tables and images are handed out as written (`keeping_tables`).
    kept_tables: bool,
}

impl Default for MarkdownStream {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkdownStream {
    pub fn new() -> Self {
        Self::with_mode(false)
    }

    /// No block-level parsing: used for table cells.
    fn inline_only() -> Self {
        Self::with_mode(true)
    }

    fn with_mode(inline_only: bool) -> Self {
        Self {
            out: String::new(),
            current_style: String::new(),
            inline_only,
            finishing: false,
            at_line_start: !inline_only,
            indent: String::new(),
            marker: String::new(),
            line_kind: LineKind::Body,
            fence: None,
            bold: false,
            italic: false,
            strike: false,
            code: false,
            escape: false,
            delim: None,
            prev: None,
            link: Link::None,
            line_dirty: false,
            after_block: false,
            table: Vec::new(),
            table_row: None,
            width: None,
            base_dir: None,
            emitted: false,
            kept_tables: false,
        }
    }

    /// Tables and images are not laid out here: each is handed out as it was
    /// written, marked off in the output, and `lay_tables` lays them out for
    /// the width and terminal capabilities where the text is drawn, each time
    /// it is drawn (a transcript that is drawn again when the terminal changes
    /// size or attaches from another terminal). Survives `finish`.
    pub fn keeping_tables(mut self) -> Self {
        self.kept_tables = true;
        self
    }

    /// The terminal's width in columns, so tables and images can be laid out
    /// to fit. Takes effect from the next table/image, and survives `finish`.
    pub fn set_width(&mut self, columns: Option<usize>) {
        self.width = columns.filter(|columns| *columns > 0);
    }

    /// Base directory used to resolve relative image paths in direct rendering.
    /// Survives `finish`.
    pub fn set_base_dir(&mut self, base_dir: Option<std::path::PathBuf>) {
        self.base_dir = base_dir;
    }

    /// Feed a sanitized chunk; returns styled text ready to write (possibly
    /// empty if everything in the chunk is still being held back).
    pub fn push(&mut self, text: &str) -> String {
        for c in text.chars() {
            self.feed(c);
        }
        self.take_output()
    }

    /// End of a reply (or a tool boundary / interruption): emit anything still
    /// held back and reset to a fresh state.
    pub fn finish(&mut self) -> String {
        self.finishing = true;
        if let Some(row) = self.table_row.take() {
            self.table.push(row);
        } else if self.at_line_start {
            if !self.marker.is_empty() || !self.indent.is_empty() {
                self.classify('\n');
            }
        } else {
            self.end_line();
        }
        self.flush_table();
        let out = self.take_output();
        let (width, kept_tables, base_dir) = (self.width, self.kept_tables, self.base_dir.take());
        *self = Self::with_mode(self.inline_only);
        self.width = width;
        self.kept_tables = kept_tables;
        self.base_dir = base_dir;
        out
    }

    fn take_output(&mut self) -> String {
        let mut out = std::mem::take(&mut self.out);
        if !out.is_empty() {
            out.push_str(RESET);
            self.emitted = true;
        }
        // The caller may interleave other output between chunks, so the next
        // chunk must re-assert its style.
        self.current_style.clear();
        out
    }

    // ------------------------------------------------------------------
    // Character dispatch
    // ------------------------------------------------------------------

    fn feed(&mut self, c: char) {
        if let Some(row) = self.table_row.as_mut() {
            if c == '\n' {
                let row = self.table_row.take().unwrap();
                self.table.push(row);
                self.at_line_start = true;
            } else {
                row.push(c);
            }
            return;
        }

        if self.after_block {
            self.after_block = false;
            if c == '\n' {
                self.at_line_start = !self.inline_only;
                self.line_kind = if self.fence.is_some() { LineKind::Code } else { LineKind::Body };
                return;
            }
            if c == ' ' {
                return;
            }
        }

        if self.at_line_start {
            if c == '\n' {
                self.classify(c);
            } else if c == ' ' && self.marker.is_empty() {
                self.indent.push(c);
            } else if self.is_marker_char(c) && self.marker.len() < MAX_MARKER {
                self.marker.push(c);
            } else {
                self.classify(c);
            }
            return;
        }

        if c == '\n' {
            self.end_line();
        } else {
            self.inline(c);
        }
    }

    fn is_marker_char(&self, c: char) -> bool {
        if self.fence.is_some() {
            matches!(c, '`' | '~')
        } else {
            matches!(
                c,
                '#' | '-' | '*' | '+' | '>' | '`' | '~' | '_' | '|' | '.' | ')' | '0'..='9'
            )
        }
    }

    // ------------------------------------------------------------------
    // Block-level classification
    // ------------------------------------------------------------------

    /// Called with the first character that settles what kind of line this is
    /// (`next` may be '\n').
    fn classify(&mut self, next: char) {
        let indent = std::mem::take(&mut self.indent);
        let marker = std::mem::take(&mut self.marker);
        self.at_line_start = false;

        // Inside a fenced code block, the only thing that matters is whether
        // this line closes it.
        if let Some((fence_char, fence_len)) = self.fence {
            let closes = marker.chars().count() >= fence_len
                && marker.chars().all(|c| c == fence_char)
                && next.is_whitespace();
            if closes {
                self.fence = None;
                self.emit_deco(DECO, &format!("{indent}{FRAME_END}"));
                if next == '\n' {
                    self.end_line();
                } else {
                    self.line_kind = LineKind::Hidden;
                }
                return;
            }
            // No gutter on code lines: the header and footer mark the block,
            // and the colour sets the code apart, so selecting lines with the
            // mouse copies exactly the code and nothing of the frame.
            self.line_kind = LineKind::Code;
            self.emit_str(&indent);
            self.emit_str(&marker);
            self.after_marker(next);
            return;
        }

        if marker.starts_with('|') {
            let mut row = indent;
            row.push_str(&marker);
            if next == '\n' {
                self.table.push(row);
                self.at_line_start = true;
            } else {
                row.push(next);
                self.table_row = Some(row);
            }
            return;
        }
        self.flush_table();

        let count = marker.chars().count();
        let first = marker.chars().next();
        let uniform = first.is_some_and(|f| marker.chars().all(|c| c == f));

        // Horizontal rule: a whole line of ---, *** or ___
        if next == '\n' && count >= 3 && uniform && matches!(first, Some('-' | '*' | '_')) {
            self.emit_deco(DECO, &format!("{indent}{}", "─".repeat(RULE_WIDTH)));
            self.end_line();
            return;
        }

        // Code fence: ``` or ~~~ (optionally followed by a language)
        if count >= 3 && uniform && matches!(first, Some('`' | '~')) {
            self.fence = Some((first.unwrap(), count));
            self.emit_deco(DECO, &format!("{indent}{FRAME_TOP}"));
            if next == '\n' {
                self.end_line();
            } else {
                self.line_kind = LineKind::FenceInfo;
                self.emit_str(" ");
                if next != ' ' {
                    self.emit_char(next);
                }
            }
            return;
        }

        if next == ' ' {
            // Heading
            if (1..=6).contains(&count) && uniform && first == Some('#') {
                self.line_kind = LineKind::Heading(count as u8);
                self.emit_str(&indent);
                self.prev = None;
                return;
            }
            // Bullet
            if matches!(marker.as_str(), "-" | "*" | "+") {
                self.emit_str(&indent);
                self.emit_deco(BULLET, "•");
                self.emit_str(" ");
                self.prev = None;
                return;
            }
            // Numbered item: 1. or 1)
            if is_ordered_marker(&marker) {
                self.emit_str(&indent);
                self.emit_deco(BULLET, &marker);
                self.emit_str(" ");
                self.prev = None;
                return;
            }
        }

        // Block quote (one or more '>')
        if count >= 1 && uniform && first == Some('>') {
            self.line_kind = LineKind::Quote;
            self.emit_str(&indent);
            self.emit_deco(DECO, &"│ ".repeat(count));
            self.prev = None;
            if next != ' ' {
                self.after_marker(next);
            }
            return;
        }

        // Ordinary paragraph text: the buffered marker was just text.
        self.line_kind = LineKind::Body;
        self.emit_str(&indent);
        for c in marker.chars() {
            self.inline(c);
        }
        self.after_marker(next);
    }

    fn after_marker(&mut self, next: char) {
        if next == '\n' {
            self.end_line();
        } else {
            self.inline(next);
        }
    }

    fn end_line(&mut self) {
        self.resolve_delim('\n');
        self.abort_link();
        if self.escape {
            self.escape = false;
            self.emit_char('\\');
        }
        // Inline styles never leak past a line: an unmatched `*` must not turn
        // the rest of the reply italic.
        self.bold = false;
        self.italic = false;
        self.strike = false;
        self.code = false;
        self.prev = None;

        if !self.finishing {
            self.out.push_str(RESET);
            self.current_style.clear();
            self.out.push('\n');
        }
        self.line_dirty = false;

        self.line_kind = if self.fence.is_some() {
            LineKind::Code
        } else {
            LineKind::Body
        };
        self.at_line_start = !self.inline_only;
    }

    // ------------------------------------------------------------------
    // Inline parsing
    // ------------------------------------------------------------------

    fn inline(&mut self, c: char) {
        match self.line_kind {
            LineKind::Hidden => return,
            LineKind::Code | LineKind::FenceInfo => {
                self.emit_char(c);
                return;
            }
            _ => {}
        }

        if self.code {
            if c == '`' {
                self.code = false;
                self.prev = Some(c);
            } else {
                self.emit_char(c);
            }
            return;
        }

        if self.capture_link(c) {
            return;
        }

        if let Some((d, n)) = self.delim {
            if c == d {
                self.delim = Some((d, n + 1));
                return;
            }
            self.resolve_delim(c);
        }

        if self.escape {
            self.escape = false;
            if !c.is_ascii_punctuation() {
                // Not an escape (e.g. a Windows path); keep the backslash.
                self.emit_char('\\');
            }
            self.emit_char(c);
            return;
        }

        match c {
            '\\' => self.escape = true,
            '*' | '_' | '~' => self.delim = Some((c, 1)),
            '`' => {
                self.code = true;
                self.prev = Some(c);
            }
            '!' => self.link = Link::Bang,
            '[' => self.link = Link::Text { text: String::new(), image: false },
            _ => self.emit_char(c),
        }
    }

    /// Returns true if `c` was consumed by link/image capture.
    fn capture_link(&mut self, c: char) -> bool {
        match std::mem::replace(&mut self.link, Link::None) {
            Link::None => false,
            Link::Bang => {
                if c == '[' {
                    self.link = Link::Text { text: String::new(), image: true };
                    true
                } else {
                    self.emit_char('!');
                    false
                }
            }
            Link::Text { mut text, image } => {
                if c == ']' {
                    self.link = Link::Bracket { text, image };
                } else if text.len() >= MAX_LINK_TEXT || c == '[' {
                    self.link = Link::Text { text, image };
                    self.abort_link();
                    self.inline(c);
                } else {
                    text.push(c);
                    self.link = Link::Text { text, image };
                }
                true
            }
            Link::Bracket { text, image } => {
                if c == '(' {
                    self.link = Link::Url { text, url: String::new(), image };
                } else {
                    self.link = Link::Bracket { text, image };
                    self.abort_link();
                    self.inline(c);
                }
                true
            }
            Link::Url { text, mut url, image } => {
                let max_url = if image && url.starts_with("data:") {
                    MAX_IMAGE_DATA_URL
                } else {
                    MAX_LINK_URL
                };
                if c == ')' {
                    if image {
                        self.render_image(&text, &url);
                    } else {
                        self.render_link(&text, &url);
                    }
                } else if url.len() >= max_url || (!image && c == ' ') {
                    self.link = Link::Url { text, url, image };
                    self.abort_link();
                    self.inline(c);
                } else {
                    url.push(c);
                    self.link = Link::Url { text, url, image };
                }
                true
            }
        }
    }

    fn render_link(&mut self, text: &str, url: &str) {
        if text.is_empty() || text == url {
            self.emit_deco(LINK, url);
        } else {
            self.emit_deco(LINK, text);
            self.emit_deco(DECO, &format!(" ({url})"));
        }
        self.prev = Some(')');
    }

    fn render_image(&mut self, alt: &str, raw_url: &str) {
        let (url, title) = parse_image_target(raw_url);
        let caption = if !alt.trim().is_empty() {
            alt.trim()
        } else {
            title.unwrap_or("")
        };
        if self.inline_only {
            // Inside a table cell: stay on one line so table borders never break.
            let badge = crate::image_render::fallback_badge(caption, url);
            self.out.push_str(&badge);
            self.current_style.clear();
            self.line_dirty = true;
            self.prev = Some(')');
            return;
        }
        if self.line_dirty {
            self.out.push_str(RESET);
            self.out.push('\n');
        }
        if self.kept_tables {
            self.out.push(IMAGE_OPEN);
            self.out.push_str(caption);
            self.out.push(IMAGE_SEP);
            self.out.push_str(url);
            self.out.push(IMAGE_CLOSE);
            self.out.push('\n');
        } else {
            let block = crate::image_render::render_block(
                caption,
                url,
                self.width,
                self.base_dir.as_deref(),
            );
            self.out.push_str(&block);
            self.out.push('\n');
        }
        self.current_style.clear();
        self.line_dirty = false;
        self.after_block = true;
        self.prev = Some(')');
    }

    /// The bracketed text turned out not to be a link or image; print it as it was.
    fn abort_link(&mut self) {
        let raw = match std::mem::replace(&mut self.link, Link::None) {
            Link::None => return,
            Link::Bang => "!".to_string(),
            Link::Text { text, image } => {
                if image { format!("![{text}") } else { format!("[{text}") }
            }
            Link::Bracket { text, image } => {
                if image { format!("![{text}]") } else { format!("[{text}]") }
            }
            Link::Url { text, url, image } => {
                if image { format!("![{text}]({url}") } else { format!("[{text}]({url}") }
            }
        };
        self.emit_str(&raw);
    }

    /// Decide what a run of `*`, `_` or `~` means, now that the following
    /// character is known.
    fn resolve_delim(&mut self, next: char) {
        let Some((d, n)) = self.delim.take() else {
            return;
        };
        let boundary = |c: Option<char>| {
            c.is_none_or(|c| c.is_whitespace() || c.is_ascii_punctuation())
        };
        let can_open = boundary(self.prev) && !next.is_whitespace();
        let can_close = self.prev.is_some_and(|p| !p.is_whitespace())
            && (d != '_' || boundary(Some(next)));

        // Strikethrough is exactly `~~`. A single `~` stays literal because
        // it usually means "approximately" (~5 min) or a home path (~/src).
        if d == '~' {
            if n == 2 && self.strike && can_close {
                self.strike = false;
                self.prev = Some(d);
            } else if n == 2 && !self.strike && can_open {
                self.strike = true;
                self.prev = Some(d);
            } else {
                self.emit_str(&"~".repeat(n));
            }
            return;
        }

        let (want_bold, want_italic) = match n {
            1 => (false, true),
            2 => (true, false),
            3 => (true, true),
            _ => {
                self.emit_str(&d.to_string().repeat(n));
                return;
            }
        };
        let all_on = (!want_bold || self.bold) && (!want_italic || self.italic);
        let all_off = (!want_bold || !self.bold) && (!want_italic || !self.italic);

        if all_on && can_close {
            if want_bold {
                self.bold = false;
            }
            if want_italic {
                self.italic = false;
            }
            self.prev = Some(d);
        } else if all_off && can_open {
            if want_bold {
                self.bold = true;
            }
            if want_italic {
                self.italic = true;
            }
            self.prev = Some(d);
        } else {
            self.emit_str(&d.to_string().repeat(n));
        }
    }

    // ------------------------------------------------------------------
    // Tables
    // ------------------------------------------------------------------

    fn flush_table(&mut self) {
        if self.table.is_empty() {
            return;
        }
        let lines = std::mem::take(&mut self.table);
        // A table that opens the reply starts on its own line, clear of the
        // "the agent>" prefix the caller writes in front of the first output.
        let opens = !self.emitted && self.out.is_empty();
        // Handed out as written, for whoever draws it to lay out
        // (`lay_tables`).
        if self.kept_tables && is_table(&lines) {
            if opens {
                self.out.push('\n');
            }
            self.out.push(TABLE_OPEN);
            self.out.push_str(&lines.join(&TABLE_ROW.to_string()));
            self.out.push(TABLE_CLOSE);
            self.current_style.clear();
            self.line_dirty = false;
            return;
        }
        match lay_table(&lines, self.width) {
            Some(table) => {
                if opens {
                    self.out.push('\n');
                }
                self.out.push_str(&table);
            }
            // Without a |---| separator this isn't really a table: show it raw.
            None => {
                for line in &lines {
                    let mut plain = Self::inline_only();
                    let text = plain.push(line.trim_start()) + &plain.finish();
                    self.out.push_str(&text);
                    self.out.push('\n');
                }
            }
        }
        self.current_style.clear();
        self.line_dirty = false;
    }

    // ------------------------------------------------------------------
    // Output
    // ------------------------------------------------------------------

    fn style(&self) -> String {
        let mut s = String::from("\x1b[0;");
        s.push_str(match self.line_kind {
            LineKind::Body | LineKind::Hidden => BODY,
            LineKind::Heading(1) => HEADING_1,
            LineKind::Heading(_) => HEADING,
            LineKind::Quote => QUOTE,
            LineKind::Code => CODE,
            LineKind::FenceInfo => DECO,
        });
        if self.code {
            s.push(';');
            s.push_str(CODE);
        }
        if self.bold {
            s.push_str(";1");
        }
        if self.italic {
            s.push_str(";3");
        }
        if self.strike {
            s.push_str(";9");
        }
        s.push('m');
        s
    }

    fn emit_char(&mut self, c: char) {
        let style = self.style();
        if style != self.current_style {
            self.out.push_str(&style);
            self.current_style = style;
        }
        self.out.push(c);
        self.line_dirty = true;
        self.prev = Some(c);
    }

    fn emit_str(&mut self, s: &str) {
        for c in s.chars() {
            self.emit_char(c);
        }
    }

    /// Decoration added by the renderer (bullets, gutters, rules), drawn in
    /// its own style.
    fn emit_deco(&mut self, sgr: &str, s: &str) {
        let style = format!("\x1b[0;{sgr}m");
        self.out.push_str(&style);
        self.out.push_str(s);
        if !s.is_empty() {
            self.line_dirty = true;
        }
        self.current_style = style;
    }
}

// ----------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------

/// A table's lines as written, parsed: its rows' cells (the `|---|` line
/// left out), how many of them are the header's, and the columns' alignment.
/// No separator line: no header rows, and not a table.
fn table_rows(lines: &[String]) -> (Vec<Vec<String>>, usize, Vec<Align>) {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut aligns: Vec<Align> = Vec::new();
    let mut header_rows = 0;
    for line in lines {
        let cells = split_row(line);
        if header_rows == 0 && !rows.is_empty() && is_separator(&cells) {
            header_rows = rows.len();
            aligns = cells.iter().map(|c| alignment(c)).collect();
            continue;
        }
        rows.push(cells);
    }
    (rows, header_rows, aligns)
}

fn is_table(lines: &[String]) -> bool {
    table_rows(lines).1 > 0
}

/// A table's lines as written (`| a | b |`, its `|---|` line among them)
/// laid out to fit `width` columns (`None`: at its natural width), every
/// line of it ended. `None` when the lines are not a table.
fn lay_table(lines: &[String], width: Option<usize>) -> Option<String> {
    let (rows, header_rows, aligns) = table_rows(lines);
    if header_rows == 0 {
        return None;
    }
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let rendered: Vec<Vec<String>> = rows
        .iter()
        .enumerate()
        .map(|(i, row)| {
            (0..columns)
                .map(|col| {
                    let text = row.get(col).map(String::as_str).unwrap_or("");
                    let mut cell = MarkdownStream::inline_only();
                    if i < header_rows {
                        cell.line_kind = LineKind::Heading(2);
                    }
                    cell.push(text) + &cell.finish()
                })
                .collect()
        })
        .collect();

    let mut natural = vec![0usize; columns];
    let mut longest_word = vec![0usize; columns];
    for row in &rendered {
        for (col, cell) in row.iter().enumerate() {
            natural[col] = natural[col].max(visible_width(cell));
            longest_word[col] = longest_word[col].max(widest_word(cell));
        }
    }
    // Each column's least comfortable width: its longest word.
    let minimum: Vec<usize> = natural
        .iter()
        .zip(&longest_word)
        .map(|(&natural, &word)| natural.min(word.clamp(MIN_COLUMN, MAX_UNBROKEN_WORD)))
        .collect();

    // The last column stays free: a line that exactly fills the terminal
    // makes some terminals wrap early.
    let limit = width.map(|columns| columns.saturating_sub(1));
    let widths = match limit {
        None => natural,
        Some(limit) => match fit_columns(&natural, &minimum, limit) {
            Some(widths) => widths,
            None => return Some(records(&rendered, header_rows, limit)),
        },
    };

    let border = |left: &str, mid: &str, right: &str| -> String {
        let segments: Vec<String> = widths.iter().map(|w| "─".repeat(w + 2)).collect();
        format!("\x1b[0;{DECO}m{left}{}{right}{RESET}\n", segments.join(mid))
    };

    let mut out = border("┌", "┬", "┐");
    for (i, row) in rendered.iter().enumerate() {
        // Each cell wrapped to its column; the row is as tall as its
        // tallest cell.
        let cells: Vec<Vec<String>> = row.iter().enumerate().map(|(col, cell)| wrap_styled(cell, widths[col])).collect();
        let height = cells.iter().map(Vec::len).max().unwrap_or(1).max(1);
        for line in 0..height {
            out.push_str(&format!("\x1b[0;{DECO}m│{RESET}"));
            for (col, lines) in cells.iter().enumerate() {
                let cell = lines.get(line).map(String::as_str).unwrap_or("");
                let pad = widths[col].saturating_sub(visible_width(cell));
                let (left, right) = match aligns.get(col).copied().unwrap_or(Align::Left) {
                    Align::Left => (0, pad),
                    Align::Right => (pad, 0),
                    Align::Center => (pad / 2, pad - pad / 2),
                };
                out.push_str(&format!(" {}{cell}{RESET}{} \x1b[0;{DECO}m│{RESET}", " ".repeat(left), " ".repeat(right)));
            }
            out.push('\n');
        }
        if i + 1 == header_rows && rendered.len() > header_rows {
            out.push_str(&border("├", "┼", "┤"));
        }
    }
    out.push_str(&border("└", "┴", "┘"));
    Some(out)
}

/// `text` (a stream's output, its tables and images kept:
/// `MarkdownStream::keeping_tables`) with each table and inline image laid
/// out to fit `width` columns. Whoever draws the text calls this each time it
/// is drawn, so tables and images always fit the width and terminal
/// capabilities where they are shown.
pub fn lay_tables(text: &str, width: Option<usize>) -> std::borrow::Cow<'_, str> {
    if !text.contains(TABLE_OPEN) && !text.contains(IMAGE_OPEN) {
        return std::borrow::Cow::Borrowed(text);
    }
    let width = width.filter(|width| *width > 0);
    let mut out = String::with_capacity(text.len() * 2);
    let mut rest = text;
    while let Some((start, kind)) = next_kept_marker(rest) {
        out.push_str(&rest[..start]);
        match kind {
            TABLE_OPEN => {
                let after = &rest[start + TABLE_OPEN.len_utf8()..];
                let (table, tail) = match after.find(TABLE_CLOSE) {
                    Some(end) => (&after[..end], &after[end + TABLE_CLOSE.len_utf8()..]),
                    None => (after, ""),
                };
                let lines: Vec<String> = table.split(TABLE_ROW).map(str::to_string).collect();
                match lay_table(&lines, width) {
                    Some(table) => out.push_str(&table),
                    None => out.push_str(&lines.join("\n")),
                }
                rest = tail;
            }
            IMAGE_OPEN => {
                let after = &rest[start + IMAGE_OPEN.len_utf8()..];
                let (payload, tail) = match after.find(IMAGE_CLOSE) {
                    Some(end) => (&after[..end], &after[end + IMAGE_CLOSE.len_utf8()..]),
                    None => (after, ""),
                };
                let (alt, url) = payload.split_once(IMAGE_SEP).unwrap_or(("", payload));
                out.push_str(&crate::image_render::render_block(alt, url, width, None));
                rest = tail;
            }
            _ => unreachable!(),
        }
    }
    out.push_str(rest);
    std::borrow::Cow::Owned(out)
}

fn next_kept_marker(text: &str) -> Option<(usize, char)> {
    match (text.find(TABLE_OPEN), text.find(IMAGE_OPEN)) {
        (Some(t), Some(i)) => {
            if t < i {
                Some((t, TABLE_OPEN))
            } else {
                Some((i, IMAGE_OPEN))
            }
        }
        (Some(t), None) => Some((t, TABLE_OPEN)),
        (None, Some(i)) => Some((i, IMAGE_OPEN)),
        (None, None) => None,
    }
}

/// Split a markdown image destination `(<path> "title")` or `(path "title")`
/// into `(destination, optional_title)`.
fn parse_image_target(raw: &str) -> (&str, Option<&str>) {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('<')
        && let Some(end) = rest.find('>')
    {
        let dest = rest[..end].trim();
        let after = rest[end + 1..].trim();
        let title = strip_quotes(after);
        return (dest, title);
    }
    for quote in ['"', '\''] {
        if let Some(stripped) = trimmed.strip_suffix(quote)
            && let Some(open) = stripped.rfind(quote)
            && open > 0
            && stripped[..open].ends_with(char::is_whitespace)
        {
            let dest = stripped[..open].trim_end();
            let title = &stripped[open + 1..];
            if !dest.is_empty() {
                return (dest, (!title.is_empty()).then_some(title));
            }
        }
    }
    (trimmed, None)
}

fn strip_quotes(text: &str) -> Option<&str> {
    for quote in ['"', '\''] {
        if let Some(inner) = text.strip_prefix(quote).and_then(|s| s.strip_suffix(quote)) {
            return (!inner.is_empty()).then_some(inner);
        }
    }
    None
}

#[derive(Clone, Copy)]
enum Align {
    Left,
    Right,
    Center,
}

fn is_ordered_marker(marker: &str) -> bool {
    let Some(digits) = marker.strip_suffix('.').or_else(|| marker.strip_suffix(')')) else {
        return false;
    };
    !digits.is_empty() && digits.len() <= 9 && digits.chars().all(|c| c.is_ascii_digit())
}

fn split_row(line: &str) -> Vec<String> {
    let line = line.trim();
    let line = line.strip_prefix('|').unwrap_or(line);
    let line = match line.strip_suffix('|') {
        Some(rest) if !rest.ends_with('\\') => rest,
        _ => line,
    };
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cell.push('|');
                chars.next();
            }
            '|' => cells.push(std::mem::take(&mut cell).trim().to_string()),
            _ => cell.push(c),
        }
    }
    cells.push(cell.trim().to_string());
    cells
}

fn is_separator(cells: &[String]) -> bool {
    cells.iter().all(|c| {
        let c = c.trim();
        !c.is_empty() && c.contains('-') && c.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
    })
}

fn alignment(cell: &str) -> Align {
    let cell = cell.trim();
    match (cell.starts_with(':'), cell.ends_with(':')) {
        (true, true) => Align::Center,
        (false, true) => Align::Right,
        _ => Align::Left,
    }
}

/// Column widths for a table that must fit in `limit` terminal columns.
/// One that fits as written keeps its natural widths. One that does not is
/// made as short as the width allows: every column gets what its longest
/// cell needs to take the same number of lines (never less than its
/// `minimum`, its longest word), and what is left over goes where it saves
/// a line, the column taking the most lines first; so a column of long text
/// gets the room, and a short one that would wrap for nothing stays whole.
/// `None` when even the minimums do not fit: the table is better shown as
/// records.
fn fit_columns(natural: &[usize], minimum: &[usize], limit: usize) -> Option<Vec<usize>> {
    // "│" plus " cell │" for each column.
    let budget = limit.checked_sub(1 + 3 * natural.len())?;
    if natural.iter().sum::<usize>() <= budget {
        return Some(natural.to_vec());
    }
    // The widths at which no cell takes more than `lines` lines (about: a
    // line breaks at words).
    let for_lines = |lines: usize| -> Vec<usize> {
        natural.iter().zip(minimum).map(|(&want, &least)| want.div_ceil(lines).clamp(least.min(want), want)).collect()
    };
    let tallest = natural.iter().copied().max().unwrap_or(1).max(1);
    if for_lines(tallest).iter().sum::<usize>() > budget {
        return None;
    }
    // The fewest lines that fit.
    let (mut low, mut high) = (1, tallest);
    while low < high {
        let mid = (low + high) / 2;
        if for_lines(mid).iter().sum::<usize>() <= budget { high = mid } else { low = mid + 1 }
    }
    let mut widths = for_lines(low);
    let mut spare = budget - widths.iter().sum::<usize>();
    // What is left over, where it saves a line: the tallest column first,
    // then the one it costs least.
    loop {
        let saving = (0..widths.len())
            .filter_map(|column| {
                let lines = natural[column].div_ceil(widths[column].max(1));
                if lines <= 1 {
                    return None;
                }
                let more = natural[column].div_ceil(lines - 1).saturating_sub(widths[column]);
                (more > 0 && more <= spare).then_some((lines, std::cmp::Reverse(more), column))
            })
            .max();
        let Some((_, std::cmp::Reverse(more), column)) = saving else { break };
        widths[column] += more;
        spare -= more;
    }
    // The rest to the columns still wrapping, the tallest first: a little
    // more room breaks its lines at better places.
    while spare > 0 {
        let Some(column) = (0..widths.len()).filter(|&column| widths[column] < natural[column]).max_by_key(|&column| natural[column] * 1000 / widths[column].max(1)) else {
            break;
        };
        widths[column] += 1;
        spare -= 1;
    }
    Some(widths)
}

/// A character a long word may be broken after, when it has to be broken:
/// a name with hyphens, a path. (Not a dot or a comma: a number stays whole.)
fn breaks_after(c: char) -> bool {
    matches!(c, '-' | '/' | '_')
}

/// The widest a column must be for its words, ignoring styling: its widest
/// word, or for a word too long to keep whole (`MAX_UNBROKEN_WORD`), the
/// widest piece it breaks into (`breaks_after`).
fn widest_word(s: &str) -> usize {
    let mut widest = 0;
    // The word in progress, and its piece in progress; the word's widest
    // piece before that.
    let (mut word, mut piece, mut widest_piece) = (0, 0, 0);
    let mut end_word = |word: &mut usize, piece: &mut usize, widest_piece: &mut usize| {
        let needs = if *word > MAX_UNBROKEN_WORD { (*widest_piece).max(*piece) } else { *word };
        widest = widest.max(needs);
        (*word, *piece, *widest_piece) = (0, 0, 0);
    };
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => {
                for c in chars.by_ref() {
                    if c == 'm' {
                        break;
                    }
                }
            }
            ' ' => end_word(&mut word, &mut piece, &mut widest_piece),
            c => {
                let width = UnicodeWidthChar::width(c).unwrap_or(0);
                word += width;
                piece += width;
                if breaks_after(c) {
                    widest_piece = widest_piece.max(piece);
                    piece = 0;
                }
            }
        }
    }
    end_word(&mut word, &mut piece, &mut widest_piece);
    widest
}

/// A table too wide for the screen even with wrapped columns: each row as a
/// record, every cell under its column's header.
fn records(rendered: &[Vec<String>], header_rows: usize, limit: usize) -> String {
    let limit = limit.max(MIN_COLUMN);
    let rule = format!("\x1b[0;{DECO}m{}{RESET}\n", "─".repeat(limit.min(RULE_WIDTH)));
    let headers: &[String] = rendered.first().map(Vec::as_slice).unwrap_or(&[]);
    let body = rendered.get(header_rows..).unwrap_or(&[]);
    let mut out = String::new();
    let emit = |text: &str, out: &mut String| {
        // Continuation lines are indented under the first.
        for (n, line) in wrap_styled(text, limit.saturating_sub(2).max(1)).into_iter().enumerate() {
            out.push_str(if n == 0 { "" } else { "  " });
            out.push_str(&line);
            out.push_str(RESET);
            out.push('\n');
        }
    };
    if body.is_empty() {
        for header in headers {
            emit(header, &mut out);
        }
        return out;
    }
    for row in body {
        out.push_str(&rule);
        for (col, cell) in row.iter().enumerate() {
            let label = headers.get(col).map(String::as_str).unwrap_or("");
            emit(&format!("{label}{RESET}\x1b[0;{DECO}m:{RESET} {cell}"), &mut out);
        }
    }
    out.push_str(&rule);
    out
}

/// A whole document rendered as the page renders the agent's replies, in lines
/// fitted to `width` columns (each line closes its own styles), for a tab
/// that shows one: the projects tab's write-ups and reports. `text` is made
/// safe here.
pub fn render_lines(text: &str, width: usize) -> Vec<String> {
    render_lines_in(text, width, None)
}

/// Same as [`render_lines`], resolving relative markdown image paths against
/// `base_dir` (e.g. the folder holding the markdown file being previewed).
pub fn render_lines_in(text: &str, width: usize, base_dir: Option<&std::path::Path>) -> Vec<String> {
    let mut stream = MarkdownStream::new();
    stream.set_width(Some(width));
    stream.set_base_dir(base_dir.map(std::path::Path::to_path_buf));
    let mut out = stream.push(&crate::terminal::safe_text(text));
    out.push_str(&stream.finish());
    let mut lines = Vec::new();
    let mut style = String::new();
    for line in out.trim_end_matches('\n').split('\n') {
        // A style left open at the end of a line goes on into the next.
        let carried = format!("{style}{line}");
        let mut at = 0;
        while let Some(start) = carried[at..].find('\x1b') {
            let start = at + start;
            let Some(end) = carried[start..].find('m') else { break };
            style = carried[start..=start + end].to_string();
            at = start + end + 1;
        }
        if style == RESET || style.starts_with("\x1b[0m") {
            style.clear();
        }
        let wrapped = wrap_block(&carried, width);
        if wrapped.is_empty() {
            lines.push(String::new());
        }
        lines.extend(wrapped.into_iter().map(|line| format!("{line}{RESET}")));
    }
    lines
}

/// Word-wrap text carrying this module's SGR styling to `width` columns.
/// Words longer than a line are broken; a line that starts mid-span reopens
/// the style in force there, since the caller resets styles at line ends.
fn wrap_styled(text: &str, width: usize) -> Vec<String> {
    wrap_with(text, StyledWrap { width: width.max(1), ..StyledWrap::default() })
}

/// A rendered line wrapped as a block: its indentation kept, and the rows it
/// goes on to set under its text (past a list marker, behind a quote's bar).
fn wrap_block(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let plain = strip_styles(text);
    let indent = plain.chars().take_while(|c| *c == ' ').count();
    let rest = &plain[indent..];
    let digits = rest.chars().take_while(char::is_ascii_digit).count();
    let (mut hang, mut hang_width) = if rest.starts_with("│ ") && !rest.ends_with('│') {
        (format!("\x1b[0;{DECO}m│ "), indent + 2)
    } else if rest.starts_with("• ") {
        (String::new(), indent + 2)
    } else if digits > 0 && rest[digits..].starts_with(". ") {
        (String::new(), indent + digits + 2)
    } else {
        (String::new(), indent)
    };
    // Too deep for the width: the rows after start at the edge.
    if hang_width * 2 > width {
        (hang, hang_width) = (String::new(), 0);
    }
    if hang.is_empty() {
        hang = " ".repeat(hang_width);
    } else {
        hang.insert_str(0, &" ".repeat(indent));
    }
    wrap_with(text, StyledWrap { width, keep_indent: true, fresh: true, hang, hang_width, ..StyledWrap::default() })
}

/// `text` without the SGR sequences this module inserts.
fn strip_styles(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c == 'm' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn wrap_with(text: &str, mut wrap: StyledWrap) -> Vec<String> {
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => {
                let mut sequence = String::from(c);
                for c in chars.by_ref() {
                    sequence.push(c);
                    if c == 'm' {
                        break;
                    }
                }
                wrap.style(sequence);
            }
            ' ' => wrap.space(),
            c => wrap.char(c),
        }
    }
    wrap.finish()
}

#[derive(Default)]
struct StyledWrap {
    width: usize,
    lines: Vec<String>,
    line: String,
    line_width: usize,
    /// The last style sequence seen: what is in force at this point.
    style: String,
    word: String,
    word_width: usize,
    /// The style in force where `word` began.
    word_style: String,
    /// Spaces before `word`.
    gap: usize,
    /// Spaces at the start of the text are kept (`wrap_block`).
    keep_indent: bool,
    /// No word is on the line yet.
    fresh: bool,
    /// What a row the text goes on to starts with, and its width.
    hang: String,
    hang_width: usize,
}

impl StyledWrap {
    fn begin_word(&mut self) {
        if self.word.is_empty() {
            self.word_style = self.style.clone();
        }
    }

    fn style(&mut self, sequence: String) {
        self.begin_word();
        self.word.push_str(&sequence);
        self.style = sequence;
    }

    fn char(&mut self, c: char) {
        let width = UnicodeWidthChar::width(c).unwrap_or(0);
        // A word as wide as the line is broken: after a character it reads
        // well broken at (`breaks_after`), when it has one; else where it
        // fills the line.
        let room = self.width.saturating_sub(if self.fresh { self.line_width } else { self.hang_width }).max(1);
        if self.word_width > 0 && self.word_width + width > room {
            match self.last_break() {
                Some((at, head_width, style)) => {
                    let tail = self.word.split_off(at);
                    let tail_width = self.word_width - head_width;
                    self.word_width = head_width;
                    self.place();
                    self.word_style = style;
                    self.word = tail;
                    self.word_width = tail_width;
                }
                None => self.place(),
            }
        }
        self.begin_word();
        self.word.push(c);
        self.word_width += width;
    }

    /// Where the word in progress may be broken, nearest its end: the byte
    /// after a `breaks_after` character with more of the word after it, the
    /// width of what stands before, and the style in force there.
    fn last_break(&self) -> Option<(usize, usize, String)> {
        let mut found = None;
        let mut style = self.word_style.clone();
        let mut width = 0;
        let mut chars = self.word.char_indices();
        while let Some((at, c)) = chars.next() {
            if c == '\x1b' {
                let mut end = at + 1;
                for (index, c) in chars.by_ref() {
                    end = index + c.len_utf8();
                    if c == 'm' {
                        break;
                    }
                }
                style = self.word[at..end].to_string();
                continue;
            }
            width += UnicodeWidthChar::width(c).unwrap_or(0);
            let after = at + c.len_utf8();
            if breaks_after(c) && after < self.word.len() {
                found = Some((after, width, style.clone()));
            }
        }
        found
    }

    fn space(&mut self) {
        self.place();
        if self.keep_indent && self.fresh && self.lines.is_empty() {
            // Indentation: part of the line.
            self.line.push(' ');
            self.line_width += 1;
        } else {
            self.gap += 1;
        }
    }

    fn place(&mut self) {
        if self.word_width == 0 {
            // Styling only: it applies to whatever comes next.
            self.line.push_str(&self.word);
            self.word.clear();
            return;
        }
        let begun = if self.keep_indent { !self.fresh } else { self.line_width > 0 };
        if begun && self.line_width + self.gap + self.word_width > self.width {
            self.lines.push(std::mem::take(&mut self.line));
            self.line = format!("{}{}", self.hang, self.word_style);
            self.line_width = self.hang_width;
        } else if begun {
            self.line.extend(std::iter::repeat_n(' ', self.gap));
            self.line_width += self.gap;
        }
        self.fresh = false;
        self.line.push_str(&self.word);
        self.line_width += self.word_width;
        self.word.clear();
        self.word_width = 0;
        self.gap = 0;
    }

    fn finish(mut self) -> Vec<String> {
        self.place();
        if (self.line_width > 0 && !(self.keep_indent && self.fresh)) || self.lines.is_empty() {
            self.lines.push(self.line);
        }
        self.lines
    }
}

/// Display width ignoring the SGR sequences this module inserts.
fn visible_width(s: &str) -> usize {
    let mut width = 0;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c == 'm' {
                    break;
                }
            }
        } else {
            width += UnicodeWidthChar::width(c).unwrap_or(0);
        }
    }
    width
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Render in tiny chunks to exercise the streaming paths, then strip the
    /// SGR codes so assertions can look at the visible text.
    fn render(input: &str, chunk: usize) -> (String, String) {
        let mut md = MarkdownStream::new();
        let mut raw = String::new();
        let chars: Vec<char> = input.chars().collect();
        for piece in chars.chunks(chunk) {
            raw.push_str(&md.push(&piece.iter().collect::<String>()));
        }
        raw.push_str(&md.finish());
        (raw.clone(), strip(&raw))
    }

    fn strip(s: &str) -> String {
        let mut out = String::new();
        let mut chars = s.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for c in chars.by_ref() {
                    if c == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn unclosed_emphasis_does_not_leak_past_the_line() {
        for chunk in [1, usize::MAX] {
            let (raw, text) = render("an *open\nnext line\n", chunk);
            assert_eq!(text, "an open\nnext line\n");
            // Every character on the second line is drawn in plain body style.
            let second = &raw[raw.find('\n').unwrap()..];
            assert!(!second.contains(";3m"), "italic leaked: {second:?}");
        }
    }

    const WIDE: &str = "| Engine | Model | Quant | Prefill (tok/s) | Decode (tok/s) | Context | Notes |\n\
|---|---|---|---:|---:|---:|---|\n\
| ds41d | DeepSeek-V4.1-Flash-1017 | EXL3 2.7 bpw | 3012 | 101.4 | 262144 | experts on GPU, the rest paged from NVMe; steady over a long window |\n\
| vLLM | qwen38-nvfp4 | NVFP4 | 2200 | 64.0 | 131072 | baseline; falls off past 90k tokens |\n";

    fn table_at(width: usize) -> Vec<String> {
        let lines: Vec<String> = WIDE.lines().map(str::to_string).collect();
        strip(&lay_table(&lines, Some(width)).expect("a table")).lines().map(str::to_string).collect()
    }

    #[test]
    fn a_table_fits_the_width_it_is_laid_out_for_as_a_table() {
        for width in [190, 130, 100, 88, 80] {
            let rows = table_at(width);
            assert!(rows[0].starts_with('┌') && rows.last().unwrap().starts_with('└'), "{width}: {rows:#?}");
            for row in &rows {
                assert!(visible_width(row) < width, "{width}: {row:?}");
                // Every row is the table's: its borders line up.
                assert_eq!(visible_width(row), visible_width(&rows[0]), "{width}: {rows:#?}");
            }
        }
        // As written, when there is room.
        assert_eq!(table_at(190).len(), 6);
        // Too narrow for its columns: each row as a record, still in the width.
        let records = table_at(50);
        assert!(records.iter().any(|row| row.starts_with("Engine: ds41d")), "{records:#?}");
        assert!(records.iter().all(|row| visible_width(row) < 50), "{records:#?}");
    }

    #[test]
    fn a_narrow_table_gives_its_room_to_the_long_text() {
        let rows = table_at(88);
        // The notes take the room, so no row runs to many lines; the numbers
        // stay whole, and the long name breaks at its hyphens.
        assert!(rows.len() <= 14, "{rows:#?}");
        assert!(rows.iter().any(|row| row.contains("│ DeepSeek- ") || row.contains("│ DeepSeek-V4.1- ")), "{rows:#?}");
        assert!(rows.iter().any(|row| row.contains(" 262144 │")) && rows.iter().any(|row| row.contains(" 101.4 │")), "{rows:#?}");
        // A short column that would wrap for nothing is whole when the
        // width is there to give.
        let widths = fit_columns(&[4, 11, 80], &[4, 8, 12], 70).unwrap();
        assert_eq!(widths[..2], [4, 11], "{widths:?}");
        assert_eq!(widths.iter().sum::<usize>(), 70 - 1 - 9);
        assert_eq!(fit_columns(&[4, 11, 80], &[4, 8, 12], 30), None);
        assert_eq!(fit_columns(&[4, 11, 20], &[4, 8, 12], 70), Some(vec![4, 11, 20]));
    }

    #[test]
    fn a_kept_table_is_laid_out_where_it_is_drawn() {
        let markdown = format!("Before.\n\n{WIDE}\nAfter `it`.\n");
        for chunk in [1, 5, usize::MAX] {
            // Kept: the stream's output has the table as written, marked off.
            let mut kept = MarkdownStream::new().keeping_tables();
            let mut inline = MarkdownStream::new();
            inline.set_width(Some(90));
            let (mut held, mut laid) = (String::new(), String::new());
            let chars: Vec<char> = markdown.chars().collect();
            for piece in chars.chunks(chunk.min(chars.len())) {
                let piece: String = piece.iter().collect();
                held.push_str(&kept.push(&piece));
                laid.push_str(&inline.push(&piece));
            }
            held.push_str(&kept.finish());
            laid.push_str(&inline.finish());
            assert!(!held.contains('┌') && held.contains(TABLE_OPEN) && held.contains("| vLLM |"), "{held:?}");
            // Laid out for a width, it is what the stream would have written
            // for that width; for another, it fits that one.
            assert_eq!(strip(&lay_tables(&held, Some(90))), strip(&laid));
            let narrow = strip(&lay_tables(&held, Some(84)));
            assert!(narrow.lines().all(|row| visible_width(row) < 84) && narrow.contains('┬'), "{narrow}");
            assert!(narrow.starts_with("Before.\n\n┌") && narrow.ends_with("┘\n\nAfter it.\n"), "{narrow:?}");
        }
        // Text with no table in it is given back as it is.
        assert!(matches!(lay_tables("plain | text", Some(40)), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn a_long_word_breaks_where_it_reads_well() {
        let lines: Vec<String> = wrap_styled("see src/tabs/projects_tree.rs for it", 12).iter().map(|line| strip(line)).collect();
        assert_eq!(lines, ["see", "src/tabs/", "projects_", "tree.rs for", "it"]);
        // Nothing to break at: where it fills the line.
        let lines: Vec<String> = wrap_styled("abcdefghijklmnopqrstuvwxyz", 10).iter().map(|line| strip(line)).collect();
        assert_eq!(lines, ["abcdefghij", "klmnopqrst", "uvwxyz"]);
        // A word too long to keep whole needs its widest piece; a shorter one, itself.
        assert_eq!(widest_word("DeepSeek-V4.1-Flash-1017 and more"), 9);
        assert_eq!(widest_word("DeepSeek-V4.1-Flash-1017 and qwen38-nvfp4"), 12);
        assert_eq!(widest_word("262144 (tok/s)"), 7);
    }

    #[test]
    fn a_fenced_block_is_written_as_its_constants_say() {
        assert_eq!(FRAME_SGR, format!("\x1b[0;{DECO}m"));
        assert_eq!(CODE_SGR, format!("\x1b[0;{CODE}m"));
        for chunk in [1, 3, usize::MAX] {
            let (raw, text) = render("```sh\nls -l\n```\n", chunk);
            assert_eq!(text, "┌─ sh\nls -l\n└─\n");
            assert!(raw.contains(&format!("{FRAME_SGR}{FRAME_TOP}")), "{raw:?}");
            assert!(raw.contains(&format!("{CODE_SGR}l")), "{raw:?}");
            assert!(raw.contains(&format!("{FRAME_SGR}{FRAME_END}")), "{raw:?}");
        }
    }

    fn tiny_png_data_uri(w: u32, h: u32) -> String {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let mut img = image::RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(x, y, image::Rgba([(x * 20) as u8, (y * 30) as u8, 180, 255]));
            }
        }
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        format!("data:image/png;base64,{}", STANDARD.encode(buf.into_inner()))
    }

    #[test]
    fn markdown_images_stream_cleanly_in_direct_and_kept_modes() {
        let uri = tiny_png_data_uri(8, 6);
        let markdown = format!("Before.\n![demo]({uri})\n# Heading\n");
        for chunk in [1, 5, usize::MAX] {
            let mut kept = MarkdownStream::new().keeping_tables();
            let mut direct = MarkdownStream::new();
            direct.set_width(Some(60));
            let (mut held, mut laid) = (String::new(), String::new());
            let chars: Vec<char> = markdown.chars().collect();
            for piece in chars.chunks(chunk.min(chars.len())) {
                let piece: String = piece.iter().collect();
                held.push_str(&kept.push(&piece));
                laid.push_str(&direct.push(&piece));
            }
            held.push_str(&kept.finish());
            laid.push_str(&direct.finish());
            assert!(held.contains(IMAGE_OPEN) && held.contains(IMAGE_CLOSE), "{held:?}");
            let expanded = strip(&lay_tables(&held, Some(60)));
            let direct_plain = strip(&laid);
            assert_eq!(expanded, direct_plain);
            assert!(expanded.contains("[image] demo · 8×6"), "{expanded:?}");
            assert!(expanded.contains('▀'), "{expanded:?}");
            assert!(expanded.ends_with("Heading\n"), "{expanded:?}");
        }
    }

    #[test]
    fn exclamation_marks_and_escaped_images_stay_literal() {
        for chunk in [1, usize::MAX] {
            let (_, text) = render("Hi! **bold** and !**also** and \\![alt](x.png) and \\!\\[alt](x.png) and ![open\n", chunk);
            assert_eq!(text, "Hi! bold and !also and !alt (x.png) and ![alt](x.png) and ![open\n");
        }
    }

    #[test]
    fn image_inside_table_cell_stays_inline() {
        let uri = tiny_png_data_uri(8, 8);
        let md = format!("| Col |\n|---|\n| ![pic]({uri}) |\n");
        let (_, plain) = render(&md, 7);
        let rows: Vec<&str> = plain.lines().filter(|l| !l.is_empty()).collect();
        assert!(rows.first().unwrap().starts_with('┌'), "{rows:?}");
        assert!(rows.last().unwrap().starts_with('└'), "{rows:?}");
        assert!(plain.contains("[image: pic]"), "{plain:?}");
        assert!(!plain.contains("base64,"), "data URI must not dump raw base64 into table cell: {plain:?}");
        assert!(!plain.contains('▀'), "table cell image must stay single-line: {plain:?}");
    }
}
#[cfg(test)]
mod block_tests {
    use super::{render_lines, render_lines_in, strip_styles};

    fn plain(text: &str, width: usize) -> Vec<String> {
        render_lines(text, width).iter().map(|line| strip_styles(line)).collect()
    }

    #[test]
    fn rendered_lines_keep_their_indentation() {
        let text = "1. one\n   - nested\n     - deeper\n\n```rust\nfn main() {\n    body();\n}\n```\n";
        let lines = plain(text, 40);
        assert!(lines.contains(&"   • nested".to_string()), "{lines:?}");
        assert!(lines.contains(&"     • deeper".to_string()), "{lines:?}");
        assert!(lines.contains(&"    body();".to_string()), "{lines:?}");
    }

    #[test]
    fn a_wrapped_row_goes_on_under_its_text() {
        let lines = plain("- a bullet whose text is long enough to wrap\n\n> a quote that is long enough to wrap too\n", 24);
        assert_eq!(lines[0], "• a bullet whose text is");
        assert_eq!(lines[1], "  long enough to wrap");
        let quote: Vec<&String> = lines.iter().filter(|line| line.starts_with('│')).collect();
        assert!(quote.len() >= 2 && quote.iter().all(|line| line.starts_with("│ ")), "{lines:?}");
        assert!(lines.iter().all(|line| unicode_width::UnicodeWidthStr::width(line.as_str()) <= 24), "{lines:?}");
    }

    #[test]
    fn render_lines_in_resolves_relative_local_png() {
        let dir = std::env::temp_dir().join(format!("s0ma-md-img-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let img_path = dir.join("shot.png");
        let mut img = image::RgbaImage::new(10, 8);
        for p in img.pixels_mut() {
            *p = image::Rgba([80, 160, 240, 255]);
        }
        img.save(&img_path).unwrap();

        let rendered = render_lines_in("Look:\n![local](./shot.png \"title\")\nDone.\n", 36, Some(&dir));
        let _ = std::fs::remove_dir_all(&dir);
        let stripped: Vec<String> = rendered.iter().map(|l| strip_styles(l)).collect();
        assert!(stripped.iter().any(|l| l.contains("[image] local · 10×8")), "{stripped:?}");
        assert!(stripped.iter().any(|l| l.contains('▀')), "{stripped:?}");
        assert!(stripped.iter().all(|l| unicode_width::UnicodeWidthStr::width(l.as_str()) <= 36), "{stripped:?}");
    }
}
