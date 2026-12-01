//! Fenced code in the conversation, found where it is drawn: for a
//! right-click on a block, which copies it (`tabs.rs`).
//!
//! The page shows a block wrapped to the terminal's width and, collapsed,
//! hung in the gutter, so the rows it takes are not its text. A [`Scan`]
//! reads the entries on their way to a renderer that draws the conversation
//! aside, never to the screen: it keeps each block's text as it was written,
//! and puts a mark of no width on every line of the block. The rows cut from
//! that drawing still carry the marks ([`blocks`]), and are otherwise the
//! rows the page shows.
//!
//! Two kinds of block are read:
//! - in a reply, what the markdown renderer framed (`┌─ lang` … `└─`), known
//!   by the styles it writes them in, whatever the reply was cut into;
//! - in reasoning (shown expanded only), a raw fence: a line of three or more
//!   backticks or tildes, to the next such line.
//!
//! A block that never got its end (a reply stopped inside it) is read as far
//! as its code goes.

use super::{Detail, Entry};
use crate::markdown::{CODE_SGR, FRAME_END, FRAME_SGR, FRAME_TOP};

/// A mark begins with this; the block's number and `m` follow, then a reset
/// (so the rows after it do not carry it on).
const MARK: &str = "\x1b[9999;";
const RESET: &str = "\x1b[0m";

fn mark(block: usize) -> String {
    format!("{MARK}{block}m{RESET}")
}

/// A fenced block of the conversation as drawn: the rows it takes (its
/// frame's too), and its text as it was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeBlock {
    pub first: usize,
    pub last: usize,
    pub text: String,
}

/// Whose text a stream is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Reply,
    Thought,
}

/// The block being read.
struct Open {
    block: usize,
    /// How far its fence is indented: as much comes off each of its lines.
    indent: usize,
    /// In reasoning: the fence's character and how many opened it.
    fence: (char, usize),
}

/// One speaker's text, line by line.
#[derive(Default)]
struct Stream {
    /// The line in progress, as written.
    line: String,
    open: Option<Open>,
}

/// Reads the entries of a conversation for its fenced code.
#[derive(Default)]
pub struct Scan {
    /// Each block's lines, in the order the blocks begin.
    blocks: Vec<Vec<String>>,
    reply: Stream,
    thought: Stream,
}

impl Scan {
    /// `entry` with the lines of its blocks marked, when it has text that is
    /// read; `None`: drawn as it is.
    pub fn mark(&mut self, detail: Detail, entry: &Entry) -> Option<Entry> {
        match entry {
            Entry::Answer(text) => {
                self.thought.end(Kind::Thought, &mut self.blocks);
                Some(Entry::Answer(self.reply.feed(Kind::Reply, text, &mut self.blocks)))
            }
            // The last of a reply's text: the markdown renderer starts afresh.
            Entry::AnswerTail(text) => {
                self.thought.end(Kind::Thought, &mut self.blocks);
                let marked = self.reply.feed(Kind::Reply, text, &mut self.blocks);
                self.reply.end(Kind::Reply, &mut self.blocks);
                Some(Entry::AnswerTail(marked))
            }
            Entry::Reasoning(text) if detail == Detail::Expanded => {
                Some(Entry::Reasoning(self.thought.feed(Kind::Thought, text, &mut self.blocks)))
            }
            Entry::Turn => {
                self.reply.end(Kind::Reply, &mut self.blocks);
                self.thought.end(Kind::Thought, &mut self.blocks);
                None
            }
            // A reply that ended on a whole line ends with line breaks alone.
            Entry::Raw { text, operator: false } if text.trim().is_empty() => {
                self.reply.end(Kind::Reply, &mut self.blocks);
                self.thought.end(Kind::Thought, &mut self.blocks);
                None
            }
            // Someone else speaks, or a tool runs: the reasoning before is
            // over. A reply's text is told apart by its styles, so a line
            // that arrives in the middle of one (a notice, a status) leaves
            // the block being read as it is.
            Entry::Pass | Entry::Operator(_) | Entry::Raw { operator: true, .. } => {
                self.thought.end(Kind::Thought, &mut self.blocks);
                None
            }
            Entry::Status(message) if message.starts_with("[tool]") => {
                self.thought.end(Kind::Thought, &mut self.blocks);
                None
            }
            _ => None,
        }
    }

    /// Every block's text, in the order `mark` numbered them.
    pub fn finish(mut self) -> Vec<String> {
        self.reply.end(Kind::Reply, &mut self.blocks);
        self.thought.end(Kind::Thought, &mut self.blocks);
        self.blocks
            .into_iter()
            .map(|mut lines| {
                while lines.last().is_some_and(|line| line.trim().is_empty()) {
                    lines.pop();
                }
                lines.join("\n")
            })
            .collect()
    }
}

impl Stream {
    /// `text` with a mark at the end of every line that is a block's, and at
    /// its own end when it stops inside such a line.
    fn feed(&mut self, kind: Kind, text: &str, blocks: &mut Vec<Vec<String>>) -> String {
        let mut out = String::with_capacity(text.len() + 32);
        let mut rest = text;
        while let Some(at) = rest.find('\n') {
            self.line.push_str(&rest[..at]);
            out.push_str(&rest[..at]);
            let line = std::mem::take(&mut self.line);
            if let Some(block) = self.line_done(kind, &line, blocks) {
                out.push_str(&mark(block));
            }
            out.push('\n');
            rest = &rest[at + 1..];
        }
        self.line.push_str(rest);
        out.push_str(rest);
        if let Some(block) = self.in_block(kind) {
            out.push_str(&mark(block));
        }
        out
    }

    /// The speaker's text is over: the line in progress is its last, and a
    /// block still open ends there.
    fn end(&mut self, kind: Kind, blocks: &mut Vec<Vec<String>>) {
        let line = std::mem::take(&mut self.line);
        if !line.is_empty() {
            self.line_done(kind, &line, blocks);
        }
        self.open = None;
    }

    /// The block the line in progress belongs to, as far as it has come.
    fn in_block(&self, kind: Kind) -> Option<usize> {
        let open = self.open.as_ref()?;
        let line = self.line.trim_end_matches('\r');
        let its = match kind {
            Kind::Thought => !line.trim().is_empty(),
            Kind::Reply => {
                let spans = spans(line);
                is_end(&spans) || matches!(code_of(&spans), (text, true) if !text.is_empty())
            }
        };
        its.then_some(open.block)
    }

    /// A whole line: the block it belongs to, when it does.
    fn line_done(&mut self, kind: Kind, line: &str, blocks: &mut Vec<Vec<String>>) -> Option<usize> {
        let line = line.trim_end_matches('\r');
        match kind {
            Kind::Reply => self.reply_line(line, blocks),
            Kind::Thought => self.thought_line(line, blocks),
        }
    }

    fn reply_line(&mut self, line: &str, blocks: &mut Vec<Vec<String>>) -> Option<usize> {
        let spans = spans(line);
        // A frame's top begins a block wherever it stands: text before it on
        // the line is what an earlier pass stopped in.
        if let Some(at) = top_at(&spans) {
            self.rest_of_block(&spans[..at], blocks);
            let indent = spans[at].1.chars().take_while(|c| *c == ' ').count();
            blocks.push(Vec::new());
            let block = blocks.len() - 1;
            self.open = Some(Open { block, indent, fence: ('`', 3) });
            return Some(block);
        }
        let block = self.open.as_ref()?.block;
        if is_end(&spans) {
            self.open = None;
            return Some(block);
        }
        if let (text, true) = code_of(&spans) {
            self.push(&text, blocks);
            return Some(block);
        }
        // Not the block's: it ended without its frame's end.
        self.rest_of_block(&spans, blocks);
        None
    }

    /// The block being read ends before a line that is not all its own:
    /// what is code at the line's start (a line a pass stopped in) is its
    /// last.
    fn rest_of_block(&mut self, spans: &[(&str, &str)], blocks: &mut [Vec<String>]) {
        if self.open.is_some() {
            let (text, _) = code_of(spans);
            if !text.is_empty() {
                self.push(&text, blocks);
            }
        }
        self.open = None;
    }

    fn thought_line(&mut self, line: &str, blocks: &mut Vec<Vec<String>>) -> Option<usize> {
        let Some(open) = &self.open else {
            let text = line.trim_start();
            let fence = text.chars().next().filter(|c| matches!(c, '`' | '~'))?;
            let run = text.chars().take_while(|c| *c == fence).count();
            // Backticks after the fence on its line: code in a sentence.
            if run < 3 || (fence == '`' && text[run..].contains('`')) {
                return None;
            }
            blocks.push(Vec::new());
            let block = blocks.len() - 1;
            let indent = line.chars().take_while(|c| *c == ' ').count();
            self.open = Some(Open { block, indent, fence: (fence, run) });
            return Some(block);
        };
        let block = open.block;
        let (fence, run) = open.fence;
        let text = line.trim();
        if text.chars().count() >= run && text.chars().all(|c| c == fence) {
            self.open = None;
        } else {
            self.push(line, blocks);
        }
        Some(block)
    }

    /// A line of the block being read, without the fence's indentation.
    fn push(&mut self, line: &str, blocks: &mut [Vec<String>]) {
        let Some(open) = &self.open else { return };
        let indented = line.chars().take(open.indent).take_while(|c| *c == ' ').count();
        if let Some(lines) = blocks.get_mut(open.block) {
            lines.push(line[indented..].to_string());
        }
    }
}

/// A rendered line as the runs of text in it, each with the style it is
/// written in (the last colour sequence before it; none: "").
fn spans(line: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut style = "";
    let mut rest = line;
    while let Some(at) = rest.find('\x1b') {
        if at > 0 {
            out.push((style, &rest[..at]));
        }
        let sequence = &rest[at..];
        let end = match sequence.as_bytes().get(1) {
            Some(b'[') => sequence[2..].bytes().position(|byte| (0x40..=0x7e).contains(&byte)).map_or(sequence.len(), |end| end + 3),
            _ => 1,
        };
        style = &sequence[..end];
        rest = &sequence[end..];
    }
    if !rest.is_empty() {
        out.push((style, rest));
    }
    out
}

/// The run a block's frame begins at, when the line has one: the frame's
/// top in its style, alone or with the language after a space. (A table's
/// border goes on with more of the rule.)
fn top_at(spans: &[(&str, &str)]) -> Option<usize> {
    (0..spans.len()).rev().find(|&at| {
        let (style, text) = spans[at];
        let Some(after) = text.trim_start_matches(' ').strip_prefix(FRAME_TOP) else {
            return false;
        };
        let next = after.chars().next().or_else(|| spans[at + 1..].iter().find_map(|(_, text)| text.chars().next()));
        style == FRAME_SGR && next.is_none_or(|c| c == ' ')
    })
}

/// The line is a frame's end, and nothing else.
fn is_end(spans: &[(&str, &str)]) -> bool {
    let mut written = spans.iter().filter(|(_, text)| !text.trim().is_empty());
    matches!((written.next(), written.next()), (Some((style, text)), None) if *style == FRAME_SGR && text.trim() == FRAME_END)
}

/// The code a line begins with, and whether that is all of the line (a line
/// with nothing on it is).
fn code_of(spans: &[(&str, &str)]) -> (String, bool) {
    let code = spans.iter().take_while(|(style, _)| *style == CODE_SGR).count();
    let text: String = spans[..code].iter().map(|(_, text)| *text).collect();
    (text, spans[code..].iter().all(|(_, text)| text.is_empty()))
}

/// The blocks in `rows`, cut from text a [`Scan`] marked, with their `texts`
/// (`Scan::finish`): where each is drawn. One with no code, or none of its
/// lines in the rows, is left out.
pub fn blocks(rows: &[String], texts: Vec<String>) -> Vec<CodeBlock> {
    let mut found: Vec<Option<(usize, usize)>> = vec![None; texts.len()];
    for (index, row) in rows.iter().enumerate() {
        let mut rest = row.as_str();
        while let Some(at) = rest.find(MARK) {
            rest = &rest[at + MARK.len()..];
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            if let Ok(block) = rest[..digits].parse::<usize>()
                && let Some(slot) = found.get_mut(block)
            {
                *slot = Some((slot.map_or(index, |(first, _)| first), index));
            }
        }
    }
    found
        .into_iter()
        .zip(texts)
        .filter_map(|(rows, text)| {
            let (first, last) = rows?;
            (!text.trim().is_empty()).then_some(CodeBlock { first, last, text })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::markdown::MarkdownStream;
    use crate::transcript::{Out, Renderer};
    use std::time::Instant;

    /// A reply as the stream printer records it: styled a few characters at
    /// a time, what the renderer held back last as its tail, and the line
    /// breaks a finished reply ends with.
    fn reply(markdown: &str, chunk: usize) -> Vec<Entry> {
        let mut stream = MarkdownStream::new();
        let chars: Vec<char> = markdown.chars().collect();
        let mut entries: Vec<Entry> =
            chars.chunks(chunk).map(|piece| Entry::Answer(stream.push(&piece.iter().collect::<String>()))).collect();
        let tail = stream.finish();
        if !tail.is_empty() {
            entries.push(Entry::AnswerTail(tail));
        }
        entries.push(Entry::Raw { text: "\r\n\r\n".into(), operator: false });
        entries
    }

    fn visible(row: &str) -> String {
        spans(row).into_iter().map(|(_, text)| text).collect()
    }

    /// The conversation drawn `columns` wide, plain and marked: the plain
    /// rows' text, and the blocks found.
    fn drawn(detail: Detail, entries: &[Entry], columns: usize) -> (Vec<String>, Vec<CodeBlock>) {
        let at = Instant::now();
        let draw = |mut renderer: Renderer| {
            let mut text = String::new();
            let mut out = Out { text: &mut text, columns, wrapping: true };
            for entry in entries {
                renderer.apply(&mut out, at, at, entry);
            }
            renderer.finish(&mut out);
            (renderer.take_code(), crate::page::rows(&text, columns).rows)
        };
        let (_, plain) = draw(Renderer::new(detail, 3.8));
        let (texts, marked) = draw(Renderer::new(detail, 3.8).finding_code());
        let plain: Vec<String> = plain.iter().map(|row| visible(row)).collect();
        // The marks take no room: the rows are the page's.
        assert_eq!(marked.iter().map(|row| visible(row)).collect::<Vec<_>>(), plain);
        (plain, blocks(&marked, texts))
    }

    const CODE: &str = "fn main() {\n    let total = one_long_function_name(first_argument, second_argument) + another(third);\n\n    println!(\"{total}\");\n}";

    #[test]
    fn a_reply_s_block_is_found_whole_in_both_views_however_it_arrived() {
        let markdown = format!("Here it is:\n\n```rust\n{CODE}\n```\n\nThat is all.\n");
        for detail in [Detail::Collapsed, Detail::Expanded] {
            for chunk in [1, 3, 7, usize::MAX] {
                let mut entries = vec![Entry::Turn, Entry::Operator("show me".into()), Entry::Reasoning("thinking it over\n".into())];
                entries.extend(reply(&markdown, chunk.min(markdown.len())));
                let (rows, found) = drawn(detail, &entries, 48);
                assert_eq!(found.len(), 1, "{detail:?} {chunk}: {rows:#?}");
                let block = &found[0];
                // Wrapped on the page, and in the gutter collapsed; copied as written.
                assert_eq!(block.text, CODE, "{detail:?} {chunk}");
                assert_eq!(rows[block.first].trim(), "┌─ rust", "{detail:?} {chunk}: {rows:#?}");
                assert_eq!(rows[block.last].trim(), "└─", "{detail:?} {chunk}: {rows:#?}");
                assert!(block.last - block.first > 6, "the long line wraps: {rows:#?}");
                assert!(!rows[block.first - 1].contains("┌─") && rows[block.last + 1..].iter().any(|row| row.contains("That is all.")));
            }
        }
    }

    #[test]
    fn a_fence_in_reasoning_is_a_block_when_reasoning_is_shown() {
        let thought = "I could run this:\n```sh\ncd /tmp && ls -l\n```\nand then answer with `x` or ```y``` inline.\n";
        let mut entries = vec![Entry::Turn];
        // As it streams: cut anywhere.
        entries.extend(thought.as_bytes().chunks(5).map(|piece| Entry::Reasoning(String::from_utf8_lossy(piece).into_owned())));
        entries.extend(reply("Done:\n\n```\nok\n```\n", 4));
        let (rows, found) = drawn(Detail::Expanded, &entries, 60);
        assert_eq!(found.iter().map(|block| block.text.as_str()).collect::<Vec<_>>(), ["cd /tmp && ls -l", "ok"], "{rows:#?}");
        assert_eq!(rows[found[0].first].trim(), "```sh");
        assert_eq!(rows[found[0].last].trim(), "```");
        // Collapsed, the reasoning is not on the page: the reply's block alone.
        let (_, found) = drawn(Detail::Collapsed, &entries, 60);
        assert_eq!(found.iter().map(|block| block.text.as_str()).collect::<Vec<_>>(), ["ok"]);
    }

    #[test]
    fn a_reply_that_ends_in_a_block_and_one_that_begins_with_one() {
        let mut entries = vec![Entry::Turn];
        entries.extend(reply("First:\n\n```\none\n```", 2));
        // A tool runs between them; the first reply's entries end without a
        // line break after the frame.
        entries.pop();
        entries.push(Entry::Status("[tool] running: vm_exec, ls".into()));
        entries.extend(reply("```py\ntwo\n```\nand\n\n1. a step\n   ```sh\n   three\n     indented\n   ```\n", 5));
        for detail in [Detail::Collapsed, Detail::Expanded] {
            let (rows, found) = drawn(detail, &entries, 50);
            let texts: Vec<&str> = found.iter().map(|block| block.text.as_str()).collect();
            assert_eq!(texts, ["one", "two", "three\n  indented"], "{detail:?}: {rows:#?}");
            for block in &found {
                // (Expanded, a reply's first row has its name before it.)
                assert!(rows[block.first].contains("┌─") && rows[block.last].trim() == "└─", "{detail:?}: {rows:#?}");
            }
        }
    }

    #[test]
    fn a_block_cut_short_is_read_as_far_as_it_goes() {
        // Interrupted inside the fence, in the middle of a line.
        let mut stream = MarkdownStream::new();
        let mut entries = vec![Entry::Turn, Entry::Answer(stream.push("Run:\n\n```sh\nmake all\nmake inst"))];
        let tail = stream.finish();
        if !tail.is_empty() {
            entries.push(Entry::AnswerTail(tail));
        }
        entries.push(Entry::Raw { text: "\r\n".into(), operator: false });
        entries.push(Entry::Turn);
        entries.push(Entry::Operator("go on".into()));
        entries.extend(reply("Sorry, here is the rest.\n", 6));
        for detail in [Detail::Collapsed, Detail::Expanded] {
            let (rows, found) = drawn(detail, &entries, 50);
            assert_eq!(found.len(), 1, "{detail:?}: {rows:#?}");
            assert_eq!(found[0].text, "make all\nmake inst");
            assert_eq!(rows[found[0].last].trim(), "make inst", "{detail:?}: {rows:#?}");
        }
    }

    #[test]
    fn a_line_in_the_middle_of_a_block_leaves_it_whole() {
        let mut stream = MarkdownStream::new();
        let mut entries = vec![Entry::Turn, Entry::Answer(stream.push("```\nalpha\nbe"))];
        // A worker's notice arrives while the reply streams.
        entries.push(Entry::Status("[subagent 2] step 4".into()));
        entries.push(Entry::Notice { brief: "copy · done".into(), full: "[copy] done".into(), mark: crate::transcript::Mark::Work });
        entries.push(Entry::Answer(stream.push("ta\ngamma\n```\n")));
        entries.push(Entry::Raw { text: "\r\n\r\n".into(), operator: false });
        for detail in [Detail::Collapsed, Detail::Expanded] {
            let (rows, found) = drawn(detail, &entries, 50);
            assert_eq!(found.iter().map(|block| block.text.as_str()).collect::<Vec<_>>(), ["alpha\nbeta\ngamma"], "{detail:?}: {rows:#?}");
        }
    }

    #[test]
    fn a_table_and_boxes_in_text_are_not_blocks() {
        let markdown = "| a | b |\n|---|---|\n| 1 | 2 |\n\n┌─ not a frame\n└─\n\n> ┌─ quoted\n";
        let (rows, found) = drawn(Detail::Collapsed, &reply(markdown, 4), 60);
        assert!(found.is_empty(), "{rows:#?} {found:?}");
    }
}
