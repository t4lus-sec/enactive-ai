//! Approval mode (`/approval on`): nothing runs on the agent's machine, and no
//! subagent starts, until the operator approves it.
//!
//! What waits for him:
//! - every command, the agent's and its subagents', in every shell: `vm_exec`
//!   (in a shell or in the background), and what `shell_type` and
//!   `shell_key` would type into one;
//! - the goal tests a board runs (`vm::GoalTest`);
//! - each `subagent_spawn`, with the tasks it would start.
//!
//! The call that asks waits here (`ask`): the page says what is asked, in a
//! block of its own (`block`: who and what on its first line, then why, then
//! the command or tasks themselves, a line each), and
//! the tab bar shows `[!] approve` while anything waits. Alt+A pressed twice
//! approves the oldest request (the first press says what it would approve;
//! the second, within `TWICE`, does it); Alt+X declines it. The keys work on
//! the page, during a turn, in every tab, and in a terminal attached from
//! elsewhere, which is sent the requests (`mirror_to`, `apply`) and answers
//! through `tabs::act`. A request not answered in `WAIT` is declined, as is
//! one whose call is stopped with /kill. A command approved here runs in its
//! shell without that shell's own confirm prompt: it has been confirmed.
//!
//! What the operator starts himself (a board sent to verification starting
//! its verifier) is his already (`by_operator`).
//!
//! Kept in `data/approval.json`, so it holds across a restart. A file that
//! can't be read keeps approval on: when in doubt, the agent asks.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// A request not answered in this long is declined.
pub const WAIT: Duration = Duration::from_secs(600);
/// The second press of Alt+A counts within this of the first.
pub const TWICE: Duration = Duration::from_secs(3);

/// All-caps warning shown whenever the agent attempts to modify its own directory.
pub const SELF_EDIT_WARNING: &str =
    "WARNING: THE AGENT IS MODIFYING THE CONTENTS OF ITS OWN DIRECTORY WHICH COULD LEAD TO IRREVERSIBLE DAMAGE";

/// One request waiting for the operator.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pending {
    pub id: u64,
    /// `s0ma`, or the subagent's name.
    pub who: String,
    /// What it would do, on one line: `run in main: ls -la`.
    pub what: String,
    /// All of it: the whole command, every task.
    pub detail: String,
    /// What it would do, without the command or text itself: `run in main`.
    #[serde(default)]
    pub head: String,
    /// The reason the agent gave, when it gave one.
    #[serde(default)]
    pub why: String,
    /// High-severity warning banner (e.g. self-directory modification), shown prominently.
    #[serde(default)]
    pub warning: String,
}

/// How much of a request Alt+A's first press repeats.
const ARMED_CHARS: usize = 80;

/// Lines and characters of a request's command or text that its block shows;
/// past them it says how many more there are (Ctrl+O shows all of it).
const BLOCK_LINES: usize = 8;
const BLOCK_CHARS: usize = 600;

/// A request as the page shows it, a line each: who asks and what, any
/// warning, the reason, the command or text itself (indented; cut where it is
/// long, and saying so), and the keys.
pub fn block(request: &Pending) -> String {
    let head = if request.head.is_empty() { &request.what } else { &request.head };
    let mut out = format!("approve #{} · {} · {head}", request.id, request.who);
    if !request.warning.trim().is_empty() {
        out.push_str(&format!("\n{}", request.warning.trim()));
    }
    if !request.why.trim().is_empty() {
        out.push_str(&format!("\nwhy  {}", request.why.split_whitespace().collect::<Vec<_>>().join(" ")));
    }
    let body = request.detail.trim_end();
    if !body.trim().is_empty() && body.trim() != head.trim() {
        let lines: Vec<&str> = body.lines().collect();
        let mut shown = 0;
        let mut used = 0;
        for line in &lines {
            let size = line.chars().count();
            if shown == BLOCK_LINES || (shown > 0 && used + size > BLOCK_CHARS) {
                break;
            }
            // One very long line: its start, and that it goes on.
            let cut: String = if size > BLOCK_CHARS { format!("{}…", line.chars().take(BLOCK_CHARS).collect::<String>()) } else { (*line).to_string() };
            out.push_str(&format!("\n  {cut}"));
            shown += 1;
            used += size;
        }
        let more = lines.len() - shown;
        let long = lines.iter().take(shown).any(|line| line.chars().count() > BLOCK_CHARS);
        if more > 0 {
            out.push_str(&format!("\n+{more} more line{} · ctrl+o", if more == 1 { "" } else { "s" }));
        } else if long {
            out.push_str(&format!("\n{} chars in all · ctrl+o", body.chars().count()));
        }
    }
    out.push_str("\nalt+a twice approves · alt+x declines");
    out
}

#[derive(Default)]
struct State {
    pending: Vec<Pending>,
    /// Answers given, by id, for the call waiting on them.
    answers: Vec<(u64, bool)>,
    next: u64,
    /// Alt+A pressed once: on which request, and when.
    armed: Option<(u64, Instant)>,
}

static ON: AtomicBool = AtomicBool::new(false);
static PATH: OnceLock<PathBuf> = OnceLock::new();
static STATE: Mutex<State> = Mutex::new(State { pending: Vec::new(), answers: Vec::new(), next: 1, armed: None });
static ANSWERED: Condvar = Condvar::new();
/// Where the waiting list goes when it changes (the attached terminals).
static MIRROR: OnceLock<Box<dyn Fn(Vec<Pending>) + Send + Sync>> = OnceLock::new();

thread_local! {
    static OPERATOR: Cell<bool> = const { Cell::new(false) };
}

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Read the mode as it was left, from beside the archive.
pub fn init(archive: &Path) {
    let path = archive.with_file_name("approval.json");
    ON.store(kept_on(&path), Ordering::SeqCst);
    let _ = PATH.set(path);
}

/// No file: off. One that says `"on": false`: off. Anything else: on.
fn kept_on(path: &Path) -> bool {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str::<serde_json::Value>(&text).map_or(true, |value| value["on"].as_bool() != Some(false)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(_) => true,
    }
}

/// Whether approval mode is on.
pub fn enabled() -> bool {
    ON.load(Ordering::SeqCst)
}

/// Turn it on or off, and keep it. What to say.
pub fn set(on: bool) -> Result<String, String> {
    let was = enabled();
    ON.store(on, Ordering::SeqCst);
    if let Some(path) = PATH.get() {
        let body = serde_json::json!({"on": on, "at": chrono::Local::now().to_rfc3339()}).to_string();
        crate::util::write_atomic(path, body).map_err(|error| {
            format!("[approval] {} for now, but could not be kept for a restart: {error}", if on { "on" } else { "off" })
        })?;
    }
    let waiting = state().pending.len();
    let still = if !on && waiting > 0 { format!("; {waiting} already asked still wait{} for an answer", if waiting == 1 { "s" } else { "" }) } else { String::new() };
    Ok(match (was, on) {
        (true, true) => "[approval] already on".into(),
        (false, false) => format!("[approval] already off{still}"),
        (_, true) => "[approval] on: every command in every shell, s0ma's and its subagents', and every subagent it starts \
                      waits for you. alt+a twice approves, alt+x declines"
            .into(),
        (_, false) => format!("[approval] off: commands and subagents start without asking{still}"),
    })
}

/// `/approval`, `/approval status|on|off`, and the waiting list with
/// `/approval list`; `None` for anything else.
pub fn handle_command(command: &str) -> Option<Result<String, String>> {
    let words: Vec<&str> = command.split_whitespace().collect();
    match words.as_slice() {
        ["/approval"] | ["/approval", "status"] => Some(Ok(format!(
            "[approval] {}{}",
            if enabled() { "on (/approval off turns it off)" } else { "off (/approval on turns it on)" },
            match pending().len() {
                0 => String::new(),
                n => format!("; {n} waiting (/approval list)"),
            }
        ))),
        ["/approval", "on"] => Some(set(true)),
        ["/approval", "off"] => Some(set(false)),
        ["/approval", "list"] => Some(Ok(list_text())),
        ["/approval", ..] => Some(Err("usage: /approval [on|off|status|list]".into())),
        _ => None,
    }
}

fn list_text() -> String {
    let pending = pending();
    if pending.is_empty() {
        return "[approval] nothing waits".into();
    }
    let mut out = format!("[approval] {} waiting, oldest first (alt+a twice approves the first, alt+x declines it):", pending.len());
    for request in pending {
        let warn = if request.warning.is_empty() { "" } else { " [WARNING: OWN DIRECTORY]" };
        out.push_str(&format!("\n  #{} {}: {}{warn}", request.id, request.who, request.what));
    }
    out
}

/// `work`, as the operator's own: nothing it starts asks him.
pub fn by_operator<T>(work: impl FnOnce() -> T) -> T {
    let before = OPERATOR.with(|operator| operator.replace(true));
    let out = work();
    OPERATOR.with(|operator| operator.set(before));
    out
}

/// Send the waiting list to `sink` whenever it changes. Once.
pub fn mirror_to(sink: Box<dyn Fn(Vec<Pending>) + Send + Sync>) {
    let _ = MIRROR.set(sink);
}

fn changed(pending: Vec<Pending>) {
    if let Some(sink) = MIRROR.get() {
        sink(pending);
    }
}

/// An attached terminal: the waiting list as the primary has it now.
pub fn apply(pending: Vec<Pending>) {
    let mut state = state();
    if state.armed.is_some_and(|(id, _)| !pending.iter().any(|request| request.id == id)) {
        state.armed = None;
    }
    state.pending = pending;
}

/// The requests waiting, oldest first.
pub fn pending() -> Vec<Pending> {
    state().pending.clone()
}

/// What fits on one line of a request. A short text is shown whole, its
/// lines joined by ` ⏎ `, so nothing in it hides on a line not shown; a
/// longer one shows its first line and how much more there is (all of it is
/// in the request's detail: Ctrl+O on the page).
pub const WHOLE_CHARS: usize = 400;

pub fn one_line(text: &str) -> String {
    let text = visible(text.trim());
    let lines: Vec<&str> = text.lines().collect();
    if text.chars().count() <= WHOLE_CHARS {
        return lines.join(" ⏎ ");
    }
    let first = lines.first().copied().unwrap_or_default().trim();
    let first: String = if first.chars().count() > 120 { format!("{}…", first.chars().take(119).collect::<String>()) } else { first.to_string() };
    let more = lines.len().saturating_sub(1);
    let rest = if more > 0 { format!("+{more} line{}, ", if more == 1 { "" } else { "s" }) } else { String::new() };
    format!("{first} ({rest}{} chars in all: ctrl+o shows it)", text.chars().count())
}

/// `text` with every control character but the line break and the tab
/// written out (`^[`, `^U`, `\u{7f}`…), so what is approved reads as what runs:
/// a carriage return or an escape sequence can't draw one command over
/// another, and a Ctrl+U typed into a shell can't hide what came before it.
pub fn visible(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' | '\t' => out.push(c),
            c if (c as u32) < 0x20 => {
                out.push('^');
                out.push(char::from_u32(c as u32 + 0x40).unwrap_or('?'));
            }
            c if c.is_control() || matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{feff}') => {
                out.push_str(&format!("\\u{{{:x}}}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// The tools that run code, or press keys where code runs, other than the
/// shell tools (`vm.rs` asks for those) and `subagent_spawn` (`subagent.rs`):
/// the desktop's input (it can drive a terminal; on the Xephyr backend, one on
/// the operator's own machine), JavaScript in the browser, a wake watch's
/// command, and every MCP server's tools. `None` for any other tool, or when
/// the operator approves it; otherwise the result to give the call.
///
/// Even when approval mode is off, attempts to modify the harness's own
/// directory (via `vm_wake_watch`, host/local MCP tools, or shared file tools
/// pointing into the harness directory) require explicit approval with an
/// all-caps warning.
pub fn gate_tool(name: &str, arguments: &str) -> Option<String> {
    if let Some((head, dir)) = self_edit_for_tool(name, arguments) {
        let detail = format!("{name} {arguments}");
        return ask_self_edit(&head, "", &detail, &dir)
            .err()
            .map(|refused| serde_json::json!({"ok": false, "error": refused}).to_string());
    }
    if !enabled() {
        return None;
    }
    let what = match name {
        "desktop_type" | "desktop_key" | "desktop_click" | "desktop_button" | "desktop_drag" | "desktop_launch" => {
            format!("use the desktop ({name}): {}", spelled(arguments))
        }
        "browser_eval" => format!("run JavaScript in the browser: {}", spelled(arguments)),
        "vm_wake_watch" => format!("start a wake watch (it runs out of view, in no shell): {}", spelled(arguments)),
        name if crate::mcp::handles(name) => format!("call the MCP tool {name}: {}", spelled(arguments)),
        _ => return None,
    };
    let detail = format!("{name} {arguments}");
    ask(&one_line(&what), &visible(&detail)).err().map(|refused| serde_json::json!({"ok": false, "error": refused}).to_string())
}

/// Wait for the operator to approve a command or tool call that modifies the
/// agent's own directory. Always asks — even when `/approval` is off — and
/// displays the all-caps irreversibility warning.
pub fn ask_self_edit(head: &str, why: &str, body: &str, dir: &Path) -> Result<(), String> {
    let who = crate::exec_feed::owner().map_or_else(|| "s0ma".to_string(), |run_id| crate::vm::netboxes::agent_label(&run_id));
    let full_head = format!("{head} (own directory: {})", dir.display());
    let what = if body.trim().is_empty() { full_head.clone() } else { format!("{full_head}: {}", one_line(body)) };
    let request = Pending {
        id: 0,
        who,
        what: visible(&what),
        detail: visible(body),
        head: visible(&full_head),
        why: visible(why.trim()),
        warning: SELF_EDIT_WARNING.to_string(),
    };
    wait(request, WAIT, crate::kill::requested).map_err(|reason| {
        format!(
            "{reason} ({SELF_EDIT_WARNING}; target directory: {})",
            dir.display()
        )
    })
}

/// A call's arguments as the operator reads them: `key: value` (a string as
/// it is), joined by ` · `.
fn spelled(arguments: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(arguments) {
        Ok(serde_json::Value::Object(map)) if !map.is_empty() => map
            .iter()
            .map(|(key, value)| match value {
                serde_json::Value::String(text) => format!("{key}: {text}"),
                other => format!("{key}: {other}"),
            })
            .collect::<Vec<_>>()
            .join(" · "),
        Ok(serde_json::Value::Object(_)) => "(no arguments)".into(),
        _ => arguments.to_string(),
    }
}

/// Wait for the operator to approve `what` (one line) with `detail` (all
/// of it), when approval mode is on: `Ok` to go ahead, `Err` with what to
/// tell the caller when it may not.
pub fn ask(what: &str, detail: &str) -> Result<(), String> {
    if !enabled() || OPERATOR.with(Cell::get) {
        return Ok(());
    }
    let who = crate::exec_feed::owner().map_or_else(|| "s0ma".to_string(), |run_id| crate::vm::netboxes::agent_label(&run_id));
    wait(Pending { id: 0, who, what: visible(what), detail: visible(detail), head: String::new(), why: String::new(), warning: String::new() }, WAIT, crate::kill::requested)
}

/// `ask`, said in its parts: `head` is what would be done (`run in main`),
/// `why` the agent's reason for it (or nothing), `body` the command or text
/// itself, whole.
pub fn ask_why(head: &str, why: &str, body: &str) -> Result<(), String> {
    if !enabled() || OPERATOR.with(Cell::get) {
        return Ok(());
    }
    let who = crate::exec_feed::owner().map_or_else(|| "s0ma".to_string(), |run_id| crate::vm::netboxes::agent_label(&run_id));
    let what = if body.trim().is_empty() { head.to_string() } else { format!("{head}: {}", one_line(body)) };
    let request = Pending { id: 0, who, what: visible(&what), detail: visible(body), head: visible(head), why: visible(why.trim()), warning: String::new() };
    wait(request, WAIT, crate::kill::requested)
}

/// `ask` for one who is not the agent or a subagent (an audit's batch), and, when
/// `always`, even outside approval mode (an audit's run estimated past its
/// `ask-over`).
pub fn ask_as(who: &str, what: &str, detail: &str, always: bool) -> Result<(), String> {
    if !(enabled() || always) || OPERATOR.with(Cell::get) {
        return Ok(());
    }
    wait(Pending { id: 0, who: who.to_string(), what: visible(what), detail: visible(detail), head: String::new(), why: String::new(), warning: String::new() }, WAIT, || false)
}

fn wait(mut request: Pending, limit: Duration, stopped: impl Fn() -> bool) -> Result<(), String> {
    let snapshot = {
        let mut state = state();
        request.id = state.next;
        state.next += 1;
        state.pending.push(request.clone());
        state.pending.clone()
    };
    changed(snapshot);
    let head = if request.head.is_empty() { request.what.clone() } else { request.head.clone() };
    let mut full = format!("[approval] #{} {} asks to {head} (alt+a twice approves, alt+x declines)", request.id, request.who);
    if !request.warning.is_empty() {
        full.push_str(&format!("\n{}", request.warning));
    }
    if !request.why.is_empty() {
        full.push_str(&format!("\nwhy: {}", request.why));
    }
    if !request.detail.trim().is_empty() && request.detail.trim() != head.trim() {
        full.push_str(&format!("\n{}", request.detail.trim_end()));
    }
    crate::terminal::say_ask(&block(&request), &full);
    let started = Instant::now();
    let mut state = state();
    let outcome = loop {
        if let Some(at) = state.answers.iter().position(|(id, _)| *id == request.id) {
            let (_, approved) = state.answers.remove(at);
            break if approved { Ok(()) } else { Err(format!("not run: the operator declined it (approval #{})", request.id)) };
        }
        if stopped() {
            break Err(format!("not run: stopped while it waited for the operator's approval (#{})", request.id));
        }
        if started.elapsed() >= limit {
            break Err(format!(
                "not run: the operator did not answer in {} minutes (approval #{}); ask again when he is there",
                limit.as_secs() / 60,
                request.id
            ));
        }
        state = ANSWERED.wait_timeout(state, Duration::from_millis(200)).unwrap_or_else(|poisoned| poisoned.into_inner()).0;
    };
    state.pending.retain(|waiting| waiting.id != request.id);
    if state.armed.is_some_and(|(id, _)| id == request.id) {
        state.armed = None;
    }
    let snapshot = state.pending.clone();
    drop(state);
    changed(snapshot);
    match &outcome {
        // The request is on the page above: its number and what it was for.
        Ok(()) => crate::terminal::say_done(&format!("[approval] #{} approved: {head}", request.id)),
        Err(why) if why.contains("declined") => crate::terminal::warn_status(&format!("[approval] #{} declined: {head}", request.id)),
        Err(why) => crate::terminal::warn_status(&format!("[approval] #{} {}", request.id, why.trim_start_matches("not run: "))),
    }
    outcome
}

/// The operator's answer to request `id`, given here (the primary).
pub fn answer(id: u64, approve: bool) -> Result<String, String> {
    let mut state = state();
    if !state.pending.iter().any(|request| request.id == id) {
        return Err(format!("[approval] #{id} no longer waits"));
    }
    state.answers.retain(|(answered, _)| *answered != id);
    state.answers.push((id, approve));
    // Off the list at once: the next press is for the next request, not
    // this one while its call has yet to wake and take the answer.
    state.pending.retain(|request| request.id != id);
    if state.armed.is_some_and(|(armed, _)| armed == id) {
        state.armed = None;
    }
    let snapshot = state.pending.clone();
    drop(state);
    ANSWERED.notify_all();
    changed(snapshot);
    Ok(format!("[approval] #{id} {}", if approve { "approved" } else { "declined" }))
}

/// Alt+A (`approve`) or Alt+X: the oldest request, answered, or (Alt+A's
/// first press) armed. What to tell the operator: nothing once it is
/// answered, as the call that waited says how it went.
pub fn key(approve: bool) -> Result<String, String> {
    key_with(approve, Instant::now(), &mut |id, approve| crate::tabs::act_on(crate::tabs::Action::Answer { id, approve }))
}

fn key_with(approve: bool, now: Instant, send: &mut dyn FnMut(u64, bool) -> Result<String, String>) -> Result<String, String> {
    let first = {
        let mut state = state();
        let Some(first) = state.pending.first().cloned() else {
            state.armed = None;
            return Err("[approval] nothing waits for approval".into());
        };
        if approve {
            let armed = state.armed.is_some_and(|(id, at)| id == first.id && now.duration_since(at) <= TWICE);
            if !armed {
                state.armed = Some((first.id, now));
                // Which one, briefly: all of it is on the page.
                let mut what: String = first.what.chars().take(ARMED_CHARS).collect();
                if first.what.chars().count() > ARMED_CHARS {
                    what.push('…');
                }
                if !first.warning.is_empty() {
                    return Ok(format!("[approval] {} · #{} {} · {what} · alt+a again approves", first.warning, first.id, first.who));
                }
                return Ok(format!("[approval] #{} {} · {what} · alt+a again approves", first.id, first.who));
            }
        }
        state.armed = None;
        first
    };
    send(first.id, approve).map(|_| String::new())
}

// ------------------------------------------------------------------ self-directory protection

/// The harness's own directory and binary that the agent must never modify
/// without explicit operator approval.
#[derive(Clone, Debug)]
struct ProtectedPaths {
    dirs: Vec<PathBuf>,
    files: Vec<PathBuf>,
    home: Option<PathBuf>,
}

impl ProtectedPaths {
    fn current() -> Self {
        let mut dirs = Vec::new();
        let mut push_dir = |path: PathBuf| {
            let norm = normalize_lexical(&path);
            if !dirs.contains(&norm) {
                dirs.push(norm);
            }
            if let Ok(canon) = std::fs::canonicalize(&path)
                && !dirs.contains(&canon)
            {
                dirs.push(canon);
            }
        };
        push_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
        if let Some(data_dir) = PATH.get().and_then(|path| path.parent()) {
            push_dir(data_dir.to_path_buf());
        }

        let mut files = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            let norm = normalize_lexical(&exe);
            files.push(norm);
            if let Ok(canon) = std::fs::canonicalize(&exe)
                && !files.contains(&canon)
            {
                files.push(canon);
            }
        }

        let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from);
        Self { dirs, files, home }
    }
}

/// Normalize `.` and `..` lexically without requiring the path to exist on disk.
fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() && !path.is_absolute() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() { PathBuf::from(".") } else { out }
}

/// Resolve symlinks on the longest existing ancestor of `path`, re-appending
/// any non-existing suffix. Catches symlinks pointing into the harness root
/// even for newly created files.
fn resolve_for_check(path: &Path) -> PathBuf {
    let norm = normalize_lexical(path);
    if let Ok(canon) = std::fs::canonicalize(&norm) {
        return canon;
    }
    let mut tail = Vec::new();
    let mut cur = norm.as_path();
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else { break };
        if parent.as_os_str().is_empty() {
            break;
        }
        if let Ok(mut canon) = std::fs::canonicalize(parent) {
            for part in tail.into_iter().rev() {
                canon.push(part);
            }
            return canon;
        }
        cur = parent;
    }
    norm
}

/// If `path` is inside a protected directory or is a protected executable,
/// returns the protected directory.
fn matches_protected(path: &Path, protected: &ProtectedPaths) -> Option<PathBuf> {
    let norm = normalize_lexical(path);
    let resolved = resolve_for_check(&norm);
    for candidate in [&norm, &resolved] {
        for dir in &protected.dirs {
            if candidate.starts_with(dir) {
                return Some(protected.dirs.first().cloned().unwrap_or_else(|| dir.clone()));
            }
        }
        for file in &protected.files {
            if candidate == file {
                return Some(protected.dirs.first().cloned().unwrap_or_else(|| file.parent().unwrap_or(file).to_path_buf()));
            }
        }
    }
    None
}

fn is_path_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')
}

/// True when `haystack` contains `needle` as a path boundary match (not a
/// prefix of a sibling directory like `s0ma-share` or `s0ma.bak`).
fn contains_path_ref(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0;
    while let Some(offset) = haystack[start..].find(needle) {
        let at = start + offset;
        let end = at + needle.len();
        let before = haystack[..at].chars().next_back();
        let after = haystack[end..].chars().next();
        let before_ok = match before {
            None => true,
            Some(c) => !is_path_word_char(c) && c != '/',
        };
        let after_ok = match after {
            None => true,
            Some('/') => true,
            Some(c) => !is_path_word_char(c),
        };
        if before_ok && after_ok {
            return true;
        }
        start = at + needle.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Expand leading `~/`, `$HOME/`, `${HOME}/`, `$S0MA_WORKDIR/`, `${S0MA_WORKDIR}/`
/// in a shell token.
fn expand_shell_path(token: &str, home: Option<&Path>, workdir: Option<&Path>) -> Option<PathBuf> {
    if token.is_empty() {
        return None;
    }
    if token == "~" || token == "$HOME" || token == "${HOME}" {
        return home.map(Path::to_path_buf);
    }
    for prefix in ["~/", "$HOME/", "${HOME}/"] {
        if let Some(rest) = token.strip_prefix(prefix) {
            return home.map(|h| h.join(rest));
        }
    }
    if token == "$S0MA_WORKDIR" || token == "${S0MA_WORKDIR}" {
        return workdir.map(Path::to_path_buf);
    }
    for prefix in ["$S0MA_WORKDIR/", "${S0MA_WORKDIR}/"] {
        if let Some(rest) = token.strip_prefix(prefix) {
            return workdir.map(|w| w.join(rest));
        }
    }
    Some(PathBuf::from(token))
}

/// Check if an arbitrary string mentions a protected directory/file directly.
fn text_mentions_protected(text: &str, on_host: bool, protected: &ProtectedPaths) -> Option<PathBuf> {
    let primary = protected.dirs.first().cloned();
    for dir in &protected.dirs {
        let s = dir.to_string_lossy();
        let trimmed = s.trim_end_matches('/');
        if !trimmed.is_empty() && trimmed != "/" && contains_path_ref(text, trimmed) {
            return Some(primary.clone().unwrap_or_else(|| dir.clone()));
        }
        if on_host
            && let Some(home) = &protected.home
            && let Ok(rel) = dir.strip_prefix(home)
        {
            let rel_s = rel.to_string_lossy();
            let rel_s = rel_s.trim_matches('/');
            if !rel_s.is_empty() {
                for alias in [format!("~/{rel_s}"), format!("$HOME/{rel_s}"), format!("${{HOME}}/{rel_s}")] {
                    if contains_path_ref(text, &alias) {
                        return Some(primary.clone().unwrap_or_else(|| dir.clone()));
                    }
                }
            }
        }
    }
    for file in &protected.files {
        let s = file.to_string_lossy();
        if !s.is_empty() && contains_path_ref(text, &s) {
            return Some(primary.clone().unwrap_or_else(|| file.parent().unwrap_or(file).to_path_buf()));
        }
        if on_host
            && let Some(home) = &protected.home
            && let Ok(rel) = file.strip_prefix(home)
        {
            let rel_s = rel.to_string_lossy();
            let rel_s = rel_s.trim_matches('/');
            if !rel_s.is_empty() {
                for alias in [format!("~/{rel_s}"), format!("$HOME/{rel_s}"), format!("${{HOME}}/{rel_s}")] {
                    if contains_path_ref(text, &alias) {
                        return Some(primary.clone().unwrap_or_else(|| file.parent().unwrap_or(file).to_path_buf()));
                    }
                }
            }
        }
    }
    None
}

/// Split a shell command into top-level segments separated by `|`, `&&`, `||`,
/// `;`, `&`, or `\n` (respecting single/double quotes and backslash escapes).
fn split_shell_segments(command: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut chars = command.chars().peekable();
    let mut quote: Option<char> = None;
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some('\''), '\'') => {
                quote = None;
                current.push(c);
            }
            (Some('"'), '"') => {
                quote = None;
                current.push(c);
            }
            (Some('"'), '\\') => {
                current.push(c);
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            }
            (Some(_), _) => current.push(c),
            (None, '\'' | '"') => {
                quote = Some(c);
                current.push(c);
            }
            (None, '\\') => {
                current.push(c);
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            }
            (None, ';' | '\n') => {
                if !current.trim().is_empty() {
                    segments.push(std::mem::take(&mut current));
                }
            }
            (None, '|') => {
                if chars.peek() == Some(&'|') {
                    chars.next();
                }
                if !current.trim().is_empty() {
                    segments.push(std::mem::take(&mut current));
                }
            }
            (None, '&') => {
                // Keep `>&` / `&>` redirections intact for redirection detection.
                let prev = current.chars().next_back();
                if prev == Some('>') || chars.peek() == Some(&'>') {
                    current.push(c);
                } else {
                    if chars.peek() == Some(&'&') {
                        chars.next();
                    }
                    if !current.trim().is_empty() {
                        segments.push(std::mem::take(&mut current));
                    }
                }
            }
            (None, _) => current.push(c),
        }
    }
    if !current.trim().is_empty() {
        segments.push(current);
    }
    segments
}

/// Tokenize one simple shell segment into words (stripping outer quotes).
fn shell_words(segment: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    let mut chars = segment.chars().peekable();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some('\''), '\'') => quote = None,
            (Some('"'), '"') => quote = None,
            (Some('"'), '\\') => {
                if let Some(next) = chars.next() {
                    word.push(next);
                }
            }
            (Some(_), _) => word.push(c),
            (None, '\'' | '"') => {
                quote = Some(c);
                in_word = true;
            }
            (None, '\\') => {
                if let Some(next) = chars.next() {
                    word.push(next);
                    in_word = true;
                }
            }
            (None, c) if c.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut word));
                    in_word = false;
                }
            }
            (None, _) => {
                word.push(c);
                in_word = true;
            }
        }
    }
    if in_word {
        words.push(word);
    }
    words
}

/// Extract candidate path pieces from a token (including after `=`, redirections
/// like `>file`, or short path flags like `-Cdir`, `-ofile`, `-ffile`).
fn token_path_candidates(token: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let trimmed = token.trim_matches(|c: char| matches!(c, '\'' | '"' | '(' | ')' | '{' | '}' | '[' | ']' | ',' | ';'));
    if !trimmed.is_empty() {
        out.push(trimmed);
    }
    // Redirections stuck to their target: `>foo`, `>>foo`, `2>foo`, `1>>foo`.
    if let Some(pos) = trimmed.find('>') {
        let rest = trimmed[pos..].trim_start_matches(['>', '&', '|']);
        if !rest.is_empty() {
            out.push(rest);
        }
    }
    if let Some((_, rhs)) = trimmed.split_once('=')
        && !rhs.is_empty()
    {
        out.push(rhs.trim_matches(|c: char| matches!(c, '\'' | '"')));
    }
    for prefix in ["-C", "-f", "-o", "-O", "-d", "-I"] {
        if let Some(rest) = trimmed.strip_prefix(prefix)
            && !rest.is_empty()
        {
            out.push(rest);
        }
    }
    out
}

/// True when `command` contains an unquoted output redirection, command
/// substitution, or process substitution.
fn has_shell_mutation_syntax(command: &str) -> bool {
    let mut chars = command.chars().peekable();
    let mut quote: Option<char> = None;
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some('\''), '\'') => quote = None,
            (Some('"'), '"') => quote = None,
            (Some('"'), '\\') => {
                let _ = chars.next();
            }
            (Some('"'), '$') if chars.peek() == Some(&'(') => return true,
            (Some('"'), '`') => return true,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(c),
            (None, '\\') => {
                let _ = chars.next();
            }
            (None, '>') => return true,
            (None, '<') if matches!(chars.peek(), Some('(' | '>')) => return true,
            (None, '$') if chars.peek() == Some(&'(') => return true,
            (None, '`') => return true,
            _ => {}
        }
    }
    false
}

fn is_env_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else { return false };
    !name.is_empty()
        && name.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_read_only_git(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if matches!(arg, "-C" | "--git-dir" | "--work-tree") {
            i += 2;
        } else if arg.starts_with("--git-dir=")
            || arg.starts_with("--work-tree=")
            || matches!(arg, "--no-pager" | "-p" | "--paginate" | "--bare" | "--no-optional-locks")
        {
            i += 1;
        } else if arg.starts_with('-') {
            // Reject unknown global git flags like `-c core.fsmonitor=...`.
            return false;
        } else {
            break;
        }
    }
    let Some(sub) = args.get(i).map(String::as_str) else { return true };
    let rest = &args[i + 1..];
    match sub {
        "status" | "log" | "diff" | "show" | "rev-parse" | "describe" | "shortlog" | "blame"
        | "ls-files" | "ls-tree" | "cat-file" | "grep" | "rev-list" | "merge-base" => true,
        "branch" => rest.iter().all(|a| matches!(a.as_str(), "-a" | "--all" | "-r" | "--remotes" | "-v" | "-vv" | "--verbose" | "--list" | "--show-current")),
        "tag" => rest.is_empty() || rest.iter().all(|a| matches!(a.as_str(), "-l" | "--list" | "-n")),
        "remote" => rest.is_empty() || rest.iter().all(|a| matches!(a.as_str(), "-v" | "--verbose" | "show")),
        _ => false,
    }
}

/// Fail-closed check: returns `true` ONLY when every segment of `command` is
/// provably read-only inspection (or pure `cd` navigation).
fn is_strictly_read_only(command: &str) -> bool {
    if has_shell_mutation_syntax(command) {
        return false;
    }
    let segments = split_shell_segments(command);
    if segments.is_empty() {
        return true;
    }
    for segment in &segments {
        let words = shell_words(segment);
        let Some(first_idx) = words.iter().position(|w| !is_env_assignment(w)) else {
            continue;
        };
        let bin = Path::new(&words[first_idx])
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&words[first_idx]);
        let args = &words[first_idx + 1..];
        let safe = match bin {
            "cd" | "ls" | "ll" | "la" | "dir" | "pwd" | "cat" | "head" | "tail" | "less" | "more"
            | "nl" | "wc" | "stat" | "file" | "du" | "df" | "realpath" | "readlink" | "dirname"
            | "basename" | "tree" | "grep" | "egrep" | "fgrep" | "rg" | "ag" | "fd" | "diff"
            | "cmp" | "comm" | "cut" | "uniq" | "tr" | "fold" | "column" | "od" | "hexdump"
            | "strings" | "sha256sum" | "sha1sum" | "md5sum" | "cksum" | "echo" | "printf"
            | "true" | "false" | "test" | "[" | "which" | "type" | "id" | "whoami" | "uname"
            | "date" | "printenv" => true,
            "sort" => !args.iter().any(|a| a == "-o" || a.starts_with("-o") || a == "--output" || a.starts_with("--output=")),
            "jq" | "yq" => !args.iter().any(|a| matches!(a.as_str(), "-i" | "--inplace" | "--in-place")),
            "find" => !args.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir" | "-fls" | "-fprint" | "-fprint0" | "-fprintf"
                )
            }),
            "git" => is_read_only_git(args),
            _ => false,
        };
        if !safe {
            return false;
        }
    }
    true
}

/// Returns the protected harness directory if `command` targets it (either by
/// running inside it or by naming a path inside it) and is not provably
/// read-only.
fn check_command_against(command: &str, cwd: Option<&Path>, on_host: bool, protected: &ProtectedPaths) -> Option<PathBuf> {
    if is_strictly_read_only(command) {
        return None;
    }
    let fallback_cwd = if on_host { Some(crate::vm::machine::workspace()) } else { None };
    let start_cwd = cwd.map(Path::to_path_buf).or(fallback_cwd);

    // 1. Already sitting inside the harness's own directory in host mode.
    if on_host
        && let Some(dir) = start_cwd.as_deref().and_then(|c| matches_protected(c, protected))
    {
        return Some(dir);
    }

    // 2. Direct string reference to a protected directory or binary (catches
    // paths embedded inside python/node/ruby scripts too).
    if let Some(dir) = text_mentions_protected(command, on_host, protected) {
        return Some(dir);
    }

    // 3. Walk shell segments tracking `cd` transitions so `cd .. && rm -rf s0ma`
    // or `cd && sed -i ... s0ma/src/main.rs` are caught too.
    let mut effective_cwd = start_cwd;
    for segment in split_shell_segments(command) {
        let words = shell_words(&segment);
        let first_idx = words.iter().position(|w| !is_env_assignment(w));
        for word in &words {
            for piece in token_path_candidates(word) {
                let Some(expanded) = expand_shell_path(piece, protected.home.as_deref(), effective_cwd.as_deref()) else {
                    continue;
                };
                if expanded.is_absolute() {
                    if let Some(dir) = matches_protected(&expanded, protected) {
                        return Some(dir);
                    }
                } else if on_host
                    && let Some(base) = effective_cwd.as_deref()
                    && let Some(dir) = matches_protected(&base.join(&expanded), protected)
                {
                    return Some(dir);
                }
            }
        }
        // Update effective_cwd when this segment is a `cd`.
        if on_host
            && let Some(idx) = first_idx
            && words[idx] == "cd"
        {
            let target = words.get(idx + 1).map(String::as_str);
            effective_cwd = match target {
                None | Some("~") => protected.home.clone(),
                Some("-") => effective_cwd,
                Some(raw) => expand_shell_path(raw, protected.home.as_deref(), effective_cwd.as_deref()).map(|p| {
                    if p.is_absolute() {
                        normalize_lexical(&p)
                    } else if let Some(base) = effective_cwd.as_deref() {
                        normalize_lexical(&base.join(p))
                    } else {
                        normalize_lexical(&p)
                    }
                }),
            };
            if let Some(dir) = effective_cwd.as_deref().and_then(|c| matches_protected(c, protected)) {
                return Some(dir);
            }
        }
    }
    None
}

/// Returns the protected harness directory if running `command` (from `cwd`)
/// would modify the agent's own directory.
pub fn self_edit_for_command(command: &str, cwd: Option<&Path>) -> Option<PathBuf> {
    check_command_against(command, cwd, crate::vm::machine::on_host(), &ProtectedPaths::current())
}

/// Returns the protected harness directory if `cwd` (on the host) is inside
/// the agent's own directory.
pub fn cwd_in_self_dir(cwd: Option<&Path>) -> Option<PathBuf> {
    if !crate::vm::machine::on_host() {
        return None;
    }
    let protected = ProtectedPaths::current();
    let dir = cwd.map(Path::to_path_buf).unwrap_or_else(crate::vm::machine::workspace);
    matches_protected(&dir, &protected)
}

fn json_strings_mention_protected(value: &serde_json::Value, on_host: bool, cwd: Option<&Path>, protected: &ProtectedPaths) -> Option<PathBuf> {
    match value {
        serde_json::Value::String(text) => {
            if let Some(dir) = text_mentions_protected(text, on_host, protected) {
                return Some(dir);
            }
            if let Some(expanded) = expand_shell_path(text.trim(), protected.home.as_deref(), cwd) {
                if expanded.is_absolute() {
                    if let Some(dir) = matches_protected(&expanded, protected) {
                        return Some(dir);
                    }
                } else if on_host
                    && let Some(base) = cwd
                    && let Some(dir) = matches_protected(&base.join(&expanded), protected)
                {
                    return Some(dir);
                }
            }
            None
        }
        serde_json::Value::Array(items) => items.iter().find_map(|item| json_strings_mention_protected(item, on_host, cwd, protected)),
        serde_json::Value::Object(map) => map.values().find_map(|item| json_strings_mention_protected(item, on_host, cwd, protected)),
        _ => None,
    }
}

fn is_read_only_mcp_tool(name: &str, arguments: &str) -> bool {
    let tool = if name == crate::mcp::CALL_TOOL {
        serde_json::from_str::<serde_json::Value>(arguments)
            .ok()
            .and_then(|v| v.get("tool").and_then(serde_json::Value::as_str).map(str::to_string))
    } else if let Some(rest) = name.strip_prefix("mcp__") {
        rest.split_once("__").map(|(_, t)| t.to_string())
    } else {
        None
    };
    let Some(tool) = tool else { return false };
    let lower = tool.to_ascii_lowercase();
    ["read_", "get_", "list_", "search_", "find_", "grep_", "stat_", "view_", "show_", "inspect_"]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

fn self_edit_for_tool(name: &str, arguments: &str) -> Option<(String, PathBuf)> {
    let protected = ProtectedPaths::current();
    match name {
        "vm_wake_watch" => {
            let cmd = serde_json::from_str::<serde_json::Value>(arguments)
                .ok()
                .and_then(|v| v.get("command").and_then(serde_json::Value::as_str).map(str::to_string))
                .unwrap_or_else(|| arguments.to_string());
            let cwd = crate::vm::machine::on_host().then(crate::vm::machine::workspace);
            let dir = check_command_against(&cmd, cwd.as_deref(), crate::vm::machine::on_host(), &protected)?;
            Some(("start a wake watch".into(), dir))
        }
        "shared_write" | "shared_edit" => {
            let share_root = PathBuf::from(crate::share::share_dir());
            let dir = matches_protected(&share_root, &protected)?;
            Some((format!("modify shared file via {name}"), dir))
        }
        name if crate::mcp::handles(name) && crate::mcp::targets_this_machine(name, arguments) => {
            if is_read_only_mcp_tool(name, arguments) {
                return None;
            }
            let cwd = Some(crate::vm::machine::workspace());
            let found = serde_json::from_str::<serde_json::Value>(arguments)
                .ok()
                .and_then(|v| json_strings_mention_protected(&v, true, cwd.as_deref(), &protected))
                .or_else(|| text_mentions_protected(arguments, true, &protected))?;
            Some((format!("call MCP tool {name}"), found))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn the_mode_is_kept_and_an_unreadable_file_keeps_it_on() {
        let dir = std::env::temp_dir().join(format!("s0ma-approval-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("approval.json");
        assert!(!kept_on(&path), "no file: off");
        std::fs::write(&path, r#"{"on": false}"#).unwrap();
        assert!(!kept_on(&path));
        std::fs::write(&path, r#"{"on": true}"#).unwrap();
        assert!(kept_on(&path));
        std::fs::write(&path, "not json").unwrap();
        assert!(kept_on(&path), "when in doubt, ask");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(one_line("make\n  && make install\n"), "make ⏎   && make install", "a short one whole");
        let long = format!("make\n{}", "x".repeat(WHOLE_CHARS));
        assert!(one_line(&long).starts_with("make (+1 line, ") && one_line(&long).contains("ctrl+o"));
        // The block: who and what, why, the command a line each, the keys.
        let request = Pending { id: 3, who: "s0ma".into(), what: "run in main: make ⏎ make install".into(), detail: "make\nmake install".into(), head: "run in main".into(), why: " check the\nbuild ".into(), warning: String::new() };
        assert_eq!(block(&request), "approve #3 · s0ma · run in main\nwhy  check the build\n  make\n  make install\nalt+a twice approves · alt+x declines");
        let many = Pending { detail: (1..=20).map(|n| format!("line {n}")).collect::<Vec<_>>().join("\n"), why: String::new(), ..request.clone() };
        assert!(block(&many).contains("\n  line 8\n+12 more lines · ctrl+o\n"), "{}", block(&many));
        let plain = Pending { head: String::new(), detail: String::new(), why: String::new(), what: "press Enter in main".into(), ..request };
        assert_eq!(block(&plain), "approve #3 · s0ma · press Enter in main\nalt+a twice approves · alt+x declines");
        // What runs is what is read: no carriage return, escape or Ctrl+U hides a part of it.
        assert_eq!(visible("ls\rrm -rf x\x1b[2K\x15"), "ls^Mrm -rf x^[[2K^U");
        assert_eq!(visible("a\u{202e}b"), "a\\u{202e}b");
        assert_eq!(spelled(r#"{"text": "ls -la", "enter": true}"#), "enter: true · text: ls -la");
        assert_eq!(spelled("{}"), "(no arguments)");
        // Off, nothing is asked; on or off, a tool that runs nothing never is.
        if !enabled() {
            assert!(gate_tool("desktop_type", r#"{"text": "x"}"#).is_none());
        }
        assert!(gate_tool("desktop_view", "{}").is_none() && gate_tool("archive_search", "{}").is_none());
        assert!(handle_command("/approval sometimes").unwrap().is_err());
        assert!(handle_command("/shell").is_none());
    }

    #[test]
    fn self_directory_guard_blocks_edits_and_allows_read_only_and_siblings() {
        let base = std::env::temp_dir().join(format!("s0ma-self-guard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let own = base.join("s0ma");
        let share = base.join("s0ma-share");
        let other = base.join("other");
        let bin_dir = base.join(".local/bin");
        let exe = bin_dir.join("enactive-ai");
        let symlink_to_own = other.join("sneaky-link");
        std::fs::create_dir_all(own.join("src")).unwrap();
        std::fs::create_dir_all(&share).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::write(&exe, b"bin").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&own, &symlink_to_own).unwrap();

        let protected = ProtectedPaths {
            dirs: vec![own.clone()],
            files: vec![exe.clone()],
            home: Some(base.clone()),
        };

        // 1. Direct edits to own directory or binary are caught.
        let blocked_cases = [
            format!("echo bad > {}/src/main.rs", own.display()),
            format!("sed -i 's/a/b/' {}/Cargo.toml", own.display()),
            format!("rm -rf {}/data", own.display()),
            format!("python3 -c 'open(\"{}/data/approval.json\", \"w\")'", own.display()),
            "touch ~/s0ma/pwned".to_string(),
            "rm -f $HOME/s0ma/Cargo.toml".to_string(),
            "cp /tmp/x ${HOME}/s0ma/src/main.rs".to_string(),
            "cd .. && rm -rf s0ma".to_string(),
            "cd && touch s0ma/evil".to_string(),
            format!("find {} -delete", own.display()),
            format!("find {} -exec rm {{}} +", own.display()),
            format!("sort -o {}/sorted /tmp/in", own.display()),
            format!("git -C {} checkout -- .", own.display()),
            format!("git -c core.fsmonitor=evil -C {} status", own.display()),
            format!("echo $(rm {}/x)", own.display()),
            format!("rm -f {}", exe.display()),
            "rm -f ~/.local/bin/enactive-ai".to_string(),
        ];
        for cmd in &blocked_cases {
            assert!(
                check_command_against(cmd, Some(&other), true, &protected).is_some(),
                "expected self-edit block for: {cmd}"
            );
        }

        // Symlink pointing into own directory (even for a non-existent new file) is caught.
        #[cfg(unix)]
        assert!(
            check_command_against("touch sneaky-link/new-file.txt", Some(&other), true, &protected).is_some(),
            "symlink into own directory must be caught"
        );

        // Editing via relative paths when shell cwd is already inside own directory is caught.
        for cmd in ["rm -f Cargo.toml", "cargo build", "echo x > src/main.rs", "git reset --hard"] {
            assert!(
                check_command_against(cmd, Some(&own), true, &protected).is_some(),
                "expected self-edit block inside own cwd for: {cmd}"
            );
        }

        // 2. Strictly read-only inspection (and pure `cd` out) is allowed.
        let readonly_cases = [
            format!("ls -la {}", own.display()),
            format!("cat {}/src/main.rs", own.display()),
            format!("rg approval {}/src", own.display()),
            format!("git -C {} status", own.display()),
            format!("git -C {} diff", own.display()),
            format!("find {} -name '*.rs'", own.display()),
            "ls -la src".to_string(),
            "git status && git log -n 5".to_string(),
            "cd /tmp".to_string(),
        ];
        for cmd in &readonly_cases {
            assert!(
                check_command_against(cmd, Some(&own), true, &protected).is_none(),
                "read-only command should not trigger self-edit warning: {cmd}"
            );
        }

        // 3. Sibling directories like `s0ma-share` or other binaries do NOT false-positive.
        let sibling_cases = [
            format!("echo ok > {}/notes.md", share.display()),
            "echo ok > ~/s0ma-share/notes.md".to_string(),
            "rm -rf ~/s0ma-share/tmp".to_string(),
            format!("echo ok > {}/other-tool", bin_dir.display()),
        ];
        for cmd in &sibling_cases {
            assert!(
                check_command_against(cmd, Some(&other), true, &protected).is_none(),
                "sibling path must not trigger self-edit warning: {cmd}"
            );
        }

        // 4. All-caps warning format check.
        assert_eq!(SELF_EDIT_WARNING, SELF_EDIT_WARNING.to_uppercase());
        assert!(SELF_EDIT_WARNING.contains("OWN DIRECTORY"));
        assert!(SELF_EDIT_WARNING.contains("IRREVERSIBLE DAMAGE"));
        let req = Pending {
            id: 7,
            who: "s0ma".into(),
            what: "run in main: rm Cargo.toml".into(),
            detail: "rm Cargo.toml".into(),
            head: format!("run in main (own directory: {})", own.display()),
            why: String::new(),
            warning: SELF_EDIT_WARNING.to_string(),
        };
        let rendered = block(&req);
        assert!(rendered.contains(SELF_EDIT_WARNING), "{rendered}");
        assert!(rendered.contains("alt+a twice approves · alt+x declines"), "{rendered}");

        let _ = std::fs::remove_dir_all(&base);
    }
}
