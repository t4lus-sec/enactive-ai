//! Jobs: a named stretch of work whose record is removed when it ends.
//!
//! Some work is done in confidence for a client, and when it is over the record
//! of what was said has to go, while everything built on top of the archive has
//! to keep working. `/job start <name>` opens such a stretch, `/job close
//! <name>` ends it and takes the content out of every store that kept a copy.
//!
//! # Why redaction rather than deletion
//!
//! An event's id is its line number: `Hippocampus::count_events` derives the
//! next id from the number of lines in the archive. Remove a line and every
//! event after it is renumbered, which silently repoints every reference held
//! anywhere else -- the call store's `archive_events`, the keyword and semantic
//! indexes, the weakness log's cited evidence, a mistake's `pointed_at`. So the
//! archive keeps one line per id and the content is replaced with [`MARKER`].
//! What an event *was* is gone; that there was an event, when, and who spoke is
//! kept, which is what lets the agent see a gap in its own past rather than a
//! discontinuity it cannot account for.
//!
//! # What a span is
//!
//! A job covers **everything appended while it was open**, not everything about
//! a topic. Nothing here guesses which events were sensitive: an event's place
//! in time is the only thing that can be judged reliably, and a guess that got
//! it wrong would leave content behind. Unrelated work in the middle of a job
//! is what `/job pause` is for -- it closes the current span, and `/job resume`
//! opens the next one, so the gap between them is never covered.
//!
//! This is also why only one job is open at a time: two would make an event's
//! span ambiguous, and closing one would have to decide what the other's
//! redaction left of it.
//!
//! # What a close reaches
//!
//! Content lands in more places than the archive, and a close that stopped
//! there would leave the text in several of them:
//!
//! * the archive -- redacted in place (above);
//! * the keyword and semantic indexes, which hold event text and embedded
//!   chunks of it;
//! * the call store, where each saved model call holds the whole conversation
//!   as it was sent;
//! * graded memory, whose gists are written from the events;
//! * the continuous-compaction windows, likewise;
//! * `/mistake` records, which point at calls that are going;
//! * the input history file, which keeps what was typed at the prompt, and the
//!   prompt's own memory of this session;
//! * the worker journal, a second verbatim archive: a subagent is given its
//!   task in the agent's words and journals its whole transcript.
//!
//! Deep sleep continues to run while a job is open or paused, using a
//! **split-track** layout: non-job events consolidate into the base checkpoint,
//! world model, and episode store (skipping all job spans), while an open job's
//! events consolidate into a dedicated per-job SQLite sidecar under
//! `data/job_memory/<uuid>.sqlite3` (mode `0600`). The sidecar is mounted
//! read-only alongside base stores while the job is `Open`, hidden immediately
//! on `/job pause`, remounted on `/job resume`, and permanently deleted on
//! `/job close --yes`. Deep sleep is held only if `jobs.json` itself cannot be
//! read (because job boundaries would be unknown).
//!
//! # What a close cannot reach
//!
//! Said plainly because a half-kept promise is worse than a known limit:
//!
//! * **What the agent wrote down deliberately.** The world model, the board,
//!   continuity threads, skills, open loops, its attention note, and a weakness
//!   it reported (that log is hash-chained and cannot be rewritten at all) are
//!   written by tool calls, in the agent's own words, with no record of which event
//!   they came from. A job being open is in every turn header, which is where
//!   the agent is told to keep client specifics out of them.
//! * **Blocks on the disk.** A rewrite leaves the old bytes wherever the
//!   filesystem had them. The SQLite stores are vacuumed, which rebuilds them
//!   without the freed pages, but neither that nor a rename is an erase.
//! * **Anything already copied out** -- a `/share`d file, a transcript, a
//!   terminal scrollback.

mod guard;

use crate::hippocampus::Hippocampus;

use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

type Result<T> = std::result::Result<T, String>;

/// What replaces a redacted event's content when a job is closed for good.
/// Fixed and dull on purpose: it is matched in tests, read by a person
/// scrolling the archive, and indexed by both indexes once the redacted line
/// is re-read.
///
/// **The job's name is not in it.** The marker stays for good, in the archive
/// and both search indexes, and a job named after a client would have kept
/// that name there -- which can be the one thing the job was keeping back.
/// Which job a stretch belonged to is in `jobs.json` (its spans), nowhere in
/// the archive.
pub const MARKER: &str = "[redacted for a closed job]";

/// What replaces an event's content while a job is paused. Starts with
/// `"[redacted"` and carries no job name; restored to the original archive line
/// on `/job resume`, or replaced by [`MARKER`] on `/job close --yes`.
pub const PAUSED_MARKER: &str = "[redacted for a paused job]";

const FILE: &str = "jobs.json";
const VAULT_DIR: &str = "job_pauses";
const SIDECAR_DIR: &str = "job_memory";
const MAX_NAME: usize = 48;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Open: everything appended now is covered.
    Open,
    /// Set aside. The spans so far stay; nothing new is covered.
    Paused,
    /// Ended and purged.
    Closed,
}

fn state_word(state: State) -> &'static str {
    match state {
        State::Open => "open",
        State::Paused => "paused",
        State::Closed => "closed",
    }
}

/// One stretch of the archive a job covers: the events appended between the
/// moment it opened (or resumed) and the moment it paused (or closed).
///
/// `through_event_id` is absent while the span is open; the live end is the
/// archive's newest event, read when it is needed rather than stored, so a
/// crash cannot leave a span claiming to end before events it covers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Span {
    pub from_event_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub through_event_id: Option<u64>,
    pub from: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub name: String,
    pub state: State,
    pub opened_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closed_at: Option<String>,
    #[serde(default)]
    pub spans: Vec<Span>,
    /// What the close removed, kept so that `/job list` can still account for
    /// a job whose content is gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purged: Option<Purged>,
    /// Lines typed during the job that the archive never got, so that its
    /// redaction cannot hand them to the typed history's purge: a `/goal`
    /// that was refused, with the job's content after it. Emptied by the close.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub typed_elsewhere: Vec<String>,
    /// Opaque vault ID (`<data_dir>/job_pauses/<vault>.zst`) storing
    /// temporarily redacted memories while the job is paused. Absent when open,
    /// closed, or created before pause redaction existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    /// Opaque sidecar ID (`<data_dir>/job_memory/<sidecar>.sqlite3`) holding
    /// deep-sleep memory (checkpoint, consolidated facts, episodes) for this
    /// job. Mounted only while the job is `Open`, hidden while `Paused`, and
    /// permanently deleted on `/job close --yes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar: Option<String>,
    /// Top-level project folder names under `projects/` associated with this
    /// job. Access to these projects (and their boards, audits and `/share`
    /// mirror) is blocked whenever this job is paused or closed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projects: Vec<String>,
    /// MoR (Mixture of RAG) domain names linked to this job (bound directly or
    /// archived on close). Blocked whenever this job is paused or closed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mor_domains: Vec<String>,
}

/// Counts from a close. Numbers only: naming what was removed would put some of
/// it back.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Purged {
    pub events: usize,
    /// The events redacted, and what the operator's held, carried from the
    /// redaction to the stores that need them. Not part of the record: both
    /// are taken out before it is written, so nothing of a closed job's text
    /// or shape is kept in `jobs.json`.
    #[serde(skip)]
    ids: Vec<u64>,
    #[serde(skip)]
    typed: Vec<String>,
    pub calls: usize,
    pub blobs: usize,
    pub gists: usize,
    pub open_items: usize,
    pub compaction_windows: usize,
    #[serde(default)]
    pub staged_facts: usize,
    pub mistakes: usize,
    /// Lines taken out of the mistake history.
    pub history_lines: usize,
    /// Lines taken out of the prompt's typed history.
    pub typed_lines: usize,
    /// Records taken out of the worker journal.
    pub worker_records: usize,
    pub keyword_rows: usize,
    pub semantic_rows: usize,
    /// Whether the job's isolated sleep sidecar database was removed on close.
    #[serde(default)]
    pub sidecar_deleted: bool,
    /// Consolidated facts removed with the job's sidecar.
    #[serde(default)]
    pub sidecar_facts: usize,
    /// Consolidated episodes removed with the job's sidecar.
    #[serde(default)]
    pub sidecar_episodes: usize,
    /// MoR domains archived into `data/job_archives/` and purged from live stores.
    #[serde(default)]
    pub mor_domains_archived: usize,
    /// MoR chunks purged from live domain indexes on close.
    #[serde(default)]
    pub mor_chunks_purged: usize,
    /// Linked project folders archived into `data/job_archives/` on close.
    #[serde(default)]
    pub projects_archived: usize,
}

/// Everything temporarily removed from live stores while a job is paused,
/// persisted compressed with mode `0600` under an opaque UUID filename.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PausedVault {
    #[serde(default)]
    archive_lines: BTreeMap<u64, String>,
    #[serde(default)]
    typed: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    semantic: Option<crate::archive::StashedSemantic>,
    #[serde(default)]
    layers: crate::memory::layers::StashedLayers,
    #[serde(default)]
    compaction_windows: Vec<crate::sleep::continuous::StashedWindow>,
    #[serde(default)]
    staged_facts: Vec<crate::facts::StashedFact>,
    #[serde(default)]
    worker_journal: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    goal: Option<crate::goal::StashedGoal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mor_paused: Option<crate::mor::job_lifecycle::PausedMorState>,
}

impl PausedVault {
    fn merge(&mut self, incoming: PausedVault) {
        for (id, line) in incoming.archive_lines {
            // Never overwrite an already-stashed original line.
            self.archive_lines.entry(id).or_insert(line);
        }
        let mut seen_typed: HashSet<String> = self.typed.iter().cloned().collect();
        for line in incoming.typed {
            if seen_typed.insert(line.clone()) {
                self.typed.push(line);
            }
        }
        if let Some(inc_sem) = incoming.semantic {
            match &mut self.semantic {
                None => self.semantic = Some(inc_sem),
                Some(cur) if cur.fingerprint == inc_sem.fingerprint && cur.layout == inc_sem.layout => {
                    let mut have: HashSet<i64> = cur.events.iter().map(|(id, _, _)| *id).collect();
                    let mut added: HashSet<i64> = HashSet::new();
                    for ev in inc_sem.events {
                        if have.insert(ev.0) {
                            added.insert(ev.0);
                            cur.events.push(ev);
                        }
                    }
                    for chunk in inc_sem.chunks {
                        if added.contains(&chunk.0) {
                            cur.chunks.push(chunk);
                        }
                    }
                    for vec_row in inc_sem.vectors {
                        if added.contains(&vec_row.0) {
                            cur.vectors.push(vec_row);
                        }
                    }
                }
                Some(_) => {}
            }
        }
        let mut seen_gists: HashSet<i64> = self.layers.gists.iter().map(|g| g.id).collect();
        for gist in incoming.layers.gists {
            if seen_gists.insert(gist.id) {
                self.layers.gists.push(gist);
            }
        }
        let mut seen_items: HashSet<i64> = self.layers.open_items.iter().map(|i| i.id).collect();
        for item in incoming.layers.open_items {
            if seen_items.insert(item.id) {
                self.layers.open_items.push(item);
            }
        }
        let mut seen_win: HashSet<String> = self.compaction_windows.iter().map(|w| w.key.clone()).collect();
        for win in incoming.compaction_windows {
            if seen_win.insert(win.key.clone()) {
                self.compaction_windows.push(win);
            }
        }
        let mut seen_facts: HashSet<i64> = self.staged_facts.iter().map(|f| f.id).collect();
        for fact in incoming.staged_facts {
            if seen_facts.insert(fact.id) {
                self.staged_facts.push(fact);
            }
        }
        let mut seen_journal: HashSet<String> = self.worker_journal.iter().cloned().collect();
        for line in incoming.worker_journal {
            if seen_journal.insert(line.clone()) {
                self.worker_journal.push(line);
            }
        }
        if self.goal.is_none() {
            self.goal = incoming.goal;
        }
        if let Some(inc_mor) = incoming.mor_paused {
            match &mut self.mor_paused {
                None => self.mor_paused = Some(inc_mor),
                Some(cur) => {
                    for a in inc_mor.active {
                        if !cur.active.contains(&a) {
                            cur.active.push(a);
                        }
                    }
                    for p in inc_mor.pinned {
                        if !cur.pinned.contains(&p) {
                            cur.pinned.push(p);
                        }
                    }
                }
            }
        }
    }
}

fn vault_path(data_dir: &Path, vault_id: &str) -> PathBuf {
    data_dir.join(VAULT_DIR).join(format!("{vault_id}.zst"))
}

fn read_vault(data_dir: &Path, vault_id: &str) -> Result<PausedVault> {
    let path = vault_path(data_dir, vault_id);
    let compressed = fs::read(&path).map_err(|error| format!("could not read pause vault: {error}"))?;
    let bytes = zstd::decode_all(compressed.as_slice())
        .map_err(|error| format!("could not decompress pause vault: {error}"))?;
    serde_json::from_slice(&bytes).map_err(|error| format!("could not parse pause vault: {error}"))
}

fn write_vault(data_dir: &Path, vault_id: &str, vault: &PausedVault) -> Result<()> {
    let path = vault_path(data_dir, vault_id);
    if let Some(parent) = path.parent() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            if !parent.exists() {
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)
                    .map_err(|error| format!("could not create pause vault directory: {error}"))?;
            }
        }
        #[cfg(not(unix))]
        fs::create_dir_all(parent).map_err(|error| format!("could not create pause vault directory: {error}"))?;
    }
    let json = serde_json::to_vec(vault).map_err(|error| format!("could not serialize pause vault: {error}"))?;
    let compressed =
        zstd::encode_all(json.as_slice(), 3).map_err(|error| format!("could not compress pause vault: {error}"))?;
    crate::util::write_private(&path, &compressed)
        .map_err(|error| format!("could not write pause vault: {error}"))
}

fn delete_vault(data_dir: &Path, vault_id: &str) {
    let _ = fs::remove_file(vault_path(data_dir, vault_id));
}

fn sidecar_path(data_dir: &Path, sidecar_id: &str) -> PathBuf {
    data_dir.join(SIDECAR_DIR).join(format!("{sidecar_id}.sqlite3"))
}

/// Resumable batch journal beside a job's sleep sidecar (inside `job_memory/`).
pub fn sidecar_batches_path(sidecar: &Path) -> PathBuf {
    sidecar.with_extension("batches.json")
}

/// Pinned sleep window beside a job's sleep sidecar (inside `job_memory/`).
pub fn sidecar_window_path(sidecar: &Path) -> PathBuf {
    sidecar.with_extension("window.json")
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        if !dir.exists() {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)
                .map_err(|error| format!("could not create private job directory: {error}"))?;
        }
    }
    #[cfg(not(unix))]
    fs::create_dir_all(dir).map_err(|error| format!("could not create private job directory: {error}"))?;
    Ok(())
}

fn restrict_private_file(path: &Path) {
    #[cfg(unix)]
    if path.exists() {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Flush any WAL frames back into the main sidecar file before pausing so no
/// trailing `-wal`/`-shm` sits beside the unmounted store.
fn checkpoint_sidecar_wal(path: &Path) {
    if !path.exists() {
        return;
    }
    if let Ok(db) = rusqlite::Connection::open(path) {
        let _ = db.busy_timeout(std::time::Duration::from_secs(5));
        let _ = db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
    }
}

fn delete_sidecar_progress(path: &Path) {
    let _ = fs::remove_file(sidecar_batches_path(path));
    let _ = fs::remove_file(sidecar_window_path(path));
}

fn delete_sidecar(data_dir: &Path, sidecar_id: &str) {
    let path = sidecar_path(data_dir, sidecar_id);
    delete_sidecar_progress(&path);
    let _ = fs::remove_file(&path);
    let mut wal = path.as_os_str().to_os_string();
    wal.push("-wal");
    let _ = fs::remove_file(PathBuf::from(wal));
    let mut shm = path.as_os_str().to_os_string();
    shm.push("-shm");
    let _ = fs::remove_file(PathBuf::from(shm));
}

/// Read-only `(facts, episodes, checkpoint_through)` summary of an existing
/// sidecar database. Never creates the file if absent.
fn sidecar_summary(path: &Path) -> (usize, usize, Option<u64>) {
    if !path.exists() {
        return (0, 0, None);
    }
    let Ok(db) = rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY) else {
        return (0, 0, None);
    };
    let table_exists = |name: &str| -> bool {
        db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1)",
            [name],
            |r| r.get::<_, bool>(0),
        )
        .unwrap_or(false)
    };
    let facts = if table_exists("wm_records") {
        db.query_row("SELECT count(*) FROM wm_records", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0)
            .max(0) as usize
    } else {
        0
    };
    let episodes = if table_exists("consolidated_episodes") {
        db.query_row("SELECT count(*) FROM consolidated_episodes", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0)
            .max(0) as usize
    } else {
        0
    };
    let cp_through = load_job_checkpoint(path).ok().flatten().map(|cp| cp.through_event_id);
    (facts, episodes, cp_through)
}

/// Read the consolidated memory checkpoint stored inside a job's sidecar, if
/// present. Never creates the database file.
pub fn load_job_checkpoint(
    sidecar: &Path,
) -> std::result::Result<Option<crate::hippocampus::MemoryCheckpoint>, Box<dyn std::error::Error>> {
    use rusqlite::OptionalExtension;
    if !sidecar.exists() {
        return Ok(None);
    }
    let db = rusqlite::Connection::open_with_flags(sidecar, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    db.busy_timeout(std::time::Duration::from_secs(5))?;
    let has_table: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_checkpoint')",
        [],
        |r| r.get(0),
    )?;
    if !has_table {
        return Ok(None);
    }
    let payload: Option<String> = db
        .query_row("SELECT payload FROM job_checkpoint WHERE id=1", [], |r| r.get(0))
        .optional()?;
    payload.map(|raw| serde_json::from_str(&raw).map_err(Into::into)).transpose()
}

/// Persist the consolidated memory checkpoint inside a job's sidecar SQLite DB.
pub fn save_job_checkpoint(
    sidecar: &Path,
    checkpoint: &crate::hippocampus::MemoryCheckpoint,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = sidecar.parent() {
        ensure_private_dir(parent).map_err(std::io::Error::other)?;
    }
    let db = rusqlite::Connection::open(sidecar)?;
    db.busy_timeout(std::time::Duration::from_secs(10))?;
    db.execute_batch(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE IF NOT EXISTS job_checkpoint (
             id INTEGER PRIMARY KEY CHECK (id = 1),
             payload TEXT NOT NULL
         );",
    )?;
    let payload = serde_json::to_string(checkpoint)?;
    db.execute(
        "INSERT OR REPLACE INTO job_checkpoint (id, payload) VALUES (1, ?1)",
        rusqlite::params![payload],
    )?;
    restrict_private_file(sidecar);
    Ok(())
}

impl Job {
    /// The event ranges this job covers, with any open span ended at `latest`.
    /// Empty ranges (a span opened and closed with nothing appended) are left
    /// out, so a caller never sees a reversed range.
    pub fn ranges(&self, latest: u64) -> Vec<(u64, u64)> {
        self.spans
            .iter()
            .filter_map(|span| {
                let through = span.through_event_id.unwrap_or(latest);
                (through >= span.from_event_id).then_some((span.from_event_id, through))
            })
            .collect()
    }

    /// The wall-clock windows this job covers, for selecting saved calls, with
    /// any open window ended now. A call is judged by when it started.
    fn windows(&self) -> Vec<(DateTime<Local>, DateTime<Local>)> {
        let now = Local::now();
        self.spans
            .iter()
            .filter_map(|span| {
                let from = DateTime::parse_from_rfc3339(&span.from).ok()?.with_timezone(&Local);
                let to = match &span.to {
                    Some(to) => DateTime::parse_from_rfc3339(to).ok()?.with_timezone(&Local),
                    None => now,
                };
                Some((from, to))
            })
            .collect()
    }

    fn open_span(&mut self) -> Option<&mut Span> {
        self.spans.iter_mut().find(|span| span.through_event_id.is_none())
    }

    fn end_span(&mut self, latest: u64, at: &str) {
        if let Some(span) = self.open_span() {
            span.through_event_id = Some(latest);
            span.to = Some(at.to_owned());
        }
    }

    fn events(&self, latest: u64) -> u64 {
        self.ranges(latest).iter().map(|(from, through)| through - from + 1).sum()
    }
}

// ------------------------------------------------------------------ the file

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Jobs {
    #[serde(default)]
    jobs: Vec<Job>,
}

impl Jobs {
    fn get(&self, name: &str) -> Option<&Job> {
        self.jobs.iter().find(|job| job.name == name)
    }

    fn get_mut(&mut self, name: &str) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|job| job.name == name)
    }

    fn open(&self) -> Option<&Job> {
        self.jobs.iter().find(|job| job.state == State::Open)
    }
}

#[derive(Default)]
struct Store {
    dir: Option<PathBuf>,
    loaded: Option<Jobs>,
    unreadable: bool,
    rotation_owed: bool,
}

#[cfg(not(test))]
static STORE: Mutex<Store> = Mutex::new(Store {
    dir: None,
    loaded: None,
    unreadable: false,
    rotation_owed: false,
});

#[cfg(test)]
thread_local! {
    static TEST_STORE: std::cell::RefCell<Store> = std::cell::RefCell::new(Store::default());
}

fn with_store<T>(f: impl FnOnce(&mut Store) -> T) -> T {
    #[cfg(test)]
    {
        TEST_STORE.with(|store| f(&mut store.borrow_mut()))
    }
    #[cfg(not(test))]
    {
        f(&mut STORE.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }
}

/// The data folder, so the commands and the header note read the same file.
/// Called once at start-up; without it nothing here does anything, which is
/// what a mode that never calls it (`--print-system-prompt`) wants.
pub fn init(data_dir: &Path) {
    with_store(|store| {
        store.dir = Some(data_dir.to_path_buf());
        store.loaded = None;
        store.unreadable = false;
    });
    // Load now, so a job left open by the last run is in the first turn header
    // rather than appearing once something else asks.
    with(|_| ());
}

#[cfg(test)]
pub(crate) fn clear_for_test() {
    with_store(|store| *store = Store::default());
}

/// Read the jobs, loading them from disk the first time.
fn with<T>(read: impl FnOnce(&Jobs) -> T) -> Option<T> {
    with_store(|store| {
        if store.loaded.is_none() {
            let path = store.dir.as_ref()?.join(FILE);
            store.loaded = Some(load(&path).unwrap_or_else(|error| {
                crate::terminal::warn(&format!(
                    "[job] {FILE} could not be read ({error}); nothing here can say whether a job is open, so deep \
                     sleep is held and a weakness can cite no event until it is fixed by hand."
                ));
                store.unreadable = true;
                Jobs::default()
            }));
        }
        Some(read(store.loaded.as_ref()?))
    })
}

/// Change the jobs and write them back. The cache is replaced only once the
/// file is on disk, so a failed write never leaves this process believing in a
/// job the next one will not find.
fn change<T>(edit: impl FnOnce(&mut Jobs) -> Result<T>) -> Result<T> {
    with_store(|store| {
        let path = store
            .dir
            .as_ref()
            .ok_or("no data folder: jobs are unavailable in this mode")?
            .join(FILE);
        let mut jobs = match store.loaded.take() {
            Some(jobs) => jobs,
            None => load(&path).map_err(|error| format!("{FILE} could not be read: {error}"))?,
        };
        let result = edit(&mut jobs);
        if result.is_ok()
            && let Err(error) = save(&path, &jobs)
        {
            // The edit is dropped: the cache goes back to the file's contents.
            store.loaded = load(&path).ok();
            return Err(format!("{FILE} could not be written ({error}); nothing changed"));
        }
        store.loaded = Some(jobs);
        result
    })
}

fn load(path: &Path) -> std::result::Result<Jobs, Box<dyn std::error::Error>> {
    if !path.exists() {
        return Ok(Jobs::default());
    }
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn save(path: &Path, jobs: &Jobs) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut bytes = serde_json::to_vec_pretty(jobs).map_err(std::io::Error::other)?;
    bytes.push(b'\n');
    crate::util::write_atomic(path, &bytes)?;
    Ok(())
}

// ------------------------------------------------------------------ what the rest of the agent asks

/// The open job's name, or nothing. Every gate below is this question.
pub fn open_job() -> Option<String> {
    with(|jobs| jobs.open().map(|job| job.name.clone())).flatten()
}

/// The currently open job's `(name, sidecar_path)` when a sidecar ID is
/// assigned. Read-only: never mutates `jobs.json` or creates files on disk.
/// Returns `None` when no job is open, when paused/closed, or when `jobs.json`
/// is unreadable.
pub fn open_job_sidecar_path() -> Option<(String, PathBuf)> {
    if unreadable() {
        return None;
    }
    with_store(|store| {
        let dir = store.dir.as_ref()?.clone();
        let job = store.loaded.as_ref()?.open()?;
        let id = job.sidecar.as_deref()?;
        Some((job.name.clone(), sidecar_path(&dir, id)))
    })
}

/// Ensure the currently open job has an assigned sidecar ID and private
/// `job_memory/` directory, returning `Ok(Some((job_name, sidecar_path)))`.
/// Returns `Ok(None)` when no job is currently open.
pub fn ensure_open_job_sidecar() -> std::result::Result<Option<(String, PathBuf)>, String> {
    if unreadable() {
        return Err(format!("{FILE} could not be read"));
    }
    if let Some((name, path)) = open_job_sidecar_path() {
        if let Some(parent) = path.parent() {
            ensure_private_dir(parent)?;
        }
        return Ok(Some((name, path)));
    }
    let Some(name) = open_job() else {
        return Ok(None);
    };
    let id = crate::conversations::new_uuid();
    let assigned = change(|jobs| {
        let job = jobs.get_mut(&name).ok_or_else(|| format!("no job {name}"))?;
        if job.state != State::Open {
            return Ok(None);
        }
        let sid = job.sidecar.get_or_insert_with(|| id.clone()).clone();
        Ok(Some(sid))
    })?;
    let Some(sid) = assigned else {
        return Ok(None);
    };
    let Some(dir) = with_store(|store| store.dir.clone()) else {
        return Ok(None);
    };
    let path = sidecar_path(&dir, &sid);
    if let Some(parent) = path.parent() {
        ensure_private_dir(parent)?;
    }
    Ok(Some((name, path)))
}

/// The currently open job's consolidated sleep checkpoint, if one has been
/// written into its sidecar. Always `None` while paused, closed, or when no
/// job is open.
pub fn open_job_checkpoint() -> Option<(String, crate::hippocampus::MemoryCheckpoint)> {
    let (name, path) = open_job_sidecar_path()?;
    let cp = load_job_checkpoint(&path).ok().flatten()?;
    Some((name, cp))
}

/// `(job_name, ranges)` for the currently open job, with any open span ended at
/// `latest`. Returns `None` when no job is open or `jobs.json` is unreadable.
pub fn open_job_ranges(latest: u64) -> Option<(String, Vec<(u64, u64)>)> {
    if unreadable() {
        return None;
    }
    with(|jobs| jobs.open().map(|job| (job.name.clone(), job.ranges(latest)))).flatten()
}

/// All event ranges belonging to ANY job (`Open`, `Paused`, or `Closed`), so
/// base deep sleep skips every job span cleanly without mixing job work into
/// shared memory.
pub fn all_job_ranges(latest: u64) -> Vec<(u64, u64)> {
    if unreadable() {
        return Vec::new();
    }
    with(|jobs| {
        jobs.jobs
            .iter()
            .flat_map(|job| job.ranges(latest))
            .collect::<Vec<_>>()
    })
    .unwrap_or_default()
}

/// True when `id` falls inside any inclusive `(from, through)` range.
pub fn in_ranges(id: u64, ranges: &[(u64, u64)]) -> bool {
    ranges.iter().any(|(from, through)| (*from..=*through).contains(&id))
}

/// True when `[from..=through]` overlaps any inclusive range in `ranges`.
pub fn overlaps_ranges(from: u64, through: u64, ranges: &[(u64, u64)]) -> bool {
    ranges.iter().any(|(f, t)| through >= *f && from <= *t)
}

/// Restrict permissions on a newly created or updated sidecar DB (`0600` on unix).
pub fn restrict_sidecar_permissions(path: &Path) {
    restrict_private_file(path);
}

/// All jobs whose name and associated projects are currently blocked from tool
/// calls and tool outputs: every job that is paused or closed.
pub fn blocked_job_names() -> Vec<String> {
    with(|jobs| {
        jobs.jobs
            .iter()
            .filter(|job| matches!(job.state, State::Paused | State::Closed))
            .map(|job| job.name.clone())
            .collect()
    })
    .unwrap_or_default()
}

/// Top-level project names linked to any paused or closed job.
pub fn blocked_project_names() -> Vec<String> {
    with(|jobs| {
        jobs.jobs
            .iter()
            .filter(|job| matches!(job.state, State::Paused | State::Closed))
            .flat_map(|job| job.projects.iter().cloned())
            .collect()
    })
    .unwrap_or_default()
}

/// MoR domain names directly listed on any paused or closed job in `jobs.json`.
pub fn blocked_mor_domain_names() -> Vec<String> {
    with(|jobs| {
        jobs.jobs
            .iter()
            .filter(|job| matches!(job.state, State::Paused | State::Closed))
            .flat_map(|job| job.mor_domains.iter().cloned())
            .collect()
    })
    .unwrap_or_default()
}

/// Public fail-closed check for whether `jobs.json` could not be read.
pub fn jobs_unreadable() -> bool {
    unreadable()
}

/// Automatically record a MoR domain created while a job is open so pause/close
/// always tracks and blocks it even after live manifests are purged on close.
pub fn auto_link_mor_domain(domain: &str) {
    let clean = domain.trim().to_ascii_lowercase();
    if clean.is_empty() {
        return;
    }
    let Some(open_name) = open_job() else { return };
    let _ = change(|jobs| {
        if let Some(job) = jobs.get_mut(&open_name)
            && !job.mor_domains.iter().any(|d| d.eq_ignore_ascii_case(&clean))
        {
            job.mor_domains.push(clean);
        }
        Ok(())
    });
}

const SLEEP_PAUSED_MARKER: &str = "sleep_paused_job.json";

/// Pause any currently open job before deep sleep or archive backfill so sleep
/// strictly operates on the redacted archive and unrestricted projects.
/// Persists a crash-safe marker (`data/sleep_paused_job.json`) so a crash mid-sleep
/// leaves the job safely paused until explicitly resumed.
pub fn pause_open_for_sleep(memory: &Hippocampus) -> Result<Option<String>> {
    if unreadable() {
        return Err(format!("cannot pause open job: {FILE} could not be read"));
    }
    let Some(name) = open_job() else {
        return Ok(None);
    };
    let marker_path = data_dir(memory).join(SLEEP_PAUSED_MARKER);
    let payload = serde_json::json!({
        "job": name,
        "paused_at": Local::now().to_rfc3339(),
    });
    let mut bytes = serde_json::to_vec_pretty(&payload).unwrap_or_default();
    bytes.push(b'\n');
    let _ = crate::util::write_private(&marker_path, &bytes);
    match pause(memory, &name) {
        Ok(_) => Ok(Some(name)),
        Err(err) => {
            let _ = fs::remove_file(&marker_path);
            Err(err)
        }
    }
}

/// Resume only the job that sleep auto-paused once deep sleep completes or exits.
pub fn resume_after_sleep(memory: &Hippocampus, name: &str) -> Result<String> {
    let marker_path = data_dir(memory).join(SLEEP_PAUSED_MARKER);
    let _ = fs::remove_file(&marker_path);
    resume(memory, name)
}

/// On startup, clear any leftover `sleep_paused_job.json` marker from a crash during
/// deep sleep and return an informational operator note (leaving the job safely paused).
pub fn note_sleep_paused_recovery(data: &Path) -> Option<String> {
    let marker_path = data.join(SLEEP_PAUSED_MARKER);
    if !marker_path.exists() {
        return None;
    }
    let job_name = fs::read_to_string(&marker_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("job")?.as_str().map(str::to_string));
    let _ = fs::remove_file(&marker_path);
    let name = job_name?;
    Some(format!(
        "[job] previous deep sleep exited while \"{name}\" was auto-paused; it remains safely paused until `/job resume {name}`"
    ))
}

/// The job associated with top-level project `project`, if any (case-insensitive).
pub fn job_of_project(project: &str) -> Option<(String, State)> {
    let needle = project.trim();
    if needle.is_empty() {
        return None;
    }
    with(|jobs| {
        jobs.jobs
            .iter()
            .find(|job| job.projects.iter().any(|p| p.eq_ignore_ascii_case(needle)))
            .map(|job| (job.name.clone(), job.state))
    })
    .flatten()
}

/// True when `project` is linked to a paused or closed job (or when `jobs.json`
/// could not be read, fail-closed).
pub fn is_project_blocked(project: &str) -> bool {
    if unreadable() {
        return true;
    }
    job_of_project(project).is_some_and(|(_, state)| matches!(state, State::Paused | State::Closed))
}

/// Automatically associate a newly created top-level project folder with the
/// currently open job, if one is open and the project is not reserved or
/// already linked to another job.
pub fn auto_link_project(project: &str) {
    let Some(clean) = clean_project_name(project) else { return };
    let Some(open_name) = open_job() else { return };
    let _ = change(|jobs| {
        let already = jobs
            .jobs
            .iter()
            .any(|job| job.projects.iter().any(|p| p.eq_ignore_ascii_case(&clean)));
        if already {
            return Ok(());
        }
        if let Some(job) = jobs.get_mut(&open_name) {
            job.projects.push(clean);
        }
        Ok(())
    });
}

/// Keep project links in step when a top-level project folder is renamed.
pub fn rename_project(old_name: &str, new_name: &str) {
    let Some(old_clean) = clean_project_name(old_name) else { return };
    let Some(new_clean) = clean_project_name(new_name) else { return };
    let _ = change(|jobs| {
        for job in &mut jobs.jobs {
            for linked in &mut job.projects {
                if linked.eq_ignore_ascii_case(&old_clean) {
                    *linked = new_clean.clone();
                }
            }
        }
        Ok(())
    });
}

/// True when `call` (its tool name or arguments, in raw, escaped, encoded,
/// homoglyph or separated form) references any paused/closed job name or any
/// project/board/MoR domain linked to a paused/closed job.
pub fn blocks_tool_call(call: &crate::types::ToolCall) -> bool {
    let blocked_jobs = blocked_job_names();
    let blocked_projects = blocked_project_names();
    let blocked_mor = crate::mor::blocked_domain_names();
    if blocked_jobs.is_empty() && blocked_projects.is_empty() && blocked_mor.is_empty() {
        return false;
    }
    let blocked_boards = crate::projects::blocked_board_names();
    guard::blocks_any(
        &[call.function.name.as_str(), call.function.arguments.as_str()],
        &blocked_jobs,
        &blocked_projects,
        &blocked_boards,
        &blocked_mor,
    )
}

/// True when a tool's output (or any arbitrary text exposed to the agent)
/// references a paused/closed job name in any form or a blocked project/board/MoR domain.
pub fn blocks_tool_output(text: &str) -> bool {
    let blocked_jobs = blocked_job_names();
    let blocked_projects = blocked_project_names();
    let blocked_mor = crate::mor::blocked_domain_names();
    if blocked_jobs.is_empty() && blocked_projects.is_empty() && blocked_mor.is_empty() {
        return false;
    }
    let blocked_boards = crate::projects::blocked_board_names();
    guard::blocks_any(
        &[text],
        &blocked_jobs,
        &blocked_projects,
        &blocked_boards,
        &blocked_mor,
    )
}

/// Alias of `blocks_tool_output` for filtering agent-visible notices/notes.
pub fn blocks_text(text: &str) -> bool {
    blocks_tool_output(text)
}

pub fn blocked_tool_call_result() -> String {
    guard::blocked_tool_call_json()
}

pub fn blocked_tool_output_result() -> String {
    guard::blocked_tool_output_json()
}

pub fn redacted_call_arguments() -> String {
    guard::REDACTED_CALL_ARGS.to_owned()
}

/// A line typed while a job is open that the archive will not hold, to be
/// taken out of the typed history when the job closes. Best effort: a store
/// that cannot be written says so.
pub fn keep_for_close(line: &str) {
    let Some(name) = open_job() else { return };
    let kept = change(|jobs| {
        let job = jobs.get_mut(&name).ok_or(format!("no job {name}"))?;
        if !job.typed_elsewhere.iter().any(|kept| kept == line) {
            job.typed_elsewhere.push(line.to_string());
        }
        Ok(())
    });
    if let Err(error) = kept {
        crate::terminal::warn(&format!(
            "[job] a line typed during \"{name}\" could not be noted for its close ({error}); it may stay in the \
             typed history afterwards"
        ));
    }
}

/// Whether the store would not parse, in which case every question here is
/// answered the careful way round rather than as "no job".
///
/// The file is the only thing that knows a job is open, and what it gates is
/// what keeps a job's content out of the stores a close cannot reach. A missing
/// file is not this -- that is simply no jobs -- only one that would not read.
fn unreadable() -> bool {
    // The flag is raised by the load, so the load has to have happened: asked
    // before anything else has read the file, this would otherwise answer for
    // a file it has not looked at.
    with(|_| ());
    with_store(|store| store.unreadable)
}

/// Why deep sleep is held back, if at all.
///
/// Open and paused jobs do NOT hold deep sleep back: non-job events consolidate
/// into base memory (skipping all job spans) while an open job's events
/// consolidate into its isolated per-job sidecar (`data/job_memory/<uuid>.sqlite3`),
/// hidden on pause and permanently deleted on close. Only an unreadable
/// `jobs.json` holds deep sleep back, because job boundaries are unknown.
pub fn sleep_held() -> Option<String> {
    if unreadable() {
        return Some(format!("unknown — {FILE} could not be read"));
    }
    None
}

/// Whether a job state change (pause, resume, close, or linking a project to a
/// blocked job) has left the agent's live context out of step with the archive
/// or projects, so the caller owes it a context rebuild. Cleared by reading.
pub fn take_rotation_owed() -> bool {
    with_store(|store| std::mem::replace(&mut store.rotation_owed, false))
}

fn mark_rotation_owed() {
    with_store(|store| store.rotation_owed = true);
}

/// Bumped by a close. The prompt reads it before each line and forgets what it
/// is holding when it has moved.
///
/// The typed history is not only the file. The prompt keeps this session's
/// lines in memory and writes them out when it syncs -- on a steer, and on the
/// way out -- so a close that rewrote the file alone would be undone at exit,
/// putting the job's lines back. The steering pane keeps its own list too.
/// Neither is reachable from here: they belong to the thread reading the
/// keyboard, which is why this is a counter it can poll rather than a call.
/// An attached terminal hears that this agent's history was purged: its
/// prompt forgets its own lines the same way (`session.rs`).
pub fn note_history_purge() {
    HISTORY_PURGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

pub fn history_purges() -> u64 {
    HISTORY_PURGES.load(std::sync::atomic::Ordering::SeqCst)
}

static HISTORY_PURGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The tag a gist written now carries, so pausing or closing can find it again.
/// A gist tagged this way is never merged with one carrying another tag or none.
///
/// Follows the **open** job only: pausing temporarily redacts the paused job's
/// memories and rebuilds live context without them, so unrelated work during a
/// pause is not tagged with the paused job.
pub fn gist_tag() -> Option<String> {
    if unreadable() {
        return Some(format!("unknown — {FILE} could not be read"));
    }
    open_job()
}

/// Agent-safe label for the job covering `id`: names an open job (`"job acme"`),
/// but never leaks the name of a paused job (`"a paused job"`).
pub fn covering_event_display(latest: u64, id: u64) -> Option<String> {
    if unreadable() {
        return Some(format!("an unknown job — {FILE} could not be read"));
    }
    with(|jobs| {
        jobs.jobs
            .iter()
            .find(|job| {
                job.state != State::Closed
                    && job.ranges(latest).iter().any(|(from, through)| (*from..=*through).contains(&id))
            })
            .map(|job| match job.state {
                State::Open => format!("job {}", job.name),
                State::Paused | State::Closed => "a paused job".to_owned(),
            })
    })
    .flatten()
}

/// The line about the open job for a turn header, appended to `header`.
///
/// Only mentions a currently **open** job: paused jobs have their memories
/// temporarily redacted and their names blocked by the harness, so a paused
/// job's name must never be injected into turn headers.
pub fn note_for_header(header: String) -> String {
    if unreadable() {
        return format!(
            "{header}\nNote: {FILE} could not be read, so deep sleep is held and job boundaries are unknown until \
             the operator fixes it."
        );
    }
    let Some(job) = open_job() else { return header };
    format!(
        "{header}\nJob \"{job}\" is open: this is work held in confidence. Everything in the archive from here until \
         it pauses or closes will be temporarily redacted on pause (restored on resume) and permanently removed on \
         close, together with saved model calls, working memory, worker records, and this job's isolated deep-sleep \
         sidecar (checkpoint, consolidated facts, and episodes). Work normally, and say what you have to say. One \
         thing to keep in mind: manual writes into the shared world model, threads, skills, open loops, your \
         attention note or a weakness report are in your own words with no record of where they came from, so a \
         close cannot take them out. Keep client specifics in the conversation or a linked project, where they are \
         covered, and out of those."
    )
}

/// Backwards-compatible startup migration for jobs created before temporary
/// pause redaction and project-to-job linking existed:
///
/// 1. For every job, if an unlinked top-level project folder exists under
///    `projects/` matching the job's name (case-insensitively), link it.
/// 2. For every paused job with no pause vault yet (`vault: None`), temporarily
///    redact its memories into a new pause vault now so nothing from it leaks
///    into working context or search indexes.
/// 3. Rescan `projects/` so any boards or audits in blocked projects are
///    immediately hidden from the live stores.
pub fn reconcile_paused(memory: &Hippocampus) {
    if unreadable() {
        return;
    }
    // 1. Auto-link same-named top-level project folders that aren't linked yet.
    if let Some(root) = crate::projects::root()
        && let Ok(entries) = fs::read_dir(&root)
    {
        let mut folders: Vec<String> = entries
            .flatten()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
            .filter_map(|e| e.file_name().to_str().map(str::to_owned))
            .filter_map(|name| clean_project_name(&name))
            .collect();
        folders.sort();
        let mut newly_linked: Vec<(String, String)> = Vec::new();
        let _ = change(|jobs| {
            let mut claimed: HashSet<String> = jobs
                .jobs
                .iter()
                .flat_map(|j| j.projects.iter().map(|p| p.to_ascii_lowercase()))
                .collect();
            for job in &mut jobs.jobs {
                if let Some(folder) = folders.iter().find(|f| f.eq_ignore_ascii_case(&job.name))
                    && claimed.insert(folder.to_ascii_lowercase())
                {
                    job.projects.push(folder.clone());
                    newly_linked.push((job.name.clone(), folder.clone()));
                }
            }
            Ok(())
        });
        for (job, project) in newly_linked {
            crate::terminal::say_note(&format!(
                "[job] linked existing project \"{project}\" to job \"{job}\""
            ));
        }
    }

    // 2. Temporarily redact any legacy paused job that has no vault yet.
    let unvaulted: Vec<String> = with(|jobs| {
        jobs.jobs
            .iter()
            .filter(|job| job.state == State::Paused && job.vault.is_none())
            .map(|job| job.name.clone())
            .collect()
    })
    .unwrap_or_default();

    for name in unvaulted {
        match stash_paused_job(memory, &name, false) {
            Ok(report) => {
                crate::terminal::say_note(&format!(
                    "[job] reconciled paused job \"{name}\": temporarily redacted {} archive event(s), {} gist(s), \
                     {} open item(s), {} compaction window(s), {} staged fact(s), {} worker record(s) (restored on \
                     /job resume {name})",
                    report.events,
                    report.gists,
                    report.open_items,
                    report.compaction_windows,
                    report.staged_facts,
                    report.worker_records,
                ));
            }
            Err(error) => {
                crate::terminal::warn(&format!(
                    "[job] could not reconcile paused job \"{name}\" on startup: {error}"
                ));
            }
        }
    }

    // 3. Migrate any legacy staged facts for a currently open job out of base
    //    `world_model.sqlite3` and into that job's isolated sidecar.
    if let Some((open_name, open_ranges)) = open_job_ranges(memory.last_event_id()) {
        let world = memory.archive_path().with_file_name("world_model.sqlite3");
        if let Ok(legacy_staged) = crate::facts::snapshot_staged_ranges(&world, &open_ranges)
            && !legacy_staged.is_empty()
            && let Ok(Some((_, sidecar))) = ensure_open_job_sidecar()
        {
            match crate::facts::restore_staged(&sidecar, &legacy_staged) {
                Ok(migrated) => {
                    restrict_private_file(&sidecar);
                    let _ = crate::facts::purge_staged_ranges(&world, &open_ranges);
                    crate::terminal::say_note(&format!(
                        "[job] migrated {migrated} legacy staged fact(s) for open job \"{open_name}\" into its \
                         isolated sleep sidecar"
                    ));
                }
                Err(error) => {
                    crate::terminal::warn(&format!(
                        "[job] could not migrate legacy staged facts for open job \"{open_name}\": {error}"
                    ));
                }
            }
        }
    }

    // 4. Ensure blocked projects' boards/audits are immediately hidden from live DBs.
    if !blocked_project_names().is_empty() {
        crate::projects::scan();
    }
}

// ------------------------------------------------------------------ the command

const HELP: &str = "\
Jobs: a named stretch of work whose record is protected while paused and removed when it ends.

/job                                 list the jobs
/job help                            this text (also -h, --help, ?)
/job start <name> [--project <p>]    open a job: everything appended from now is covered
/job pause <name>                    temporarily redact its memories and hide linked projects
/job resume <name>                   restore its redacted memories and linked projects, open a new span
/job link <name> <project>           associate a project folder with a job (open, paused or closed)
/job unlink <name> <project>         remove a project association from a job
/job close <name>                    a preview of the removal, and nothing else
/job close <name> --yes              permanently remove archive content, indexes, saved calls,
                                     gists, compaction windows, staged facts, mistakes, typed
                                     history and worker journal (linked projects stay blocked)
/job show <name>                     one job's spans, linked projects and counts

A job covers everything appended while it was open, not everything about a
topic: time is the only thing that can be judged reliably. Pausing temporarily
redacts its memories into a private vault (restored on resume) and blocks tool
calls, tool outputs and project access referencing the job or its projects.
One job is open at a time.

The name is kept in the job list only (/job list): the markers left in place of
redacted content never carry it.

Projects created while a job is open are linked automatically, and existing
projects can be linked or unlinked at any time with /job link / /job unlink.

Deep sleep continues to run while a job is open or paused: non-job events
consolidate into base memory (skipping all job spans), while an open job's
checkpoint, consolidated facts, and episodes live in an isolated per-job
sidecar that is hidden on pause, remounted on resume, and permanently deleted
on close.";

/// Whether this command is about to redact, restore, or change job/project
/// visibility, so a caller must quiesce background folding and compaction first.
pub fn will_remove(command: &str) -> bool {
    let mut words = command.split_whitespace();
    if words.next() != Some("/job") {
        return false;
    }
    match words.next() {
        Some("close") => command.split_whitespace().any(|word| word == "--yes"),
        Some("pause" | "resume" | "link" | "unlink") => true,
        _ => false,
    }
}

/// Returns None if `command` isn't a /job command.
pub fn handle_operator_command(
    memory: &Hippocampus,
    command: &str,
) -> Option<std::result::Result<String, String>> {
    let mut words = command.split_whitespace();
    if words.next()? != "/job" {
        return None;
    }
    let args: Vec<&str> = words.collect();
    Some(run(memory, &args).map_err(|error| format!("[job] {error}")))
}

fn validate_job_name(name: &str, usage: &str) -> Result<String> {
    if name.is_empty() || name.starts_with("--") {
        return Err(format!("usage: {usage}"));
    }
    if name.chars().count() > MAX_NAME {
        return Err(format!("that name is longer than {MAX_NAME} characters"));
    }
    if !name.chars().all(|c| c.is_alphanumeric() || "-_.".contains(c)) {
        return Err("a job name holds letters, digits, '-', '_' and '.' only".into());
    }
    Ok(name.to_owned())
}

fn clean_project_name(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_matches('/');
    let trimmed = trimmed.strip_prefix("projects/").unwrap_or(trimmed).trim_matches('/');
    if trimmed.is_empty()
        || trimmed.starts_with('.')
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed == "."
        || trimmed == ".."
        || trimmed.eq_ignore_ascii_case("inbox")
        || trimmed.eq_ignore_ascii_case("imported")
    {
        return None;
    }
    Some(trimmed.to_owned())
}

fn name_of(args: &[&str], sub: &str) -> Result<String> {
    let name = args.get(1).copied().unwrap_or_default();
    let usage = format!("/job {sub} <name>");
    let name = validate_job_name(name, &usage)?;
    // A name holds no spaces, so anything after it was meant to be part of one
    // and would name a different job than the one typed. `--yes` is the only
    // word allowed after a name, and only where it means something.
    let extra: Vec<&str> = args[2..].iter().copied().filter(|word| *word != "--yes").collect();
    if !extra.is_empty() {
        return Err(format!(
            "a job name is one word, so \"{}\" is not part of it: /job {sub} <name>",
            extra.join(" ")
        ));
    }
    if args.contains(&"--yes") && sub != "close" {
        return Err(format!("--yes means nothing to /job {sub}"));
    }
    Ok(name)
}

fn parse_start(args: &[&str]) -> Result<(String, Option<String>)> {
    let name = args.get(1).copied().unwrap_or_default();
    let name = validate_job_name(name, "/job start <name> [--project <project>]")?;
    let rest = &args[2..];
    match rest {
        [] => Ok((name, None)),
        ["--project", project] => {
            let clean = clean_project_name(project)
                .ok_or_else(|| format!("invalid project name \"{project}\" (cannot be empty, nested, inbox or imported)"))?;
            Ok((name, Some(clean)))
        }
        _ if rest.contains(&"--yes") => Err("--yes means nothing to /job start".into()),
        _ => Err(format!(
            "a job name is one word, so \"{}\" is not part of it: /job start <name> [--project <project>]",
            rest.join(" ")
        )),
    }
}

fn parse_link(args: &[&str], sub: &str) -> Result<(String, String)> {
    let usage = format!("/job {sub} <job> <project>");
    if args.len() != 3 {
        return Err(format!("usage: {usage}"));
    }
    let job = validate_job_name(args[1], &usage)?;
    let project = clean_project_name(args[2])
        .ok_or_else(|| format!("invalid project name \"{}\" (cannot be empty, nested, inbox or imported)", args[2]))?;
    Ok((job, project))
}

fn run(memory: &Hippocampus, args: &[&str]) -> Result<String> {
    let sub = args.first().copied().unwrap_or("list");
    match sub {
        "help" | "-h" | "--help" | "?" => Ok(HELP.to_owned()),
        "list" => list(memory),
        "show" => show(memory, &name_of(args, "show")?),
        "start" => {
            let (name, project) = parse_start(args)?;
            start(memory, &name, project.as_deref())
        }
        "pause" => pause(memory, &name_of(args, "pause")?),
        "resume" => resume(memory, &name_of(args, "resume")?),
        "link" => {
            let (job, project) = parse_link(args, "link")?;
            link_project(memory, &job, &project)
        }
        "unlink" => {
            let (job, project) = parse_link(args, "unlink")?;
            unlink_project(memory, &job, &project)
        }
        "close" => close(memory, &name_of(args, "close")?, args.contains(&"--yes")),
        other => Err(format!("unknown subcommand '{other}'\n{HELP}")),
    }
}

fn list(memory: &Hippocampus) -> Result<String> {
    let latest = memory.last_event_id();
    let lines = with(|jobs| {
        jobs.jobs
            .iter()
            .map(|job| {
                let events = match &job.purged {
                    Some(purged) => format!("{} events removed", purged.events),
                    None if job.state == State::Paused && job.vault.is_some() => {
                        format!("{} events (temporarily redacted)", job.events(latest))
                    }
                    None => format!("{} events", job.events(latest)),
                };
                let projects = if job.projects.is_empty() {
                    String::new()
                } else {
                    format!("  [projects: {}]", job.projects.join(", "))
                };
                format!("{:<20} {:<7} {events}{projects}", job.name, state_word(job.state))
            })
            .collect::<Vec<_>>()
    })
    .unwrap_or_default();
    if lines.is_empty() {
        Ok("[job] none yet. /job start <name> opens one.".into())
    } else {
        Ok(lines.join("\n"))
    }
}

fn show(memory: &Hippocampus, name: &str) -> Result<String> {
    let latest = memory.last_event_id();
    with(|jobs| match jobs.get(name) {
        None => Err(format!("no job {name}")),
        Some(job) => {
            let mut lines = vec![format!(
                "{} — {}, opened {}{}",
                job.name,
                state_word(job.state),
                job.opened_at,
                job.closed_at.as_ref().map(|at| format!(", closed {at}")).unwrap_or_default()
            )];
            if !job.projects.is_empty() {
                let status = if job.state == State::Open { "accessible" } else { "blocked" };
                lines.push(format!("  projects ({status}): {}", job.projects.join(", ")));
            }
            for (index, span) in job.spans.iter().enumerate() {
                lines.push(match span.through_event_id {
                    Some(through) => format!("  span {}: events #{}..#{through}", index + 1, span.from_event_id),
                    None => format!("  span {}: events #{}.. (open)", index + 1, span.from_event_id),
                });
            }
            if let Some(purged) = &job.purged {
                let sidecar_note = if purged.sidecar_deleted {
                    format!(
                        ", sleep sidecar ({} facts, {} episodes)",
                        purged.sidecar_facts, purged.sidecar_episodes
                    )
                } else {
                    String::new()
                };
                lines.push(format!(
                    "  removed: {} events, {} calls, {} blobs, {} gists, {} open items, {} compaction windows, \
                     {} staged facts, {} mistakes ({} history lines), {} typed lines, {} worker records, \
                     {} keyword rows, {} semantic rows{sidecar_note}",
                    purged.events,
                    purged.calls,
                    purged.blobs,
                    purged.gists,
                    purged.open_items,
                    purged.compaction_windows,
                    purged.staged_facts,
                    purged.mistakes,
                    purged.history_lines,
                    purged.typed_lines,
                    purged.worker_records,
                    purged.keyword_rows,
                    purged.semantic_rows
                ));
            } else {
                if job.state == State::Paused && job.vault.is_some() {
                    lines.push(format!(
                        "  covers {} events (temporarily redacted in pause vault; restored on /job resume {})",
                        job.events(latest),
                        job.name
                    ));
                } else {
                    lines.push(format!("  covers {} events so far", job.events(latest)));
                }
                if let Some(ref sid) = job.sidecar {
                    let sp = sidecar_path(data_dir(memory), sid);
                    let (facts, episodes, cp_through) = sidecar_summary(&sp);
                    if facts > 0 || episodes > 0 || cp_through.is_some() {
                        let mounted = if job.state == State::Open {
                            "mounted"
                        } else {
                            "unmounted while paused"
                        };
                        let cp = cp_through
                            .map(|id| format!(", checkpoint through #{id}"))
                            .unwrap_or_default();
                        lines.push(format!(
                            "  sleep sidecar ({mounted}): {facts} fact(s), {episodes} episode(s){cp}"
                        ));
                    }
                }
            }
            Ok(lines.join("\n"))
        }
    })
    .unwrap_or_else(|| Err("no data folder: jobs are unavailable in this mode".into()))
}

/// Resolve a project folder name on disk (case-insensitively) when `projects/`
/// is initialized; returns the exact on-disk folder name.
fn resolve_existing_project(name: &str) -> Result<String> {
    let Some(root) = crate::projects::root() else {
        return Ok(name.to_owned());
    };
    let entries = fs::read_dir(&root)
        .map_err(|error| format!("cannot inspect projects folder ({error})"))?;
    for entry in entries.flatten() {
        if entry.file_type().is_ok_and(|t| t.is_dir())
            && let Some(folder) = entry.file_name().to_str()
            && folder.eq_ignore_ascii_case(name)
        {
            return Ok(folder.to_owned());
        }
    }
    Err(format!("no project folder \"{name}\" under projects/"))
}

fn find_unlinked_same_named_project(jobs: &Jobs, job_name: &str) -> Option<String> {
    let root = crate::projects::root()?;
    let entries = fs::read_dir(&root).ok()?;
    for entry in entries.flatten() {
        if entry.file_type().is_ok_and(|t| t.is_dir())
            && let Some(folder) = entry.file_name().to_str()
            && let Some(clean) = clean_project_name(folder)
            && clean.eq_ignore_ascii_case(job_name)
        {
            let taken = jobs
                .jobs
                .iter()
                .any(|j| j.projects.iter().any(|p| p.eq_ignore_ascii_case(&clean)));
            if !taken {
                return Some(clean);
            }
        }
    }
    None
}

fn start(memory: &Hippocampus, name: &str, explicit_project: Option<&str>) -> Result<String> {
    let resolved_project = match explicit_project {
        Some(project) => Some(resolve_existing_project(project)?),
        None => None,
    };
    let from = memory.last_event_id() + 1;
    let at = Local::now().to_rfc3339();
    let mut linked_project: Option<String> = None;
    change(|jobs| {
        if let Some(existing) = jobs.get(name) {
            return Err(format!(
                "there is already a job called {name} ({}). Names are kept after a close, so its record stays \
                 accountable; pick another",
                state_word(existing.state)
            ));
        }
        if let Some(open) = jobs.open() {
            return Err(format!(
                "job \"{}\" is open: pause or close it first. One job is open at a time, so that every event \
                 belongs to one of them",
                open.name
            ));
        }
        let mut projects = Vec::new();
        if let Some(project) = &resolved_project {
            if let Some(owner) = jobs
                .jobs
                .iter()
                .find(|j| j.projects.iter().any(|p| p.eq_ignore_ascii_case(project)))
            {
                return Err(format!(
                    "project \"{project}\" is already linked to job \"{}\"; /job unlink {} {project} first",
                    owner.name, owner.name
                ));
            }
            projects.push(project.clone());
            linked_project = Some(project.clone());
        } else if let Some(found) = find_unlinked_same_named_project(jobs, name) {
            projects.push(found.clone());
            linked_project = Some(found);
        }
        jobs.jobs.push(Job {
            name: name.to_owned(),
            state: State::Open,
            opened_at: at.clone(),
            closed_at: None,
            spans: vec![Span { from_event_id: from, through_event_id: None, from: at.clone(), to: None }],
            purged: None,
            typed_elsewhere: Vec::new(),
            vault: None,
            sidecar: Some(crate::conversations::new_uuid()),
            projects,
            mor_domains: Vec::new(),
        });
        Ok(())
    })?;
    let mut msg = format!(
        "[job] {name} open from event #{from}. Everything appended until it pauses or closes is covered. Deep sleep \
         isolates this job's checkpoint, facts, and episodes into a per-job sidecar (hidden on pause, permanently \
         deleted on close).\n        The redaction reads \"{MARKER}\" on close (\"{PAUSED_MARKER}\" while \
         paused): the name stays in the job list only."
    );
    if let Some(project) = linked_project {
        msg.push_str(&format!("\n        Linked project: {project}."));
    }
    Ok(msg)
}

fn link_project(memory: &Hippocampus, name: &str, project: &str) -> Result<String> {
    let resolved = resolve_existing_project(project)?;
    let state = change(|jobs| {
        if let Some(owner) = jobs
            .jobs
            .iter()
            .find(|j| j.name != name && j.projects.iter().any(|p| p.eq_ignore_ascii_case(&resolved)))
        {
            return Err(format!(
                "project \"{resolved}\" is already linked to job \"{}\"; /job unlink {} {resolved} first",
                owner.name, owner.name
            ));
        }
        let job = jobs.get_mut(name).ok_or_else(|| format!("no job {name}"))?;
        if job.projects.iter().any(|p| p.eq_ignore_ascii_case(&resolved)) {
            return Err(format!("project \"{resolved}\" is already linked to job \"{name}\""));
        }
        job.projects.push(resolved.clone());
        Ok(job.state)
    })?;
    crate::projects::scan();
    if matches!(state, State::Paused | State::Closed) {
        crate::context::resume::forget(data_dir(memory));
        mark_rotation_owed();
        Ok(format!(
            "[job] linked project \"{resolved}\" to {} job \"{name}\". Access to \"{resolved}\" (pages, boards, \
             audits and VM /share) is now blocked until the job is resumed.",
            state_word(state)
        ))
    } else {
        Ok(format!(
            "[job] linked project \"{resolved}\" to open job \"{name}\". It will be blocked automatically whenever \
             \"{name}\" is paused or closed."
        ))
    }
}

fn unlink_project(memory: &Hippocampus, name: &str, project: &str) -> Result<String> {
    let (removed_name, state) = change(|jobs| {
        let job = jobs.get_mut(name).ok_or_else(|| format!("no job {name}"))?;
        let Some(pos) = job.projects.iter().position(|p| p.eq_ignore_ascii_case(project)) else {
            return Err(format!("project \"{project}\" is not linked to job \"{name}\""));
        };
        let removed = job.projects.remove(pos);
        Ok((removed, job.state))
    })?;
    crate::projects::scan();
    if matches!(state, State::Paused | State::Closed) {
        crate::context::resume::forget(data_dir(memory));
        mark_rotation_owed();
    }
    Ok(format!("[job] unlinked project \"{removed_name}\" from job \"{name}\"."))
}

#[derive(Default)]
struct PauseReport {
    events: usize,
    gists: usize,
    open_items: usize,
    compaction_windows: usize,
    staged_facts: usize,
    worker_records: usize,
    keyword_rows: usize,
    semantic_rows: usize,
    goal_paused: bool,
    notes: Vec<String>,
}

/// Core temporary-redaction routine shared by `/job pause` (`closing_open_span
/// = true`) and startup reconciliation of legacy paused jobs (`false`).
///
/// Always persists the private pause vault to disk BEFORE redacting the archive
/// or deleting rows from any derived store, so a crash at any point never loses
/// job memories.
fn stash_paused_job(memory: &Hippocampus, name: &str, closing_open_span: bool) -> Result<PauseReport> {
    let data = data_dir(memory);
    let world = memory.archive_path().with_file_name("world_model.sqlite3");
    let at = Local::now().to_rfc3339();

    let (existing_vault_id, windows_initial, job_projects) = with(|jobs| {
        jobs.get(name)
            .map(|job| (job.vault.clone(), job.windows(), job.projects.clone()))
    })
    .flatten()
    .ok_or_else(|| format!("no job {name}"))?;

    let vault_id = existing_vault_id
        .clone()
        .unwrap_or_else(crate::conversations::new_uuid);
    let mut vault = if let Some(ref existing_id) = existing_vault_id
        && vault_path(data, existing_id).exists()
    {
        read_vault(data, existing_id)?
    } else {
        PausedVault::default()
    };

    let mut report = PauseReport::default();
    let mut all_ids: BTreeSet<u64> = BTreeSet::new();
    let layers = crate::memory::layers::MemoryLayers::beside_archive(memory.archive_path());

    // Snapshot -> persist vault -> redact archive, looping until no new events
    // land while the open span is being sealed.
    let mut latest;
    let mut passes = 0;
    loop {
        latest = memory.last_event_id();
        let ranges = with(|jobs| jobs.get(name).map(|job| job.ranges(latest)))
            .flatten()
            .unwrap_or_default();
        let windows = with(|jobs| jobs.get(name).map(Job::windows))
            .flatten()
            .unwrap_or_else(|| windows_initial.clone());

        let snap = memory
            .snapshot_ranges(&ranges, &[PAUSED_MARKER, MARKER])
            .map_err(|error| format!("could not snapshot archive ({error}); nothing changed"))?;
        for id in &snap.ids {
            all_ids.insert(*id);
        }
        let ids_to_redact: BTreeSet<u64> = snap.lines.keys().copied().collect();

        let mut incoming = PausedVault {
            archive_lines: snap.lines,
            typed: snap.typed,
            semantic: crate::archive::stash_semantic(memory, &snap.ids),
            layers: layers.snapshot_job(name, &ranges).unwrap_or_default(),
            compaction_windows: crate::sleep::continuous::snapshot_ranges(memory, &ranges).unwrap_or_default(),
            staged_facts: crate::facts::snapshot_staged_ranges(&world, &ranges).unwrap_or_default(),
            worker_journal: crate::subagent::snapshot_journal_windows(&windows).unwrap_or_default(),
            goal: crate::goal::snapshot_for_pause(name),
            mor_paused: if passes == 0 {
                match crate::mor::pause_for_job(name, &job_projects) {
                    Ok(saved) if !saved.active.is_empty() || !saved.pinned.is_empty() => Some(saved),
                    Ok(_) => None,
                    Err(error) => {
                        report.notes.push(format!("unmounting MoR domains failed: {error}"));
                        None
                    }
                }
            } else {
                None
            },
        };
        // Avoid storing an empty semantic payload.
        if incoming.semantic.as_ref().is_some_and(|s| s.events.is_empty()) {
            incoming.semantic = None;
        }
        vault.merge(incoming);

        // Persist vault and record its ID in `jobs.json` BEFORE mutating any store.
        write_vault(data, &vault_id, &vault)?;
        change(|jobs| {
            let job = jobs.get_mut(name).ok_or(format!("no job {name}"))?;
            if job.vault.is_none() {
                job.vault = Some(vault_id.clone());
            }
            Ok(())
        })?;

        if !ids_to_redact.is_empty() {
            let redacted = memory
                .redact_ids(&ids_to_redact, PAUSED_MARKER)
                .map_err(|error| format!("the archive was not redacted ({error}); vault kept safely"))?;
            report.events += redacted.events;
            if redacted.unreadable > 0 {
                report.notes.push(format!(
                    "{} archive line(s) would not parse and were temporarily replaced",
                    redacted.unreadable
                ));
            }
        }

        passes += 1;
        if !closing_open_span || memory.last_event_id() == latest {
            break;
        }
        if passes >= 3 {
            return Err(format!(
                "events kept being appended through {passes} passes of the pause redaction, so \"{name}\" stays \
                 open; stop the active writer and run /job pause {name} again"
            ));
        }
    }

    // Seal the span and mark the job Paused now that all covered archive lines
    // are safely in the vault and temporarily redacted.
    change(|jobs| {
        let job = jobs.get_mut(name).ok_or(format!("no job {name}"))?;
        if closing_open_span {
            job.end_span(latest, &at);
        }
        job.state = State::Paused;
        job.vault = Some(vault_id.clone());
        Ok(())
    })?;

    let ranges = with(|jobs| jobs.get(name).map(|job| job.ranges(latest)))
        .flatten()
        .unwrap_or_default();
    let windows = with(|jobs| jobs.get(name).map(Job::windows))
        .flatten()
        .unwrap_or_default();

    let all_ids_vec: Vec<u64> = all_ids.into_iter().collect();
    let forgotten = crate::archive::forget_events(memory, &all_ids_vec);
    report.keyword_rows = forgotten.keyword_rows;
    report.semantic_rows = forgotten.semantic_rows;
    for failure in forgotten.failures {
        report.notes.push(format!("clearing {failure}"));
    }

    match layers.purge_job(name, &ranges) {
        Ok((gists, items)) => {
            report.gists = gists;
            report.open_items = items;
        }
        Err(error) => report.notes.push(format!("stashing memory layers failed: {error}")),
    }

    match crate::sleep::continuous::forget_ranges(memory, &ranges) {
        Ok(n) => report.compaction_windows = n,
        Err(error) => report.notes.push(format!("stashing compaction windows failed: {error}")),
    }

    match crate::facts::purge_staged_ranges(&world, &ranges) {
        Ok(n) => report.staged_facts = n,
        Err(error) => report.notes.push(format!("stashing staged facts failed: {error}")),
    }

    match crate::subagent::forget_journal_windows(&windows) {
        Ok(n) => report.worker_records = n,
        Err(error) => report.notes.push(format!("stashing worker journal failed: {error}")),
    }

    match crate::goal::pause_job(name) {
        Ok(Some(_)) => report.goal_paused = true,
        Ok(None) => {}
        Err(error) => report.notes.push(format!("pausing goal failed: {error}")),
    }

    crate::context::resume::forget(data);
    crate::conversations::job_paused(name);
    crate::tabs::editor_forget_copies();

    let pin = memory.archive_path().with_file_name("daily_sleep_window.json");
    if pin.exists() {
        let _ = fs::remove_file(&pin);
    }
    if let Some(sid) = with(|jobs| jobs.get(name).and_then(|j| j.sidecar.clone())).flatten() {
        let sp = sidecar_path(data, &sid);
        delete_sidecar_progress(&sp);
        checkpoint_sidecar_wal(&sp);
    }

    mark_rotation_owed();
    crate::projects::scan();
    Ok(report)
}

fn pause(memory: &Hippocampus, name: &str) -> Result<String> {
    if crate::calls::current_turn().is_some() {
        return Err(format!(
            "s0ma is in the middle of a turn; let the turn finish (or interrupt it) before pausing \"{name}\" so \
             nothing from the turn leaks past the pause"
        ));
    }
    let state = with(|jobs| jobs.get(name).map(|job| job.state))
        .flatten()
        .ok_or_else(|| format!("no job {name}"))?;
    match state {
        State::Closed => return Err(format!("{name} is closed")),
        State::Paused => return Err(format!("{name} is already paused")),
        State::Open => {}
    }

    let report = stash_paused_job(memory, name, true)?;
    let latest = memory.last_event_id();
    let linked: Vec<String> = with(|jobs| jobs.get(name).map(|j| j.projects.clone()))
        .flatten()
        .unwrap_or_default();

    let mut reply = format!(
        "[job] {name} paused at event #{latest}. Temporarily redacted: {} archive events, {} gists, {} open items, \
         {} compaction windows, {} staged facts, {} worker records, {} keyword rows, {} semantic rows.",
        report.events,
        report.gists,
        report.open_items,
        report.compaction_windows,
        report.staged_facts,
        report.worker_records,
        report.keyword_rows,
        report.semantic_rows
    );
    if report.goal_paused {
        reply.push_str(" Goal stashed until resume.");
    }
    let sidecar_id = with(|jobs| jobs.get(name).and_then(|j| j.sidecar.clone())).flatten();
    let (sc_facts, sc_episodes, sc_cp) = sidecar_id
        .as_deref()
        .map(|sid| sidecar_summary(&sidecar_path(data_dir(memory), sid)))
        .unwrap_or((0, 0, None));
    if sc_facts > 0 || sc_episodes > 0 || sc_cp.is_some() {
        reply.push_str(&format!(
            "\n        Unmounted job sleep sidecar ({sc_facts} fact(s), {sc_episodes} episode(s)); hidden until \
             /job resume {name}."
        ));
    }
    if !linked.is_empty() {
        reply.push_str(&format!("\n        Blocked linked project(s): {}.", linked.join(", ")));
    }
    if !report.notes.is_empty() {
        reply.push_str("\n        ");
        reply.push_str(&report.notes.join("\n        "));
    }
    reply.push_str(&format!(
        "\n        Tool calls and tool outputs referencing this job are blocked while paused; /job resume {name} \
         restores its memories and linked projects."
    ));
    Ok(reply)
}

fn resume(memory: &Hippocampus, name: &str) -> Result<String> {
    let (vault_id, existing_sidecar_id, old_ranges) = with(|jobs| {
        if let Some(open) = jobs.open()
            && open.name != name
        {
            return Err(format!("job \"{}\" is open: pause or close it first", open.name));
        }
        let job = jobs.get(name).ok_or_else(|| format!("no job {name}"))?;
        match job.state {
            State::Closed => Err(format!("{name} is closed: its record has been removed, and it cannot reopen")),
            State::Open => Err(format!("{name} is already open")),
            State::Paused => Ok((job.vault.clone(), job.sidecar.clone(), job.ranges(memory.last_event_id()))),
        }
    })
    .unwrap_or_else(|| Err("no data folder: jobs are unavailable in this mode".into()))?;

    let data = data_dir(memory);
    let target_sidecar_id = existing_sidecar_id.unwrap_or_else(crate::conversations::new_uuid);
    let target_sidecar_path = sidecar_path(data, &target_sidecar_id);
    let vault = match &vault_id {
        Some(id) => Some(read_vault(data, id)?),
        None => None,
    };

    let mut restored_events = 0usize;
    let mut restored_gists = 0usize;
    let mut restored_items = 0usize;
    let mut restored_windows = 0usize;
    let mut restored_facts = 0usize;
    let mut restored_journal = 0usize;
    let mut restored_semantic = 0usize;
    let mut notes: Vec<String> = Vec::new();

    if let Some(vault) = &vault {
        let restored_ids = memory
            .restore_lines(&vault.archive_lines)
            .map_err(|error| format!("could not restore archive lines ({error}); job remains paused"))?;
        restored_events = restored_ids.len();

        // Drop any `PAUSED_MARKER` rows indexed while paused and clear FTS mark
        // so keyword search immediately re-indexes the restored archive text.
        let forgotten = crate::archive::forget_events(memory, &restored_ids);
        for failure in forgotten.failures {
            notes.push(format!("refreshing index failed: {failure}"));
        }
        if let Some(semantic) = &vault.semantic {
            match crate::archive::restore_semantic(memory, semantic) {
                Ok(n) => restored_semantic = n,
                Err(error) => notes.push(format!("restoring semantic vectors failed (will re-embed): {error}")),
            }
        }

        let layers = crate::memory::layers::MemoryLayers::beside_archive(memory.archive_path());
        match layers.restore_stashed(&vault.layers) {
            Ok((g, i)) => {
                restored_gists = g;
                restored_items = i;
            }
            Err(error) => notes.push(format!("restoring memory layers failed: {error}")),
        }

        match crate::sleep::continuous::restore_windows(memory, &old_ranges, &vault.compaction_windows) {
            Ok(n) => restored_windows = n,
            Err(error) => notes.push(format!("restoring compaction windows failed: {error}")),
        }

        // Restore any stashed staged facts straight into the job's isolated
        // sidecar (never back into shared base `world_model.sqlite3`).
        if !vault.staged_facts.is_empty() {
            if let Some(parent) = target_sidecar_path.parent() {
                let _ = ensure_private_dir(parent);
            }
            match crate::facts::restore_staged(&target_sidecar_path, &vault.staged_facts) {
                Ok(n) => {
                    restrict_private_file(&target_sidecar_path);
                    restored_facts = n;
                }
                Err(error) => notes.push(format!("restoring staged facts failed: {error}")),
            }
        }

        match crate::subagent::restore_journal_records(&vault.worker_journal) {
            Ok(n) => restored_journal = n,
            Err(error) => notes.push(format!("restoring worker journal failed: {error}")),
        }

        if let Some(stashed_goal) = &vault.goal {
            match crate::goal::restore_job(name, stashed_goal) {
                Ok(true) => {}
                Ok(false) => notes.push("paused job's goal was not restored because another goal is active".into()),
                Err(error) => notes.push(format!("restoring goal failed: {error}")),
            }
        }

        let pin = memory.archive_path().with_file_name("daily_sleep_window.json");
        if pin.exists() {
            let _ = fs::remove_file(&pin);
        }
    }

    let from = memory.last_event_id() + 1;
    let at = Local::now().to_rfc3339();
    let (linked, sidecar_id) = change(|jobs| {
        if let Some(open) = jobs.open()
            && open.name != name
        {
            return Err(format!("job \"{}\" is open: pause or close it first", open.name));
        }
        let job = jobs.get_mut(name).ok_or(format!("no job {name}"))?;
        if job.state != State::Paused {
            return Err(format!("{name} is no longer paused"));
        }
        job.spans.push(Span {
            from_event_id: from,
            through_event_id: None,
            from: at.clone(),
            to: None,
        });
        job.state = State::Open;
        job.vault = None;
        if job.sidecar.is_none() {
            job.sidecar = Some(target_sidecar_id.clone());
        }
        Ok((job.projects.clone(), job.sidecar.clone()))
    })?;

    if let Some(id) = &vault_id {
        delete_vault(data, id);
    }
    if let Some(sid) = &sidecar_id {
        delete_sidecar_progress(&sidecar_path(data, sid));
    }
    crate::context::resume::forget(data);
    mark_rotation_owed();
    crate::projects::scan();
    if let Some(stashed_mor) = vault.as_ref().and_then(|v| v.mor_paused.as_ref()) {
        match crate::mor::resume_for_job(stashed_mor) {
            Ok(overflow) if !overflow.is_empty() => {
                notes.push(format!(
                    "MoR domain(s) unblocked but waiting for a free active slot (5 total cap): {}",
                    overflow.join(", ")
                ));
            }
            Ok(_) => {}
            Err(error) => notes.push(format!("restoring MoR domains failed: {error}")),
        }
    }

    let mut reply = format!("[job] {name} open again from event #{from}.");
    if vault.is_some() {
        reply.push_str(&format!(
            " Restored: {restored_events} archive events, {restored_gists} gists, {restored_items} open items, \
             {restored_windows} compaction windows, {restored_facts} staged facts, {restored_journal} worker records, \
             {restored_semantic} semantic entries."
        ));
    }
    if let Some(sid) = &sidecar_id {
        let (sc_facts, sc_episodes, sc_cp) = sidecar_summary(&sidecar_path(data, sid));
        if sc_facts > 0 || sc_episodes > 0 || sc_cp.is_some() {
            let cp = sc_cp.map(|id| format!(", checkpoint through #{id}")).unwrap_or_default();
            reply.push_str(&format!(
                "\n        Remounted job sleep sidecar ({sc_facts} fact(s), {sc_episodes} episode(s){cp})."
            ));
        }
    }
    if !linked.is_empty() {
        reply.push_str(&format!("\n        Restored linked project(s): {}.", linked.join(", ")));
    }
    if !notes.is_empty() {
        reply.push_str("\n        ");
        reply.push_str(&notes.join("\n        "));
    }
    Ok(reply)
}

/// What a close would remove, counted before anything is touched.
struct Plan {
    ranges: Vec<(u64, u64)>,
    events: u64,
    mid_turn: bool,
}

fn plan(memory: &Hippocampus, name: &str) -> Result<Plan> {
    let latest = memory.last_event_id();
    let job = with(|jobs| jobs.get(name).cloned())
        .flatten()
        .ok_or_else(|| format!("no job {name}"))?;
    if job.state == State::Closed {
        return Err(format!("{name} is already closed"));
    }
    let ranges = job.ranges(latest);
    Ok(Plan {
        events: ranges.iter().map(|(from, through)| through - from + 1).sum(),
        ranges,
        mid_turn: crate::calls::current_turn().is_some(),
    })
}

fn close(memory: &Hippocampus, name: &str, confirmed: bool) -> Result<String> {
    let plan = plan(memory, name)?;
    if !confirmed {
        let mut lines = vec![format!(
            "[job] closing {name} would remove the content of {} archive events, in {} stretch(es): {}",
            plan.events,
            plan.ranges.len(),
            plan.ranges
                .iter()
                .map(|(from, through)| format!("#{from}..#{through}"))
                .collect::<Vec<_>>()
                .join(", ")
        )];
        lines.push(format!(
            "        Each of those events keeps its number, its time and who spoke; its content becomes \
             \"{MARKER}\" (the job's name is not in it). Also removed: those events' rows in the keyword and \
             semantic indexes, every saved model call from the job (each holds the whole conversation as it \
             was sent), the gists and NOT SETTLED items of the job, the compaction windows covering it, any \
             staged facts from it, the job's isolated deep-sleep sidecar (checkpoint, consolidated facts, \
             and episodes), the /mistake records on those calls, the matching lines of the typed history, \
             and a /goal set during it. Linked projects remain blocked after close."
        ));
        lines.push(
            "        Not removed, because nothing records where it came from: s0ma's own writing in the world \
             model, threads, skills, open loops or its attention note, and any weakness it \
             reported — that log is hash-chained, so it cannot be rewritten at all."
                .into(),
        );
        if plan.mid_turn {
            lines.push(
                "        s0ma is working now. Anything it appends after the close is not covered by the job, \
                 so pause the job instead if this stretch is not finished."
                    .into(),
            );
        }
        lines.push(format!("        This cannot be undone. /job close {name} --yes does it."));
        return Ok(lines.join("\n"));
    }

    if plan.mid_turn {
        return Err(format!(
            "s0ma is in the middle of a turn, and the model call it is making now cannot be removed cleanly: \
             it is not in the call store yet, so nothing here can find it, and its request holds this \
             conversation. Let the turn finish (or interrupt it) and run this again. \"{name}\" stays open \
             until you do, so nothing stops being covered meanwhile."
        ));
    }

    let data = data_dir(memory);
    let world = memory.archive_path().with_file_name("world_model.sqlite3");
    let at = Local::now().to_rfc3339();
    let mut purged = Purged::default();
    let mut notes: Vec<String> = Vec::new();

    // If closing while paused, load the vault first so we keep original
    // operator-typed lines (for input history purge), stashed goal state, and
    // accurate removal counts when the vault is destroyed.
    let (vault_id, sidecar_id) = with(|jobs| {
        jobs.get(name).map(|j| (j.vault.clone(), j.sidecar.clone()))
    })
    .flatten()
    .unwrap_or((None, None));
    let stashed_vault = match &vault_id {
        Some(id) => match read_vault(data, id) {
            Ok(v) => Some(v),
            Err(error) => {
                notes.push(format!("reading pause vault before close failed: {error}"));
                None
            }
        },
        None => None,
    };

    let mut latest;
    let mut passes = 0;
    loop {
        latest = memory.last_event_id();
        let ranges = with(|jobs| jobs.get(name).map(|job| job.ranges(latest)))
            .flatten()
            .unwrap_or_default();
        let redacted = memory
            .redact_ranges(&ranges, MARKER)
            .map_err(|error| format!("the archive was not redacted ({error}); the job is still open"))?;
        purged.events = redacted.events;
        purged.ids = redacted.ids;
        purged.typed.extend(redacted.typed);
        if redacted.unreadable > 0 {
            notes.push(format!(
                "{} archive line(s) would not parse and were replaced whole rather than edited",
                redacted.unreadable
            ));
        }
        passes += 1;
        if memory.last_event_id() == latest {
            break;
        }
        if passes >= 3 {
            return Err(format!(
                "events kept being appended through {passes} passes of the redaction, so some of \"{name}\" \
                 may still hold its content and the job is left open. The redacted part stays redacted. \
                 Find the writer to the archive -- a loop, or a worker -- stop it, and close again."
            ));
        }
    }
    let ids = std::mem::take(&mut purged.ids);
    let mut typed = std::mem::take(&mut purged.typed);
    if let Some(vault) = &stashed_vault {
        typed.extend(vault.typed.iter().cloned());
    }
    typed.extend(with(|jobs| jobs.get(name).map(|job| job.typed_elsewhere.clone())).flatten().unwrap_or_default());

    // Now the span can close: everything it covered has been redacted.
    change(|jobs| {
        let job = jobs.get_mut(name).ok_or(format!("no job {name}"))?;
        job.end_span(latest, &at);
        Ok(())
    })?;
    let ranges = with(|jobs| jobs.get(name).map(|job| job.ranges(latest)))
        .flatten()
        .unwrap_or_default();
    let windows = with(|jobs| jobs.get(name).map(Job::windows)).flatten().unwrap_or_default();

    let mut failed = |what: &str, error: String| notes.push(format!("{what} failed: {error}"));

    let forgotten = crate::archive::forget_events(memory, &ids);
    purged.keyword_rows = forgotten.keyword_rows;
    purged.semantic_rows = forgotten.semantic_rows;
    for failure in forgotten.failures {
        failed("clearing", failure);
    }
    match crate::calls::purge_window(data, &windows, &ranges) {
        Ok(calls) => {
            purged.calls = calls.calls;
            purged.blobs = calls.blobs;
            purged.mistakes = calls.mistakes;
            purged.history_lines = calls.history_lines;
        }
        Err(error) => failed("dropping the saved model calls", error.to_string()),
    }
    crate::context::resume::forget(data);
    crate::conversations::job_closed(name);
    crate::tabs::editor_forget_copies();
    let layers = crate::memory::layers::MemoryLayers::beside_archive(memory.archive_path());
    match layers.purge_job(name, &ranges) {
        Ok((gists, items)) => {
            purged.gists = gists;
            purged.open_items = items;
        }
        Err(error) => failed("clearing the memory of it", error.to_string()),
    }
    match crate::sleep::continuous::forget_ranges(memory, &ranges) {
        Ok(windows) => purged.compaction_windows = windows,
        Err(error) => failed("dropping the compaction windows", error.to_string()),
    }
    match crate::facts::purge_staged_ranges(&world, &ranges) {
        Ok(facts) => purged.staged_facts = facts,
        Err(error) => failed("dropping staged facts", error.to_string()),
    }
    let mut goal_line = None;
    match crate::goal::forget_job(name) {
        Ok(forgotten) => {
            if let Some(line) = forgotten.typed {
                typed.push(line);
            }
            goal_line = match (forgotten.removed, forgotten.scrubbed) {
                (true, _) => Some("The goal set during it was cleared."),
                (false, true) => Some("The goal's note from during it was cleared; the goal itself was set before it."),
                (false, false) => None,
            };
        }
        Err(error) => failed("clearing the goal set during it", error),
    }
    if let Some(stashed_goal) = stashed_vault.as_ref().and_then(|v| v.goal.as_ref()) {
        match crate::goal::close_paused_job(name, stashed_goal) {
            Ok(forgotten) => {
                if let Some(line) = forgotten.typed {
                    typed.push(line);
                }
                if goal_line.is_none() {
                    goal_line = match (forgotten.removed, forgotten.scrubbed) {
                        (true, _) => Some("The goal set during it was cleared."),
                        (false, true) => {
                            Some("The goal's note from during it was cleared; the goal itself was set before it.")
                        }
                        (false, false) => None,
                    };
                }
            }
            Err(error) => failed("finalizing the paused goal", error),
        }
    }
    match purge_typed_history(data, &typed) {
        Ok(lines) => purged.typed_lines = lines,
        Err(error) => failed("clearing the typed history", error.to_string()),
    }
    match crate::subagent::forget_journal_windows(&windows) {
        Ok(records) => purged.worker_records = records,
        Err(error) => failed("clearing the worker journal", error.to_string()),
    }
    // Account for items already moved out of live stores into the pause vault
    // that are now permanently destroyed with the vault.
    if let Some(vault) = &stashed_vault {
        purged.gists += vault.layers.gists.len();
        purged.open_items += vault.layers.open_items.len();
        purged.compaction_windows += vault.compaction_windows.len();
        purged.staged_facts += vault.staged_facts.len();
        purged.worker_records += vault.worker_journal.len();
        if let Some(sem) = &vault.semantic {
            purged.semantic_rows += sem.events.len();
        }
    }
    if let Some(id) = &vault_id {
        delete_vault(data, id);
    }
    if let Some(sid) = &sidecar_id {
        let sp = sidecar_path(data, sid);
        let existed = sp.exists()
            || sidecar_batches_path(&sp).exists()
            || sidecar_window_path(&sp).exists();
        if existed {
            let (facts, episodes, _) = sidecar_summary(&sp);
            purged.sidecar_deleted = true;
            purged.sidecar_facts = facts;
            purged.sidecar_episodes = episodes;
        }
        delete_sidecar(data, sid);
    }

    let (job_projects, job_mor_domains) = with(|jobs| {
        jobs.get(name)
            .map(|j| (j.projects.clone(), j.mor_domains.clone()))
    })
    .flatten()
    .unwrap_or_default();
    let mut archived_mor_names: Vec<String> = Vec::new();
    match crate::mor::archive_and_purge_for_job(name, &job_projects, &job_mor_domains) {
        Ok((mor_counts, domain_names)) => {
            purged.mor_domains_archived = mor_counts.domains_archived;
            purged.mor_chunks_purged = mor_counts.chunks_purged;
            purged.projects_archived = mor_counts.projects_archived;
            archived_mor_names = domain_names;
        }
        Err(error) => failed("archiving & purging MoR domains", error),
    }

    let pin = memory.archive_path().with_file_name("daily_sleep_window.json");
    if pin.exists()
        && let Err(error) = fs::remove_file(&pin) {
            failed("dropping the pinned daily review window", error.to_string());
            notes.push(
                "until that file goes, every deep sleep will refuse with \"daily review source changed\": its \
                 pinned source was just redacted"
                    .into(),
            );
        }

    mark_rotation_owed();
    let counts = purged.clone();
    change(|jobs| {
        let job = jobs.get_mut(name).ok_or(format!("no job {name}"))?;
        job.state = State::Closed;
        job.closed_at = Some(at.clone());
        job.purged = Some(counts);
        job.typed_elsewhere.clear();
        job.vault = None;
        job.sidecar = None;
        for dom in &archived_mor_names {
            if !job.mor_domains.iter().any(|d| d.eq_ignore_ascii_case(dom)) {
                job.mor_domains.push(dom.clone());
            }
        }
        Ok(())
    })?;
    crate::projects::scan();

    let sidecar_note = if purged.sidecar_deleted {
        format!(
            ", sleep sidecar ({} facts, {} episodes)",
            purged.sidecar_facts, purged.sidecar_episodes
        )
    } else {
        String::new()
    };
    let mor_note = if purged.mor_domains_archived > 0 || purged.projects_archived > 0 {
        format!(
            ", {} MoR domain(s) archived & purged ({} chunks), {} project(s) archived",
            purged.mor_domains_archived, purged.mor_chunks_purged, purged.projects_archived
        )
    } else {
        String::new()
    };
    let mut report = format!(
        "[job] {name} closed. Removed: {} archive events' content, {} saved calls ({} stored objects), \
         {} gists, {} open items, {} compaction windows, {} staged facts, {} mistakes, {} typed lines, \
         {} worker records, {} keyword rows, {} semantic rows{sidecar_note}{mor_note}.",
        purged.events,
        purged.calls,
        purged.blobs,
        purged.gists,
        purged.open_items,
        purged.compaction_windows,
        purged.staged_facts,
        purged.mistakes,
        purged.typed_lines,
        purged.worker_records,
        purged.keyword_rows,
        purged.semantic_rows
    );
    if let Some(line) = goal_line {
        report.push(' ');
        report.push_str(line);
    }
    if !notes.is_empty() {
        report.push_str("\n        ");
        report.push_str(&notes.join("\n        "));
        report.push_str("\n        The parts listed above did go. Run /job show ");
        report.push_str(name);
        report.push_str(" for the counts.");
    }
    Ok(report)
}

/// The data folder, from the archive beside it.
fn data_dir(memory: &Hippocampus) -> &Path {
    memory.archive_path().parent().unwrap_or(Path::new("."))
}

/// Take the job's own lines out of the prompt's typed history.
///
/// The history is what ↑ walks back through, and it keeps a plain list of lines
/// with no times and no ids -- so the only thing to match on is the text, which
/// is why the redaction hands it back. Every line equal to one of the operator's
/// redacted events goes; one of them is exactly what was typed.
///
/// Two kinds of line are left alone. A command is not client content and is
/// most of what the history is for -- `/job pause acme` would otherwise go,
/// having been typed during the job and archived like anything else. And a very
/// short line (`y`, `ok`) carries nothing worth removing while matching all
/// over the file.
fn purge_typed_history(data_dir: &Path, typed: &[String]) -> Result<usize> {
    const KEEP_SHORTER_THAN: usize = 12;
    // `/goal <objective>` is the exception among commands: the objective is
    // what was asked, as much the job's as a message.
    let keep = |line: &str| {
        (line.starts_with('/') && !crate::goal::carries_objective(line)) || line.chars().count() < KEEP_SHORTER_THAN
    };
    if typed.is_empty() {
        return Ok(0);
    }
    // Both forms of each line. The history file escapes a newline as `<\n>`
    // (reedline's own encoding), so a pasted multi-line message is one line
    // there and several events here -- and a paste is the case most worth
    // removing.
    let mut doomed: std::collections::HashSet<String> = std::collections::HashSet::new();
    for line in typed.iter().map(|line| line.trim()).filter(|line| !keep(line)) {
        doomed.insert(line.to_owned());
        if line.contains('\n') {
            doomed.insert(line.replace('\n', "<\\n>"));
        }
    }
    remove_from_history(data_dir, &doomed)
}

/// One line typed at the prompt, taken out of its history: the file, the
/// prompt's own memory of this session, and attached terminals'. For a line
/// that carried a secret (`/model key …`).
pub fn forget_typed_line(data_dir: &Path, line: &str) -> Result<usize> {
    remove_from_history(data_dir, &std::iter::once(line.trim().to_owned()).collect())
}

/// `doomed` lines out of `input_history.txt`, and the prompt told to forget
/// what it holds.
fn remove_from_history(data_dir: &Path, doomed: &std::collections::HashSet<String>) -> Result<usize> {
    // Asked for first, and whatever the file turns out to hold. The prompt
    // keeps this session's lines in memory until something syncs, and those are
    // the ones most likely to be the job's -- a file that does not exist yet
    // means exactly that nothing has been written out, not that there is
    // nothing to forget.
    HISTORY_PURGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    // Attached terminals keep their own prompt history, from the same file:
    // told once the file is purged, however this returns, so one that
    // attaches before then hears of it, and one after reads the purged file.
    struct TellAttached;
    impl Drop for TellAttached {
        fn drop(&mut self) {
            crate::terminal::mirror(|| crate::terminal::Mirrored::HistoryPurged);
        }
    }
    let _tell = TellAttached;
    let path = data_dir.join("input_history.txt");
    if !path.exists() {
        return Ok(0);
    }
    let text = fs::read_to_string(&path).map_err(|error| format!("cannot read it: {error}"))?;
    let mut kept = String::new();
    let mut removed = 0;
    for line in text.lines() {
        if doomed.contains(line.trim()) {
            removed += 1;
            continue;
        }
        kept.push_str(line);
        kept.push('\n');
    }
    if removed > 0 {
        let temp = path.with_extension("tmp");
        fs::write(&temp, kept.as_bytes()).map_err(|error| format!("cannot write it: {error}"))?;
        fs::rename(&temp, &path).map_err(|error| format!("cannot replace it: {error}"))?;
    }
    Ok(removed)
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    /// The store is a global, so the tests that use it run one at a time.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    struct Fixture {
        dir: PathBuf,
        memory: Hippocampus,
        _guard: std::sync::MutexGuard<'static, ()>,
        // A close consults the goal, a global too.
        _goal: std::sync::MutexGuard<'static, ()>,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let goal = crate::goal::TEST_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let dir = std::env::temp_dir().join(format!("s0ma-job-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let memory = Hippocampus::new(dir.join("hippocampus.jsonl")).unwrap();
            init(&dir);
            crate::goal::init(&dir);
            // Every global this module keeps, so one test cannot see another's.
            take_rotation_owed();
            with_store(|store| store.unreadable = false);
            Self { dir, memory, _guard: guard, _goal: goal }
        }

        /// One event from the operator, one from the agent, as a turn would leave.
        fn turn(&mut self, said: &str) {
            self.memory.remember_operator(said.to_string()).unwrap();
            self.memory.remember_s0ma(format!("about {said}")).unwrap();
        }

        fn run(&self, command: &str) -> std::result::Result<String, String> {
            handle_operator_command(&self.memory, command).expect("a /job command")
        }

        fn ok(&self, command: &str) -> String {
            self.run(command).unwrap_or_else(|error| panic!("{command}: {error}"))
        }

        fn content(&self, id: u64) -> String {
            self.memory.get_event(id).unwrap().expect("the event is still there").content
        }

        fn lines(&self) -> usize {
            fs::read_to_string(self.dir.join("hippocampus.jsonl")).unwrap().lines().count()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            clear_for_test();
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn a_close_redacts_the_events_and_keeps_every_id() {
        let mut fixture = Fixture::new("close");
        fixture.turn("ordinary work");
        fixture.ok("/job start acme");
        fixture.turn("the client's secret");
        let before = fixture.lines();
        let next_id = fixture.memory.last_event_id() + 1;

        let report = fixture.ok("/job close acme --yes");
        assert!(report.contains("closed"), "{report}");

        // The job's events: content gone, everything else kept.
        assert_eq!(fixture.content(3), MARKER);
        assert_eq!(fixture.content(4), MARKER);
        // The name is in the job list only: nowhere in the archive.
        assert!(!MARKER.contains("acme"));
        assert!(!fs::read_to_string(fixture.dir.join("hippocampus.jsonl")).unwrap().contains("acme"), "the name is not in the archive");
        // Outside the job: untouched.
        assert_eq!(fixture.content(1), "ordinary work");
        assert_eq!(fixture.content(2), "about ordinary work");
        // An id is a line number, so the count may not move and the next event
        // must still take the id it would have.
        assert_eq!(fixture.lines(), before, "a redaction adds and removes no lines");
        fixture.turn("after the close");
        assert_eq!(fixture.content(next_id), "after the close", "the next id is unchanged");

        // Closed for good.
        assert_eq!(open_job(), None);
        assert_eq!(sleep_held(), None);
        assert!(fixture.run("/job resume acme").unwrap_err().contains("closed"));
        assert!(fixture.run("/job close acme").unwrap_err().contains("already closed"));
        let shown = fixture.ok("/job show acme");
        assert!(shown.contains("removed: 2 events"), "{shown}");
    }

    #[test]
    fn a_close_rotates_the_context_because_it_cannot_edit_it() {
        let fixture = Fixture::new("rotation");
        assert!(!take_rotation_owed());
        fixture.ok("/job start acme");
        fixture.ok("/job close acme --yes");
        assert!(take_rotation_owed(), "the live context still holds what the archive no longer does");
        assert!(!take_rotation_owed(), "and the caller is told once");
    }

    #[test]
    fn a_refused_goal_line_typed_during_the_job_goes_at_its_close() {
        let mut fixture = Fixture::new("refused-goal");
        fixture.ok("/job start acme");
        let line = "/goal --turn 5 fix the acme deploy pipeline";
        // As the prompt does, the line is in the history whether or not /goal took it.
        fs::write(fixture.dir.join("input_history.txt"), format!("{line}\n/goal pause\n")).unwrap();
        assert!(crate::goal::handle_command(line, None).unwrap().reply.is_err(), "--turn is not a flag");
        fixture.turn("the deploy key is in the vault");
        fixture.ok("/job close acme --yes");
        let left = fs::read_to_string(fixture.dir.join("input_history.txt")).unwrap();
        assert!(!left.contains("acme"), "{left}");
        assert!(left.contains("/goal pause"));
        assert!(!fs::read_to_string(fixture.dir.join("jobs.json")).unwrap().contains("acme deploy"), "not kept after");
    }

    #[test]
    fn a_name_that_would_not_survive_being_written_into_the_archive_is_refused() {
        let fixture = Fixture::new("names");
        for bad in ["/job start ../etc", "/job start with space", "/job start a\"quote"] {
            assert!(fixture.run(bad).is_err(), "{bad} was accepted");
        }
        assert!(fixture.run(&format!("/job start {}", "x".repeat(MAX_NAME + 1))).is_err());
        assert!(fixture.run("/job start").unwrap_err().contains("usage"));
        fixture.ok("/job start a-client_1.2");
    }

    /// The weakness log is append-only and hash-chained, and it stores an
    /// excerpt of every event it cites. Citing a job event would leave the only
    /// surviving copy of it in the one file a close cannot edit.
    #[test]
    fn a_weakness_cannot_cite_an_event_the_close_will_redact() {
        let mut fixture = Fixture::new("weakness");
        fixture.turn("ordinary work");
        fixture.ok("/job start acme");
        fixture.turn("the client's secret");

        let log = crate::weaknesses::WeaknessLog::beside_archive(fixture.memory.archive_path());
        let report = |events: &str| crate::types::ToolCall {
            id: "c1".into(),
            kind: "function".into(),
            function: crate::types::FunctionCall {
                name: "weakness_report".into(),
                arguments: format!(
                    r#"{{"title":"stated something unsourced","behavior":"said it as fact",
                        "expected":"I say I do not know.",
                        "justification":"the reply states it with nothing in context behind it at all",
                        "event_ids":{events}}}"#
                ),
            },
        };

        let refused: serde_json::Value = serde_json::from_str(
            &crate::weaknesses::execute_with(&log, &fixture.memory, "m", &report("[4]")).unwrap(),
        )
        .unwrap();
        assert_eq!(refused["recorded"], false, "{refused}");
        let error = refused["error"].as_str().unwrap();
        assert!(error.contains("job acme"), "{error}");
        assert!(error.contains("excerpt"), "it says why, not just no: {error}");
        assert!(log.entries().unwrap().is_empty(), "nothing was written");

        // An event from outside the job is fine.
        let accepted: serde_json::Value = serde_json::from_str(
            &crate::weaknesses::execute_with(&log, &fixture.memory, "m", &report("[2]")).unwrap(),
        )
        .unwrap();
        assert_eq!(accepted["recorded"], true, "{accepted}");
    }

    #[test]
    fn pause_temporarily_redacts_all_stores_and_resume_restores_them() {
        let mut fixture = Fixture::new("pause-resume");
        fixture.turn("before job ordinary work");
        fixture.ok("/job start acme");
        fixture.turn("acme secret credential alpha-99");
        let after_span1 = fixture.memory.last_event_id();
        let before_lines = fixture.lines();

        // Populate graded memory layers, continuous compaction, staged facts, and goal.
        let layers = crate::memory::layers::MemoryLayers::beside_archive(fixture.memory.archive_path());
        layers
            .append(&crate::memory::layers::NewGist {
                level: crate::memory::layers::Level::Episode,
                from_event_id: 3,
                through_event_id: 4,
                source_hash: "h1".into(),
                tokens: 12,
                time_label: "today".into(),
                written_by: "test".into(),
                text: "acme secret gist".into(),
                mechanical: false,
                distance: 10,
                job: gist_tag(),
            })
            .unwrap();
        let item_id = layers.next_item_id().unwrap();
        layers
            .add_item(
                item_id,
                &crate::memory::layers::NewOpenItem {
                    from_event_id: 3,
                    through_event_id: 4,
                    text: "acme secret open question".into(),
                    distance: 10,
                    job: gist_tag(),
                },
            )
            .unwrap();

        let compaction_db = crate::db::open(fixture.dir.join("continuous_compaction.sqlite3")).unwrap();
        compaction_db
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS windows(key TEXT PRIMARY KEY,from_id INTEGER NOT NULL,through_id INTEGER NOT NULL,payload TEXT NOT NULL);
                 CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY,value TEXT NOT NULL);",
            )
            .unwrap();
        compaction_db
            .execute(
                "INSERT INTO windows VALUES('w-acme', 3, 4, '{\"key\":\"w-acme\",\"ids\":[3,4],\"source_hash\":\"h\",\"batches\":[],\"complete\":true}')",
                [],
            )
            .unwrap();
        drop(compaction_db);

        let world_path = fixture.dir.join("world_model.sqlite3");
        crate::facts::stage(
            &world_path,
            &[crate::facts::Candidate {
                statement: "acme staging database uses secret token alpha-99".into(),
                basis: "observed",
                evidence: vec![4],
                from_event: 3,
                through_event: 4,
            }],
        )
        .unwrap();

        assert!(crate::goal::handle_command("/goal ship acme release", None).unwrap().reply.is_ok());
        fs::write(
            fixture.dir.join("input_history.txt"),
            "before job ordinary work\nacme secret credential alpha-99\n/goal ship acme release\n",
        )
        .unwrap();

        // While open: tool calls & outputs mentioning `acme` are allowed.
        let acme_call = crate::types::ToolCall {
            id: "t1".into(),
            kind: "function".into(),
            function: crate::types::FunctionCall {
                name: "vm_exec".into(),
                arguments: r#"{"command":"echo acme"}"#.into(),
            },
        };
        assert!(!blocks_tool_call(&acme_call));
        assert!(!blocks_tool_output("hello acme"));
        assert!(note_for_header("H".into()).contains("acme"));

        // Pause: temporary redaction across all stores.
        let paused = fixture.ok("/job pause acme");
        assert!(paused.contains("paused"), "{paused}");
        assert!(take_rotation_owed(), "pause owes a working-context rebuild");

        assert_eq!(fixture.lines(), before_lines, "line count stays invariant");
        assert_eq!(fixture.content(1), "before job ordinary work");
        assert_eq!(fixture.content(3), PAUSED_MARKER);
        assert_eq!(fixture.content(4), PAUSED_MARKER);
        let raw_archive = fs::read_to_string(fixture.dir.join("hippocampus.jsonl")).unwrap();
        assert!(!raw_archive.contains("acme") && !raw_archive.contains("alpha-99"));

        assert!(layers.level(crate::memory::layers::Level::Episode).unwrap().is_empty());
        assert!(layers.open_items().unwrap().is_empty());
        assert!(crate::sleep::continuous::snapshot_ranges(&fixture.memory, &[(3, 4)]).unwrap().is_empty());
        assert!(crate::facts::snapshot_staged_ranges(&world_path, &[(3, 4)]).unwrap().is_empty());
        assert!(crate::goal::current().is_none(), "owned goal is stashed while paused");

        // No job name leakage while paused.
        assert_eq!(note_for_header("H".into()), "H", "paused job name must not enter turn header");
        assert_eq!(gist_tag(), None, "unrelated work during pause must not be tagged with paused job");
        assert_eq!(
            covering_event_display(after_span1, 3).as_deref(),
            Some("a paused job"),
            "covering label must not leak paused job name"
        );

        // Vault file exists with opaque UUID name (no job name).
        let vault_files: Vec<String> = fs::read_dir(fixture.dir.join(VAULT_DIR))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(vault_files.len(), 1);
        assert!(!vault_files[0].contains("acme"));

        // Harness blocks tool calls and outputs mentioning `acme` in any form while paused.
        assert!(blocks_tool_call(&acme_call));
        let encoded_call = crate::types::ToolCall {
            id: "t2".into(),
            kind: "function".into(),
            function: crate::types::FunctionCall {
                name: "vm_exec".into(),
                arguments: r#"{"command":"echo YWNtZQ== | base64 -d"}"#.into(),
            },
        };
        assert!(blocks_tool_call(&encoded_call));
        assert!(blocks_tool_output("found %61%63%6d%65 in logs"));

        // Unrelated work during pause is NOT covered by acme.
        fixture.turn("unrelated work during pause");
        let pause_event_id = fixture.memory.last_event_id();

        // Resume: exact restoration of every stashed store.
        let resumed = fixture.ok("/job resume acme");
        assert!(resumed.contains("Restored: 2 archive events"), "{resumed}");
        assert!(take_rotation_owed(), "resume owes a working-context rebuild");

        assert_eq!(fixture.content(3), "acme secret credential alpha-99");
        assert_eq!(fixture.content(4), "about acme secret credential alpha-99");
        assert_eq!(fixture.content(pause_event_id - 1), "unrelated work during pause");
        assert_eq!(layers.level(crate::memory::layers::Level::Episode).unwrap().len(), 1);
        assert_eq!(layers.open_items().unwrap().len(), 1);
        assert_eq!(crate::sleep::continuous::snapshot_ranges(&fixture.memory, &[(3, 4)]).unwrap().len(), 1);
        let (_, sidecar) = open_job_sidecar_path().expect("resumed job has sidecar");
        assert!(
            crate::facts::snapshot_staged_ranges(&world_path, &[(3, 4)]).unwrap().is_empty(),
            "restored job staged facts must stay out of shared base world_model.sqlite3"
        );
        assert_eq!(crate::facts::snapshot_staged_ranges(&sidecar, &[(3, 4)]).unwrap().len(), 1);
        assert_eq!(crate::goal::current().unwrap().objective, "ship acme release");
        assert!(!blocks_tool_call(&acme_call), "open job is allowed again");
        assert!(fs::read_dir(fixture.dir.join(VAULT_DIR)).unwrap().next().is_none(), "vault removed on resume");

        // Second span + pause + close while paused.
        fixture.turn("acme span two secret beta-42");
        let span2_end = fixture.memory.last_event_id();
        fixture.ok("/job pause acme");
        assert_eq!(fixture.content(3), PAUSED_MARKER);
        assert_eq!(fixture.content(span2_end), PAUSED_MARKER);
        assert_eq!(fixture.content(pause_event_id - 1), "unrelated work during pause");

        let closed = fixture.ok("/job close acme --yes");
        assert!(closed.contains("closed"), "{closed}");
        assert_eq!(fixture.content(3), MARKER);
        assert_eq!(fixture.content(4), MARKER);
        assert_eq!(fixture.content(span2_end - 1), MARKER);
        assert_eq!(fixture.content(span2_end), MARKER);
        assert_eq!(fixture.content(pause_event_id - 1), "unrelated work during pause");
        assert!(fs::read_dir(fixture.dir.join(VAULT_DIR)).unwrap().next().is_none(), "vault deleted on close");

        // Typed history purged even though closed while paused.
        let history = fs::read_to_string(fixture.dir.join("input_history.txt")).unwrap();
        assert!(!history.contains("alpha-99"), "{history}");
        assert!(!history.contains("ship acme release"), "{history}");
        assert!(history.contains("before job ordinary work"), "{history}");

        // Closed job remains blocked by harness guard.
        assert!(blocks_tool_call(&acme_call));
        assert!(blocks_tool_output("ACME"));
    }

    #[test]
    fn backwards_compat_reconciles_legacy_paused_job_and_blocks_linked_projects() {
        let mut fixture = Fixture::new("legacy-compat");
        fixture.turn("ordinary work");
        fixture.turn("legacyclient confidential details");

        // Set up a projects root with BOTH a same-named project (`legacyclient`)
        // and a differently-named project (`secretproj`) plus an unrelated one (`publicproj`).
        let share_dir = fixture.dir.join("share");
        let projects_root = share_dir.join("projects");
        fs::create_dir_all(projects_root.join("legacyclient")).unwrap();
        fs::write(projects_root.join("legacyclient/index.md"), "# Legacy Client\nTop secret\n").unwrap();
        fs::create_dir_all(projects_root.join("secretproj")).unwrap();
        fs::write(projects_root.join("secretproj/index.md"), "# Secret Project\nHidden notes\n").unwrap();
        fs::create_dir_all(projects_root.join("publicproj")).unwrap();
        fs::write(projects_root.join("publicproj/index.md"), "# Public Project\nVisible\n").unwrap();
        crate::projects::set_for_test(Some(projects_root.clone()), &fixture.dir);
        crate::audit::set_store_for_test(fixture.dir.join("audit.sqlite3"));

        // Write a pre-upgrade `jobs.json` with NO `vault` and NO `projects` fields.
        let legacy_json = r#"{
  "jobs": [
    {
      "name": "legacyclient",
      "state": "paused",
      "opened_at": "2026-10-01T10:00:00-06:00",
      "spans": [
        {
          "from_event_id": 3,
          "through_event_id": 4,
          "from": "2026-10-01T10:00:00-06:00",
          "to": "2026-10-01T11:00:00-06:00"
        }
      ]
    }
  ]
}"#;
        fs::write(fixture.dir.join(FILE), legacy_json).unwrap();

        // Reload and reconcile as App::load does on startup.
        init(&fixture.dir);
        reconcile_paused(&fixture.memory);

        // 1. Legacy paused job's unredacted memories were automatically temporarily redacted.
        assert_eq!(fixture.content(3), PAUSED_MARKER);
        assert_eq!(fixture.content(4), PAUSED_MARKER);
        assert_eq!(fixture.content(1), "ordinary work");

        // 2. Same-named project was automatically linked and blocked.
        assert_eq!(job_of_project("legacyclient"), Some(("legacyclient".into(), State::Paused)));
        assert!(crate::projects::is_blocked_rel("legacyclient/index.md"));
        assert!(!crate::projects::is_blocked_rel("secretproj/index.md"));

        // 3. Operator retroactively links `secretproj` to the already-paused job.
        let linked = fixture.ok("/job link legacyclient secretproj");
        assert!(linked.contains("blocked"), "{linked}");
        assert!(crate::projects::is_blocked_rel("secretproj/index.md"));

        // 4. project_read / page_write refuse blocked projects and omit them from listings.
        let call = |name: &str, args: serde_json::Value| crate::types::ToolCall {
            id: "c".into(),
            kind: "function".into(),
            function: crate::types::FunctionCall { name: name.into(), arguments: args.to_string() },
        };
        let listed: serde_json::Value =
            serde_json::from_str(&crate::projects::tools::execute(&call("project_read", serde_json::json!({}))).unwrap())
                .unwrap();
        let proj_names: Vec<&str> = listed["projects"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p["project"].as_str())
            .collect();
        assert!(proj_names.contains(&"publicproj"), "{proj_names:?}");
        assert!(!proj_names.contains(&"legacyclient"), "{proj_names:?}");
        assert!(!proj_names.contains(&"secretproj"), "{proj_names:?}");

        let read_blocked: serde_json::Value = serde_json::from_str(
            &crate::projects::tools::execute(&call("project_read", serde_json::json!({"path": "secretproj/index.md"})))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(read_blocked["ok"], false, "{read_blocked}");
        assert!(!read_blocked.to_string().contains("legacyclient"), "refusal must not leak job name");

        let write_blocked: serde_json::Value = serde_json::from_str(
            &crate::projects::tools::execute(&call(
                "page_write",
                serde_json::json!({"path": "secretproj/new.md", "markdown": "x"}),
            ))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(write_blocked["ok"], false, "{write_blocked}");

        // 5. Harness tool-call guard also blocks shell commands referencing `secretproj` paths.
        assert!(blocks_tool_call(&call(
            "vm_exec",
            serde_json::json!({"command": "cat /share/projects/secretproj/index.md"})
        )));

        // 6. Resuming restores BOTH memories AND project access!
        fixture.ok("/job resume legacyclient");
        assert_eq!(fixture.content(3), "legacyclient confidential details");
        assert!(!crate::projects::is_blocked_rel("secretproj/index.md"));
        let read_ok: serde_json::Value = serde_json::from_str(
            &crate::projects::tools::execute(&call("project_read", serde_json::json!({"path": "secretproj/index.md"})))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(read_ok["ok"], true, "{read_ok}");
        assert!(read_ok["text"].as_str().unwrap().contains("Hidden notes"));

        // 7. Closing permanently redacts memories AND keeps linked projects blocked.
        fixture.ok("/job close legacyclient --yes");
        assert_eq!(fixture.content(3), MARKER);
        assert!(crate::projects::is_blocked_rel("legacyclient/index.md"));
        assert!(crate::projects::is_blocked_rel("secretproj/index.md"));
        let read_closed: serde_json::Value = serde_json::from_str(
            &crate::projects::tools::execute(&call("project_read", serde_json::json!({"path": "secretproj/index.md"})))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(read_closed["ok"], false, "{read_closed}");

        crate::projects::set_for_test(None, &fixture.dir);
    }

    #[test]
    fn project_auto_links_on_creation_and_follows_rename() {
        let fixture = Fixture::new("project-link");
        let projects_root = fixture.dir.join("projects");
        fs::create_dir_all(&projects_root).unwrap();
        crate::projects::set_for_test(Some(projects_root.clone()), &fixture.dir);

        fixture.ok("/job start alpha");
        // Creating a top-level project while a job is open auto-links it.
        crate::projects::tree::create_folder("", "billing").unwrap();
        assert_eq!(job_of_project("billing"), Some(("alpha".into(), State::Open)));

        // Renaming the project updates the job's link.
        crate::projects::tree::rename("billing", "billing-v2").unwrap();
        assert_eq!(job_of_project("billing"), None);
        assert_eq!(job_of_project("billing-v2"), Some(("alpha".into(), State::Open)));

        // Pausing blocks it; unlinking unblocks it.
        fixture.ok("/job pause alpha");
        assert!(crate::projects::is_blocked_rel("billing-v2/index.md"));
        fixture.ok("/job unlink alpha billing-v2");
        assert!(!crate::projects::is_blocked_rel("billing-v2/index.md"));

        crate::projects::set_for_test(None, &fixture.dir);
    }

    #[test]
    fn boards_inside_a_linked_project_are_blocked_on_pause_and_restored_on_resume() {
        let mut fixture = Fixture::new("project-board");
        let projects_root = fixture.dir.join("projects");
        fs::create_dir_all(projects_root.join("clientproj")).unwrap();
        crate::projects::set_for_test(Some(projects_root.clone()), &fixture.dir);

        let boards = crate::board::BoardStore::beside_archive(fixture.memory.archive_path());
        let models = crate::world_model::Models::new(crate::world_model::path_for(&fixture.memory));

        fixture.ok("/job start acme --project clientproj");
        assert_eq!(job_of_project("clientproj"), Some(("acme".into(), State::Open)));

        let call = |name: &str, args: serde_json::Value| crate::types::ToolCall {
            id: "b".into(),
            kind: "function".into(),
            function: crate::types::FunctionCall { name: name.into(), arguments: args.to_string() },
        };

        // Open a board inside `clientproj` while the job is open.
        let opened: serde_json::Value = {
            let mut ctx = crate::board::Context {
                store: &boards,
                archive: &mut fixture.memory,
                models: &models,
                tests: &crate::vm::GoalTest,
                worker: "s0ma",
                subagent: None,
            };
            serde_json::from_str(
                &crate::board::execute(
                    &mut ctx,
                    &call(
                        "board_open",
                        serde_json::json!({
                            "name": "invoice-bug",
                            "title": "Fix invoice rounding bug",
                            "origin": "Reported by client during billing review",
                            "goal": "Fix rounding mismatch across totals",
                            "goal_test": "cargo test invoice",
                            "goal_test_kind": "command",
                            "in": "clientproj"
                        }),
                    ),
                )
                .unwrap(),
            )
            .unwrap()
        };
        assert_eq!(opened["ok"], true, "{opened}");
        assert!(boards.board("invoice-bug").unwrap().is_some());

        // Pause job: `projects::scan()` pulls the board out of `board.sqlite3`,
        // `board_list` hides it, `board_read` & `board_open` refuse it.
        fixture.ok("/job pause acme");
        assert!(boards.board("invoice-bug").unwrap().is_none(), "paused project board removed from live DB");
        assert!(crate::projects::is_board_name_blocked("invoice-bug"));

        let read_paused: serde_json::Value = {
            let mut ctx = crate::board::Context {
                store: &boards,
                archive: &mut fixture.memory,
                models: &models,
                tests: &crate::vm::GoalTest,
                worker: "s0ma",
                subagent: None,
            };
            serde_json::from_str(
                &crate::board::execute(&mut ctx, &call("board_read", serde_json::json!({"name": "invoice-bug"})))
                    .unwrap(),
            )
            .unwrap()
        };
        assert_eq!(read_paused["ok"], false, "{read_paused}");
        assert!(!read_paused.to_string().contains("acme"), "error must not leak job name");

        let open_in_paused: serde_json::Value = {
            let mut ctx = crate::board::Context {
                store: &boards,
                archive: &mut fixture.memory,
                models: &models,
                tests: &crate::vm::GoalTest,
                worker: "s0ma",
                subagent: None,
            };
            serde_json::from_str(
                &crate::board::execute(
                    &mut ctx,
                    &call(
                        "board_open",
                        serde_json::json!({
                            "name": "other-board",
                            "title": "Attempt to open in paused project",
                            "origin": "Attempt while project is paused",
                            "goal": "Should be rejected cleanly",
                            "goal_test": "true",
                            "goal_test_kind": "command",
                            "in": "clientproj"
                        }),
                    ),
                )
                .unwrap(),
            )
            .unwrap()
        };
        assert_eq!(open_in_paused["ok"], false, "{open_in_paused}");

        // Resume job: board is replayed back into `board.sqlite3` and readable again!
        fixture.ok("/job resume acme");
        assert!(boards.board("invoice-bug").unwrap().is_some(), "resumed project board restored to live DB");
        let read_resumed: serde_json::Value = {
            let mut ctx = crate::board::Context {
                store: &boards,
                archive: &mut fixture.memory,
                models: &models,
                tests: &crate::vm::GoalTest,
                worker: "s0ma",
                subagent: None,
            };
            serde_json::from_str(
                &crate::board::execute(&mut ctx, &call("board_read", serde_json::json!({"name": "invoice-bug"})))
                    .unwrap(),
            )
            .unwrap()
        };
        assert_eq!(read_resumed["ok"], true, "{read_resumed}");

        crate::projects::set_for_test(None, &fixture.dir);
    }

    #[test]
    fn sleep_sidecar_isolates_facts_episodes_checkpoint_across_pause_resume_close() {
        let mut fixture = Fixture::new("sidecar-lifecycle");
        fixture.turn("base infrastructure host alpha runs nginx");
        let base_through = fixture.memory.last_event_id();
        assert_eq!(base_through, 2);

        // Seed base checkpoint, base fact, and base episode.
        let base_cp = crate::hippocampus::MemoryCheckpoint {
            timestamp: Local::now().to_rfc3339(),
            from_event_id: 1,
            through_event_id: 2,
            source_event_count: 2,
            summary: "Base checkpoint: host alpha runs nginx.".into(),
        };
        fixture.memory.append_checkpoint(&base_cp).unwrap();

        let base_world = crate::world_model::path_for(&fixture.memory);
        crate::world_model::define(&base_world, "infra", "Infrastructure", "Hosts", 0).unwrap();
        crate::world_model::put(
            &base_world,
            crate::world_model::Record {
                id: "base-host".into(),
                model_id: "infra".into(),
                kind: "claim".into(),
                title: "Host alpha".into(),
                statement: "Host alpha runs nginx on port 443.".into(),
                basis: "observed".into(),
                status: "supported".into(),
                supporting_evidence_ids: vec![1],
                ..Default::default()
            },
            0,
            "seed base fact",
            &fixture.memory,
        )
        .unwrap();

        let write_episode = |memory: &Hippocampus, db_path: &Path, id: &str, title: &str, cue: &str, ev_id: u64| {
            let ev = memory.get_event(ev_id).unwrap().unwrap();
            let speaker = match ev.speaker {
                crate::hippocampus::Speaker::Operator => "operator",
                crate::hippocampus::Speaker::S0ma => "s0ma",
            };
            let ev_hash = {
                use sha2::{Digest, Sha256};
                let raw = serde_json::to_string(&(&ev.timestamp, speaker, &ev.content)).unwrap();
                format!("{:x}", Sha256::digest(raw.as_bytes()))
            };
            let db = rusqlite::Connection::open(db_path).unwrap();
            db.execute_batch(
                "CREATE TABLE IF NOT EXISTS consolidated_episodes (
                    id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, created_at TEXT NOT NULL,
                    record_json TEXT NOT NULL, source_digests_json TEXT NOT NULL);
                 CREATE TABLE IF NOT EXISTS episode_supersessions (
                    older_id TEXT NOT NULL, newer_id TEXT NOT NULL, PRIMARY KEY(older_id, newer_id));",
            )
            .unwrap();
            let record = serde_json::json!({
                "title": title,
                "situation": cue,
                "cues": [cue],
                "uncertainty": "none",
                "outcome": "resolved",
                "resolution": cue,
                "lesson": cue,
                "applicability": "test",
                "limitations": "none",
                "source_event_ids": [ev_id],
                "supersedes": []
            });
            let digests = serde_json::json!({ ev_id.to_string(): ev_hash });
            db.execute(
                "INSERT INTO consolidated_episodes VALUES (?1, 1, '2026-11-01T00:00:00Z', ?2, ?3)",
                rusqlite::params![id, record.to_string(), digests.to_string()],
            )
            .unwrap();
        };
        let base_ep_db = fixture.memory.archive_path().with_extension("semantic.sqlite3");
        write_episode(&fixture.memory, &base_ep_db, "ep_base", "Base nginx episode", "nginx port 443 baseline", 1);

        // Start job: deep sleep is NOT held while open.
        fixture.ok("/job start acme");
        assert_eq!(sleep_held(), None);
        fixture.turn("acme secret vault token zeta-77 on host alpha");

        // Split-track prepare puts ONLY job events into the job track; base has nothing new.
        let plan = crate::sleep::prepare(&fixture.memory).unwrap().unwrap();
        assert!(plan.base.is_none(), "base already covers #1..#2 and must skip job span #3..#4");
        let job_plan = plan.job.expect("open job track should be prepared");
        assert_eq!(job_plan.name, "acme");
        assert!(!job_plan.sidecar.to_string_lossy().contains("acme"), "sidecar path must be opaque UUID");
        let job_ids: Vec<u64> = job_plan.input.source_events.iter().map(|e| e.id).collect();
        assert_eq!(job_ids, vec![3, 4]);

        // Populate job sidecar checkpoint, facts (including read-only base dedup guard), and episode.
        let sidecar = job_plan.sidecar.clone();
        let job_cp = crate::hippocampus::MemoryCheckpoint {
            timestamp: Local::now().to_rfc3339(),
            from_event_id: 3,
            through_event_id: 4,
            source_event_count: 2,
            summary: "Acme job checkpoint: vault token zeta-77 configured.".into(),
        };
        save_job_checkpoint(&sidecar, &job_cp).unwrap();

        // Stage two job facts: one overlapping base-host, one brand new job secret.
        crate::facts::stage(
            &sidecar,
            &[
                crate::facts::Candidate {
                    statement: "Host alpha runs nginx on port 443 and also hosts acme proxy.".into(),
                    basis: "observed",
                    evidence: vec![3],
                    from_event: 3,
                    through_event: 4,
                },
                crate::facts::Candidate {
                    statement: "Acme vault uses secret token zeta-77.".into(),
                    basis: "observed",
                    evidence: vec![3],
                    from_event: 3,
                    through_event: 4,
                },
            ],
        )
        .unwrap();
        let pending = crate::facts::pending_staged_with_base(&fixture.memory, &sidecar, Some(&base_world)).unwrap();
        assert_eq!(pending.len(), 2);
        let first_nearest = &pending[0].nearest;
        assert!(
            first_nearest.iter().any(|n| n.id == "base-host" && n.read_only),
            "base fact must be surfaced read_only=true for dedup context: {first_nearest:?}"
        );

        // Mechanically verify confirm/update on a read-only base ID NEVER mutates base world_model.sqlite3.
        let confirm_base = crate::facts::SleepFactDecision {
            staged: pending[0].id,
            op: "update".into(),
            model_id: Some("infra".into()),
            record_id: Some("acme-alpha-proxy".into()),
            kind: Some("claim".into()),
            title: Some("Acme proxy on host alpha".into()),
            statement: Some("Host alpha hosts acme proxy for this engagement.".into()),
            basis: Some("observed".into()),
            status: Some("supported".into()),
            volatility: Some("volatile".into()),
            target: Some("base-host".into()),
            evidence_ids: vec![3],
            reason: "job-scoped refinement".into(),
        };
        let written_sidecar =
            crate::facts::apply_sleep_decision_with_base(&fixture.memory, &sidecar, Some(&base_world), confirm_base)
                .unwrap();
        assert_eq!(written_sidecar.as_deref(), Some("acme-alpha-proxy"));
        // Base record is 100% untouched (still revision 1, original statement).
        assert_eq!(crate::world_model::record_state(&base_world, "base-host").unwrap(), Some((1, "supported".into())));
        assert!(!crate::world_model::record_exists(&base_world, "acme-alpha-proxy").unwrap());

        let add_secret = crate::facts::SleepFactDecision {
            staged: pending[1].id,
            op: "add".into(),
            model_id: Some("general".into()),
            record_id: Some("acme-vault".into()),
            kind: Some("claim".into()),
            title: Some("Acme vault token".into()),
            statement: Some("Acme vault uses secret token zeta-77.".into()),
            basis: Some("observed".into()),
            status: Some("supported".into()),
            volatility: Some("volatile".into()),
            target: None,
            evidence_ids: vec![3],
            reason: "consolidated from job span".into(),
        };
        assert_eq!(
            crate::facts::apply_sleep_decision_with_base(&fixture.memory, &sidecar, Some(&base_world), add_secret)
                .unwrap()
                .as_deref(),
            Some("acme-vault")
        );
        assert!(!crate::world_model::record_exists(&base_world, "acme-vault").unwrap());

        write_episode(&fixture.memory, &sidecar, "ep_acme", "Acme vault incident", "secret token zeta-77 rotation", 3);

        // --- While Open: runtime overlay exposes BOTH base and job sidecar ---
        let projections = crate::runtime_context::ContextProjections::default();
        let open_ctx = crate::runtime_context::build_for_test(
            crate::runtime_context::ContextMode::Rotated,
            "BASE PROMPT",
            &fixture.memory,
            Some(&base_cp),
            &projections,
            &crate::llm::ChatOptions::normal(),
        )
        .unwrap();
        assert!(open_ctx.system_context.contains("LONG-TERM MEMORY CHECKPOINT"));
        assert!(open_ctx.system_context.contains("ACTIVE JOB MEMORY CHECKPOINT (job \"acme\")"));
        assert!(open_ctx.system_context.contains("zeta-77"));
        assert!(!open_ctx.system_context.contains("UNCONSOLIDATED EPISODIC MEMORY"), "consolidated job events #3..#4 must not replay verbatim");
        assert!(open_ctx.system_context.contains("[ACTIVE JOB FACTS]"));

        let search_facts = |memory: &Hippocampus, q: &str| {
            crate::facts::find_with(
                memory,
                &crate::facts::Args {
                    query: q.into(),
                    subject: None,
                    since: None,
                    until: None,
                    include: crate::facts::Include::Current,
                    limit: 10,
                },
                crate::facts::Arms::Literal,
                Err("offline".into()),
            )
            .unwrap()
        };
        assert!(search_facts(&fixture.memory, "nginx").hits.iter().any(|h| h.id == "base-host"));
        assert!(search_facts(&fixture.memory, "zeta-77").hits.iter().any(|h| h.id == "acme-vault"));

        // note_use_for_memory routes sidecar fact IDs to sidecar ONLY (never base world_model.sqlite3).
        crate::facts::note_use_for_memory(&fixture.memory, &["acme-vault".into(), "base-host".into()]);
        let base_db = crate::world_model::open(&base_world).unwrap();
        let leaked_use: i64 = base_db
            .query_row("SELECT count(*) FROM fact_uses WHERE record_id='acme-vault'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(leaked_use, 0, "sidecar fact ID must never enter base fact_uses");

        let tool_call = |name: &str, args: serde_json::Value| crate::types::ToolCall {
            id: "t".into(),
            kind: "function".into(),
            function: crate::types::FunctionCall { name: name.into(), arguments: args.to_string() },
        };
        let rec_open: serde_json::Value = serde_json::from_str(
            &crate::world_model::execute(&fixture.memory, &tool_call("world_record_get", serde_json::json!({"id": "acme-vault"}))).unwrap(),
        )
        .unwrap();
        assert_eq!(rec_open["id"], "acme-vault");

        let ep_search_open: serde_json::Value = serde_json::from_str(
            &crate::archive::recall::execute(
                &fixture.memory,
                &tool_call("episode_search", serde_json::json!({"query": "zeta-77", "mode": "literal"})),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(ep_search_open["hits"][0]["id"], "ep_acme", "{ep_search_open}");
        let ep_get_open: serde_json::Value = serde_json::from_str(
            &crate::archive::recall::execute(&fixture.memory, &tool_call("episode_get", serde_json::json!({"id": "ep_acme"}))).unwrap(),
        )
        .unwrap();
        assert_eq!(ep_get_open["ok"], true, "{ep_get_open}");

        // --- Pause: sidecar immediately unmounted & invisible; base sleep keeps working ---
        let pause_msg = fixture.ok("/job pause acme");
        assert!(pause_msg.contains("Unmounted job sleep sidecar"), "{pause_msg}");
        assert_eq!(sleep_held(), None, "paused job must not hold deep sleep back");
        assert!(open_job_sidecar_path().is_none());
        assert!(open_job_checkpoint().is_none());

        let paused_ctx = crate::runtime_context::build_for_test(
            crate::runtime_context::ContextMode::Rotated,
            "BASE PROMPT",
            &fixture.memory,
            Some(&base_cp),
            &projections,
            &crate::llm::ChatOptions::normal(),
        )
        .unwrap();
        assert!(!paused_ctx.system_context.contains("ACTIVE JOB MEMORY CHECKPOINT"));
        assert!(!paused_ctx.system_context.contains("zeta-77"));
        assert!(!paused_ctx.system_context.contains("acme"));
        assert!(!paused_ctx.system_context.contains("[ACTIVE JOB FACTS]"));
        assert!(search_facts(&fixture.memory, "zeta-77").hits.is_empty(), "sidecar facts must be invisible while paused");
        assert!(search_facts(&fixture.memory, "nginx").hits.iter().any(|h| h.id == "base-host"));
        assert!(
            crate::world_model::execute(&fixture.memory, &tool_call("world_record_get", serde_json::json!({"id": "acme-vault"}))).is_err()
        );
        let ep_search_paused: serde_json::Value = serde_json::from_str(
            &crate::archive::recall::execute(
                &fixture.memory,
                &tool_call("episode_search", serde_json::json!({"query": "zeta-77", "mode": "literal"})),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(ep_search_paused["hits"].as_array().unwrap().is_empty(), "sidecar episodes hidden on pause");
        let ep_get_paused: serde_json::Value = serde_json::from_str(
            &crate::archive::recall::execute(&fixture.memory, &tool_call("episode_get", serde_json::json!({"id": "ep_acme"}))).unwrap(),
        )
        .unwrap();
        assert_eq!(ep_get_paused["ok"], false);

        // Ordinary work during pause consolidates into base track, skipping paused job span #3..#4!
        fixture.turn("ordinary work during pause on billing");
        let paused_plan = crate::sleep::prepare(&fixture.memory).unwrap().unwrap();
        assert!(paused_plan.job.is_none());
        let base_ids: Vec<u64> = paused_plan.base.unwrap().source_events.iter().map(|e| e.id).collect();
        assert_eq!(base_ids, vec![5, 6], "base sleep must skip paused span #3..#4");
        let base_cp2 = crate::hippocampus::MemoryCheckpoint {
            timestamp: Local::now().to_rfc3339(),
            from_event_id: 5,
            through_event_id: 6,
            source_event_count: 2,
            summary: "Base checkpoint through #6: nginx + billing work.".into(),
        };
        fixture.memory.append_checkpoint(&base_cp2).unwrap();
        let _ = fs::remove_file(fixture.dir.join("daily_sleep_window.json"));

        // --- Resume: sidecar remounts cleanly; next sleep covers ONLY new job span #7..#8 ---
        let resume_msg = fixture.ok("/job resume acme");
        assert!(resume_msg.contains("Remounted job sleep sidecar"), "{resume_msg}");
        assert!(search_facts(&fixture.memory, "zeta-77").hits.iter().any(|h| h.id == "acme-vault"));
        let resumed_ctx = crate::runtime_context::build_for_test(
            crate::runtime_context::ContextMode::Rotated,
            "BASE PROMPT",
            &fixture.memory,
            Some(&base_cp2),
            &projections,
            &crate::llm::ChatOptions::normal(),
        )
        .unwrap();
        assert!(resumed_ctx.system_context.contains("ACTIVE JOB MEMORY CHECKPOINT (job \"acme\")"));
        assert!(resumed_ctx.system_context.contains("zeta-77"));

        fixture.turn("acme span two follow-up detail");
        let plan_after_resume = crate::sleep::prepare(&fixture.memory).unwrap().unwrap();
        assert!(plan_after_resume.base.is_none());
        let job_plan2 = plan_after_resume.job.unwrap();
        let job_ids2: Vec<u64> = job_plan2.input.source_events.iter().map(|e| e.id).collect();
        assert_eq!(job_ids2, vec![7, 8], "resumed job sleep picks up after sidecar checkpoint #4");
        assert_eq!(job_plan2.input.previous_checkpoint.as_ref().map(|c| c.through_event_id), Some(4));

        // --- Close: sidecar permanently deleted; base memories 100% intact ---
        let close_msg = fixture.ok("/job close acme --yes");
        assert!(close_msg.contains("sleep sidecar (2 facts, 1 episodes)"), "{close_msg}");
        assert!(!sidecar.exists(), "sidecar SQLite file must be deleted on close");
        assert!(!sidecar_batches_path(&sidecar).exists());
        assert!(!sidecar_window_path(&sidecar).exists());

        assert!(search_facts(&fixture.memory, "zeta-77").hits.is_empty());
        assert!(search_facts(&fixture.memory, "nginx").hits.iter().any(|h| h.id == "base-host"));
        let ep_base_check: serde_json::Value = serde_json::from_str(
            &crate::archive::recall::execute(&fixture.memory, &tool_call("episode_get", serde_json::json!({"id": "ep_base"}))).unwrap(),
        )
        .unwrap();
        assert_eq!(ep_base_check["ok"], true, "base episode survives job close untouched");
        let ep_acme_check: serde_json::Value = serde_json::from_str(
            &crate::archive::recall::execute(&fixture.memory, &tool_call("episode_get", serde_json::json!({"id": "ep_acme"}))).unwrap(),
        )
        .unwrap();
        assert_eq!(ep_acme_check["ok"], false, "job episode is gone after close");
    }

    #[test]
    fn split_track_sleep_and_fold_handoff_never_mix_base_and_job_stores() {
        let mut fixture = Fixture::new("split-track-handoff");
        fixture.turn("base unconsolidated work");
        fixture.ok("/job start beta");
        fixture.turn("beta confidential finding");

        // Both tracks prepare simultaneously with disjoint event ranges.
        let plan = crate::sleep::prepare(&fixture.memory).unwrap().unwrap();
        let base_ids: Vec<u64> = plan.base.unwrap().source_events.iter().map(|e| e.id).collect();
        let job_plan = plan.job.unwrap();
        let job_ids: Vec<u64> = job_plan.input.source_events.iter().map(|e| e.id).collect();
        assert_eq!(base_ids, vec![1, 2]);
        assert_eq!(job_ids, vec![3, 4]);

        // Live fold stage_facts routes non-job facts to base and open-job facts to sidecar.
        use crate::memory::layers::Sources;
        let staged_n = fixture.memory.stage_facts(&[
            crate::facts::Candidate {
                statement: "Base system has 64 GB RAM installed.".into(),
                basis: "observed",
                evidence: vec![1],
                from_event: 1,
                through_event: 2,
            },
            crate::facts::Candidate {
                statement: "Beta client uses private endpoint beta-internal.".into(),
                basis: "observed",
                evidence: vec![3],
                from_event: 3,
                through_event: 4,
            },
        ]);
        assert_eq!(staged_n, 2);
        let base_world = crate::world_model::path_for(&fixture.memory);
        let base_pending = crate::facts::pending_staged(&fixture.memory, &base_world).unwrap();
        assert_eq!(base_pending.len(), 1);
        assert!(base_pending[0].statement.contains("64 GB RAM"));
        let job_pending = crate::facts::pending_staged(&fixture.memory, &job_plan.sidecar).unwrap();
        assert_eq!(job_pending.len(), 1);
        assert!(job_pending[0].statement.contains("beta-internal"));

        // hand_off_unsettled routes non-job open items to base and open-job items to sidecar.
        let layers = crate::memory::layers::MemoryLayers::beside_archive(fixture.memory.archive_path());
        let id1 = layers.next_item_id().unwrap();
        layers
            .add_item(
                id1,
                &crate::memory::layers::NewOpenItem {
                    from_event_id: 1,
                    through_event_id: 2,
                    text: "Check base RAM speed [inferred]".into(),
                    distance: 10,
                    job: None,
                },
            )
            .unwrap();
        let id2 = layers.next_item_id().unwrap();
        layers
            .add_item(
                id2,
                &crate::memory::layers::NewOpenItem {
                    from_event_id: 3,
                    through_event_id: 4,
                    text: "Verify beta client failover [inferred]".into(),
                    distance: 20,
                    job: Some("beta".into()),
                },
            )
            .unwrap();
        let handoff = crate::memory::fold::hand_off_unsettled(&layers, &fixture.memory, 4).unwrap();
        assert_eq!(handoff.written, 2);
        assert!(crate::world_model::record_exists(&base_world, &format!("unsettled:U{id1}")).unwrap());
        assert!(!crate::world_model::record_exists(&base_world, &format!("unsettled:U{id2}")).unwrap());
        assert!(crate::world_model::record_exists(&job_plan.sidecar, &format!("unsettled:U{id2}")).unwrap());
        assert!(!crate::world_model::record_exists(&job_plan.sidecar, &format!("unsettled:U{id1}")).unwrap());

        // Unreadable jobs.json still fails closed and holds deep sleep back.
        fs::write(fixture.dir.join(FILE), "{not valid json").unwrap();
        init(&fixture.dir);
        assert!(sleep_held().is_some(), "unreadable jobs.json must fail-closed and hold sleep");
    }

    #[test]
    fn backwards_compat_open_job_without_sidecar_allocates_sidecar_lazily() {
        let mut fixture = Fixture::new("legacy-open-sidecar");
        fixture.turn("ordinary work");
        fixture.turn("legacy open job turn");

        // Pre-sidecar jobs.json with no `sidecar` field on an open job.
        let legacy = r#"{
  "jobs": [
    {
      "name": "legacyopen",
      "state": "open",
      "opened_at": "2026-10-01T10:00:00-06:00",
      "spans": [
        { "from_event_id": 3, "from": "2026-10-01T10:00:00-06:00" }
      ]
    }
  ]
}"#;
        fs::write(fixture.dir.join(FILE), legacy).unwrap();
        init(&fixture.dir);
        assert_eq!(open_job().as_deref(), Some("legacyopen"));
        assert!(open_job_sidecar_path().is_none(), "read-only lookup does not mutate legacy job");

        // Preparing sleep lazily assigns a sidecar UUID cleanly.
        let plan = crate::sleep::prepare(&fixture.memory).unwrap().unwrap();
        let job_plan = plan.job.unwrap();
        assert_eq!(job_plan.name, "legacyopen");
        assert!(open_job_sidecar_path().is_some(), "sidecar UUID persisted to jobs.json");

        // Pre-sidecar staged facts sitting in base world_model.sqlite3 for an
        // open job are migrated to its sidecar on reconcile_paused, and base
        // pending_staged skips any job-overlapping staged rows even before migration.
        let base_world = crate::world_model::path_for(&fixture.memory);
        crate::facts::stage(
            &base_world,
            &[crate::facts::Candidate {
                statement: "Legacy open job secret key k-999.".into(),
                basis: "observed",
                evidence: vec![3],
                from_event: 3,
                through_event: 4,
            }],
        )
        .unwrap();
        assert!(
            crate::facts::pending_staged(&fixture.memory, &base_world).unwrap().is_empty(),
            "base fact consolidation must never pick up job-span staged facts"
        );
        reconcile_paused(&fixture.memory);
        assert!(
            crate::facts::snapshot_staged_ranges(&base_world, &[(3, 4)]).unwrap().is_empty(),
            "startup reconciliation moves legacy open-job staged facts out of base DB"
        );
        assert_eq!(
            crate::facts::snapshot_staged_ranges(&job_plan.sidecar, &[(3, 4)]).unwrap().len(),
            1
        );

        // Pre-sidecar `daily_sleep_window.json` (no `split_track` field) with
        // an incompatible hash is cleanly replaced instead of failing sleep.
        fs::write(
            fixture.dir.join("daily_sleep_window.json"),
            r#"{"baseline":0,"through":4,"source_hash":"legacy-unsplit-hash"}"#,
        )
        .unwrap();
        let re_prepared = crate::sleep::prepare(&fixture.memory).unwrap().unwrap();
        let base_ids: Vec<u64> = re_prepared.base.unwrap().source_events.iter().map(|e| e.id).collect();
        assert_eq!(base_ids, vec![1, 2], "legacy pin replaced cleanly with split-track base window");
    }
}
