//! `~/s0ma-share` on the operator's machine (`share::receive_dir`) kept in step with
//! `/share` on the agent's (`share::share_dir`), both ways, while the agent runs.
//!
//! Every few seconds the two sides are listed: the operator's folder from the disk,
//! the agent's through one guest command (`crate::share::files::list`). Each file is set
//! against how it was when last in step (`Synced`: its local size and
//! modification time, and its stamp on the agent's side), kept in
//! `.s0ma-sync.json` in the operator's folder, and the one side that changed is
//! copied to the other:
//!
//! | here | there | was in step | does |
//! |---|---|---|---|
//! | new | — | no | upload |
//! | — | new | no | download |
//! | both | both | no | the same: recorded; different: a conflict |
//! | changed | as it was | yes | upload |
//! | as it was | changed | yes | download |
//! | changed | changed | yes | the same: recorded; different: a conflict |
//! | deleted | as it was | yes | delete there |
//! | as it was | deleted | yes | put aside here, in `.s0ma-deleted/`, and said |
//! | deleted | changed | yes | download (the change wins over the delete) |
//! | changed | deleted | yes | upload |
//!
//! **A conflict loses nothing:** the operator's version is renamed beside it here,
//! `plan (operator copy).md`, and both go to both sides on the next rounds.
//!
//! **Uploads** go through `crate::share::files::write`, so they are written over a
//! file only when it is still the version listed, and the agent hears of them as
//! of the share tab's edits: with the operator's next message, an edit as a diff.
//! **Downloads** are written beside the file and renamed over it, only if
//! the file here is still as listed.
//!
//! **A move is a move:** a file gone from one path whose new path on the same
//! side holds the same file (the same signature here; the same size, time and
//! inode there), with the other side still as it was, is moved there too,
//! rather than deleted (put aside) and copied. A board's file never leaves
//! the operator's folder on the way, so the projects scan never stops its work.
//!
//! **Projects** (`projects/`) have their own rules, checked on
//! `ProjectsLogSync.tla` and `ProjectsMoveSync.tla`:
//! - A board's or audit's file is a log of lines with ids. Changed there, it
//!   is merged by line id, never kept twice: read here under the file's lock
//!   (so an append made meanwhile stays), written here, and uploaded only if
//!   the agent's copy is still as read. Uploads read it under the lock too,
//!   so no line goes half written. These carry no note for the agent.
//! - A page (`.md`) changed on both sides is merged three ways against the
//!   version last in step (kept in `.s0ma-sync-base/`); only a clash keeps
//!   both, as anywhere else.
//! - The hidden files a project keeps (`.folder`, `.trash/`, `.s0ma/`) are
//!   synced.
//!
//! Other hidden files and folders, `node_modules` and `__pycache__` are left
//! out on both sides, and files over 32 MB are not copied.
//! `S0MA_SHARE_SYNC=off` turns it off.

use crate::share::files::{Change, Expect, Run, WriteError};

use serde::{Deserialize, Serialize};

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, UNIX_EPOCH};

/// How often the two sides are compared, and how long after a failure.
const EVERY: Duration = Duration::from_secs(3);
const AFTER_FAILURE: Duration = Duration::from_secs(30);
/// Bigger files are not copied.
const MAX_BYTES: u64 = crate::share::MAX_SEND_BYTES;
const DEPTH: usize = 8;
const MAX_FILES: usize = 3000;
const STATE_FILE: &str = ".s0ma-sync.json";

/// A file as it was when last in step on both sides.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Synced {
    /// Here: `size:modified-nanoseconds`.
    local: String,
    /// There: `shared_files` stamp.
    remote: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct SyncState {
    /// The folder on the agent's side these records are for.
    remote_dir: String,
    files: BTreeMap<String, Synced>,
    /// A round has run: what was here before it is not news.
    #[serde(default)]
    primed: bool,
    /// Host mode used the shared folder directly since the last VM sync round:
    /// the next VM round catches up quietly without blaming those changes on
    /// the operator in `[SHARED FILES]`.
    #[serde(default)]
    host_ran: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LocalFile {
    sig: String,
    bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RemoteFile {
    stamp: String,
    bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Nothing,
    Upload,
    Download,
    /// Both there, not known to be in step: the same is recorded, different
    /// is a conflict.
    Compare,
    DeleteRemote,
    DeleteLocal,
    Forget,
}

/// What one file needs.
pub(crate) fn decide(local: Option<&LocalFile>, remote: Option<&RemoteFile>, base: Option<&Synced>) -> Step {
    match (local, remote, base) {
        (None, None, _) => Step::Forget,
        (Some(_), None, None) => Step::Upload,
        (None, Some(_), None) => Step::Download,
        (Some(_), Some(_), None) => Step::Compare,
        (Some(local), Some(remote), Some(base)) => match (local.sig != base.local, remote.stamp != base.remote) {
            (false, false) => Step::Nothing,
            (true, false) => Step::Upload,
            (false, true) => Step::Download,
            (true, true) => Step::Compare,
        },
        (Some(local), None, Some(base)) => {
            if local.sig != base.local {
                Step::Upload
            } else {
                Step::DeleteLocal
            }
        }
        (None, Some(remote), Some(base)) => {
            if remote.stamp != base.remote {
                Step::Download
            } else {
                Step::DeleteRemote
            }
        }
    }
}

// ------------------------------------------------------------------ this side

fn signature(metadata: &std::fs::Metadata) -> String {
    let nanos = metadata.modified().ok().and_then(|at| at.duration_since(UNIX_EPOCH).ok()).map_or(0, |at| at.as_nanos());
    format!("{}:{nanos}", metadata.len())
}

/// Left out: hidden names (but a project's own, inside `projects/`),
/// `node_modules`, `__pycache__`. `prefix` is the folder the name is in.
fn skipped(prefix: &str, name: &str) -> bool {
    if prefix.starts_with("projects/") && crate::share::files::PROJECT_HIDDEN.contains(&name) {
        return false;
    }
    name.starts_with('.') || name == "node_modules" || name == "__pycache__"
}

/// A board's or audit's file: merged by line id.
fn is_log(path: &str) -> bool {
    path.starts_with("projects/") && !path.contains("/.trash/") && (path.ends_with(".board") || path.ends_with(".audit"))
}

/// A project page: merged three ways.
fn is_page(path: &str) -> bool {
    path.starts_with("projects/") && !path.contains("/.trash/") && path.ends_with(".md")
}

/// The projects' own files and MoR `rag/` drops: no note for the agent of each
/// change (projects tools and MoR emit their own compact status lines).
fn quiet(path: &str) -> bool {
    path.starts_with("rag/")
        || (path.starts_with("projects/")
            && (is_log(path) || path.split('/').any(|part| part.starts_with('.'))))
}

/// Where a page's last version in step is kept, for the three-way merge.
const BASES: &str = ".s0ma-sync-base";
/// Pages bigger than this are not kept (a clash keeps both).
const BASE_MAX: usize = 256 * 1024;

fn keep_base(root: &Path, path: &str, bytes: &[u8]) {
    if !is_page(path) {
        return;
    }
    let kept = root.join(BASES).join(path);
    if bytes.len() > BASE_MAX {
        let _ = std::fs::remove_file(kept);
        return;
    }
    if let Some(parent) = kept.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = crate::util::write_atomic(&kept, bytes);
}

fn base_of(root: &Path, path: &str) -> Option<String> {
    std::fs::read_to_string(root.join(BASES).join(path)).ok()
}

fn forget_base(root: &Path, path: &str) {
    let _ = std::fs::remove_file(root.join(BASES).join(path));
}

/// Dedicated file cap for `rag/` so large MoR corpora never crowd out regular
/// shared files or `projects/`.
const MAX_RAG_FILES: usize = 3_000;

/// The operator's folder: its files by path inside it.
pub(crate) fn scan(root: &Path) -> BTreeMap<String, LocalFile> {
    let mut found = BTreeMap::new();
    let mut regular_count = 0usize;
    let mut rag_count = 0usize;
    let mut stack = vec![(root.to_path_buf(), String::new(), 0usize)];
    while let Some((dir, prefix, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.filter_map(Result::ok) {
            let Ok(name) = entry.file_name().into_string() else { continue };
            if skipped(&prefix, &name) {
                continue;
            }
            let Ok(metadata) = std::fs::symlink_metadata(entry.path()) else { continue };
            let path = format!("{prefix}{name}");
            let is_rag = path == "rag" || path.starts_with("rag/");
            if metadata.is_dir() {
                if depth + 1 < DEPTH {
                    stack.push((entry.path(), format!("{path}/"), depth + 1));
                }
            } else if metadata.is_file() {
                if is_rag {
                    if rag_count >= MAX_RAG_FILES {
                        continue;
                    }
                    rag_count += 1;
                } else {
                    if regular_count >= MAX_FILES {
                        continue;
                    }
                    regular_count += 1;
                }
                found.insert(path, LocalFile { sig: signature(&metadata), bytes: metadata.len() });
            }
        }
    }
    found
}

/// The files of the mirror at `root` the sync keeps, with each one's
/// signature: what a backup holds (`share/backup.rs`), and what tells it
/// whether anything changed since the last.
pub(crate) fn listing(root: &Path) -> Vec<(String, String)> {
    scan(root).into_iter().map(|(path, file)| (path, file.sig)).collect()
}

fn local_sig(path: &Path) -> Option<String> {
    std::fs::symlink_metadata(path).ok().filter(|metadata| metadata.is_file()).map(|metadata| signature(&metadata))
}

/// `bytes` in place of `path`, written beside it and renamed over it, only
/// if the file there is still `expected` (none: not there). Its signature.
fn put_local(path: &Path, bytes: &[u8], expected: Option<&str>) -> Result<Option<String>, String> {
    let parent = path.parent().ok_or("no folder")?;
    std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    let name = path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
    let temp = parent.join(format!(".{name}.s0ma-sync-{}", std::process::id()));
    std::fs::write(&temp, bytes).map_err(|error| error.to_string())?;
    if local_sig(path).as_deref() != expected {
        let _ = std::fs::remove_file(&temp);
        return Ok(None);
    }
    std::fs::rename(&temp, path).map_err(|error| {
        let _ = std::fs::remove_file(&temp);
        error.to_string()
    })?;
    Ok(local_sig(path))
}

/// A free name beside `path` on both sides: `plan (operator copy).md`.
fn beside(path: &str, taken: impl Fn(&str) -> bool) -> String {
    let (parent, name) = match path.rsplit_once('/') {
        Some((parent, name)) => (format!("{parent}/"), name),
        None => (String::new(), path),
    };
    let (stem, extension) = crate::share::split_name(name);
    (1..)
        .map(|n| if n == 1 { format!("{parent}{stem} (operator copy){extension}") } else { format!("{parent}{stem} (operator copy {n}){extension}") })
        .find(|candidate| !taken(candidate))
        .expect("an unbounded range")
}

// ------------------------------------------------------------------ a round

/// The folder here that a file deleted on the agent's side is moved into, under
/// the path it had: hidden, so the sync leaves it out.
pub const ASIDE: &str = ".s0ma-deleted";

/// How a round's line says a file was put aside (`DeleteLocal`).
const DELETED: &str = "deleted on s0ma's machine: ";

/// `path` (inside `root`) moved into `root/.s0ma-deleted/`, under its path;
/// a name taken there gets the time after it. Where it went.
fn put_aside(root: &Path, path: &str) -> Result<std::path::PathBuf, String> {
    let mut kept = root.join(ASIDE).join(path);
    if kept.exists() {
        let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
        let name = kept.file_name().map(|name| name.to_string_lossy().to_string()).unwrap_or_default();
        kept.set_file_name(format!("{name}.{stamp}"));
    }
    if let Some(parent) = kept.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    std::fs::rename(root.join(path), &kept).map_err(|error| error.to_string())?;
    Ok(kept)
}

/// What a round did, a line each, for the status line.
pub(crate) fn round(root: &Path, dir: &str, state: &mut SyncState, run: Run) -> Result<Vec<String>, String> {
    if state.remote_dir != dir {
        *state = SyncState { remote_dir: dir.to_string(), ..SyncState::default() };
    }
    std::fs::create_dir_all(root).map_err(|error| format!("cannot make {}: {error}", root.display()))?;
    let remote_entries = crate::share::files::list(dir, run)?;
    let mut remote_dirs: Vec<String> = remote_entries
        .iter()
        .filter(|entry| entry.dir)
        .map(|entry| entry.path.clone())
        .collect();
    let mut remote: BTreeMap<String, RemoteFile> = remote_entries
        .into_iter()
        .filter(|entry| !entry.dir)
        .map(|entry| (entry.path, RemoteFile { stamp: entry.stamp, bytes: entry.bytes }))
        .collect();
    let mut local = scan(root);
    // The first round: what was already here is announced by name only.
    let first = !state.primed;
    // Returning from host mode: changes made while running directly on the host
    // sync back to the VM without generating fake "[SHARED FILES]" operator diffs.
    let quiet_notes = state.host_ran;
    let mut did = Vec::new();
    moves(root, dir, &mut local, &mut remote, state, run, quiet_notes, &mut did);
    let paths: BTreeSet<String> = local.keys().chain(remote.keys()).chain(state.files.keys()).cloned().collect();
    for path in paths {
        let (here, there) = (local.get(&path), remote.get(&path));
        // Projects (and their boards) linked to a paused or closed job stay
        // intact in the operator's ~/s0ma-share, never upload to the VM, and
        // are removed from /share on the VM until the job is resumed.
        if crate::projects::is_blocked_share_path(&path) {
            if let Some(there) = there {
                let base = state.files.get(&path).cloned();
                // Pull any last-second remote-only or newer remote edit into
                // the operator's folder before removing from the VM.
                if there.bytes <= MAX_BYTES {
                    match (here, base.as_ref()) {
                        (None, _) => {
                            let _ = download(root, dir, &path, None, there, state, run);
                        }
                        (Some(here), Some(base)) if there.stamp != base.remote && here.sig == base.local => {
                            let _ = download(root, dir, &path, Some(here), there, state, run);
                        }
                        (Some(_), Some(base)) if there.stamp != base.remote => {
                            if let Ok(read) = crate::share::files::read(dir, &path, MAX_BYTES, true, run) {
                                let kept = beside(&path, |cand| {
                                    local.contains_key(cand) || remote.contains_key(cand) || root.join(cand).exists()
                                });
                                let _ = put_local(&root.join(&kept), &read.bytes, None);
                            }
                        }
                        _ => {}
                    }
                }
                match crate::share::files::remove(dir, &path, Some(&there.stamp), run) {
                    Ok(()) => {
                        state.files.remove(&path);
                        forget_base(root, &path);
                    }
                    Err(WriteError::Changed) => {}
                    Err(WriteError::Failed(error)) => did.push(format!("{path}: {error}")),
                }
            } else {
                state.files.remove(&path);
                forget_base(root, &path);
            }
            continue;
        }
        if here.is_some_and(|file| file.bytes > MAX_BYTES) || there.is_some_and(|file| file.bytes > MAX_BYTES) {
            continue;
        }
        let base = state.files.get(&path).cloned();
        let step = decide(here, there, base.as_ref());
        let result = match step {
            Step::Nothing => Ok(None),
            Step::Forget => {
                state.files.remove(&path);
                forget_base(root, &path);
                Ok(None)
            }
            Step::Upload => upload(root, dir, &path, here.expect("here"), there, base.as_ref(), first, quiet_notes, state, run),
            // A log changed there: merged by line id, whether or not it
            // changed here too.
            Step::Download | Step::Compare if is_log(&path) && here.is_some() => {
                merge_log(root, dir, &path, here.expect("here"), there.expect("there"), &local, &remote, state, run)
            }
            Step::Download => download(root, dir, &path, here, there.expect("there"), state, run),
            Step::Compare if is_page(&path) => merge_page(root, dir, &path, here.expect("here"), there.expect("there"), &local, &remote, quiet_notes, state, run),
            Step::Compare => compare(root, dir, &path, here.expect("here"), there.expect("there"), &local, &remote, state, run),
            Step::DeleteRemote => {
                let there = there.expect("there");
                match crate::share::files::remove(dir, &path, Some(&there.stamp), run) {
                    Ok(()) => {
                        state.files.remove(&path);
                        forget_base(root, &path);
                        if !quiet(&path) && !quiet_notes {
                            crate::share::files::record(Change::Removed { path: path.clone() });
                        }
                        Ok(Some(format!("deleted {path} on s0ma's side")))
                    }
                    // Changed there meanwhile: the next round downloads it.
                    Err(WriteError::Changed) => Ok(None),
                    Err(WriteError::Failed(error)) => Err(error),
                }
            }
            // Gone on the agent's side: put aside here, not deleted, and said.
            Step::DeleteLocal => {
                let file = root.join(&path);
                if local_sig(&file).as_deref() == here.map(|file| file.sig.as_str()) {
                    let kept = put_aside(root, &path)?;
                    state.files.remove(&path);
                    forget_base(root, &path);
                    Ok(Some(format!("{DELETED}{path} · kept as {}", home_short(&kept))))
                } else {
                    Ok(None)
                }
            }
        };
        match result {
            Ok(Some(line)) => did.push(line),
            Ok(None) => {}
            Err(error) => did.push(format!("{path}: {error}")),
        }
    }
    // Remove empty remote directories left behind after removing blocked
    // project/board files from the VM (deepest first).
    remote_dirs.sort_by_key(|d| std::cmp::Reverse(d.matches('/').count()));
    for remote_dir in remote_dirs {
        if crate::projects::is_blocked_share_path(&remote_dir) {
            let _ = crate::share::files::remove(dir, &remote_dir, None, run);
        }
    }
    state.primed = true;
    state.host_ran = false;
    Ok(did)
}

#[allow(clippy::too_many_arguments)]
fn upload(
    root: &Path,
    dir: &str,
    path: &str,
    here: &LocalFile,
    there: Option<&RemoteFile>,
    base: Option<&Synced>,
    first: bool,
    quiet_notes: bool,
    state: &mut SyncState,
    run: Run,
) -> Result<Option<String>, String> {
    let file = root.join(path);
    // A log is read under its lock, so no line goes half written.
    let locked = if is_log(path) { Some(crate::projects::log::Locked::shared(&file)?) } else { None };
    let bytes = std::fs::read(&file).map_err(|error| error.to_string())?;
    // Changing as it is read: the next round.
    if local_sig(&file).as_deref() != Some(here.sig.as_str()) {
        return Ok(None);
    }
    drop(locked);
    // For the agent: what it was, when it is text small enough to show a diff.
    let before = if quiet_notes {
        None
    } else {
        match (there, base) {
            (Some(there), Some(_)) if there.bytes <= 256 * 1024 => crate::share::files::read(dir, path, there.bytes.max(1), true, run)
                .ok()
                .filter(|read| read.stamp == there.stamp)
                .and_then(|read| crate::share::files::text_of(&read.bytes).map(str::to_string)),
            _ => None,
        }
    };
    let expect = there.map_or(Expect::New, |there| Expect::Stamp(there.stamp.clone()));
    let stamp = match crate::share::files::write(dir, path, &bytes, &expect, run) {
        Ok(stamp) => stamp,
        Err(WriteError::Changed) => return Ok(None),
        Err(WriteError::Failed(error)) => return Err(error),
    };
    state.files.insert(path.to_string(), Synced { local: here.sig.clone(), remote: stamp.clone() });
    keep_base(root, path, &bytes);
    crate::tabs::share_seen(dir, path, &stamp);
    wrote(dir, path, &stamp);
    if quiet(path) || quiet_notes {
        return Ok(Some(format!("{path} → s0ma")));
    }
    let after = crate::share::files::text_of(&bytes).and_then(crate::share::files::carried);
    crate::share::files::record(match there {
        Some(there) => Change::Edited { path: path.to_string(), before_stamp: there.stamp.clone(), before, after, stamp },
        None if first => Change::Added {
            line: format!("{} ({}, already in ~/s0ma-share)", crate::share::files::shown(dir, path), crate::share::human_size(bytes.len() as u64)),
        },
        None => Change::Created { path: path.to_string(), after, stamp },
    });
    Ok(Some(format!("{path} → s0ma")))
}

fn download(
    root: &Path,
    dir: &str,
    path: &str,
    here: Option<&LocalFile>,
    there: &RemoteFile,
    state: &mut SyncState,
    run: Run,
) -> Result<Option<String>, String> {
    let read = crate::share::files::read(dir, path, MAX_BYTES, true, run)?;
    let Some(sig) = put_local(&root.join(path), &read.bytes, here.map(|file| file.sig.as_str()))? else {
        // The operator changed it meanwhile: the next round sees both changed.
        return Ok(None);
    };
    let _ = there;
    keep_base(root, path, &read.bytes);
    state.files.insert(path.to_string(), Synced { local: sig, remote: read.stamp });
    Ok(Some(format!("{path} ← s0ma")))
}

#[allow(clippy::too_many_arguments)]
fn compare(
    root: &Path,
    dir: &str,
    path: &str,
    here: &LocalFile,
    there: &RemoteFile,
    local: &BTreeMap<String, LocalFile>,
    remote: &BTreeMap<String, RemoteFile>,
    state: &mut SyncState,
    run: Run,
) -> Result<Option<String>, String> {
    let file = root.join(path);
    let mine = std::fs::read(&file).map_err(|error| error.to_string())?;
    let theirs = if here.bytes == there.bytes { Some(crate::share::files::read(dir, path, MAX_BYTES, true, run)?) } else { None };
    if let Some(theirs) = theirs.filter(|theirs| theirs.bytes == mine) {
        state.files.insert(path.to_string(), Synced { local: here.sig.clone(), remote: theirs.stamp });
        keep_base(root, path, &mine);
        return Ok(None);
    }
    // Both changed: the operator's is kept beside, and both reach both sides.
    let kept = beside(path, |candidate| local.contains_key(candidate) || remote.contains_key(candidate) || root.join(candidate).exists());
    if local_sig(&file).as_deref() != Some(here.sig.as_str()) {
        return Ok(None);
    }
    std::fs::rename(&file, root.join(&kept)).map_err(|error| error.to_string())?;
    state.files.remove(path);
    crate::share::files::record(Change::KeptBeside { path: path.to_string(), kept_as: kept.clone() });
    Ok(Some(format!("{path} changed on both sides · yours is {kept}")))
}

// ------------------------------------------------------------------ moves

/// Moves made on one side since the last round, made on the other as moves:
/// a path gone from one side while the other still has it as it was, and a
/// new path on the first side holding the same file (one only). The maps
/// and records follow, so the paths' own rules find nothing left to do.
#[allow(clippy::too_many_arguments)]
fn moves(
    root: &Path,
    dir: &str,
    local: &mut BTreeMap<String, LocalFile>,
    remote: &mut BTreeMap<String, RemoteFile>,
    state: &mut SyncState,
    run: Run,
    quiet_notes: bool,
    did: &mut Vec<String>,
) {
    let bases: Vec<(String, Synced)> = state.files.iter().map(|(path, base)| (path.clone(), base.clone())).collect();
    for (from, base) in bases {
        if crate::projects::is_blocked_share_path(&from) {
            continue;
        }
        let (here, there) = (local.get(&from), remote.get(&from));
        let new_here = |path: &String| {
            !state.files.contains_key(path)
                && !remote.contains_key(path)
                && !crate::projects::is_blocked_share_path(path)
        };
        // Moved here: there, the same.
        if here.is_none() && there.is_some_and(|there| there.stamp == base.remote) {
            let to: Vec<String> = local.iter().filter(|(path, file)| file.sig == base.local && new_here(path)).map(|(path, _)| path.clone()).collect();
            let [to] = to.as_slice() else { continue };
            match crate::share::files::rename(dir, &from, to, crate::share::files::identity(&base.remote), run) {
                Ok(stamp) => {
                    let bytes = remote.remove(&from).map_or(0, |file| file.bytes);
                    remote.insert(to.clone(), RemoteFile { stamp: stamp.clone(), bytes });
                    state.files.remove(&from);
                    state.files.insert(to.clone(), Synced { local: base.local.clone(), remote: stamp.clone() });
                    move_base(root, &from, to);
                    crate::tabs::share_seen(dir, to, &stamp);
                    wrote(dir, to, &stamp);
                    if !quiet(to) && !quiet_notes {
                        crate::share::files::record(Change::Moved { from: from.clone(), to: to.clone() });
                    }
                    did.push(format!("{from} → {to} on s0ma's side"));
                }
                // Changed there meanwhile: each path's own rule.
                Err(WriteError::Changed) => {}
                Err(WriteError::Failed(error)) => did.push(format!("{from}: {error}")),
            }
            continue;
        }
        // Moved there: here, the same.
        if there.is_none() && here.is_some_and(|here| here.sig == base.local) {
            let identity = crate::share::files::identity(&base.remote).to_string();
            let new_there = |path: &String| {
                !state.files.contains_key(path)
                    && !local.contains_key(path)
                    && !crate::projects::is_blocked_share_path(path)
            };
            let to: Vec<String> = remote
                .iter()
                .filter(|(path, file)| crate::share::files::identity(&file.stamp) == identity && new_there(path))
                .map(|(path, _)| path.clone())
                .collect();
            let [to] = to.as_slice() else { continue };
            match move_local(root, &from, to, &base.local) {
                Ok(true) => {
                    if let Some(file) = local.remove(&from) {
                        local.insert(to.clone(), file);
                    }
                    let stamp = remote.get(to).map(|file| file.stamp.clone()).unwrap_or_default();
                    state.files.remove(&from);
                    state.files.insert(to.clone(), Synced { local: base.local.clone(), remote: stamp });
                    move_base(root, &from, to);
                    did.push(format!("{from} → {to} ← s0ma"));
                }
                Ok(false) => {}
                Err(error) => did.push(format!("{from}: {error}")),
            }
        }
    }
}

/// `from` renamed to `to` here, if it is still `sig` and nothing is at `to`;
/// the folders it leaves empty go. Under the projects' lock, so no store
/// writes it and no scan looks while it moves.
fn move_local(root: &Path, from: &str, to: &str, sig: &str) -> Result<bool, String> {
    let (source, target) = (root.join(from), root.join(to));
    crate::projects::while_writing(|| {
        if local_sig(&source).as_deref() != Some(sig) || target.symlink_metadata().is_ok() {
            return Ok(false);
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        std::fs::rename(&source, &target).map_err(|error| error.to_string())?;
        let mut folder = source.parent().map(Path::to_path_buf);
        while let Some(dir) = folder.filter(|dir| dir.starts_with(root) && dir != root) {
            if std::fs::remove_dir(&dir).is_err() {
                break;
            }
            folder = dir.parent().map(Path::to_path_buf);
        }
        Ok(true)
    })
}

fn move_base(root: &Path, from: &str, to: &str) {
    let (source, target) = (root.join(BASES).join(from), root.join(BASES).join(to));
    if source.exists() {
        if let Some(parent) = target.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::rename(source, target);
    }
}

// ------------------------------------------------------------------ projects

/// A board's or audit's file changed there (and maybe here): both as one, by
/// line id. Read here under the file's lock, so a line the harness appends
/// meanwhile is in the merge or after it, never written over; uploaded only
/// if the agent's copy is still as read (else the next round merges again).
/// Not a log, or another board's: as any file.
#[allow(clippy::too_many_arguments)]
fn merge_log(
    root: &Path,
    dir: &str,
    path: &str,
    here: &LocalFile,
    there: &RemoteFile,
    local: &BTreeMap<String, LocalFile>,
    remote: &BTreeMap<String, RemoteFile>,
    state: &mut SyncState,
    run: Run,
) -> Result<Option<String>, String> {
    use crate::projects::log;
    let read = crate::share::files::read(dir, path, MAX_BYTES, true, run)?;
    let Ok(theirs) = log::parse(read.bytes.as_slice()) else {
        return compare(root, dir, path, here, there, local, remote, state, run);
    };
    let file = root.join(path);
    let locked = log::Locked::exclusive(&file)?;
    let mine = log::read_from(&locked.file)?;
    if mine.id() != theirs.id() || mine.kind() != theirs.kind() {
        drop(locked);
        return compare(root, dir, path, here, there, local, remote, state, run);
    }
    let merged = log::merge(&mine, &theirs);
    let text = log::to_text(&merged)?;
    let current = std::fs::read(&file).map_err(|error| error.to_string())?;
    let sig = if text.as_bytes() != current.as_slice() {
        log::rewrite_locked(&file, &locked, &merged)?;
        // Lines may be appended to the new file at once: unknown, so the next
        // round uploads whatever it holds then.
        String::new()
    } else {
        local_sig(&file).unwrap_or_default()
    };
    drop(locked);
    let stamp = if text.as_bytes() != read.bytes.as_slice() {
        match crate::share::files::write(dir, path, text.as_bytes(), &Expect::Stamp(read.stamp.clone()), run) {
            Ok(stamp) => {
                crate::tabs::share_seen(dir, path, &stamp);
                wrote(dir, path, &stamp);
                stamp
            }
            Err(WriteError::Changed) => read.stamp.clone(),
            Err(WriteError::Failed(error)) => return Err(error),
        }
    } else {
        read.stamp.clone()
    };
    state.files.insert(path.to_string(), Synced { local: sig, remote: stamp });
    Ok(Some(format!("{path} ⇄ merged")))
}

/// A page changed on both sides: the two edits as one, against the version
/// last in step, when they don't clash; else both kept, as any file.
#[allow(clippy::too_many_arguments)]
fn merge_page(
    root: &Path,
    dir: &str,
    path: &str,
    here: &LocalFile,
    there: &RemoteFile,
    local: &BTreeMap<String, LocalFile>,
    remote: &BTreeMap<String, RemoteFile>,
    quiet_notes: bool,
    state: &mut SyncState,
    run: Run,
) -> Result<Option<String>, String> {
    let file = root.join(path);
    let merged = (|| {
        let base = base_of(root, path)?;
        let mine = std::fs::read_to_string(&file).ok()?;
        let read = crate::share::files::read(dir, path, MAX_BYTES, true, run).ok()?;
        let theirs = crate::share::files::text_of(&read.bytes)?.to_string();
        let text = crate::editor::merge_text(&base, &mine, &theirs)?;
        Some((text, theirs, read.stamp))
    })();
    let Some((text, theirs, theirs_stamp)) = merged else {
        return compare(root, dir, path, here, there, local, remote, state, run);
    };
    let Some(sig) = put_local(&file, text.as_bytes(), Some(&here.sig))? else {
        // Changed here meanwhile: the next round.
        return Ok(None);
    };
    let stamp = if text != theirs {
        match crate::share::files::write(dir, path, text.as_bytes(), &Expect::Stamp(theirs_stamp.clone()), run) {
            Ok(stamp) => {
                crate::tabs::share_seen(dir, path, &stamp);
                wrote(dir, path, &stamp);
                if !quiet_notes {
                    crate::share::files::record(Change::Edited {
                        path: path.to_string(),
                        before_stamp: theirs_stamp,
                        before: crate::share::files::carried(&theirs),
                        after: crate::share::files::carried(&text),
                        stamp: stamp.clone(),
                    });
                }
                stamp
            }
            // Changed there again: merged again next round, from the same base.
            Err(WriteError::Changed) => return Ok(None),
            Err(WriteError::Failed(error)) => return Err(error),
        }
    } else {
        theirs_stamp
    };
    state.files.insert(path.to_string(), Synced { local: sig, remote: stamp });
    keep_base(root, path, text.as_bytes());
    Ok(Some(format!("{path} changed on both sides · merged")))
}

// ------------------------------------------------------------------ running

fn load(root: &Path) -> SyncState {
    std::fs::read(root.join(STATE_FILE)).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or_default()
}

fn save(root: &Path, state: &SyncState) {
    let Ok(json) = serde_json::to_vec_pretty(state) else { return };
    // Missed, the next sync compares by content and loses nothing.
    let _ = crate::util::write_atomic(&root.join(STATE_FILE), json);
}

/// Normalize a path string for comparison when canonicalization is unavailable
/// (trailing slashes stripped, leading `~/` expanded against `HOME`).
fn normalized_path(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    let expanded = if let Some(rest) = raw.strip_prefix("~/") {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(rest)).unwrap_or_else(|| path.to_path_buf())
    } else if raw == "~" {
        std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| path.to_path_buf())
    } else {
        path.to_path_buf()
    };
    let text = expanded.to_string_lossy();
    let trimmed = text.trim_end_matches('/');
    if trimmed.is_empty() && text.starts_with('/') { PathBuf::from("/") } else { PathBuf::from(trimmed) }
}

/// True when `a` and `b` refer to the same directory (resolving symlinks when
/// both exist, and normalizing `~/` and trailing slashes otherwise).
pub(crate) fn same_folder(a: &Path, b: &Path) -> bool {
    let na = normalized_path(a);
    let nb = normalized_path(b);
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(&na), std::fs::canonicalize(&nb)) {
        return ca == cb;
    }
    na == nb
}

/// Record in an existing `.s0ma-sync.json` that host mode worked directly in
/// `root`, so a later return to VM mode syncs changes cleanly without
/// misattributing host agent writes as operator edits.
pub(crate) fn mark_host_session(root: &Path) {
    if !root.join(STATE_FILE).exists() {
        return;
    }
    let mut state = load(root);
    if !state.host_ran {
        state.host_ran = true;
        save(root, &state);
    }
}

struct Status {
    root: PathBuf,
    dir: String,
    problem: Option<String>,
    /// Host mode where `dir` IS `root` (no mirror thread runs).
    local_only: bool,
}

static STATUS: Mutex<Option<Status>> = Mutex::new(None);
/// On an attached terminal: the status as the agent running the sync last
/// reported it (`mirror`).
static MIRRORED: Mutex<Option<Status>> = Mutex::new(None);

/// The sync's status here, or as reported to this attached terminal.
fn status<T>(read: impl FnOnce(&Status) -> Option<T>) -> Option<T> {
    for status in [&STATUS, &MIRRORED] {
        let status = status.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(status) = status.as_ref() {
            return read(status);
        }
    }
    None
}

/// For the share tab: `⇄ ~/s0ma-share` (or `local ~/s0ma-share` in host mode),
/// and why it is paused, if it is.
pub fn label() -> Option<(String, Option<String>)> {
    status(|status| {
        let prefix = if status.local_only { "local" } else { "⇄" };
        Some((format!("{prefix} {}", home_short(&status.root)), status.problem.clone()))
    })
}

/// Where a file of `/share` is on the operator's machine, while they are in step
/// (or directly on this computer in host mode).
pub fn local_path(dir: &str, path: &str) -> Option<PathBuf> {
    status(|status| same_folder(Path::new(&status.dir), Path::new(dir)).then(|| status.root.join(path)))
}

/// What the sync is doing, for an attached terminal's share tab: its
/// folders and problem, and the files it wrote after mark `since`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// Not running (turned off, or not started yet).
    pub root: Option<PathBuf>,
    pub dir: String,
    pub problem: Option<String>,
    /// Host mode: `dir` is `root` itself, not mirrored.
    #[serde(default)]
    pub local_only: bool,
    /// (folder, path, stamp) of each file written, oldest first.
    pub wrote: Vec<(String, String, String)>,
    /// To ask from next time.
    pub mark: u64,
}

/// The files the sync wrote, kept for attached terminals: (mark, folder,
/// path, stamp), the latest `WROTE_KEPT`.
type Wrote = (u64, String, String, String);
static WROTE: Mutex<(u64, std::collections::VecDeque<Wrote>)> = Mutex::new((0, std::collections::VecDeque::new()));
const WROTE_KEPT: usize = 500;

fn wrote(dir: &str, path: &str, stamp: &str) {
    let mut wrote = WROTE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    wrote.0 += 1;
    let mark = wrote.0;
    wrote.1.push_back((mark, dir.to_string(), path.to_string(), stamp.to_string()));
    if wrote.1.len() > WROTE_KEPT {
        wrote.1.pop_front();
    }
}

pub fn report(since: u64) -> Report {
    let (root, dir, problem, local_only) = STATUS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .map(|status| (Some(status.root.clone()), status.dir.clone(), status.problem.clone(), status.local_only))
        .unwrap_or_default();
    let wrote = WROTE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // A mark from before this agent started (the terminal attached to the
    // one before): everything kept.
    let since = if since > wrote.0 { 0 } else { since };
    Report {
        root,
        dir,
        problem,
        local_only,
        wrote: wrote.1.iter().filter(|(mark, ..)| *mark > since).map(|(_, dir, path, stamp)| (dir.clone(), path.clone(), stamp.clone())).collect(),
        mark: wrote.0,
    }
}

/// On an attached terminal: the status `report` gave.
pub fn mirror(report: Report) {
    let status = report.root.map(|root| Status { root, dir: report.dir, problem: report.problem, local_only: report.local_only });
    *MIRRORED.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = status;
}

pub fn home_short(path: &Path) -> String {
    let shown = path.display().to_string();
    match std::env::var("HOME") {
        Ok(home) if !home.is_empty() && shown.starts_with(&format!("{home}/")) => format!("~{}", &shown[home.len()..]),
        _ => shown,
    }
}

/// Once, in the agent that runs the turns.
pub fn start() {
    if cfg!(test) {
        return;
    }
    let root = crate::share::receive_dir();
    let dir = crate::share::share_dir();
    // Host mode: the shared folder is this computer's, with nothing to sync.
    // Still make sure the folder exists, mark any existing VM sync state so a
    // later return to VM mode catches up quietly, and publish local status so
    // the share tab (`Alt+S`) knows files are already on this computer.
    if crate::vm::machine::on_host() && same_folder(&root, Path::new(&dir)) {
        let _ = std::fs::create_dir_all(&root);
        mark_host_session(&root);
        if let Ok(mut status) = STATUS.lock() {
            *status = Some(Status { root, dir, problem: None, local_only: true });
        }
        return;
    }
    if std::env::var("S0MA_SHARE_SYNC").is_ok_and(|value| matches!(value.trim(), "off" | "0" | "false" | "no")) {
        return;
    }
    if let Ok(mut status) = STATUS.lock() {
        *status = Some(Status { root: root.clone(), dir: dir.clone(), problem: None, local_only: false });
    }
    let _ = std::thread::Builder::new().name("share-sync".into()).spawn(move || {
        let mut state = load(&root);
        let mut failing = false;
        loop {
            let started = Instant::now();
            let before = serde_json::to_string(&state).unwrap_or_default();
            let result = round(&root, &dir, &mut state, &mut crate::share::run_on_machine);
            if serde_json::to_string(&state).unwrap_or_default() != before {
                save(&root, &state);
            }
            let problem = match result {
                Ok(did) => {
                    if failing {
                        crate::terminal::say_done(&format!("[share] in step again: {} ⇄ {dir}", home_short(&root)));
                    }
                    failing = false;
                    // Files the agent's side deleted are said, one line each, as
                    // are problems; what was copied is the share tab's to show.
                    for line in &did {
                        if line.starts_with(DELETED) {
                            crate::terminal::warn_status(&format!("[share] {line}"));
                        } else if line.contains(": ") {
                            crate::terminal::warn_status(&format!("[share] sync: {line}"));
                        }
                    }
                    None
                }
                Err(error) => {
                    if !failing {
                        crate::terminal::warn_status(&format!(
                            "[share] {} and {dir} are not in step: {error}; trying again every {}s",
                            home_short(&root),
                            AFTER_FAILURE.as_secs()
                        ));
                    }
                    failing = true;
                    Some(error)
                }
            };
            if let Ok(mut status) = STATUS.lock()
                && let Some(status) = status.as_mut()
            {
                status.problem = problem;
            }
            let wait = if failing { AFTER_FAILURE } else { EVERY };
            std::thread::sleep(wait.saturating_sub(started.elapsed()));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::share::files::tests::{Folder, NOTES, local as run_local};

    struct Pair {
        here: Folder,
        there: Folder,
        state: SyncState,
    }

    impl Pair {
        fn new(tag: &str) -> Pair {
            Pair { here: Folder::new(&format!("{tag}-here")), there: Folder::new(&format!("{tag}-there")), state: SyncState::default() }
        }

        fn round(&mut self) -> Vec<String> {
            // A change within the same clock tick would look like none.
            std::thread::sleep(Duration::from_millis(15));
            round(Path::new(&self.here.0), &self.there.0, &mut self.state, &mut run_local).unwrap()
        }
    }

    #[test]
    fn a_change_on_both_sides_keeps_both() {
        let _notes = NOTES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut pair = Pair::new("sync-both");
        pair.here.put("both.md", "one\n");
        pair.round();
        pair.here.put("both.md", "the operator's\n");
        pair.there.put("both.md", "s0ma's two\n");
        let did = pair.round();
        assert!(did.iter().any(|line| line.contains("both (operator copy).md")), "{did:?}");
        pair.round();
        assert_eq!(pair.here.get("both.md"), "s0ma's two\n");
        assert_eq!(pair.there.get("both.md"), "s0ma's two\n");
        assert_eq!(pair.here.get("both (operator copy).md"), "the operator's\n");
        assert_eq!(pair.there.get("both (operator copy).md"), "the operator's\n");
        assert!(pair.round().is_empty());
        // Deleted here while changed there: the change wins.
        std::fs::remove_file(Path::new(&pair.here.0).join("both.md")).unwrap();
        pair.there.put("both.md", "s0ma's three\n");
        pair.round();
        assert_eq!(pair.here.get("both.md"), "s0ma's three\n");
        // Two different files of one name, both new: both kept.
        pair.here.put("fresh.md", "mine");
        pair.there.put("fresh.md", "theirs");
        pair.round();
        pair.round();
        assert_eq!((pair.here.get("fresh.md").as_str(), pair.here.get("fresh (operator copy).md").as_str()), ("theirs", "mine"));
        assert_eq!(pair.there.get("fresh (operator copy).md"), "mine");
        let _ = crate::share::files::take_note();
    }

    #[test]
    fn a_download_never_goes_over_a_file_changed_meanwhile() {
        let here = Folder::new("sync-put");
        here.put("a.md", "the operator's new words");
        let path = Path::new(&here.0).join("a.md");
        let listed = "0:0".to_string();
        assert_eq!(put_local(&path, b"s0ma's", Some(&listed)).unwrap(), None);
        assert_eq!(here.get("a.md"), "the operator's new words");
        assert_eq!(put_local(&Path::new(&here.0).join("b.md"), b"x", Some(&listed)).unwrap(), None, "gone meanwhile");
        let sig = local_sig(&path);
        assert!(put_local(&path, b"s0ma's", sig.as_deref()).unwrap().is_some());
        assert_eq!(here.get("a.md"), "s0ma's");
        assert_eq!(std::fs::read_dir(&here.0).unwrap().count(), 1, "no temp file left");
    }

    fn exists(folder: &Folder, relative: &str) -> bool {
        Path::new(&folder.0).join(relative).exists()
    }

    const HEADER: &str = "{\"s0ma\":\"board\",\"v\":1,\"id\":\"board-0001\"}\n";

    fn line(n: &str, text: &str) -> String {
        format!("{{\"n\":\"{n}\",\"at\":\"2026-11-13T10:00:00.{}Z\",\"op\":\"hint\",\"text\":\"{text}\"}}\n", &n[1..])
    }

    /// A board's file appended to on both sides: every line on both, once,
    /// and no copy kept beside it.
    #[test]
    fn a_log_changed_on_both_sides_is_merged_by_line() {
        let _notes = NOTES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut pair = Pair::new("sync-log");
        let board = "projects/calc/edit-lost.board";
        pair.here.put(board, &format!("{HEADER}{}", line("a.1", "one")));
        pair.round();
        assert_eq!(pair.there.get(board), pair.here.get(board));
        pair.here.put(board, &format!("{HEADER}{}{}", line("a.1", "one"), line("a.2", "two here")));
        pair.there.put(board, &format!("{HEADER}{}{}", line("a.1", "one"), line("b.1", "three there")));
        let did = pair.round();
        assert!(did.iter().any(|l| l.contains("merged")), "{did:?}");
        pair.round();
        for side in [&pair.here, &pair.there] {
            let text = side.get(board);
            assert!(text.contains("two here") && text.contains("three there") && text.matches("\"one\"").count() == 1, "{text}");
        }
        assert_eq!(pair.here.get(board), pair.there.get(board));
        assert!(!exists(&pair.here, "projects/calc/edit-lost (operator copy).board"));
        assert!(pair.round().is_empty(), "in step");
        assert!(crate::share::files::take_note().is_none(), "no note for the agent of a board's lines");
    }

    /// A page edited on both sides, in different places: both edits on both.
    #[test]
    fn a_page_changed_on_both_sides_is_merged() {
        let _notes = NOTES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut pair = Pair::new("sync-page");
        let page = "projects/calc/index.md";
        pair.here.put(page, "# calc\n\nfirst\n\nmiddle\n\nlast\n");
        pair.round();
        pair.here.put(page, "# calc\n\nfirst, the operator's\n\nmiddle\n\nlast\n");
        pair.there.put(page, "# calc\n\nfirst\n\nmiddle\n\nlast, the agent's\n");
        let did = pair.round();
        assert!(did.iter().any(|l| l.contains("merged")), "{did:?}");
        let both = "# calc\n\nfirst, the operator's\n\nmiddle\n\nlast, the agent's\n";
        assert_eq!(pair.here.get(page), both);
        assert_eq!(pair.there.get(page), both);
        assert!(pair.round().is_empty());
        // The same line changed on both: both kept, as anywhere.
        pair.here.put(page, "# calc, mine\n");
        pair.there.put(page, "# calc, theirs\n");
        pair.round();
        assert!(exists(&pair.here, "projects/calc/index (operator copy).md"));
        let _ = crate::share::files::take_note();
    }

    /// Moved on either side: moved on the other, nothing put aside, the
    /// folders left empty gone.
    #[test]
    fn a_move_is_a_move() {
        let _notes = NOTES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut pair = Pair::new("sync-move");
        pair.here.put("projects/inbox/edit-lost.board", HEADER);
        pair.here.put("projects/calc/index.md", "# calc\n");
        pair.round();
        // Here.
        std::fs::rename(Path::new(&pair.here.0).join("projects/inbox/edit-lost.board"), Path::new(&pair.here.0).join("projects/calc/edit-lost.board")).unwrap();
        let did = pair.round();
        assert!(did.iter().any(|l| l.contains("on s0ma's side") && l.contains("→")), "{did:?}");
        assert!(exists(&pair.there, "projects/calc/edit-lost.board"));
        assert!(!exists(&pair.there, "projects/inbox"), "the empty folder went");
        assert!(pair.round().is_empty());
        // There.
        let there = Path::new(&pair.there.0);
        std::fs::create_dir_all(there.join("projects/.trash/1")).unwrap();
        std::fs::rename(there.join("projects/calc/edit-lost.board"), there.join("projects/.trash/1/edit-lost.board")).unwrap();
        let did = pair.round();
        assert!(did.iter().any(|l| l.contains("← s0ma")), "{did:?}");
        assert!(exists(&pair.here, "projects/.trash/1/edit-lost.board"), "the trash is synced");
        assert!(!exists(&pair.here, ".s0ma-deleted"), "nothing put aside");
        assert!(pair.round().is_empty());
        let _ = crate::share::files::take_note();
    }

    /// A project's hidden files are synced; others are not.
    #[test]
    fn a_projects_hidden_files_are_synced() {
        let _notes = NOTES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut pair = Pair::new("sync-hidden");
        pair.here.put("projects/calc/.folder", "{\"s0ma\":\"folder\",\"v\":1}\n");
        pair.here.put(".private", "mine");
        pair.here.put("notes/.hidden", "mine");
        pair.round();
        assert!(exists(&pair.there, "projects/calc/.folder"));
        assert!(!exists(&pair.there, ".private") && !exists(&pair.there, "notes/.hidden"));
        // And back.
        pair.there.put("projects/calc/.folder", "{\"s0ma\":\"folder\",\"v\":1}\n{\"op\":\"archived\"}\n");
        pair.round();
        assert!(pair.here.get("projects/calc/.folder").contains("archived"));
        let _ = crate::share::files::take_note();
    }

    #[test]
    fn paused_job_project_is_removed_from_vm_and_restored_on_resume() {
        let _notes = NOTES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut pair = Pair::new("sync-job-pause");
        let data = std::env::temp_dir().join(format!("s0ma-sync-job-data-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        std::fs::create_dir_all(&data).unwrap();
        let memory = crate::hippocampus::Hippocampus::new(data.join("hippocampus.jsonl")).unwrap();
        let projects_root = Path::new(&pair.here.0).join("projects");
        std::fs::create_dir_all(&projects_root).unwrap();
        crate::projects::set_for_test(Some(projects_root), &data);
        crate::jobs::init(&data);

        crate::jobs::handle_operator_command(&memory, "/job start alpha").unwrap().unwrap();
        pair.here.put("projects/billing/index.md", "# Billing\nConfidential\n");
        pair.here.put("projects/public/index.md", "# Public\nVisible\n");
        crate::jobs::handle_operator_command(&memory, "/job link alpha billing").unwrap().unwrap();

        // While job is open: both projects sync to the VM.
        pair.round();
        assert!(exists(&pair.there, "projects/billing/index.md"));
        assert!(exists(&pair.there, "projects/public/index.md"));

        // Pause job: `billing` is removed from VM `/share` while local stays intact;
        // `public` stays synced on both sides.
        crate::jobs::handle_operator_command(&memory, "/job pause alpha").unwrap().unwrap();
        pair.round();
        assert!(!exists(&pair.there, "projects/billing/index.md"), "paused project removed from VM");
        assert!(exists(&pair.here, "projects/billing/index.md"), "operator copy stays intact");
        assert!(exists(&pair.there, "projects/public/index.md"), "unrelated project untouched");

        // Resume job: `billing` mirrors back to the VM automatically.
        crate::jobs::handle_operator_command(&memory, "/job resume alpha").unwrap().unwrap();
        pair.round();
        assert!(exists(&pair.there, "projects/billing/index.md"), "resumed project restored to VM");

        let _ = crate::share::files::take_note();
        crate::projects::set_for_test(None, &data);
        crate::jobs::clear_for_test();
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn same_folder_handles_trailing_slashes_and_symlinks() {
        let base = std::env::temp_dir().join(format!("s0ma-same-folder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let real = base.join("real");
        let link = base.join("link");
        let other = base.join("other");
        std::fs::create_dir_all(&real).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real, &link).unwrap();

        assert!(same_folder(&real, Path::new(&format!("{}/", real.display()))));
        #[cfg(unix)]
        assert!(same_folder(&real, &link));
        assert!(!same_folder(&real, &other));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn returning_from_host_mode_syncs_changes_quietly_without_false_conflicts() {
        let _notes = NOTES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _ = crate::share::files::take_note();
        let mut pair = Pair::new("sync-host-return");

        // 1. VM mode: establish synced baseline and persist `.s0ma-sync.json`.
        pair.here.put("notes.md", "v1\n");
        pair.here.put("old.md", "gone soon\n");
        pair.here.put("clash.md", "base\n");
        pair.round();
        save(Path::new(&pair.here.0), &pair.state);
        let _ = crate::share::files::take_note();

        // 2. Switch to host mode: sync is paused, host works directly in `here`.
        mark_host_session(Path::new(&pair.here.0));
        pair.state = load(Path::new(&pair.here.0));
        assert!(pair.state.host_ran);
        std::thread::sleep(Duration::from_millis(15));
        pair.here.put("notes.md", "v2 from host\n");
        pair.here.put("new_on_host.md", "created on host\n");
        std::fs::remove_file(Path::new(&pair.here.0).join("old.md")).unwrap();
        // Genuine conflict: edited on both sides while switched.
        pair.here.put("clash.md", "host edit\n");
        pair.there.put("clash.md", "vm edit\n");

        // 3. Switch back to VM mode: first round reconciles cleanly.
        pair.round();
        assert!(!pair.state.host_ran, "cleared after catch-up round");
        assert_eq!(pair.there.get("notes.md"), "v2 from host\n");
        assert_eq!(pair.there.get("new_on_host.md"), "created on host\n");
        assert!(!exists(&pair.there, "old.md"));
        assert!(!exists(&pair.here, "notes (operator copy).md"), "no spurious conflict on host-only edit");
        // Real conflict is still preserved and reported!
        assert!(exists(&pair.here, "clash (operator copy).md"));
        let note = crate::share::files::take_note().unwrap_or_default();
        assert!(!note.contains("notes.md"), "no fake operator diff for host catch-up: {note}");
        assert!(!note.contains("new_on_host.md"), "no fake operator create for host catch-up: {note}");
        assert!(!note.contains("old.md"), "no fake operator delete for host catch-up: {note}");
        assert!(note.contains("clash.md"), "real conflict still reported: {note}");

        // 4. Subsequent VM rounds report real operator edits normally again.
        std::thread::sleep(Duration::from_millis(15));
        pair.here.put("notes.md", "v3 from operator\n");
        pair.round();
        let note = crate::share::files::take_note().unwrap_or_default();
        assert!(note.contains("notes.md"), "normal operator diffs resume: {note}");
    }
}
