//! Incremental share-only ingestion (`~/s0ma-share/rag/<domain>/` + linked
//! `~/s0ma-share/projects/<P>/`), symlink-escape guard, cooperative background
//! embedder, and secret-free `s0ma/_system/specs.md` bootstrap.

use super::chunker::{self, MAX_FILE_BYTES};
use super::index::{self, open_index};
use super::job_lifecycle;
use super::manifest::{
    self, CORE_DOMAIN, DomainKind, INDEX_FILE, Manifest, PendingDelta, SourceEntry, SourcesLedger,
    domain_data_dir, domain_share_dir, domain_sources_dir, load_sources, load_state,
    safe_stored_source_path, save_sources, save_state,
};
use chrono::Local;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

const MAX_WALK_DEPTH: usize = 12;
const EMBED_BATCH_SIZE: usize = 8;

/// Pause switch for background MoR embedding (`/mor embed pause|resume`).
static EMBED_PAUSED: AtomicBool = AtomicBool::new(false);

pub fn embed_paused() -> bool {
    EMBED_PAUSED.load(Ordering::SeqCst)
}

pub fn set_embed_paused(paused: bool) {
    EMBED_PAUSED.store(paused, Ordering::SeqCst);
}

#[derive(Debug, Clone)]
pub struct ScannedFile {
    pub source_root: String, // "rag" | "project"
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub bytes: u64,
    pub mtime_ns: i128,
}

#[derive(Debug, Clone, Default)]
pub struct ScanDiff {
    pub added: Vec<ScannedFile>,
    pub modified: Vec<ScannedFile>,
    pub removed: Vec<(String, String)>, // (source_root, rel_path)
    pub skipped: usize,
}

impl ScanDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.removed.is_empty()
    }

    pub fn to_pending_delta(&self, reason: String) -> PendingDelta {
        let mut sample_paths: Vec<String> = self
            .added
            .iter()
            .chain(self.modified.iter())
            .take(8)
            .map(|f| f.rel_path.clone())
            .collect();
        for (_, r) in self.removed.iter().take(8usize.saturating_sub(sample_paths.len())) {
            sample_paths.push(format!("(deleted) {r}"));
        }
        PendingDelta {
            added: self.added.len(),
            modified: self.modified.len(),
            removed: self.removed.len(),
            reason,
            sample_paths,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct IngestReport {
    pub domain: String,
    pub added: usize,
    pub modified: usize,
    pub removed: usize,
    pub skipped: usize,
    pub chunks_written: usize,
    pub embedded_now: usize,
    pub held_for_approval: bool,
}

impl IngestReport {
    pub fn summary(&self) -> String {
        if self.held_for_approval {
            return format!(
                "{}: +{} new, ~{} updated, -{} removed held pending approval · /mor ingest {}",
                self.domain, self.added, self.modified, self.removed, self.domain
            );
        }
        if self.added == 0 && self.modified == 0 && self.removed == 0 {
            return format!("{}: up to date", self.domain);
        }
        let embed_note = if self.embedded_now > 0 {
            format!(" · embedded {} chunks", self.embedded_now)
        } else if crate::model_config::embeddings_on() {
            " · FTS ready; embedding in background".to_string()
        } else {
            " · FTS ready (embeddings off)".to_string()
        };
        format!(
            "{}: +{} new, ~{} updated, -{} removed ({} chunks){}",
            self.domain, self.added, self.modified, self.removed, self.chunks_written, embed_note
        )
    }
}

/// Scan a domain's allowed source folders under `~/s0ma-share/` and diff against `sources.json`.
pub fn scan_domain_diff(
    mor_root: &Path,
    share_root: &Path,
    manifest: &Manifest,
    force_rebuild: bool,
) -> Result<ScanDiff, String> {
    if job_lifecycle::is_manifest_blocked(manifest) {
        return Err(job_lifecycle::BLOCKED_DOMAIN_ERROR.into());
    }

    let mut current: BTreeMap<String, ScannedFile> = BTreeMap::new();
    let mut skipped = 0usize;

    let rag_dir = domain_share_dir(share_root, &manifest.name);
    if rag_dir.is_dir() {
        walk_confined(&rag_dir, "rag", manifest.chunk_profile, false, &mut current, &mut skipped);
    }

    if manifest.kind == DomainKind::Project
        && manifest.include_project_tree
        && let Some(project) = manifest.project.as_deref()
    {
        let proj_dir = share_root.join("projects").join(project);
        if proj_dir.is_dir() {
            walk_confined(&proj_dir, "project", manifest.chunk_profile, true, &mut current, &mut skipped);
        }
    }

    let ledger = if force_rebuild {
        SourcesLedger::default()
    } else {
        load_sources(mor_root, &manifest.name)
    };

    let mut diff = ScanDiff {
        skipped,
        ..ScanDiff::default()
    };

    for (key, file) in &current {
        match ledger.files.get(key) {
            None => diff.added.push(file.clone()),
            Some(prev) => {
                if prev.bytes != file.bytes || prev.mtime_ns != file.mtime_ns {
                    // Verify real content change via SHA-256 before re-chunking.
                    if let Ok(bytes) = fs::read(&file.abs_path)
                        && chunker::sha256_bytes(&bytes) == prev.content_sha256
                    {
                        continue;
                    }
                    diff.modified.push(file.clone());
                }
            }
        }
    }

    for (key, prev) in &ledger.files {
        if !current.contains_key(key) {
            diff.removed.push((prev.source_root.clone(), prev.rel_path.clone()));
        }
    }

    Ok(diff)
}

fn walk_confined(
    root: &Path,
    source_root: &str,
    profile: manifest::ChunkProfile,
    in_project_tree: bool,
    out: &mut BTreeMap<String, ScannedFile>,
    skipped: &mut usize,
) {
    let Ok(canonical_root) = fs::canonicalize(root) else {
        return;
    };
    let mut stack = vec![(canonical_root.clone(), String::new(), 0usize)];
    while let Some((dir, prefix, depth)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            // Refuse symlinks escaping the domain's share root.
            if meta.file_type().is_symlink() {
                let Ok(resolved) = fs::canonicalize(&path) else {
                    *skipped += 1;
                    continue;
                };
                if !resolved.starts_with(&canonical_root) {
                    *skipped += 1;
                    continue;
                }
                let Ok(rmeta) = fs::metadata(&resolved) else {
                    *skipped += 1;
                    continue;
                };
                if rmeta.is_file() && rmeta.len() <= MAX_FILE_BYTES && !chunker::is_ignored_file(&name, profile) {
                    let rel = format!("{prefix}{name}");
                    let key = format!("{source_root}:{rel}");
                    out.insert(
                        key,
                        ScannedFile {
                            source_root: source_root.to_string(),
                            rel_path: rel,
                            abs_path: resolved,
                            bytes: rmeta.len(),
                            mtime_ns: mtime_nanos(&rmeta),
                        },
                    );
                } else {
                    *skipped += 1;
                }
                continue;
            }
            if meta.is_dir() {
                if chunker::is_ignored_dir(&name, in_project_tree) || depth + 1 >= MAX_WALK_DEPTH {
                    continue;
                }
                stack.push((path, format!("{prefix}{name}/"), depth + 1));
            } else if meta.is_file() {
                if meta.len() == 0 || meta.len() > MAX_FILE_BYTES || chunker::is_ignored_file(&name, profile) {
                    *skipped += 1;
                    continue;
                }
                let rel = format!("{prefix}{name}");
                let key = format!("{source_root}:{rel}");
                out.insert(
                    key,
                    ScannedFile {
                        source_root: source_root.to_string(),
                        rel_path: rel,
                        abs_path: path,
                        bytes: meta.len(),
                        mtime_ns: mtime_nanos(&meta),
                    },
                );
            }
        }
    }
}

fn mtime_nanos(meta: &fs::Metadata) -> i128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as i128)
}

/// Apply incremental Stage 1 ingestion (FTS5 + embed queue) for one domain.
/// If `embed_now` is true (and `!fts_only`), also embeds queued chunks synchronously.
pub fn ingest_domain(
    mor_root: &Path,
    share_root: &Path,
    manifest: &Manifest,
    force_rebuild: bool,
    fts_only: bool,
    embed_now: bool,
) -> Result<IngestReport, String> {
    let diff = scan_domain_diff(mor_root, share_root, manifest, force_rebuild)?;
    let mut report = IngestReport {
        domain: manifest.name.clone(),
        skipped: diff.skipped,
        ..IngestReport::default()
    };

    if diff.is_empty() && !force_rebuild && !embed_now {
        clear_pending(mor_root, &manifest.name);
        return Ok(report);
    }

    let private = manifest.job_id.is_some();
    let idx_path = domain_data_dir(mor_root, &manifest.name).join(INDEX_FILE);
    let sources_root = domain_sources_dir(mor_root, &manifest.name);
    if force_rebuild {
        if idx_path.exists() {
            let _ = fs::remove_file(&idx_path);
            let _ = fs::remove_file(idx_path.with_extension("sqlite3-wal"));
            let _ = fs::remove_file(idx_path.with_extension("sqlite3-shm"));
        }
        if sources_root.exists() {
            let _ = fs::remove_dir_all(&sources_root);
        }
    }
    let mut db = open_index(&idx_path, private)?;
    let mut ledger = if force_rebuild {
        SourcesLedger {
            version: 1,
            files: BTreeMap::new(),
        }
    } else {
        load_sources(mor_root, &manifest.name)
    };
    let now = Local::now().to_rfc3339();
    let enqueue_embed = !fts_only && crate::model_config::embeddings_on();

    for (src_root, rel_path) in &diff.removed {
        if index::remove_document(&mut db, src_root, rel_path)? {
            report.removed += 1;
        }
        remove_stored_source(mor_root, &manifest.name, src_root, rel_path);
        ledger.files.remove(&format!("{src_root}:{rel_path}"));
    }

    for (is_new, file) in diff
        .added
        .iter()
        .map(|f| (true, f))
        .chain(diff.modified.iter().map(|f| (false, f)))
    {
        let Ok(bytes) = fs::read(&file.abs_path) else {
            report.skipped += 1;
            continue;
        };
        let sha = chunker::sha256_bytes(&bytes);
        let extracted = match chunker::extract_file(&file.abs_path, &file.rel_path, &bytes)? {
            Some(doc) => doc,
            None => {
                report.skipped += 1;
                continue;
            }
        };

        // Guard against leaking paused/closed job text into any domain.
        if manifest.kind != DomainKind::Project && crate::jobs::blocks_text(&extracted.text) {
            report.skipped += 1;
            continue;
        }

        let chunks = chunker::chunk_document(
            &manifest.name,
            &file.rel_path,
            &extracted,
            manifest.chunk_profile,
            &manifest.chunk_config,
        );
        if chunks.is_empty() {
            report.skipped += 1;
            continue;
        }
        let stored_path = store_source_snapshot(
            mor_root,
            &manifest.name,
            &file.source_root,
            &file.rel_path,
            &bytes,
            private,
        )?;
        let origin = infer_origin(&file.source_root, &file.rel_path);
        let n = index::upsert_document(
            &mut db,
            &file.source_root,
            &file.rel_path,
            &extracted.title,
            &extracted.format,
            &sha,
            file.bytes,
            file.mtime_ns,
            origin,
            &now,
            &chunks,
            enqueue_embed,
        )?;
        report.chunks_written += n;
        if is_new {
            report.added += 1;
        } else {
            report.modified += 1;
        }
        ledger.files.insert(
            format!("{}:{}", file.source_root, file.rel_path),
            SourceEntry {
                source_root: file.source_root.clone(),
                rel_path: file.rel_path.clone(),
                stored_path,
                content_sha256: sha,
                bytes: file.bytes,
                mtime_ns: file.mtime_ns,
                format: extracted.format,
                origin: origin.to_string(),
                ingested_at: now.clone(),
            },
        );
    }

    save_sources(mor_root, &manifest.name, &ledger, private)?;
    clear_pending(mor_root, &manifest.name);

    if embed_now && !fts_only && crate::model_config::embeddings_on() {
        report.embedded_now = embed_domain_sync(mor_root, manifest, false)?;
    }

    Ok(report)
}

/// Rebuild a domain's SQLite index purely from its stored source-doc snapshot
/// in `data/mor/<domain>/sources/`, without requiring the live share tree.
pub fn rebuild_from_store(
    mor_root: &Path,
    manifest: &Manifest,
    fts_only: bool,
    embed_now: bool,
) -> Result<IngestReport, String> {
    if job_lifecycle::is_manifest_blocked(manifest) {
        return Err(job_lifecycle::BLOCKED_DOMAIN_ERROR.into());
    }
    let sources_root = domain_sources_dir(mor_root, &manifest.name);
    if !sources_root.is_dir() {
        return Err(format!(
            "no stored source documents found for domain '{}' in {}",
            manifest.name,
            sources_root.display()
        ));
    }

    let mut current: BTreeMap<String, ScannedFile> = BTreeMap::new();
    let mut skipped = 0usize;
    for src_root in ["rag", "project"] {
        let sub = sources_root.join(src_root);
        if sub.is_dir() {
            walk_confined(
                &sub,
                src_root,
                manifest.chunk_profile,
                src_root == "project",
                &mut current,
                &mut skipped,
            );
        }
    }

    let private = manifest.job_id.is_some();
    let idx_path = domain_data_dir(mor_root, &manifest.name).join(INDEX_FILE);
    if idx_path.exists() {
        let _ = fs::remove_file(&idx_path);
        let _ = fs::remove_file(idx_path.with_extension("sqlite3-wal"));
        let _ = fs::remove_file(idx_path.with_extension("sqlite3-shm"));
    }
    let mut db = open_index(&idx_path, private)?;
    let mut ledger = SourcesLedger {
        version: 1,
        files: BTreeMap::new(),
    };
    let now = Local::now().to_rfc3339();
    let enqueue_embed = !fts_only && crate::model_config::embeddings_on();
    let mut report = IngestReport {
        domain: manifest.name.clone(),
        skipped,
        ..IngestReport::default()
    };

    for file in current.values() {
        let Ok(bytes) = fs::read(&file.abs_path) else {
            report.skipped += 1;
            continue;
        };
        let sha = chunker::sha256_bytes(&bytes);
        let extracted = match chunker::extract_file(&file.abs_path, &file.rel_path, &bytes)? {
            Some(doc) => doc,
            None => {
                report.skipped += 1;
                continue;
            }
        };
        if manifest.kind != DomainKind::Project && crate::jobs::blocks_text(&extracted.text) {
            report.skipped += 1;
            continue;
        }
        let chunks = chunker::chunk_document(
            &manifest.name,
            &file.rel_path,
            &extracted,
            manifest.chunk_profile,
            &manifest.chunk_config,
        );
        if chunks.is_empty() {
            report.skipped += 1;
            continue;
        }
        let (_, stored_rel) =
            safe_stored_source_path(mor_root, &manifest.name, &file.source_root, &file.rel_path)?;
        let origin = infer_origin(&file.source_root, &file.rel_path);
        let n = index::upsert_document(
            &mut db,
            &file.source_root,
            &file.rel_path,
            &extracted.title,
            &extracted.format,
            &sha,
            file.bytes,
            file.mtime_ns,
            origin,
            &now,
            &chunks,
            enqueue_embed,
        )?;
        report.chunks_written += n;
        report.added += 1;
        ledger.files.insert(
            format!("{}:{}", file.source_root, file.rel_path),
            SourceEntry {
                source_root: file.source_root.clone(),
                rel_path: file.rel_path.clone(),
                stored_path: stored_rel,
                content_sha256: sha,
                bytes: file.bytes,
                mtime_ns: file.mtime_ns,
                format: extracted.format,
                origin: origin.to_string(),
                ingested_at: now.clone(),
            },
        );
    }

    save_sources(mor_root, &manifest.name, &ledger, private)?;
    clear_pending(mor_root, &manifest.name);

    if embed_now && !fts_only && crate::model_config::embeddings_on() {
        report.embedded_now = embed_domain_sync(mor_root, manifest, false)?;
    }

    Ok(report)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct StoredSourceInfo {
    pub source_root: String,
    pub rel_path: String,
    pub stored_path: String,
    pub snapshot_present: bool,
    pub bytes: u64,
    pub format: String,
    pub origin: String,
    pub sha256_prefix: String,
    pub ingested_at: String,
}

/// Inspect all source documents stored for a domain (metadata + live snapshot check).
pub fn list_stored_sources(mor_root: &Path, domain: &str) -> Vec<StoredSourceInfo> {
    let ledger = load_sources(mor_root, domain);
    let dom_dir = domain_data_dir(mor_root, domain);
    ledger
        .files
        .into_values()
        .map(|entry| {
            let stored_rel = if !entry.stored_path.is_empty() {
                entry.stored_path.clone()
            } else {
                format!("{}/{}/{}", manifest::SOURCES_DIR, entry.source_root, entry.rel_path)
            };
            let snapshot_present = dom_dir.join(&stored_rel).is_file();
            let sha256_prefix: String = entry.content_sha256.chars().take(12).collect();
            StoredSourceInfo {
                source_root: entry.source_root,
                rel_path: entry.rel_path,
                stored_path: stored_rel,
                snapshot_present,
                bytes: entry.bytes,
                format: entry.format,
                origin: entry.origin,
                sha256_prefix,
                ingested_at: entry.ingested_at,
            }
        })
        .collect()
}

fn store_source_snapshot(
    mor_root: &Path,
    domain: &str,
    source_root: &str,
    rel_path: &str,
    bytes: &[u8],
    private: bool,
) -> Result<String, String> {
    let (dst, stored_rel) = safe_stored_source_path(mor_root, domain, source_root, rel_path)?;
    if let Some(parent) = dst.parent() {
        create_source_dirs(parent, private)?;
    }
    if private {
        crate::util::write_private(&dst, bytes)
            .map_err(|e| format!("cannot store source snapshot {}: {e}", dst.display()))?;
    } else {
        crate::util::write_atomic(&dst, bytes)
            .map_err(|e| format!("cannot store source snapshot {}: {e}", dst.display()))?;
    }
    Ok(stored_rel)
}

fn remove_stored_source(mor_root: &Path, domain: &str, source_root: &str, rel_path: &str) {
    let Ok((dst, _)) = safe_stored_source_path(mor_root, domain, source_root, rel_path) else {
        return;
    };
    let _ = fs::remove_file(&dst);
    let stop_at = domain_sources_dir(mor_root, domain);
    let mut cur = dst.parent();
    while let Some(dir) = cur {
        if dir == stop_at || !dir.starts_with(&stop_at) {
            break;
        }
        if fs::remove_dir(dir).is_err() {
            break;
        }
        cur = dir.parent();
    }
}

fn create_source_dirs(dir: &Path, private: bool) -> Result<(), String> {
    if dir.exists() {
        return Ok(());
    }
    #[cfg(unix)]
    if private {
        use std::os::unix::fs::DirBuilderExt;
        return fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()));
    }
    let _ = private;
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))
}

fn infer_origin(source_root: &str, rel_path: &str) -> &'static str {
    if source_root == "project" {
        "project_tree"
    } else if rel_path.starts_with("_sleep/") {
        "sleep"
    } else if rel_path.starts_with("_system/") {
        "system"
    } else {
        "operator"
    }
}

fn clear_pending(mor_root: &Path, domain: &str) {
    let mut state = load_state(mor_root);
    if state.pending_ingest.remove(domain).is_some() {
        let _ = save_state(mor_root, &state);
    }
}

/// Record pending delta in `state.json` when `/approval` is on (or open-job drop guard).
pub fn mark_pending(mor_root: &Path, domain: &str, delta: PendingDelta) {
    let mut state = load_state(mor_root);
    if delta.total() == 0 {
        if state.pending_ingest.remove(domain).is_some() {
            let _ = save_state(mor_root, &state);
        }
        return;
    }
    if state.pending_ingest.get(domain) != Some(&delta) {
        state.pending_ingest.insert(domain.to_string(), delta);
        let _ = save_state(mor_root, &state);
    }
}

/// Detect any unregistered top-level subdirectories inside `~/s0ma-share/rag/`.
pub fn unregistered_rag_folders(mor_root: &Path, share_root: &Path) -> Vec<String> {
    let rag_root = share_root.join("rag");
    let Ok(entries) = fs::read_dir(&rag_root) else {
        return Vec::new();
    };
    let known: BTreeSet<String> = manifest::list_manifests(mor_root)
        .into_iter()
        .map(|m| m.name)
        .collect();
    let blocked: BTreeSet<String> = job_lifecycle::blocked_domain_names(mor_root).into_iter().collect();
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with('.') || known.contains(&name) || blocked.contains(&name) {
            continue;
        }
        // Only warn if non-empty.
        if fs::read_dir(&path).ok().is_some_and(|mut it| it.next().is_some()) {
            out.push(name);
        }
    }
    out.sort();
    out
}

/// Cooperative watcher pass across all unblocked domains.
/// Auto-ingests when `/approval` is off (except drops into `s0ma`/general while a `/job` is `Open`).
/// Holds changes pending when `/approval` is on.
pub fn watcher_tick(mor_root: &Path, share_root: &Path) -> Vec<String> {
    let mut notices = Vec::new();
    let approval_on = crate::approval::enabled();
    let open_job = crate::jobs::open_job();

    for m in manifest::list_manifests(mor_root) {
        if job_lifecycle::is_manifest_blocked(&m) {
            continue;
        }
        let Ok(diff) = scan_domain_diff(mor_root, share_root, &m, false) else {
            continue;
        };
        if diff.is_empty() {
            clear_pending(mor_root, &m.name);
            continue;
        }
        // While a `/job` is open, changes dropped into `s0ma` or general domains are gated
        // behind operator approval so client data cannot accidentally enter general RAGs.
        let open_job_gate = open_job.is_some()
            && m.kind != DomainKind::Project
            && diff
                .added
                .iter()
                .chain(diff.modified.iter())
                .any(|f| !f.rel_path.starts_with("_system/"));

        if approval_on || open_job_gate {
            let reason = if open_job_gate {
                "open job active — approve before ingesting into general/s0ma domain".to_string()
            } else {
                "approval mode is on".to_string()
            };
            let delta = diff.to_pending_delta(reason);
            let prev = load_state(mor_root).pending_ingest.get(&m.name).cloned();
            mark_pending(mor_root, &m.name, delta.clone());
            if prev.as_ref() != Some(&delta) {
                notices.push(format!(
                    "[!] mor · {} has +{} new, ~{} updated, -{} removed waiting to ingest ({}) · /mor ingest {}",
                    m.name, delta.added, delta.modified, delta.removed, delta.reason, m.name
                ));
            }
        } else if let Ok(report) = ingest_domain(mor_root, share_root, &m, false, false, false)
            && (report.added > 0 || report.modified > 0 || report.removed > 0)
        {
            notices.push(format!("[+] mor · {}", report.summary()));
        }
    }
    notices
}

/// Embed one batch of queued chunks for a single domain, optionally yielding to active LLM generation.
pub fn embed_domain_step(mor_root: &Path, manifest: &Manifest, yield_to_gen: bool) -> Result<usize, String> {
    if job_lifecycle::is_manifest_blocked(manifest) {
        return Ok(0);
    }
    if !crate::model_config::embeddings_on() {
        return Ok(0);
    }
    let idx_path = domain_data_dir(mor_root, &manifest.name).join(INDEX_FILE);
    if !idx_path.exists() {
        return Ok(0);
    }
    let embedder = crate::archive::Embedder::new().map_err(|e| e.to_string())?;
    let fp = embedder.fingerprint();
    let db = open_index(&idx_path, manifest.job_id.is_some())?;
    let now = Local::now().to_rfc3339();
    let _ = index::reconcile_fingerprint(&db, &fp, &now)?;

    let batch = index::next_embed_batch(&db, EMBED_BATCH_SIZE)?;
    if batch.is_empty() {
        return Ok(0);
    }
    let mut done = 0usize;
    for (chunk_id, embed_text) in batch {
        if yield_to_gen {
            if embed_paused() || job_lifecycle::is_manifest_blocked(manifest) {
                break;
            }
            let _ = crate::archive::yield_to_generation();
        }
        let truncated = crate::archive::truncate_for_embedding(&embed_text);
        match embedder.document(truncated) {
            Ok(vec) => {
                index::store_vector(&db, chunk_id, &fp, &vec)?;
                done += 1;
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(done)
}

/// Drain the entire `embed_queue` for a domain (used by `/mor ingest <name> --now`).
pub fn embed_domain_sync(mor_root: &Path, manifest: &Manifest, yield_to_gen: bool) -> Result<usize, String> {
    let mut total = 0usize;
    loop {
        let n = embed_domain_step(mor_root, manifest, yield_to_gen)?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

/// Run one cooperative background embedding step across domains (`s0ma` and active domains first).
pub fn background_embed_step(mor_root: &Path) -> usize {
    if embed_paused() || !crate::model_config::embeddings_on() {
        return 0;
    }
    let state = load_state(mor_root);
    let active: BTreeSet<String> = state.active.into_iter().collect();
    let mut manifests = manifest::list_manifests(mor_root);
    manifests.sort_by_key(|m| {
        let rank = if m.name == CORE_DOMAIN {
            0u8
        } else if active.contains(&m.name) {
            1u8
        } else {
            2u8
        };
        (rank, m.name.clone())
    });
    for m in manifests {
        if job_lifecycle::is_manifest_blocked(&m) {
            continue;
        }
        match embed_domain_step(mor_root, &m, true) {
            Ok(n) if n > 0 => return n,
            _ => {}
        }
    }
    0
}

/// Write/refresh secret-free `~/s0ma-share/rag/s0ma/_system/specs.md` summarizing
/// host/harness runtime specs so `s0ma` core RAG has accurate self-specs from day 1.
pub fn refresh_system_specs(share_root: &Path) -> Result<PathBuf, String> {
    let dir = domain_share_dir(share_root, CORE_DOMAIN).join("_system");
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let path = dir.join("specs.md");

    let os_pretty = read_os_pretty().unwrap_or_else(|| std::env::consts::OS.to_string());
    let arch = std::env::consts::ARCH;
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mem_gb = read_mem_gb();
    let gpu = read_gpu_summary();
    let machine_mode = if crate::vm::machine::on_host() {
        "host (commands run directly on this machine)"
    } else {
        "vm (commands run inside libvirt/QEMU VM)"
    };
    let shown = crate::model_config::shown();
    let share_display = crate::share::sync::home_short(share_root);

    let mut md = String::new();
    md.push_str("# s0ma System & Harness Specifications\n\n");
    md.push_str(&format!("_Updated: {}_\n\n", Local::now().format("%Y-%m-%d %H:%M %Z")));
    md.push_str("## Host Hardware & OS\n\n");
    md.push_str(&format!("- **OS:** {os_pretty} ({arch})\n"));
    md.push_str(&format!("- **CPU logical cores:** {cpus}\n"));
    if let Some(gb) = mem_gb {
        md.push_str(&format!("- **RAM:** ~{gb:.1} GiB\n"));
    }
    if let Some(gpu_line) = gpu {
        md.push_str(&format!("- **GPU:** {gpu_line}\n"));
    }
    md.push_str("\n## Harness Runtime\n\n");
    md.push_str(&format!("- **Execution machine mode:** {machine_mode}\n"));
    md.push_str(&format!("- **Shared folder:** `{share_display}` (MoR drop root: `{share_display}/rag/`)\n"));
    md.push_str(&format!("- **LLM server URL:** `{}`\n", shown.server));
    md.push_str(&format!("- **LLM model:** `{}`\n", shown.model));
    md.push_str(&format!(
        "- **Embeddings:** {}\n",
        if shown.embeddings { "enabled (loopback :8081)" } else { "disabled" }
    ));
    md.push_str("- **MoR active slot budget:** `s0ma` (always-on core) + up to 4 active work/project domains (5 total)\n");

    // Scrub any accidental key patterns as defense-in-depth.
    let safe_md = crate::model_config::hide_key(&md);
    // Avoid bumping mtime if the body (excluding the timestamp line) did not change.
    if let Ok(existing) = fs::read_to_string(&path)
        && strip_updated_line(&existing) == strip_updated_line(&safe_md)
    {
        return Ok(path);
    }
    crate::util::write_atomic(&path, safe_md.as_ref()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(path)
}

fn strip_updated_line(text: &str) -> String {
    text.lines()
        .filter(|l| !l.starts_with("_Updated:"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn read_os_pretty() -> Option<String> {
    let text = fs::read_to_string("/etc/os-release").ok()?;
    for line in text.lines() {
        if let Some(val) = line.strip_prefix("PRETTY_NAME=") {
            return Some(val.trim().trim_matches('"').to_string());
        }
    }
    None
}

fn read_mem_gb() -> Option<f64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / (1024.0 * 1024.0));
        }
    }
    None
}

fn read_gpu_summary() -> Option<String> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    (!lines.is_empty()).then(|| lines.join("; "))
}
