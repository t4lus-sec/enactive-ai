//! One-time backwards-compatibility sync (`data/mor/backfill.json`) for MoR:
//! - Step A (automatic, deterministic, zero-LLM, idempotent):
//!   1. Writes/refreshes secret-free `~/s0ma-share/rag/s0ma/_system/specs.md`.
//!   2. Migrates current non-superseded, non-retired `data/world_model.sqlite3`
//!      records into `s0ma/_sleep/{people,system,general}.md` through the full
//!      project-to-general firewall, `jobs::blocks_text`, and secret scrubber.
//!   3. Discovers existing unrestricted, non-archived projects under
//!      `~/s0ma-share/projects/` and registers inactive project-linked MoR
//!      domains (`proj-<slug>`), linking any open job's projects into
//!      `Job.mor_domains`, then runs Stage 1 FTS5 + source-doc snapshot storage.
//! - Step B (opt-in `/mor backfill --archive [--since <id>]`):
//!   Auto-pauses any open job first (with RAII crash-safe resume), then streams
//!   non-job redacted archive events in resumable batches through `sleep_sort`.

use super::chunker;
use super::ingest;
use super::job_lifecycle;
use super::manifest::{
    self, BACKFILL_FILE, CORE_DOMAIN, ChunkProfile, DomainKind, Manifest, SleepPendingEntry,
    domain_share_dir, list_manifests, load_manifest, read_json_opt, save_manifest, write_json,
};
use super::sleep_sort;
use crate::hippocampus::{Hippocampus, RecalledEvent};
use crate::world_model::Record;
use chrono::Local;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

const ARCHIVE_BATCH_MAX_BYTES: usize = 18_000;
const ARCHIVE_BATCH_MAX_EVENTS: usize = 40;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BackfillState {
    pub version: u32,
    #[serde(default)]
    pub step_a_done: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_a_at: Option<String>,
    #[serde(default)]
    pub world_records_imported: usize,
    #[serde(default)]
    pub world_records_skipped_firewall: usize,
    #[serde(default)]
    pub projects_registered: Vec<String>,
    #[serde(default)]
    pub archive_last_event_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_completed_at: Option<String>,
    #[serde(default)]
    pub archive_entries_written: usize,
    #[serde(default)]
    pub archive_entries_staged: usize,
}

#[derive(Debug, Clone, Default)]
pub struct BackfillReport {
    pub already_done: bool,
    pub world_records_imported: usize,
    pub world_records_skipped_firewall: usize,
    pub projects_registered: Vec<String>,
    pub domains_ingested: usize,
}

impl BackfillReport {
    pub fn summary(&self) -> String {
        if self.already_done {
            return "MoR backwards-compatibility sync already completed (pass --force to re-run)".into();
        }
        format!(
            "MoR backfill complete: {} world-model record(s) imported into s0ma ({} filtered by firewall), {} project domain(s) registered, {} domain(s) indexed",
            self.world_records_imported,
            self.world_records_skipped_firewall,
            self.projects_registered.len(),
            self.domains_ingested
        )
    }
}

#[derive(Debug, Clone, Default)]
pub struct ArchiveBackfillReport {
    pub batches_processed: usize,
    pub events_scanned: usize,
    pub last_event_id: u64,
    pub entries_written: usize,
    pub entries_staged: usize,
    pub firewall_dropped: usize,
}

impl ArchiveBackfillReport {
    pub fn summary(&self) -> String {
        format!(
            "MoR archive backfill: {} batch(es), {} event(s) scanned through #{}, +{} written, +{} staged, {} firewall-dropped",
            self.batches_processed,
            self.events_scanned,
            self.last_event_id,
            self.entries_written,
            self.entries_staged,
            self.firewall_dropped
        )
    }
}

pub fn load_backfill_state(mor_root: &Path) -> BackfillState {
    read_json_opt::<BackfillState>(&mor_root.join(BACKFILL_FILE))
        .ok()
        .flatten()
        .unwrap_or(BackfillState {
            version: 1,
            ..BackfillState::default()
        })
}

pub fn save_backfill_state(mor_root: &Path, state: &BackfillState) -> Result<(), String> {
    let mut s = state.clone();
    s.version = 1;
    write_json(&mor_root.join(BACKFILL_FILE), &s, false)
}

/// Step A: automatic, deterministic, idempotent backwards-compatibility sync.
/// Runs once on first boot (`mor::init`) or whenever `/mor backfill --force` is invoked.
pub fn run_one_time_backfill(
    data_dir: &Path,
    mor_root: &Path,
    share_root: &Path,
    force: bool,
) -> Result<BackfillReport, String> {
    let mut state = load_backfill_state(mor_root);
    if !force && state.step_a_done {
        return Ok(BackfillReport {
            already_done: true,
            ..BackfillReport::default()
        });
    }

    let mut report = BackfillReport::default();

    // 1. Refresh secret-free s0ma/_system/specs.md.
    let _ = ingest::refresh_system_specs(share_root);

    // Build complete known-project list (unrestricted + blocked) for the project-to-general firewall.
    let known_projects = all_known_projects(share_root);

    // 2. Import current non-superseded, non-project world_model.sqlite3 records into s0ma/_sleep/.
    let wm_path = data_dir.join("world_model.sqlite3");
    if wm_path.is_file() {
        let (imported, skipped_fw) = import_world_model_to_core(&wm_path, share_root, &known_projects);
        report.world_records_imported = imported;
        report.world_records_skipped_firewall = skipped_fw;
    }

    // 3. Discover existing unrestricted, non-archived projects and register inactive project MoR domains.
    let existing_manifests = list_manifests(mor_root);
    let mut existing_project_domains: BTreeSet<String> = existing_manifests
        .iter()
        .filter(|m| m.kind == DomainKind::Project)
        .filter_map(|m| m.project.as_ref().map(|p| p.to_ascii_lowercase()))
        .collect();
    let mut used_names: BTreeSet<String> = existing_manifests.iter().map(|m| m.name.clone()).collect();

    let open_job = crate::jobs::open_job();
    let now = Local::now().to_rfc3339();
    let mut newly_created: Vec<Manifest> = Vec::new();

    for project in discover_unarchived_unrestricted_projects(share_root) {
        if existing_project_domains.contains(&project.to_ascii_lowercase()) {
            // Ensure existing project domain is linked if its project belongs to the open job.
            if let Some(open) = open_job.as_deref()
                && crate::jobs::job_of_project(&project)
                    .map(|(j, _)| j)
                    .as_deref()
                    == Some(open)
                && let Some(m) = existing_manifests.iter().find(|m| {
                    m.kind == DomainKind::Project
                        && m.project
                            .as_deref()
                            .is_some_and(|p| p.eq_ignore_ascii_case(&project))
                })
            {
                crate::jobs::auto_link_mor_domain(&m.name);
            }
            continue;
        }

        let domain_name = allocate_project_slug(&project, &used_names);
        let job_id = crate::jobs::job_of_project(&project).map(|(j, _)| j);
        let manifest = Manifest {
            version: 1,
            name: domain_name.clone(),
            kind: DomainKind::Project,
            description: format!("Project RAG for '{project}' (auto-synced from existing project tree)."),
            created_at: now.clone(),
            created_by: "backfill".to_string(),
            system: false,
            chunk_profile: ChunkProfile::Code,
            chunk_config: ChunkProfile::Code.default_config(),
            project: Some(project.clone()),
            include_project_tree: true,
            job_id: job_id.clone(),
        };
        let share_dir = domain_share_dir(share_root, &domain_name);
        if fs::create_dir_all(&share_dir).is_err() {
            continue;
        }
        if save_manifest(mor_root, &manifest).is_ok() {
            used_names.insert(domain_name.clone());
            existing_project_domains.insert(project.to_ascii_lowercase());
            if open_job.is_some() && job_id.as_deref() == open_job.as_deref() {
                crate::jobs::auto_link_mor_domain(&domain_name);
            }
            report.projects_registered.push(domain_name);
            newly_created.push(manifest);
        }
    }

    // 4. Run Stage 1 FTS5 + source-doc snapshot ingestion for `s0ma` and newly registered projects.
    if let Some(core_manifest) = load_manifest(mor_root, CORE_DOMAIN)
        && ingest::ingest_domain(mor_root, share_root, &core_manifest, false, false, false).is_ok()
    {
        report.domains_ingested += 1;
    }
    for m in &newly_created {
        if !job_lifecycle::is_manifest_blocked(m)
            && ingest::ingest_domain(mor_root, share_root, m, false, false, false).is_ok()
        {
            report.domains_ingested += 1;
        }
    }

    state.step_a_done = true;
    state.step_a_at = Some(now);
    state.world_records_imported += report.world_records_imported;
    state.world_records_skipped_firewall += report.world_records_skipped_firewall;
    for name in &report.projects_registered {
        if !state.projects_registered.contains(name) {
            state.projects_registered.push(name.clone());
        }
    }
    save_backfill_state(mor_root, &state)?;

    Ok(report)
}

/// Step B: opt-in historical archive backfill (`/mor backfill --archive [--since <id>]`).
/// Automatically pauses any open job before running (and resumes it on exit via RAII guard)
/// so it strictly processes the redacted archive and unrestricted projects.
pub fn run_archive_backfill(
    memory: &Hippocampus,
    mor_root: &Path,
    share_root: &Path,
    since_override: Option<u64>,
) -> Result<ArchiveBackfillReport, String> {
    if crate::jobs::jobs_unreadable() {
        return Err("cannot run archive backfill while jobs.json is unreadable".into());
    }

    // Auto-pause any open job so archive backfill always works off the redacted archive.
    let paused_job = crate::jobs::pause_open_for_sleep(memory)?;
    struct ResumeGuard<'a> {
        memory: &'a Hippocampus,
        job_name: Option<String>,
    }
    impl Drop for ResumeGuard<'_> {
        fn drop(&mut self) {
            if let Some(name) = self.job_name.take() {
                let _ = crate::jobs::resume_after_sleep(self.memory, &name);
            }
        }
    }
    let _guard = ResumeGuard {
        memory,
        job_name: paused_job,
    };

    if crate::jobs::open_job().is_some() {
        return Err("refused archive backfill: a job is still open".into());
    }

    let mut state = load_backfill_state(mor_root);
    let cursor = since_override.unwrap_or(state.archive_last_event_id);
    let latest = memory.last_event_id();
    let all_job_ranges = crate::jobs::all_job_ranges(latest);
    let events: Vec<RecalledEvent> = memory
        .recall_after(cursor)
        .map_err(|e| format!("failed to read archive: {e}"))?
        .into_iter()
        .filter(|e| {
            !crate::jobs::in_ranges(e.id, &all_job_ranges)
                && e.content != crate::jobs::MARKER
                && e.content != crate::jobs::PAUSED_MARKER
                && !e.content.starts_with("[redacted for a")
        })
        .collect();

    let mut report = ArchiveBackfillReport {
        last_event_id: cursor,
        ..ArchiveBackfillReport::default()
    };
    if events.is_empty() {
        state.archive_completed_at = Some(Local::now().to_rfc3339());
        let _ = save_backfill_state(mor_root, &state);
        return Ok(report);
    }

    let known_projects = all_known_projects(share_root);
    let approval_on = crate::approval::enabled();
    let batches = chunk_events_for_sort(&events);

    for batch in batches {
        let batch_last = batch.last().map_or(report.last_event_id, |e| e.id);
        report.events_scanned += batch.len();
        report.batches_processed += 1;

        let outcome = sleep_sort::sort_batch_with_model(
            mor_root,
            share_root,
            &batch,
            &known_projects,
            approval_on,
        );
        let written = outcome.total_committed();
        let staged = outcome.total_staged();
        report.entries_written += written;
        report.entries_staged += staged;
        report.firewall_dropped += outcome.blocked_project_to_general;
        report.last_event_id = batch_last;

        state.archive_last_event_id = batch_last;
        state.archive_entries_written += written;
        state.archive_entries_staged += staged;
        save_backfill_state(mor_root, &state)?;
    }

    state.archive_completed_at = Some(Local::now().to_rfc3339());
    save_backfill_state(mor_root, &state)?;

    // Ingest any unblocked domains that received new `_sleep/` cards (when `/approval` is off).
    if !approval_on && report.entries_written > 0 {
        for m in list_manifests(mor_root) {
            if !job_lifecycle::is_manifest_blocked(&m) {
                let _ = ingest::ingest_domain(mor_root, share_root, &m, false, false, false);
            }
        }
    }

    Ok(report)
}

fn chunk_events_for_sort(events: &[RecalledEvent]) -> Vec<Vec<RecalledEvent>> {
    let mut batches = Vec::new();
    let mut cur = Vec::new();
    let mut bytes = 0usize;
    for ev in events {
        let ev_len = ev.content.len().min(1_200) + 64;
        if !cur.is_empty()
            && (cur.len() >= ARCHIVE_BATCH_MAX_EVENTS || bytes + ev_len > ARCHIVE_BATCH_MAX_BYTES)
        {
            batches.push(std::mem::take(&mut cur));
            bytes = 0;
        }
        bytes += ev_len;
        cur.push(ev.clone());
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

fn import_world_model_to_core(
    wm_path: &Path,
    share_root: &Path,
    known_projects: &[String],
) -> (usize, usize) {
    let Ok(db) = Connection::open_with_flags(wm_path, OpenFlags::SQLITE_OPEN_READ_ONLY) else {
        return (0, 0);
    };

    let mut models: BTreeMap<String, String> = BTreeMap::new();
    if let Ok(mut stmt) = db.prepare("SELECT id, title FROM wm_models")
        && let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
    {
        for row in rows.flatten() {
            models.insert(row.0, row.1);
        }
    }

    let Ok(mut stmt) = db.prepare("SELECT body FROM wm_records ORDER BY model_id, id") else {
        return (0, 0);
    };
    let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) else {
        return (0, 0);
    };

    let mut imported = 0usize;
    let mut skipped_firewall = 0usize;
    let now = Local::now().to_rfc3339();

    for body_json in rows.flatten() {
        let Ok(rec) = serde_json::from_str::<Record>(&body_json) else {
            continue;
        };
        if rec.superseded_by.is_some()
            || matches!(rec.status.as_str(), "retired" | "contradicted")
            || rec.statement.trim().is_empty()
        {
            continue;
        }
        let model_title = models
            .get(&rec.model_id)
            .cloned()
            .unwrap_or_else(|| rec.model_id.clone());

        let combined = format!(
            "{} {} {} {} {}",
            rec.model_id,
            model_title,
            rec.title,
            rec.statement,
            rec.aliases.join(" ")
        );

        // Hard firewall: never migrate paused/closed job data OR project-specific facts into s0ma core RAG.
        if crate::jobs::blocks_text(&combined)
            || sleep_sort::mentions_any_project(&rec.title, &combined, known_projects)
        {
            skipped_firewall += 1;
            continue;
        }

        let safe_title = sleep_sort::scrub_secrets(rec.title.trim());
        let mut body = sleep_sort::scrub_secrets(rec.statement.trim());
        if !rec.aliases.is_empty() {
            let safe_aliases: Vec<String> = rec
                .aliases
                .iter()
                .map(|a| sleep_sort::scrub_secrets(a.trim()))
                .filter(|a| !a.is_empty())
                .collect();
            if !safe_aliases.is_empty() {
                body.push_str(&format!("\n\n_Aliases: {}_", safe_aliases.join(", ")));
            }
        }
        body.push_str(&format!(
            "\n\n_World model: {} ({}, basis: {})_",
            sleep_sort::scrub_secrets(&model_title),
            rec.kind,
            rec.basis
        ));

        let topic = classify_world_record_topic(&rec, &model_title);
        let sha = chunker::sha256_hex(&format!("{CORE_DOMAIN}|{topic}|{safe_title}|{body}"));
        let entry = SleepPendingEntry {
            id: sha.chars().take(16).collect(),
            target_domain: CORE_DOMAIN.to_string(),
            topic: topic.to_string(),
            title: safe_title,
            body,
            source_event_ids: rec.supporting_evidence_ids.clone(),
            content_sha256: sha,
            created_at: now.clone(),
        };

        if let Ok(true) = sleep_sort::write_sleep_card(share_root, &entry) {
            imported += 1;
        }
    }

    (imported, skipped_firewall)
}

fn classify_world_record_topic(rec: &Record, model_title: &str) -> &'static str {
    let hay = format!(
        "{} {} {} {}",
        rec.model_id, model_title, rec.title, rec.statement
    )
    .to_ascii_lowercase();

    if rec.kind == "entity"
        && ["agent", "bot", "assistant", "peer", "llm", "model"]
            .iter()
            .any(|k| hay.contains(k))
    {
        return "agents";
    }
    if rec.kind == "entity"
        || [
            "operator",
            "person",
            "people",
            "contact",
            "colleague",
            "collaborator",
            "teammate",
            "user",
        ]
        .iter()
        .any(|k| hay.contains(k))
    {
        return "people";
    }
    if [
        "gpu",
        "cpu",
        "ram",
        "vram",
        "hardware",
        "machine",
        "linux",
        "ubuntu",
        "vllm",
        "embed",
        "server",
        "kitty",
        "terminal",
        "harness",
        "libvirt",
        "qemu",
        "vm ",
        "port ",
        "nvidia",
        "toolchain",
        "disk",
    ]
    .iter()
    .any(|k| hay.contains(k))
    {
        return "system";
    }
    "general"
}

fn all_known_projects(share_root: &Path) -> Vec<String> {
    let mut set = BTreeSet::new();
    for p in crate::jobs::blocked_project_names() {
        set.insert(p);
    }
    let proj_root = share_root.join("projects");
    if let Ok(entries) = fs::read_dir(&proj_root) {
        for entry in entries.flatten() {
            if entry.path().is_dir()
                && let Ok(name) = entry.file_name().into_string()
                && !name.starts_with('.')
            {
                set.insert(name);
            }
        }
    }
    set.into_iter().collect()
}

fn discover_unarchived_unrestricted_projects(share_root: &Path) -> Vec<String> {
    let proj_root = share_root.join("projects");
    let Ok(entries) = fs::read_dir(&proj_root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with('.') || crate::jobs::is_project_blocked(&name) {
            continue;
        }
        if is_project_archived(&path) {
            continue;
        }
        out.push(name);
    }
    out.sort();
    out
}

fn is_project_archived(project_dir: &Path) -> bool {
    let meta_path = project_dir.join(".folder");
    fs::read_to_string(&meta_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("archived")?.as_bool())
        .unwrap_or(false)
}

fn allocate_project_slug(project: &str, used: &BTreeSet<String>) -> String {
    let mut clean = String::new();
    let mut last_dash = false;
    for ch in project.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            clean.push(ch);
            last_dash = false;
        } else if !clean.is_empty() && !last_dash {
            clean.push('-');
            last_dash = true;
        }
        if clean.len() >= 36 {
            break;
        }
    }
    let clean = clean.trim_matches('-');
    let base = if clean.is_empty() {
        "proj-item".to_string()
    } else {
        format!("proj-{clean}")
    };
    let base = manifest::valid_name(&base).unwrap_or_else(|_| "proj-item".to_string());
    if !used.contains(&base) {
        return base;
    }
    for i in 2..=999 {
        let candidate = format!("{base}-{i}");
        if candidate.len() <= manifest::MAX_NAME_LEN && !used.contains(&candidate) {
            return candidate;
        }
    }
    format!("proj-{}", chunker::sha256_hex(project).chars().take(12).collect::<String>())
}
