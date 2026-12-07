//! Sleep-pass MoR sorting & 4-layer anti-contamination firewall.
//!
//! Deep sleep pauses all open jobs before running, so sleep always operates
//! strictly against the redacted archive and unrestricted (non-job) projects.
//! Even among unrestricted projects, project data is strictly forbidden from
//! entering `s0ma` or any `general` domain RAG.

use super::chunker;
use super::job_lifecycle;
use super::manifest::{
    DomainKind, Manifest, SleepPendingEntry, domain_share_dir, list_manifests, load_sleep_pending,
    save_sleep_pending, valid_topic,
};
use crate::hippocampus::RecalledEvent;
use chrono::Local;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

const MAX_SLEEP_TOPIC_BYTES: usize = 48 * 1024;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CandidateEntry {
    pub target_domain: String,
    #[serde(default)]
    pub topic: String,
    pub title: String,
    pub body: String,
    #[serde(default)]
    pub source_event_ids: Vec<u64>,
    #[serde(default)]
    pub project_specific: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SortOutcome {
    pub committed: BTreeMap<String, usize>,
    pub staged_for_approval: BTreeMap<String, usize>,
    pub blocked_project_to_general: usize,
    pub skipped_no_project_rag: BTreeSet<String>,
    pub rejected_invalid: usize,
}

impl SortOutcome {
    pub fn total_committed(&self) -> usize {
        self.committed.values().sum()
    }

    pub fn total_staged(&self) -> usize {
        self.staged_for_approval.values().sum()
    }

    pub fn merge(&mut self, other: SortOutcome) {
        for (k, v) in other.committed {
            *self.committed.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.staged_for_approval {
            *self.staged_for_approval.entry(k).or_insert(0) += v;
        }
        self.blocked_project_to_general += other.blocked_project_to_general;
        self.skipped_no_project_rag.extend(other.skipped_no_project_rag);
        self.rejected_invalid += other.rejected_invalid;
    }

    pub fn summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        if !self.committed.is_empty() {
            let list: Vec<String> = self.committed.iter().map(|(k, v)| format!("{k} +{v}")).collect();
            parts.push(format!("sorted: {}", list.join(", ")));
        }
        if !self.staged_for_approval.is_empty() {
            let list: Vec<String> = self
                .staged_for_approval
                .iter()
                .map(|(k, v)| format!("{k} +{v}"))
                .collect();
            parts.push(format!("staged for approval ({}) · /mor approve-sleep", list.join(", ")));
        }
        if self.blocked_project_to_general > 0 {
            parts.push(format!(
                "{} project-tainted item(s) blocked from general domains",
                self.blocked_project_to_general
            ));
        }
        if !self.skipped_no_project_rag.is_empty() {
            let projs: Vec<&str> = self.skipped_no_project_rag.iter().map(String::as_str).collect();
            parts.push(format!("no project MoR for: {}", projs.join(", ")));
        }
        (!parts.is_empty()).then(|| format!("mor: {}", parts.join("; ")))
    }
}

/// Determine which unrestricted project(s) each event deterministically touches
/// (via `projects/<P>/` paths, board/audit ownership, or explicit project labels).
pub fn taint_events(
    events: &[RecalledEvent],
    known_projects: &[String],
) -> HashMap<u64, BTreeSet<String>> {
    let mut map: HashMap<u64, BTreeSet<String>> = HashMap::new();
    for ev in events {
        let mut touched = BTreeSet::new();
        let lower = ev.content.to_ascii_lowercase();
        // 1. Direct `projects/<P>/` path mentions.
        for marker in ["projects/", "/share/projects/"] {
            let mut rest = ev.content.as_str();
            while let Some(at) = rest.find(marker) {
                let after = &rest[at + marker.len()..];
                if let Some(proj) = crate::projects::project_of_rel(after) {
                    let clean: String = proj
                        .chars()
                        .take_while(|c| !matches!(c, ' ' | '\t' | '\n' | '"' | '\'' | ')' | ']' | ',' | ';'))
                        .collect();
                    if !clean.is_empty() {
                        touched.insert(clean);
                    }
                }
                rest = after;
            }
        }
        // 2. Explicit known project names mentioned alongside project/board/audit context.
        for project in known_projects {
            let p_lower = project.to_ascii_lowercase();
            if p_lower.len() >= 3
                && lower.contains(&p_lower)
                && (lower.contains("project")
                    || lower.contains("board")
                    || lower.contains("audit")
                    || lower.contains(&format!("{p_lower}/")))
            {
                touched.insert(project.clone());
            }
        }
        if !touched.is_empty() {
            map.insert(ev.id, touched);
        }
    }
    map
}

/// Build the strict prompt handed to a `low`-effort sleep batch to extract
/// durable reference cards for MoR.
pub fn build_sort_prompt(targets: &[Manifest], events_text: &str) -> String {
    let mut catalog = String::new();
    for m in targets {
        let scope = match m.kind {
            DomainKind::Core => "core (people/agents met, system/hardware/harness specs, general operator preferences ONLY)".to_string(),
            DomainKind::General => "general domain (reusable domain-general knowledge ONLY; NEVER project specifics)".to_string(),
            DomainKind::Project => format!(
                "project domain for project `{}` ONLY",
                m.project.as_deref().unwrap_or(&m.name)
            ),
        };
        catalog.push_str(&format!("- `{}` [{}]: {}\n", m.name, scope, m.description));
    }
    format!(
        "Extract durable reference entries from these archived events for MoR (Mixture of RAG).\n\
         Allowed target domains:\n{catalog}\n\
         Strict rules:\n\
         1. NEVER put project-specific data (client details, repo paths, internal endpoints, findings, boards, project architecture) into `s0ma` or any `general` domain.\n\
         2. Put people/agents s0ma meets (non-project), s0ma's own system/hardware/harness specs, and general preferences into `s0ma` (topics: `people`, `agents`, `system`, `general`).\n\
         3. Put project-specific durable reference knowledge ONLY into that project's own domain (and mark `project_specific: true`). If a project has no listed target domain, omit it.\n\
         4. Skip ephemeral chatter, raw logs, unverified guesses, and secrets/API keys. Every entry MUST cite valid `source_event_ids` from the events below.\n\
         5. Return ONLY JSON: {{\"entries\":[{{\"target_domain\":\"...\",\"topic\":\"...\",\"title\":\"...\",\"body\":\"...\",\"source_event_ids\":[123],\"project_specific\":false}}]}} (empty array if nothing durable).\n\n\
         EVENTS:\n{events_text}"
    )
}

/// Parse JSON array/object emitted by the sleep sort model call.
pub fn parse_candidates(raw: &str) -> Vec<CandidateEntry> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_end().strip_suffix("```").unwrap_or(s).trim())
        .unwrap_or(trimmed);
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(stripped) {
        if let Some(arr) = val.get("entries").and_then(|v| v.as_array()) {
            return arr
                .iter()
                .filter_map(|item| serde_json::from_value::<CandidateEntry>(item.clone()).ok())
                .collect();
        }
        if let Ok(list) = serde_json::from_value::<Vec<CandidateEntry>>(val) {
            return list;
        }
    }
    // Fallback: find first `{...}` block.
    if let (Some(s), Some(e)) = (stripped.find('{'), stripped.rfind('}'))
        && e > s
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&stripped[s..=e])
        && let Some(arr) = val.get("entries").and_then(|v| v.as_array())
    {
        return arr
            .iter()
            .filter_map(|item| serde_json::from_value::<CandidateEntry>(item.clone()).ok())
            .collect();
    }
    Vec::new()
}

/// Validate candidates through the 4-layer anti-contamination firewall and either
/// materialize into `~/s0ma-share/rag/<domain>/_sleep/<topic>.md` (when `/approval` is off)
/// or stage into `data/mor/<domain>/sleep_pending.json` (when `/approval` is on).
pub fn apply_sorted_candidates(
    mor_root: &Path,
    share_root: &Path,
    batch_events: &[RecalledEvent],
    candidates: Vec<CandidateEntry>,
    known_projects: &[String],
    approval_on: bool,
) -> Result<SortOutcome, String> {
    // Hard invariant: refuse if any job is open (sleep must have paused all jobs first).
    if crate::jobs::open_job().is_some() {
        return Err("refusing sleep MoR sort while a job is open".into());
    }

    let valid_ids: BTreeSet<u64> = batch_events.iter().map(|e| e.id).collect();
    let taints = taint_events(batch_events, known_projects);
    let manifests: HashMap<String, Manifest> = list_manifests(mor_root)
        .into_iter()
        .filter(|m| !job_lifecycle::is_manifest_blocked(m))
        .map(|m| (m.name.clone(), m))
        .collect();

    let mut outcome = SortOutcome::default();
    let mut domains_touched: BTreeSet<String> = BTreeSet::new();
    let now = Local::now().to_rfc3339();

    for cand in candidates {
        let title = cand.title.trim();
        let body = cand.body.trim();
        if title.is_empty() || body.is_empty() {
            outcome.rejected_invalid += 1;
            continue;
        }
        // Layer 2a: Mandatory valid in-batch source event IDs.
        let cited: Vec<u64> = cand
            .source_event_ids
            .iter()
            .copied()
            .filter(|id| valid_ids.contains(id))
            .collect();
        if cited.is_empty() {
            outcome.rejected_invalid += 1;
            continue;
        }

        // Collect all project taints across cited events.
        let mut cited_projects: BTreeSet<String> = BTreeSet::new();
        for id in &cited {
            if let Some(projs) = taints.get(id) {
                for p in projs {
                    cited_projects.insert(p.clone());
                }
            }
        }

        let Some(target) = manifests.get(&cand.target_domain) else {
            // If tainted by a single project that has no RAG domain, record hint instead of dropping silently.
            if cited_projects.len() == 1 {
                let p = cited_projects.iter().next().unwrap();
                let has_proj_rag = manifests
                    .values()
                    .any(|m| m.kind == DomainKind::Project && m.project.as_deref().is_some_and(|mp| mp.eq_ignore_ascii_case(p)));
                if !has_proj_rag {
                    outcome.skipped_no_project_rag.insert(p.clone());
                    continue;
                }
            }
            outcome.rejected_invalid += 1;
            continue;
        };

        // Layer 3a: Global job/blocked guard on text.
        if crate::jobs::blocks_text(title) || crate::jobs::blocks_text(body) {
            outcome.blocked_project_to_general += 1;
            continue;
        }

        // Layer 2b + 3b: Strict Project-to-General Firewall.
        match target.kind {
            DomainKind::Core | DomainKind::General => {
                if cand.project_specific || !cited_projects.is_empty() {
                    outcome.blocked_project_to_general += 1;
                    for p in &cited_projects {
                        let has_proj_rag = manifests.values().any(|m| {
                            m.kind == DomainKind::Project
                                && m.project.as_deref().is_some_and(|mp| mp.eq_ignore_ascii_case(p))
                        });
                        if !has_proj_rag {
                            outcome.skipped_no_project_rag.insert(p.clone());
                        }
                    }
                    continue;
                }
                if mentions_any_project(title, body, known_projects) {
                    outcome.blocked_project_to_general += 1;
                    continue;
                }
            }
            DomainKind::Project => {
                let Some(target_proj) = target.project.as_deref() else {
                    outcome.rejected_invalid += 1;
                    continue;
                };
                // Cross-project isolation: cannot write project A's events into project B's RAG.
                if !cited_projects.is_empty()
                    && !cited_projects.iter().all(|p| p.eq_ignore_ascii_case(target_proj))
                {
                    outcome.blocked_project_to_general += 1;
                    continue;
                }
            }
        }

        // Scrub secrets before writing.
        let clean_title = scrub_secrets(title);
        let clean_body = scrub_secrets(body);
        let topic = valid_topic(&cand.topic);
        let content_sha = chunker::sha256_hex(&format!("{}\n{}\n{}", target.name, clean_title, clean_body));
        let entry = SleepPendingEntry {
            id: content_sha[..12].to_string(),
            target_domain: target.name.clone(),
            topic,
            title: clean_title,
            body: clean_body,
            source_event_ids: cited,
            content_sha256: content_sha,
            created_at: now.clone(),
        };

        // Layer 4: Approval gate vs automatic materialization.
        if approval_on {
            let mut pending = load_sleep_pending(mor_root, &target.name);
            if !pending.iter().any(|e| e.content_sha256 == entry.content_sha256) {
                pending.push(entry);
                save_sleep_pending(mor_root, &target.name, &pending, target.job_id.is_some())?;
                *outcome.staged_for_approval.entry(target.name.clone()).or_insert(0) += 1;
            }
        } else if write_sleep_card(share_root, &entry)? {
            *outcome.committed.entry(target.name.clone()).or_insert(0) += 1;
            domains_touched.insert(target.name.clone());
        }
    }

    // Immediately run Stage 1 FTS5 indexing (and enqueue Stage 2 background embeds) for updated domains.
    for domain in domains_touched {
        if let Some(m) = manifests.get(&domain) {
            let _ = super::ingest::ingest_domain(mor_root, share_root, m, false, false, false);
        }
    }

    Ok(outcome)
}

/// Append a validated sleep entry idempotently to `~/s0ma-share/rag/<domain>/_sleep/<topic>.md`.
/// Returns `Ok(true)` if newly added, `Ok(false)` if already present.
pub fn write_sleep_card(share_root: &Path, entry: &SleepPendingEntry) -> Result<bool, String> {
    let dir = domain_share_dir(share_root, &entry.target_domain).join("_sleep");
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let path = dir.join(format!("{}.md", valid_topic(&entry.topic)));
    let marker = format!("<!-- mor-entry:{} -->", &entry.content_sha256[..16]);

    let existing = fs::read_to_string(&path).unwrap_or_default();
    if existing.contains(&marker) {
        return Ok(false);
    }

    let events_csv = entry
        .source_event_ids
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let block = format!(
        "\n## {}\n{marker}\n_Events: {events_csv} · Recorded: {}_\n\n{}\n",
        entry.title, entry.created_at, entry.body
    );

    let mut next = if existing.is_empty() {
        format!("# {} — {}\n{block}", entry.target_domain, entry.topic)
    } else {
        format!("{existing}{block}")
    };

    // Bounded size discipline: if topic file grows past MAX_SLEEP_TOPIC_BYTES, drop oldest
    // `## ` sections while keeping the heading and newest entries intact.
    if next.len() > MAX_SLEEP_TOPIC_BYTES {
        next = trim_oldest_sections(&next, MAX_SLEEP_TOPIC_BYTES);
    }

    crate::util::write_atomic(&path, next).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(true)
}

fn trim_oldest_sections(doc: &str, limit: usize) -> String {
    let mut parts = doc.split("\n## ");
    let header = parts.next().unwrap_or("");
    let mut sections: Vec<&str> = parts.collect();
    while sections.len() > 1 {
        let total = header.len() + sections.iter().map(|s| s.len() + 4).sum::<usize>();
        if total <= limit {
            break;
        }
        sections.remove(0);
    }
    let mut out = header.to_string();
    for s in sections {
        out.push_str("\n## ");
        out.push_str(s);
    }
    out
}

/// Approve and materialize staged sleep entries (`sleep_pending.json` -> `_sleep/<topic>.md` + ingest).
pub fn approve_pending_sleep(
    mor_root: &Path,
    share_root: &Path,
    domain_filter: Option<&str>,
) -> Result<(usize, Vec<String>), String> {
    let mut total = 0usize;
    let mut touched = Vec::new();
    for m in list_manifests(mor_root) {
        if job_lifecycle::is_manifest_blocked(&m) {
            continue;
        }
        if let Some(filter) = domain_filter
            && !m.name.eq_ignore_ascii_case(filter)
        {
            continue;
        }
        let pending = load_sleep_pending(mor_root, &m.name);
        if pending.is_empty() {
            continue;
        }
        let mut added = 0usize;
        for entry in &pending {
            if write_sleep_card(share_root, entry)? {
                added += 1;
            }
        }
        save_sleep_pending(mor_root, &m.name, &[], m.job_id.is_some())?;
        if added > 0 {
            let _ = super::ingest::ingest_domain(mor_root, share_root, &m, false, false, false);
            total += added;
            touched.push(format!("{} (+{added})", m.name));
        }
    }
    Ok((total, touched))
}

/// Discard staged sleep entries.
pub fn reject_pending_sleep(mor_root: &Path, domain_filter: Option<&str>) -> Result<usize, String> {
    let mut removed = 0usize;
    for m in list_manifests(mor_root) {
        if job_lifecycle::is_manifest_blocked(&m) {
            continue;
        }
        if let Some(filter) = domain_filter
            && !m.name.eq_ignore_ascii_case(filter)
        {
            continue;
        }
        let pending = load_sleep_pending(mor_root, &m.name);
        if !pending.is_empty() {
            removed += pending.len();
            save_sleep_pending(mor_root, &m.name, &[], m.job_id.is_some())?;
        }
    }
    Ok(removed)
}

pub(crate) fn mentions_any_project(title: &str, body: &str, known_projects: &[String]) -> bool {
    let combined = format!("{title}\n{body}").to_ascii_lowercase();
    if combined.contains("projects/") || combined.contains("/share/projects/") {
        return true;
    }
    for proj in known_projects {
        let p = proj.to_ascii_lowercase();
        if p.len() >= 3 && contains_word(&combined, &p) {
            return true;
        }
    }
    false
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(needle) {
        let at = start + pos;
        let before_ok = at == 0 || !bytes[at - 1].is_ascii_alphanumeric();
        let after = at + nlen;
        let after_ok = after >= bytes.len() || !bytes[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = at + 1;
    }
    false
}

pub fn scrub_secrets(text: &str) -> String {
    let text = crate::model_config::hide_key(text);
    // Redact common bearer/token prefixes defensively.
    let mut out = String::with_capacity(text.len());
    for token in text.split_inclusive(char::is_whitespace) {
        let trimmed = token.trim_matches(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '-' | '_'));
        if (trimmed.starts_with("sk-")
            || trimmed.starts_with("ghp_")
            || trimmed.starts_with("gho_")
            || trimmed.starts_with("xoxb-")
            || trimmed.starts_with("BSA"))
            && trimmed.len() >= 20
        {
            let ws: String = token.chars().filter(|c| c.is_whitespace()).collect();
            out.push_str("[redacted-secret]");
            out.push_str(&ws);
        } else {
            out.push_str(token);
        }
    }
    out
}

/// Discover unrestricted top-level project names under `~/s0ma-share/projects/`.
pub fn unrestricted_projects(share_root: &Path) -> Vec<String> {
    let proj_root = share_root.join("projects");
    let Ok(entries) = fs::read_dir(&proj_root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with('.') || crate::jobs::is_project_blocked(&name) {
            continue;
        }
        out.push(name);
    }
    out.sort();
    out
}

/// Allowed sleep sort targets (strictly excluding blocked domains, always listing `s0ma` first).
pub fn sleep_sort_targets(mor_root: &Path) -> Vec<Manifest> {
    list_manifests(mor_root)
        .into_iter()
        .filter(|m| !job_lifecycle::is_manifest_blocked(m))
        .collect()
}

/// Run the LLM MoR sort pass over one sleep batch of redacted non-job events.
/// Fails open (returns empty outcome on model error) so sleep consolidation never aborts.
pub fn sort_batch_with_model(
    mor_root: &Path,
    share_root: &Path,
    events: &[RecalledEvent],
    known_projects: &[String],
    approval_on: bool,
) -> SortOutcome {
    if events.is_empty() || crate::jobs::open_job().is_some() {
        return SortOutcome::default();
    }
    let targets = sleep_sort_targets(mor_root);
    if targets.is_empty() {
        return SortOutcome::default();
    }
    let mut events_text = String::new();
    for ev in events {
        if ev.content.starts_with("[redacted for a") {
            continue;
        }
        let snippet = chunker::truncate_utf8(&ev.content, 1200);
        let speaker = crate::archive::speaker_label(&ev.speaker, &ev.content);
        events_text.push_str(&format!("[event #{} {} {}] {}\n", ev.id, ev.timestamp, speaker, snippet));
        if events_text.len() >= 20_000 {
            break;
        }
    }
    if events_text.is_empty() {
        return SortOutcome::default();
    }
    let prompt = build_sort_prompt(&targets, &events_text);
    let messages = vec![
        crate::types::Message::system(
            "You sort durable reference knowledge into MoR domains. Output valid JSON only.".into(),
        ),
        crate::types::Message::user(prompt),
    ];
    let options = crate::llm::ChatOptions::sleep_low(2_048);
    let reply = match crate::llm::chat_sleep(&messages, &options, 1) {
        Ok(resp) if !resp.content.trim().is_empty() => resp.content,
        _ => return SortOutcome::default(),
    };
    let candidates = parse_candidates(&reply);
    if candidates.is_empty() {
        return SortOutcome::default();
    }
    apply_sorted_candidates(mor_root, share_root, events, candidates, known_projects, approval_on)
        .unwrap_or_default()
}
