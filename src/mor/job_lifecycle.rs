//! Confidential job lifecycle integration for MoR:
//! - Blocking paused/closed job MoR domains (and project-linked MoRs) everywhere.
//! - Saving/restoring active & pinned MoR state across `/job pause` / `/job resume`.
//! - Full `0600` offline archiving of linked projects + MoR domains + live purge
//!   on `/job close --yes`.

use super::manifest::{
    self, AUDIT_FILE, CORE_DOMAIN, DomainKind, MAX_ACTIVE_TOTAL, Manifest, domain_data_dir, domain_share_dir,
    list_manifests, load_state, save_state,
};
use chrono::Local;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

pub const BLOCKED_DOMAIN_ERROR: &str =
    "access denied: this domain is associated with a paused or closed job";

/// Pre-pause MoR activation state stored inside `jobs::PausedVault`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PausedMorState {
    #[serde(default)]
    pub active: Vec<String>,
    #[serde(default)]
    pub pinned: Vec<String>,
}

/// Counts-only close report (never echoes domain or project names).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MorCloseCounts {
    pub domains_archived: usize,
    pub chunks_purged: usize,
    pub projects_archived: usize,
}

/// All MoR domains bound directly to `job_name` OR linked to any project in `projects`.
pub fn domains_for_job(mor_root: &Path, job_name: &str, projects: &[String]) -> Vec<Manifest> {
    list_manifests(mor_root)
        .into_iter()
        .filter(|m| {
            m.kind != DomainKind::Core
                && (m.job_id.as_deref().is_some_and(|j| j.eq_ignore_ascii_case(job_name))
                    || m.project
                        .as_deref()
                        .is_some_and(|p| projects.iter().any(|jp| jp.eq_ignore_ascii_case(p))))
        })
        .collect()
}

/// All MoR domain names currently blocked because they belong to a paused or
/// closed job (directly via `job_id` or via their linked `project`, or listed
/// on a paused/closed job in `jobs.json`).
pub fn blocked_domain_names(mor_root: &Path) -> Vec<String> {
    let mut blocked = BTreeSet::new();
    for name in crate::jobs::blocked_mor_domain_names() {
        blocked.insert(name);
    }
    let blocked_jobs = crate::jobs::blocked_job_names();
    let blocked_projects = crate::jobs::blocked_project_names();
    for m in list_manifests(mor_root) {
        if m.kind == DomainKind::Core {
            continue;
        }
        let job_blocked = m
            .job_id
            .as_deref()
            .is_some_and(|j| blocked_jobs.iter().any(|bj| bj.eq_ignore_ascii_case(j)));
        let proj_blocked = m.project.as_deref().is_some_and(|p| {
            crate::jobs::is_project_blocked(p)
                || blocked_projects.iter().any(|bp| bp.eq_ignore_ascii_case(p))
        });
        if job_blocked || proj_blocked {
            blocked.insert(m.name);
        }
    }
    blocked.into_iter().collect()
}

/// True when `manifest` is blocked (paused/closed job, or fail-closed if `jobs.json` unreadable).
pub fn is_manifest_blocked(manifest: &Manifest) -> bool {
    if manifest.kind == DomainKind::Core {
        return false;
    }
    if (manifest.job_id.is_some() || manifest.project.is_some())
        && crate::jobs::jobs_unreadable()
    {
        return true;
    }
    if let Some(job_id) = manifest.job_id.as_deref()
        && crate::jobs::blocked_job_names()
            .iter()
            .any(|j| j.eq_ignore_ascii_case(job_id))
    {
        return true;
    }
    if let Some(project) = manifest.project.as_deref()
        && crate::jobs::is_project_blocked(project)
    {
        return true;
    }
    crate::jobs::blocked_mor_domain_names()
        .iter()
        .any(|d| d.eq_ignore_ascii_case(&manifest.name))
}

/// True when `name` refers to a blocked MoR domain (even if its manifest was already purged on close).
pub fn is_domain_name_blocked(mor_root: &Path, name: &str) -> bool {
    if name.eq_ignore_ascii_case(CORE_DOMAIN) {
        return false;
    }
    if crate::jobs::blocked_mor_domain_names()
        .iter()
        .any(|d| d.eq_ignore_ascii_case(name))
    {
        return true;
    }
    if let Some(m) = manifest::load_manifest(mor_root, name) {
        return is_manifest_blocked(&m);
    }
    false
}

/// True when a share-relative path `rag/<domain>/...` belongs to a blocked MoR domain.
pub fn is_blocked_rag_share_path(mor_root: &Path, rel_in_share: &str) -> bool {
    let norm = rel_in_share.replace('\\', "/");
    let p = norm.trim().trim_start_matches('/');
    let p = p.strip_prefix("share/").unwrap_or(p);
    let Some(after) = p.strip_prefix("rag/") else {
        return false;
    };
    let domain = after.split('/').next().unwrap_or("").trim();
    if domain.is_empty() || domain.starts_with('.') {
        return false;
    }
    is_domain_name_blocked(mor_root, domain)
}

/// Immediately unmount all MoR domains belonging to `job_name` / `projects`
/// on `/job pause`, returning their pre-pause active & pinned names for `PausedVault`.
pub fn pause_for_job(mor_root: &Path, job_name: &str, projects: &[String]) -> Result<PausedMorState, String> {
    let target_names: BTreeSet<String> = domains_for_job(mor_root, job_name, projects)
        .into_iter()
        .map(|m| m.name)
        .collect();
    let mut state = load_state(mor_root);
    let mut saved = PausedMorState::default();
    state.active.retain(|name| {
        if target_names.contains(name) {
            saved.active.push(name.clone());
            false
        } else {
            true
        }
    });
    state.pinned.retain(|name| {
        if target_names.contains(name) {
            saved.pinned.push(name.clone());
            false
        } else {
            true
        }
    });
    for name in &target_names {
        state.pending_ingest.remove(name);
    }
    save_state(mor_root, &state)?;
    Ok(saved)
}

/// Restore pre-pause active/pinned MoR domains on `/job resume`, respecting
/// `MAX_ACTIVE_TOTAL`. Returns names that could not be re-activated due to the cap.
pub fn resume_for_job(mor_root: &Path, paused: &PausedMorState) -> Result<Vec<String>, String> {
    let mut state = load_state(mor_root);
    let mut overflow = Vec::new();
    for name in &paused.active {
        if manifest::load_manifest(mor_root, name).is_none() {
            continue;
        }
        if state.active.iter().any(|a| a == name) {
            continue;
        }
        if state.active.len() < MAX_ACTIVE_TOTAL {
            state.active.push(name.clone());
        } else {
            overflow.push(name.clone());
        }
    }
    for name in &paused.pinned {
        if state.active.iter().any(|a| a == name) && !state.pinned.iter().any(|p| p == name) {
            state.pinned.push(name.clone());
        }
    }
    save_state(mor_root, &state)?;
    Ok(overflow)
}

/// Archive linked projects and MoR domains into `data/job_archives/<ts>-<uuid>/`
/// (mode `0700`/`0600`), then completely purge all live MoR stores, drop folders,
/// active state entries, and audit lines. Returns counts only.
pub fn archive_and_purge_for_job(
    data_dir: &Path,
    mor_root: &Path,
    share_root: &Path,
    job_name: &str,
    projects: &[String],
    extra_domains: &[String],
) -> Result<(MorCloseCounts, Vec<String>), String> {
    let mut domains: Vec<Manifest> = domains_for_job(mor_root, job_name, projects);
    for name in extra_domains {
        if !domains.iter().any(|d| d.name == *name)
            && let Some(m) = manifest::load_manifest(mor_root, name)
            && m.kind != DomainKind::Core
        {
            domains.push(m);
        }
    }

    let mut counts = MorCloseCounts::default();
    let domain_names: Vec<String> = domains.iter().map(|d| d.name.clone()).collect();
    let existing_projects: Vec<String> = projects
        .iter()
        .filter(|p| share_root.join("projects").join(p).is_dir())
        .cloned()
        .collect();

    if domains.is_empty() && existing_projects.is_empty() {
        return Ok((counts, domain_names));
    }

    // Create opaque 0700 offline archive directory outside ~/s0ma-share.
    let ts = Local::now().format("%Y%m%d-%H%M%S").to_string();
    let opaque = opaque_id(job_name, &ts);
    let archive_root = data_dir.join("job_archives").join(format!("{ts}-{opaque}"));
    create_private_dir(&archive_root)?;

    let mut inventory: Vec<serde_json::Value> = Vec::new();

    // 1. Archive each MoR domain's manifest, sources ledger, and share drop folder.
    for m in &domains {
        let dom_data = domain_data_dir(mor_root, &m.name);
        let dom_share = domain_share_dir(share_root, &m.name);
        let dst = archive_root.join("rag").join(&m.name);
        create_private_dir(&dst)?;

        if let Ok(Some(db)) = super::index::open_readonly_if_exists(&dom_data.join(manifest::INDEX_FILE)) {
            counts.chunks_purged += super::index::stats(&db).chunks_total;
        }

        for meta_name in [manifest::MANIFEST_FILE, manifest::SOURCES_FILE, manifest::SLEEP_PENDING_FILE] {
            let src = dom_data.join(meta_name);
            if src.is_file() {
                let target = dst.join(meta_name);
                copy_private_file(&src, &target, &mut inventory)?;
            }
        }
        let dom_sources = dom_data.join(manifest::SOURCES_DIR);
        if dom_sources.is_dir() {
            copy_dir_private(&dom_sources, &dst.join(manifest::SOURCES_DIR), &mut inventory)?;
        }
        if dom_share.is_dir() {
            copy_dir_private(&dom_share, &dst.join("files"), &mut inventory)?;
        }
        counts.domains_archived += 1;
    }

    // 2. Snapshot linked project trees into the job archive (and mark archived in projects/).
    for project in &existing_projects {
        let src_proj = share_root.join("projects").join(project);
        let dst_proj = archive_root.join("projects").join(project);
        copy_dir_private(&src_proj, &dst_proj, &mut inventory)?;
        // Mark the project folder archived in `.folder` so it stays out of live stores.
        mark_project_folder_archived(&src_proj);
        counts.projects_archived += 1;
    }

    // Write 0600 inventory manifest.
    let archive_meta = serde_json::json!({
        "version": 1,
        "archived_at": Local::now().to_rfc3339(),
        "domains_archived": counts.domains_archived,
        "projects_archived": counts.projects_archived,
        "chunks_purged": counts.chunks_purged,
        "file_count": inventory.len(),
        "files": inventory,
    });
    manifest::write_json(&archive_root.join("archive.json"), &archive_meta, true)?;

    // 3. Purge live MoR data directories, share drop folders, registry state, and audit lines.
    let mut state = load_state(mor_root);
    let name_set: BTreeSet<&str> = domain_names.iter().map(String::as_str).collect();
    state.active.retain(|n| !name_set.contains(n.as_str()));
    state.pinned.retain(|n| !name_set.contains(n.as_str()));
    for name in &domain_names {
        state.pending_ingest.remove(name);
    }
    let _ = save_state(mor_root, &state);

    for name in &domain_names {
        let dom_data = domain_data_dir(mor_root, name);
        if dom_data.exists() {
            let _ = fs::remove_dir_all(&dom_data);
        }
        let dom_share = domain_share_dir(share_root, name);
        if dom_share.exists() {
            let _ = fs::remove_dir_all(&dom_share);
        }
    }

    purge_audit_lines(mor_root, &name_set);
    Ok((counts, domain_names))
}

fn mark_project_folder_archived(project_dir: &Path) {
    let meta_path = project_dir.join(".folder");
    let mut obj = fs::read_to_string(&meta_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&s).ok())
        .unwrap_or_default();
    obj.insert("archived".into(), serde_json::Value::Bool(true));
    if let Ok(text) = serde_json::to_string_pretty(&obj) {
        let _ = crate::util::write_atomic(&meta_path, format!("{text}\n"));
    }
}

fn purge_audit_lines(mor_root: &Path, domains: &BTreeSet<&str>) {
    if domains.is_empty() {
        return;
    }
    let audit_path = mor_root.join(AUDIT_FILE);
    let Ok(text) = fs::read_to_string(&audit_path) else {
        return;
    };
    let mut kept = Vec::new();
    for line in text.lines() {
        let mentions = domains.iter().any(|d| line.contains(d));
        if !mentions {
            kept.push(line);
        }
    }
    let out = if kept.is_empty() {
        String::new()
    } else {
        format!("{}\n", kept.join("\n"))
    };
    let _ = crate::util::write_atomic(&audit_path, out);
}

fn opaque_id(job_name: &str, ts: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut hasher = Sha256::new();
    hasher.update(job_name.as_bytes());
    hasher.update(ts.as_bytes());
    hasher.update(nanos.to_le_bytes());
    let hex = format!("{:x}", hasher.finalize());
    hex[..12].to_string()
}

fn create_private_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn copy_private_file(
    src: &Path,
    dst: &Path,
    inventory: &mut Vec<serde_json::Value>,
) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        create_private_dir(parent)?;
    }
    let bytes = fs::read(src).map_err(|e| format!("cannot read {}: {e}", src.display()))?;
    let sha = super::chunker::sha256_bytes(&bytes);
    fs::write(dst, &bytes).map_err(|e| format!("cannot write {}: {e}", dst.display()))?;
    crate::jobs::restrict_sidecar_permissions(dst);
    inventory.push(serde_json::json!({
        "bytes": bytes.len(),
        "sha256": sha,
    }));
    Ok(())
}

fn copy_dir_private(
    src: &Path,
    dst: &Path,
    inventory: &mut Vec<serde_json::Value>,
) -> Result<(), String> {
    create_private_dir(dst)?;
    let Ok(entries) = fs::read_dir(src) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let target = dst.join(entry.file_name());
        if meta.is_dir() {
            copy_dir_private(&path, &target, inventory)?;
        } else if meta.is_file() {
            copy_private_file(&path, &target, inventory)?;
        }
    }
    Ok(())
}
