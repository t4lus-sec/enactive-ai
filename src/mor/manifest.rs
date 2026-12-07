//! Data types, naming validation, manifests, registry state, and source
//! ledgers for MoR (Mixture of RAG).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Reserved always-on core domain storing general knowledge (people/agents,
/// system specs, operator preferences, environment notes).
pub const CORE_DOMAIN: &str = "s0ma";
/// Maximum total simultaneously active MoR domains (`s0ma` + up to 4 others).
pub const MAX_ACTIVE_TOTAL: usize = 5;
/// Maximum domain slug length.
pub const MAX_NAME_LEN: usize = 48;
/// Maximum domain description length.
pub const MAX_DESCRIPTION_LEN: usize = 280;

pub const STATE_FILE: &str = "state.json";
pub const BACKFILL_FILE: &str = "backfill.json";
pub const MANIFEST_FILE: &str = "manifest.json";
pub const SOURCES_FILE: &str = "sources.json";
pub const SOURCES_DIR: &str = "sources";
pub const SLEEP_PENDING_FILE: &str = "sleep_pending.json";
pub const INDEX_FILE: &str = "index.sqlite3";
pub const AUDIT_FILE: &str = "mor_audit.jsonl";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainKind {
    /// Reserved exclusively for `s0ma`.
    Core,
    /// Reusable domain-general knowledge; project data is strictly forbidden.
    General,
    /// Bound to a single project folder (and optionally a confidential `/job`).
    Project,
}

impl DomainKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DomainKind::Core => "core",
            DomainKind::General => "general",
            DomainKind::Project => "project",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkProfile {
    #[default]
    Prose,
    Code,
    Reference,
}

impl ChunkProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            ChunkProfile::Prose => "prose",
            ChunkProfile::Code => "code",
            ChunkProfile::Reference => "reference",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prose" | "docs" | "markdown" => Some(ChunkProfile::Prose),
            "code" | "repo" | "source" => Some(ChunkProfile::Code),
            "reference" | "ref" | "glossary" => Some(ChunkProfile::Reference),
            _ => None,
        }
    }

    pub fn default_config(self) -> ChunkConfig {
        match self {
            ChunkProfile::Prose => ChunkConfig {
                chunk_bytes: 1600,
                overlap_bytes: 240,
                max_header_bytes: 180,
                include_globs: Vec::new(),
                exclude_globs: Vec::new(),
            },
            ChunkProfile::Code => ChunkConfig {
                chunk_bytes: 1800,
                overlap_bytes: 200,
                max_header_bytes: 180,
                include_globs: Vec::new(),
                exclude_globs: Vec::new(),
            },
            ChunkProfile::Reference => ChunkConfig {
                chunk_bytes: 900,
                overlap_bytes: 120,
                max_header_bytes: 180,
                include_globs: Vec::new(),
                exclude_globs: Vec::new(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkConfig {
    pub chunk_bytes: usize,
    pub overlap_bytes: usize,
    #[serde(default = "default_max_header")]
    pub max_header_bytes: usize,
    #[serde(default)]
    pub include_globs: Vec<String>,
    #[serde(default)]
    pub exclude_globs: Vec<String>,
}

fn default_max_header() -> usize {
    180
}

impl Default for ChunkConfig {
    fn default() -> Self {
        ChunkProfile::Prose.default_config()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub name: String,
    pub kind: DomainKind,
    pub description: String,
    pub created_at: String,
    pub created_by: String,
    #[serde(default)]
    pub system: bool,
    #[serde(default)]
    pub chunk_profile: ChunkProfile,
    #[serde(default)]
    pub chunk_config: ChunkConfig,
    /// Top-level project folder name under `~/s0ma-share/projects/` when `kind == Project`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Index `~/s0ma-share/projects/<project>/` alongside `~/s0ma-share/rag/<name>/`.
    #[serde(default)]
    pub include_project_tree: bool,
    /// Bound confidential job name when created while a job was open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
}

impl Manifest {
    pub fn core_default(now: String) -> Self {
        Self {
            version: 1,
            name: CORE_DOMAIN.to_string(),
            kind: DomainKind::Core,
            description: "Always-on s0ma core knowledge: people and agents met, system/hardware/harness specs, operator preferences, and general environment notes.".to_string(),
            created_at: now,
            created_by: "system".to_string(),
            system: true,
            chunk_profile: ChunkProfile::Reference,
            chunk_config: ChunkProfile::Reference.default_config(),
            project: None,
            include_project_tree: false,
            job_id: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistryState {
    pub version: u32,
    /// Currently active domain names (len <= MAX_ACTIVE_TOTAL; includes `s0ma` when active).
    #[serde(default)]
    pub active: Vec<String>,
    /// Operator-pinned domains (and `s0ma` by default) that `s0ma` cannot deactivate.
    #[serde(default)]
    pub pinned: Vec<String>,
    /// Domains with uningested changes held pending because `/approval` was on
    /// (or because an open job tried to drop into `s0ma`/general).
    #[serde(default)]
    pub pending_ingest: BTreeMap<String, PendingDelta>,
}

impl Default for RegistryState {
    fn default() -> Self {
        Self {
            version: 1,
            active: vec![CORE_DOMAIN.to_string()],
            pinned: vec![CORE_DOMAIN.to_string()],
            pending_ingest: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingDelta {
    pub added: usize,
    pub modified: usize,
    pub removed: usize,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub sample_paths: Vec<String>,
}

impl PendingDelta {
    pub fn total(&self) -> usize {
        self.added + self.modified + self.removed
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceEntry {
    /// `"rag"` (`~/s0ma-share/rag/<domain>/`) or `"project"` (`~/s0ma-share/projects/<P>/`).
    pub source_root: String,
    pub rel_path: String,
    /// Relative path inside `data/mor/<domain>/` to the stored source snapshot
    /// (`sources/<source_root>/<rel_path>`).
    #[serde(default)]
    pub stored_path: String,
    pub content_sha256: String,
    pub bytes: u64,
    pub mtime_ns: i128,
    pub format: String,
    /// `"operator"` | `"agent"` | `"sleep"` | `"system"` | `"project_tree"`.
    pub origin: String,
    pub ingested_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SourcesLedger {
    pub version: u32,
    /// Keyed by `"{source_root}:{rel_path}"`.
    #[serde(default)]
    pub files: BTreeMap<String, SourceEntry>,
}

/// One validated sleep-sorted entry waiting in `sleep_pending.json` while `/approval` is on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepPendingEntry {
    pub id: String,
    pub target_domain: String,
    pub topic: String,
    pub title: String,
    pub body: String,
    pub source_event_ids: Vec<u64>,
    pub content_sha256: String,
    pub created_at: String,
}

/// Validate a MoR domain name slug: lowercase ASCII `[a-z0-9][a-z0-9_-]{0,47}`.
pub fn valid_name(raw: &str) -> Result<String, String> {
    let name = raw.trim().to_ascii_lowercase();
    if name.is_empty() {
        return Err("domain name cannot be empty".into());
    }
    if name.len() > MAX_NAME_LEN {
        return Err(format!("domain name must be at most {MAX_NAME_LEN} characters"));
    }
    let bytes = name.as_bytes();
    if !bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit() {
        return Err("domain name must start with a lowercase letter or digit".into());
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_')
    {
        return Err("domain name may only contain lowercase letters, digits, '-' and '_'".into());
    }
    if matches!(name.as_str(), "." | ".." | "_sleep" | "_system" | "state" | "all") {
        return Err(format!("domain name {name:?} is reserved"));
    }
    Ok(name)
}

pub fn domain_data_dir(mor_root: &Path, name: &str) -> PathBuf {
    mor_root.join(name)
}

pub fn domain_sources_dir(mor_root: &Path, name: &str) -> PathBuf {
    domain_data_dir(mor_root, name).join(SOURCES_DIR)
}

/// Resolve and validate the per-domain source snapshot destination
/// (`data/mor/<domain>/sources/<source_root>/<rel_path>`), rejecting any
/// path traversal (`..`, root, or prefix components).
pub fn safe_stored_source_path(
    mor_root: &Path,
    domain: &str,
    source_root: &str,
    rel_path: &str,
) -> Result<(PathBuf, String), String> {
    if !matches!(source_root, "rag" | "project") {
        return Err(format!("invalid source root {source_root:?}"));
    }
    let rel = Path::new(rel_path);
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            std::path::Component::Normal(seg) => {
                let s = seg
                    .to_str()
                    .ok_or_else(|| format!("non-UTF-8 path segment in {rel_path:?}"))?;
                if s.is_empty() {
                    continue;
                }
                parts.push(s);
            }
            _ => return Err(format!("refused unsafe relative path {rel_path:?}")),
        }
    }
    if parts.is_empty() {
        return Err("empty relative source path".into());
    }
    let mut abs = domain_sources_dir(mor_root, domain).join(source_root);
    for seg in &parts {
        abs.push(seg);
    }
    let stored_rel = format!("{SOURCES_DIR}/{source_root}/{}", parts.join("/"));
    Ok((abs, stored_rel))
}

pub fn domain_share_dir(share_root: &Path, name: &str) -> PathBuf {
    share_root.join("rag").join(name)
}

pub fn read_json_opt<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let val = serde_json::from_str(&text).map_err(|e| format!("corrupt JSON in {}: {e}", path.display()))?;
    Ok(Some(val))
}

pub fn write_json<T: Serialize>(path: &Path, value: &T, private: bool) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let mut text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    text.push('\n');
    crate::util::write_atomic(path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    if private {
        crate::jobs::restrict_sidecar_permissions(path);
    }
    Ok(())
}

pub fn load_state(mor_root: &Path) -> RegistryState {
    let path = mor_root.join(STATE_FILE);
    read_json_opt::<RegistryState>(&path)
        .ok()
        .flatten()
        .unwrap_or_default()
}

pub fn save_state(mor_root: &Path, state: &RegistryState) -> Result<(), String> {
    write_json(&mor_root.join(STATE_FILE), state, false)
}

pub fn load_manifest(mor_root: &Path, name: &str) -> Option<Manifest> {
    read_json_opt::<Manifest>(&domain_data_dir(mor_root, name).join(MANIFEST_FILE))
        .ok()
        .flatten()
}

pub fn save_manifest(mor_root: &Path, manifest: &Manifest) -> Result<(), String> {
    let private = manifest.job_id.is_some();
    write_json(
        &domain_data_dir(mor_root, &manifest.name).join(MANIFEST_FILE),
        manifest,
        private,
    )
}

pub fn load_sources(mor_root: &Path, name: &str) -> SourcesLedger {
    read_json_opt::<SourcesLedger>(&domain_data_dir(mor_root, name).join(SOURCES_FILE))
        .ok()
        .flatten()
        .unwrap_or(SourcesLedger {
            version: 1,
            files: BTreeMap::new(),
        })
}

pub fn save_sources(mor_root: &Path, name: &str, ledger: &SourcesLedger, private: bool) -> Result<(), String> {
    write_json(&domain_data_dir(mor_root, name).join(SOURCES_FILE), ledger, private)
}

pub fn load_sleep_pending(mor_root: &Path, name: &str) -> Vec<SleepPendingEntry> {
    read_json_opt::<Vec<SleepPendingEntry>>(&domain_data_dir(mor_root, name).join(SLEEP_PENDING_FILE))
        .ok()
        .flatten()
        .unwrap_or_default()
}

pub fn save_sleep_pending(
    mor_root: &Path,
    name: &str,
    entries: &[SleepPendingEntry],
    private: bool,
) -> Result<(), String> {
    let path = domain_data_dir(mor_root, name).join(SLEEP_PENDING_FILE);
    if entries.is_empty() {
        let _ = fs::remove_file(path);
        return Ok(());
    }
    write_json(&path, &entries, private)
}

pub fn list_manifests(mor_root: &Path) -> Vec<Manifest> {
    let Ok(entries) = fs::read_dir(mor_root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && let Some(manifest) = load_manifest(mor_root, name)
        {
            out.push(manifest);
        }
    }
    out.sort_by(|a, b| {
        // Always list `s0ma` core first, then alphabetical.
        let a_core = a.kind == DomainKind::Core;
        let b_core = b.kind == DomainKind::Core;
        b_core.cmp(&a_core).then_with(|| a.name.cmp(&b.name))
    });
    out
}

/// Clean a topic slug for `_sleep/<topic>.md`.
pub fn valid_topic(raw: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            last_dash = false;
        } else if (ch == '-' || ch == '_' || ch == ' ') && !slug.is_empty() && !last_dash {
            slug.push('-');
            last_dash = true;
        }
        if slug.len() >= 40 {
            break;
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() {
        "general".to_string()
    } else {
        slug
    }
}
