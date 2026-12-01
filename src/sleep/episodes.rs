//! Durable structured episodes consolidated during sleep.
//!
//! Batch workers extract candidate episodes with validated `source_event_ids`.
//! Sleep then clusters overlapping proposals deterministically in Rust:
//! singletons commit directly with zero extra model calls, while overlapping
//! clusters run bounded parallel `low`-effort merge calls before transactional
//! commit into `consolidated_episodes`.

use super::*;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Maximum episodes merged in a single worker call.
const MAX_CLUSTER_SIZE: usize = 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Episode {
    pub title: String,
    pub situation: String,
    pub cues: Vec<String>,
    pub uncertainty: String,
    pub outcome: Outcome,
    pub resolution: String,
    pub lesson: Option<String>,
    pub applicability: String,
    pub limitations: String,
    pub source_event_ids: Vec<u64>,
    #[serde(default)]
    pub supersedes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Outcome {
    Resolved,
    Unresolved,
    FalseLead,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn episode_digest(episode: &Episode) -> String {
    digest(&serde_json::to_vec(episode).expect("episode serialization"))
}

pub(super) fn schema() -> serde_json::Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "title": {"type": "string"},
            "situation": {"type": "string"},
            "cues": {"type": "array", "items": {"type": "string"}},
            "uncertainty": {"type": "string"},
            "outcome": {"type": "string", "enum": ["resolved", "unresolved", "false_lead"]},
            "resolution": {"type": "string"},
            "lesson": {"type": ["string", "null"]},
            "applicability": {"type": "string"},
            "limitations": {"type": "string"},
            "source_event_ids": {"type": "array", "items": {"type": "integer", "minimum": 0}},
            "supersedes": {"type": "array", "items": {"type": "string"}}
        },
        "required": [
            "title", "situation", "cues", "uncertainty", "outcome", "resolution",
            "lesson", "applicability", "limitations", "source_event_ids", "supersedes"
        ]
    })
}

/// What is wrong with `episode`, said so that it can be fixed; None if nothing.
fn problem(episode: &Episode, allowed: Option<&BTreeSet<u64>>) -> Option<String> {
    for (name, value) in [
        ("title", &episode.title),
        ("situation", &episode.situation),
        ("uncertainty", &episode.uncertainty),
        ("resolution", &episode.resolution),
        ("applicability", &episode.applicability),
        ("limitations", &episode.limitations),
    ] {
        if value.trim().is_empty() {
            return Some(format!("{name} is empty"));
        }
        if value.len() > 12_000 {
            return Some(format!("{name} is {} bytes; at most 12000", value.len()));
        }
    }
    if episode.title.len() > 240 {
        return Some(format!(
            "title is {} bytes; at most 240",
            episode.title.len()
        ));
    }
    if episode.cues.is_empty() {
        return Some("cues is empty; give 1 to 16".into());
    }
    if episode.cues.len() > 16 {
        return Some(format!("cues has {}; at most 16", episode.cues.len()));
    }
    for (index, cue) in episode.cues.iter().enumerate() {
        if cue.trim().is_empty() {
            return Some(format!("cue {index} is empty"));
        }
        if cue.len() > 1000 {
            return Some(format!("cue {index} is {} bytes; at most 1000", cue.len()));
        }
    }
    match &episode.lesson {
        Some(lesson) if lesson.trim().is_empty() => {
            return Some("lesson is empty; use null for none".into());
        }
        Some(lesson) if lesson.len() > 12_000 => {
            return Some(format!("lesson is {} bytes; at most 12000", lesson.len()));
        }
        _ => {}
    }
    if episode.source_event_ids.is_empty() {
        return Some("source_event_ids is empty".into());
    }
    let mut unique = BTreeSet::new();
    for id in &episode.source_event_ids {
        if !unique.insert(*id) {
            return Some(format!("source_event_ids repeats #{id}"));
        }
    }
    if let Some(allowed) = allowed {
        let outside: Vec<String> = unique
            .difference(allowed)
            .map(|id| format!("#{id}"))
            .collect();
        if !outside.is_empty() {
            let shown = outside
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            let more = if outside.len() > 5 {
                format!(" and {} more", outside.len() - 5)
            } else {
                String::new()
            };
            return Some(format!(
                "source_event_ids {shown}{more} are not in this sleep window"
            ));
        }
    }
    let mut links = BTreeSet::new();
    for link in &episode.supersedes {
        if !links.insert(link) {
            return Some(format!("supersedes names {link} twice"));
        }
    }
    None
}

pub(super) fn validate(episodes: &[Episode], allowed: Option<&BTreeSet<u64>>) -> Result<()> {
    for (index, episode) in episodes.iter().enumerate() {
        if let Some(problem) = problem(episode, allowed) {
            return Err(format!("episode {index}: {problem}").into());
        }
    }
    Ok(())
}

fn connect(path: &Path) -> Result<Connection> {
    let db = Connection::open(path)?;
    db.busy_timeout(std::time::Duration::from_secs(10))?;
    // These are durable tables, not part of the rebuildable semantic index.
    db.execute_batch(
        "PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS consolidated_episodes (
          id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, created_at TEXT NOT NULL,
          record_json TEXT NOT NULL, source_digests_json TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS episode_supersessions (
          older_id TEXT NOT NULL REFERENCES consolidated_episodes(id),
          newer_id TEXT NOT NULL REFERENCES consolidated_episodes(id),
          PRIMARY KEY(older_id,newer_id));
        CREATE TABLE IF NOT EXISTS episode_sleep_receipts (
          sleep_key TEXT PRIMARY KEY, created_at TEXT NOT NULL, episode_ids_json TEXT NOT NULL,
          empty_reason TEXT);",
    )?;
    Ok(db)
}

fn token_set(episode: &Episode) -> BTreeSet<String> {
    let mut text = episode.title.to_ascii_lowercase();
    for cue in &episode.cues {
        text.push(' ');
        text.push_str(&cue.to_ascii_lowercase());
    }
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(str::to_owned)
        .collect()
}

fn lexical_overlap(a: &BTreeSet<String>, b: &BTreeSet<String>) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let shared = a.intersection(b).count();
    if shared < 3 {
        return false;
    }
    let union = a.len() + b.len() - shared;
    shared * 5 >= union * 3
}

/// One batch worker's episode proposal.
struct Proposal {
    handle: String,
    episode: Episode,
}

pub(super) struct Session {
    path: PathBuf,
    key: String,
    sources: BTreeMap<u64, String>,
    proposals: Vec<Proposal>,
    staged: Option<(Vec<Episode>, Option<String>)>,
    committed: Option<Vec<String>>,
}

impl Session {
    #[allow(dead_code)]
    pub fn new(memory: &Hippocampus, input: &SleepInput) -> Result<Self> {
        // Use the existing SQLite archive sidecar, with independent durable tables.
        let path = memory.archive_path().with_extension("semantic.sqlite3");
        Self::new_at(path, input)
    }

    pub fn new_at(path: PathBuf, input: &SleepInput) -> Result<Self> {
        let sources = input
            .source_events
            .iter()
            .map(|event| {
                Ok((
                    event.id,
                    digest(&serde_json::to_vec(&(
                        &event.timestamp,
                        match event.speaker {
                            Speaker::Operator => "operator",
                            Speaker::S0ma => "s0ma",
                        },
                        &event.content,
                    ))?),
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        // A prompt/schema-plan change may rerun batches, but must not duplicate
        // a previously committed source window. Actual source edits change this key.
        let key = digest(&serde_json::to_vec(&("episode-window-v1", &sources))?);
        Self::open(path, &key, sources)
    }

    fn open(path: PathBuf, key: &str, sources: BTreeMap<u64, String>) -> Result<Self> {
        let db = connect(&path)?;
        let receipt: Option<String> = db
            .query_row(
                "SELECT episode_ids_json FROM episode_sleep_receipts WHERE sleep_key=?1",
                [key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(Self {
            path,
            key: key.into(),
            sources,
            proposals: Vec::new(),
            staged: None,
            committed: receipt.map(|s| serde_json::from_str(&s)).transpose()?,
        })
    }

    /// Register batch `batch`'s (0-based) next proposal; returns its handle,
    /// `b<batch + 1>.<n>`.
    pub fn register_proposal(&mut self, batch: usize, episode: Episode) -> Result<String> {
        validate(std::slice::from_ref(&episode), Some(&self.allowed_events()))?;
        let prefix = format!("b{}.", batch + 1);
        let n = self
            .proposals
            .iter()
            .filter(|proposal| proposal.handle.starts_with(&prefix))
            .count()
            + 1;
        let handle = format!("{prefix}{n}");
        self.proposals.push(Proposal {
            handle: handle.clone(),
            episode,
        });
        Ok(handle)
    }

    /// Whether this window's episodes were committed, by this session or an
    /// earlier one.
    pub fn committed(&self) -> bool {
        self.committed.is_some()
    }

    /// The episode IDs this session committed, for the sleep manifest. Empty
    /// until `commit` has run.
    pub fn committed_ids(&self) -> Vec<String> {
        self.committed.clone().unwrap_or_default()
    }

    pub fn allowed_events(&self) -> BTreeSet<u64> {
        self.sources.keys().copied().collect()
    }

    /// Cluster deduplicated proposals into connected components of likely
    /// duplicates/continuations: pairs sharing at least half of the smaller's
    /// `source_event_ids` OR strong lexical title+cue overlap. Singletons need
    /// no LLM merge call; oversized clusters are split to `MAX_CLUSTER_SIZE`.
    pub fn cluster_proposals(&self) -> Vec<Vec<(String, Episode)>> {
        let mut seen = BTreeSet::new();
        let mut unique: Vec<(String, Episode)> = Vec::new();
        for proposal in &self.proposals {
            if seen.insert(episode_digest(&proposal.episode)) {
                unique.push((proposal.handle.clone(), proposal.episode.clone()));
            }
        }
        let n = unique.len();
        if n <= 1 {
            return if unique.is_empty() {
                Vec::new()
            } else {
                vec![unique]
            };
        }

        let mut parent: Vec<usize> = (0..n).collect();
        fn find_root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let union = |parent: &mut [usize], a: usize, b: usize| {
            let ra = find_root(parent, a);
            let rb = find_root(parent, b);
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        };

        // 1. Overlapping source_event_ids (same rule as earlier likely_duplicates).
        let mut by_event: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (idx, (_, ep)) in unique.iter().enumerate() {
            for &id in &ep.source_event_ids {
                by_event.entry(id).or_default().push(idx);
            }
        }
        let mut shared: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for list in by_event.values() {
            for (i, &a) in list.iter().enumerate() {
                for &b in &list[i + 1..] {
                    *shared.entry((a, b)).or_default() += 1;
                }
            }
        }
        for (&(a, b), &count) in &shared {
            let smaller = unique[a]
                .1
                .source_event_ids
                .len()
                .min(unique[b].1.source_event_ids.len());
            if count * 2 >= smaller.max(1) {
                union(&mut parent, a, b);
            }
        }

        // 2. High title + cue lexical overlap (catches adjacent-batch retellings).
        let tokens: Vec<BTreeSet<String>> = unique.iter().map(|(_, ep)| token_set(ep)).collect();
        for a in 0..n {
            for b in (a + 1)..n {
                if find_root(&mut parent, a) != find_root(&mut parent, b)
                    && lexical_overlap(&tokens[a], &tokens[b])
                {
                    union(&mut parent, a, b);
                }
            }
        }

        let mut groups: BTreeMap<usize, Vec<(String, Episode)>> = BTreeMap::new();
        for (idx, item) in unique.into_iter().enumerate() {
            let r = find_root(&mut parent, idx);
            groups.entry(r).or_default().push(item);
        }

        let mut out = Vec::new();
        for mut members in groups.into_values() {
            while members.len() > MAX_CLUSTER_SIZE {
                let rest = members.split_off(MAX_CLUSTER_SIZE);
                out.push(members);
                members = rest;
            }
            out.push(members);
        }
        out
    }

    /// Stage the final consolidated episodes ready for transactional `commit()`.
    pub fn stage_final(
        &mut self,
        episodes: Vec<Episode>,
        empty_reason: Option<String>,
    ) -> Result<()> {
        if self.committed.is_some() {
            return Ok(());
        }
        let allowed = self.allowed_events();
        validate(&episodes, Some(&allowed))?;
        let db = connect(&self.path)?;
        let mut seen = BTreeSet::new();
        let mut deduped = Vec::new();
        for mut ep in episodes {
            // Strip any supersedes entry that does not name an existing durable episode.
            ep.supersedes.retain(|id| {
                id.starts_with("ep_")
                    && db
                        .query_row(
                            "SELECT EXISTS(SELECT 1 FROM consolidated_episodes WHERE id=?1)",
                            [id],
                            |r| r.get::<_, bool>(0),
                        )
                        .unwrap_or(false)
            });
            if seen.insert(episode_digest(&ep)) {
                deduped.push(ep);
            }
        }
        self.staged = Some((deduped, empty_reason));
        Ok(())
    }

    pub fn commit(&mut self) -> Result<Vec<String>> {
        if let Some(ids) = &self.committed {
            return Ok(ids.clone());
        }
        let (episodes, reason) = self
            .staged
            .take()
            .ok_or("episode consolidation was not staged")?;
        let empty_reason = episodes
            .is_empty()
            .then(|| reason.unwrap_or_else(|| "no episode proposals".to_owned()));
        let mut db = connect(&self.path)?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let existing: Option<String> = tx
            .query_row(
                "SELECT episode_ids_json FROM episode_sleep_receipts WHERE sleep_key=?1",
                [&self.key],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(existing) = existing {
            let ids = serde_json::from_str(&existing)?;
            self.committed = Some(ids);
            return Ok(self.committed.clone().unwrap());
        }
        let mut ids = BTreeSet::new();
        let now = Local::now().to_rfc3339();
        for episode in &episodes {
            let mut episode = episode.clone();
            episode.source_event_ids.sort_unstable();
            episode.supersedes.sort();
            let sources: BTreeMap<_, _> = episode
                .source_event_ids
                .iter()
                .map(|id| (*id, self.sources[id].clone()))
                .collect();
            let record = serde_json::to_string(&episode)?;
            let provenance = serde_json::to_string(&sources)?;
            let id = format!(
                "ep_{}",
                digest(&serde_json::to_vec(&(1, &record, &provenance))?)
            );
            tx.execute(
                "INSERT OR IGNORE INTO consolidated_episodes VALUES (?1,1,?2,?3,?4)",
                params![id, now, record, provenance],
            )?;
            for old in &episode.supersedes {
                if old == &id {
                    return Err("episode cannot supersede itself".into());
                }
                // Existing targets only: corrections form an append-only chronological graph.
                tx.execute(
                    "INSERT OR IGNORE INTO episode_supersessions VALUES (?1,?2)",
                    params![old, id],
                )?;
            }
            ids.insert(id);
        }
        let ids: Vec<_> = ids.into_iter().collect();
        tx.execute(
            "INSERT INTO episode_sleep_receipts VALUES (?1,?2,?3,?4)",
            params![self.key, now, serde_json::to_string(&ids)?, empty_reason],
        )?;
        tx.commit()?;
        self.committed = Some(ids.clone());
        crate::terminal::say_note(&format!("[sleep] committed {} durable episodes", ids.len()));
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "s0ma-episodes-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn session(&self, key: &str) -> Session {
            Session::open(
                self.0.join("archive.sqlite3"),
                key,
                BTreeMap::from([
                    (4, "source hash".into()),
                    (5, "other source hash".into()),
                    (6, "third".into()),
                ]),
            )
            .unwrap()
        }
        fn count(&self, table: &str) -> i64 {
            connect(&self.0.join("archive.sqlite3"))
                .unwrap()
                .query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
                .unwrap()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn episode() -> Episode {
        Episode {
            title: "Empty capture".into(),
            situation: "The capture was empty".into(),
            cues: vec!["No recorded requests".into()],
            uncertainty: "Recorder status unknown".into(),
            outcome: Outcome::Unresolved,
            resolution: "Recorder has not been checked".into(),
            lesson: None,
            applicability: "Capture-based negative claims".into(),
            limitations: "No positive control yet".into(),
            source_event_ids: vec![4],
            supersedes: vec![],
        }
    }

    fn titled(title: &str, cue: &str, sources: &[u64]) -> Episode {
        Episode {
            title: title.into(),
            cues: vec![cue.into()],
            source_event_ids: sources.to_vec(),
            ..episode()
        }
    }

    #[test]
    fn cluster_proposals_groups_shared_events_and_keeps_unrelated_singletons() {
        let f = Fixture::new();
        let mut s = f.session("clusters");
        s.register_proposal(0, titled("First incident", "lock held twice", &[4, 5]))
            .unwrap();
        s.register_proposal(0, titled("Unrelated cache", "stale page returned", &[6]))
            .unwrap();
        s.register_proposal(1, titled("Retold incident", "different cue text", &[5]))
            .unwrap();

        let clusters = s.cluster_proposals();
        assert_eq!(clusters.len(), 2);
        let merged = clusters
            .iter()
            .find(|c| c.len() == 2)
            .expect("merged cluster");
        let handles: Vec<&str> = merged.iter().map(|(h, _)| h.as_str()).collect();
        assert_eq!(handles, vec!["b1.1", "b2.1"]);
        let single = clusters.iter().find(|c| c.len() == 1).expect("singleton");
        assert_eq!(single[0].0, "b1.2");
    }

    #[test]
    fn cluster_proposals_groups_lexically_matching_adjacent_batches() {
        let f = Fixture::new();
        let mut s = f.session("lexical");
        s.register_proposal(
            0,
            titled(
                "Mutex deadlock in cache",
                "worker blocked on mutex lock",
                &[4],
            ),
        )
        .unwrap();
        s.register_proposal(
            1,
            titled(
                "Mutex deadlock in cache",
                "worker blocked on mutex lock",
                &[5],
            ),
        )
        .unwrap();
        s.register_proposal(
            1,
            titled("Font rendering glitch", "glyph clipped at margin", &[6]),
        )
        .unwrap();

        let clusters = s.cluster_proposals();
        assert_eq!(clusters.len(), 2);
        assert!(clusters.iter().any(|c| c.len() == 2));
        assert!(
            clusters
                .iter()
                .any(|c| c.len() == 1 && c[0].1.title.contains("Font"))
        );
    }

    #[test]
    fn source_window_receipt_survives_replanning_but_not_source_edits() {
        let f = Fixture::new();
        let memory = Hippocampus::new(f.0.join("hippocampus.jsonl")).unwrap();
        let mut input = SleepInput {
            previous_checkpoint: None,
            source_events: vec![RecalledEvent {
                id: 4,
                timestamp: "2026-09-15T00:00:00Z".into(),
                speaker: Speaker::S0ma,
                content: "Empty capture".into(),
            }],
        };
        let mut first = Session::new(&memory, &input).unwrap();
        first.stage_final(vec![episode()], None).unwrap();
        first.commit().unwrap();
        assert!(Session::new(&memory, &input).unwrap().committed());
        input.source_events[0].content = "Recorder was active".into();
        assert!(!Session::new(&memory, &input).unwrap().committed());
    }

    #[test]
    fn committed_retry_is_idempotent_and_preserves_unresolved_evidence() {
        let f = Fixture::new();
        let mut s = f.session("window");
        s.stage_final(vec![episode()], None).unwrap();
        let ids = s.commit().unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(s.commit().unwrap(), ids);

        let mut resumed = f.session("window");
        assert!(resumed.committed());
        resumed.stage_final(vec![episode()], None).unwrap();
        assert_eq!(resumed.commit().unwrap(), ids);
        assert_eq!(f.count("consolidated_episodes"), 1);

        let db = connect(&f.0.join("archive.sqlite3")).unwrap();
        let (record, provenance): (String, String) = db
            .query_row(
                "SELECT record_json,source_digests_json FROM consolidated_episodes",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert!(record.contains("unresolved"));
        assert!(record.contains("\"lesson\":null"));
        assert!(provenance.contains("source hash"));
    }
}
