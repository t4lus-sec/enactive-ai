//! Per-domain rebuildable SQLite index (`index.sqlite3`) for MoR:
//! documents, chunks, FTS5 lexical search, i16 quantized cosine vectors,
//! cooperative embedding queue, and hybrid RRF retrieval.

use super::chunker::ChunkDraft;
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

const SCHEMA_VERSION: &str = "s0ma-mor-index-v1";
/// RRF smoothing constant (same family as `archive.rs` and `facts.rs`).
const RRF_K: f32 = 60.0;
/// Per-arm candidate pool before fusion.
const ARM_POOL: usize = 24;

#[derive(Debug, Clone, Default, Serialize)]
pub struct DomainIndexStats {
    pub documents: usize,
    pub chunks_total: usize,
    pub chunks_embedded: usize,
    pub pending_embeds: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct MorHit {
    pub domain: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    pub chunk_id: i64,
    pub doc_id: i64,
    pub path: String,
    pub title: String,
    pub heading: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    pub start_line: usize,
    pub end_line: usize,
    pub preview: String,
    pub match_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cosine: Option<f32>,
    pub rank_score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChunkWindow {
    pub domain: String,
    pub doc_id: i64,
    pub path: String,
    pub title: String,
    pub origin: String,
    pub start_line: usize,
    pub end_line: usize,
    pub chunks: Vec<WindowChunk>,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct WindowChunk {
    pub chunk_id: i64,
    pub ordinal: usize,
    pub heading: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
}

pub fn open_index(path: &Path, private: bool) -> Result<Connection, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let db = Connection::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    db.busy_timeout(Duration::from_secs(2)).map_err(|e| e.to_string())?;
    db.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         CREATE TABLE IF NOT EXISTS meta (
             key TEXT PRIMARY KEY,
             value TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS documents (
             doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
             source_root TEXT NOT NULL,
             rel_path TEXT NOT NULL,
             title TEXT NOT NULL,
             format TEXT NOT NULL,
             content_sha256 TEXT NOT NULL,
             bytes INTEGER NOT NULL,
             mtime_ns INTEGER NOT NULL,
             origin TEXT NOT NULL,
             ingested_at TEXT NOT NULL,
             UNIQUE(source_root, rel_path)
         );
         CREATE TABLE IF NOT EXISTS chunks (
             chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
             doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
             ordinal INTEGER NOT NULL,
             heading_path TEXT NOT NULL,
             symbol TEXT NOT NULL,
             start_line INTEGER NOT NULL,
             end_line INTEGER NOT NULL,
             start_byte INTEGER NOT NULL,
             end_byte INTEGER NOT NULL,
             text TEXT NOT NULL,
             text_sha256 TEXT NOT NULL,
             embed_text TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_chunks_doc_ord ON chunks(doc_id, ordinal);
         CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
             title,
             heading_path,
             symbol,
             text,
             tokenize='porter unicode61'
         );
         CREATE TABLE IF NOT EXISTS chunk_vectors (
             chunk_id INTEGER PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
             fingerprint TEXT NOT NULL,
             dimensions INTEGER NOT NULL,
             vector_i16 BLOB NOT NULL
         );
         CREATE TABLE IF NOT EXISTS embed_queue (
             chunk_id INTEGER PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
             priority INTEGER NOT NULL DEFAULT 0,
             queued_at TEXT NOT NULL
         );",
    )
    .map_err(|e| format!("cannot initialize MoR schema in {}: {e}", path.display()))?;
    db.execute(
        "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?1)",
        [SCHEMA_VERSION],
    )
    .map_err(|e| e.to_string())?;
    if private {
        crate::jobs::restrict_sidecar_permissions(path);
    }
    Ok(db)
}

pub fn open_readonly_if_exists(path: &Path) -> Result<Option<Connection>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let db = Connection::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    db.busy_timeout(Duration::from_secs(2)).map_err(|e| e.to_string())?;
    Ok(Some(db))
}

/// Ensure stored vectors match `fingerprint`. When the embedding model or
/// prefixes changed, drops stale vectors and re-queues all chunks while
/// keeping FTS5 intact. Returns the number of dropped vectors if reset.
pub fn reconcile_fingerprint(db: &Connection, fingerprint: &str, now: &str) -> Result<usize, String> {
    let stored: Option<String> = db
        .query_row("SELECT value FROM meta WHERE key = 'embed_fingerprint'", [], |r| r.get(0))
        .optional()
        .map_err(|e| e.to_string())?;
    if stored.as_deref() == Some(fingerprint) {
        return Ok(0);
    }
    let dropped: i64 = db
        .query_row("SELECT COUNT(*) FROM chunk_vectors", [], |r| r.get(0))
        .unwrap_or(0);
    let tx = db.unchecked_transaction().map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM chunk_vectors", []).map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM embed_queue", []).map_err(|e| e.to_string())?;
    tx.execute(
        "INSERT OR IGNORE INTO embed_queue (chunk_id, priority, queued_at) SELECT chunk_id, 0, ?1 FROM chunks",
        [now],
    )
    .map_err(|e| e.to_string())?;
    tx.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('embed_fingerprint', ?1)",
        [fingerprint],
    )
    .map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())?;
    Ok(dropped.max(0) as usize)
}

#[allow(clippy::too_many_arguments)]
pub fn upsert_document(
    db: &mut Connection,
    source_root: &str,
    rel_path: &str,
    title: &str,
    format: &str,
    content_sha256: &str,
    bytes: u64,
    mtime_ns: i128,
    origin: &str,
    ingested_at: &str,
    chunks: &[ChunkDraft],
    enqueue_embed: bool,
) -> Result<usize, String> {
    let tx = db.transaction().map_err(|e| e.to_string())?;
    // Remove any previous version of this document and its FTS5 rows.
    if let Some(old_doc_id) = tx
        .query_row(
            "SELECT doc_id FROM documents WHERE source_root = ?1 AND rel_path = ?2",
            params![source_root, rel_path],
            |r| r.get::<_, i64>(0),
        )
        .optional()
        .map_err(|e| e.to_string())?
    {
        tx.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT chunk_id FROM chunks WHERE doc_id = ?1)",
            [old_doc_id],
        )
        .map_err(|e| e.to_string())?;
        tx.execute("DELETE FROM documents WHERE doc_id = ?1", [old_doc_id])
            .map_err(|e| e.to_string())?;
    }

    tx.execute(
        "INSERT INTO documents (source_root, rel_path, title, format, content_sha256, bytes, mtime_ns, origin, ingested_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            source_root,
            rel_path,
            title,
            format,
            content_sha256,
            bytes as i64,
            mtime_ns as i64,
            origin,
            ingested_at,
        ],
    )
    .map_err(|e| e.to_string())?;
    let doc_id = tx.last_insert_rowid();

    for chunk in chunks {
        tx.execute(
            "INSERT INTO chunks (doc_id, ordinal, heading_path, symbol, start_line, end_line, start_byte, end_byte, text, text_sha256, embed_text)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                doc_id,
                chunk.ordinal as i64,
                &chunk.heading_path,
                &chunk.symbol,
                chunk.start_line as i64,
                chunk.end_line as i64,
                chunk.start_byte as i64,
                chunk.end_byte as i64,
                &chunk.text,
                &chunk.text_sha256,
                &chunk.embed_text,
            ],
        )
        .map_err(|e| e.to_string())?;
        let chunk_id = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO chunks_fts (rowid, title, heading_path, symbol, text) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![chunk_id, title, &chunk.heading_path, &chunk.symbol, &chunk.text],
        )
        .map_err(|e| e.to_string())?;
        if enqueue_embed {
            tx.execute(
                "INSERT OR REPLACE INTO embed_queue (chunk_id, priority, queued_at) VALUES (?1, 0, ?2)",
                params![chunk_id, ingested_at],
            )
            .map_err(|e| e.to_string())?;
        }
    }

    tx.commit().map_err(|e| e.to_string())?;
    Ok(chunks.len())
}

pub fn remove_document(db: &mut Connection, source_root: &str, rel_path: &str) -> Result<bool, String> {
    let tx = db.transaction().map_err(|e| e.to_string())?;
    let Some(doc_id) = tx
        .query_row(
            "SELECT doc_id FROM documents WHERE source_root = ?1 AND rel_path = ?2",
            params![source_root, rel_path],
            |r| r.get::<_, i64>(0),
        )
        .optional()
        .map_err(|e| e.to_string())?
    else {
        return Ok(false);
    };
    tx.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT chunk_id FROM chunks WHERE doc_id = ?1)",
        [doc_id],
    )
    .map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM documents WHERE doc_id = ?1", [doc_id])
        .map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())?;
    Ok(true)
}

pub fn stats(db: &Connection) -> DomainIndexStats {
    let documents: i64 = db.query_row("SELECT COUNT(*) FROM documents", [], |r| r.get(0)).unwrap_or(0);
    let chunks_total: i64 = db.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0)).unwrap_or(0);
    let chunks_embedded: i64 = db.query_row("SELECT COUNT(*) FROM chunk_vectors", [], |r| r.get(0)).unwrap_or(0);
    let pending_embeds: i64 = db.query_row("SELECT COUNT(*) FROM embed_queue", [], |r| r.get(0)).unwrap_or(0);
    DomainIndexStats {
        documents: documents.max(0) as usize,
        chunks_total: chunks_total.max(0) as usize,
        chunks_embedded: chunks_embedded.max(0) as usize,
        pending_embeds: pending_embeds.max(0) as usize,
    }
}

pub fn next_embed_batch(db: &Connection, limit: usize) -> Result<Vec<(i64, String)>, String> {
    let mut stmt = db
        .prepare(
            "SELECT q.chunk_id, c.embed_text
             FROM embed_queue q
             JOIN chunks c ON c.chunk_id = q.chunk_id
             ORDER BY q.priority DESC, q.chunk_id ASC
             LIMIT ?1",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([limit as i64], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

pub fn store_vector(db: &Connection, chunk_id: i64, fingerprint: &str, vec: &[f32]) -> Result<(), String> {
    let blob = quantize_i16(vec);
    db.execute(
        "INSERT OR REPLACE INTO chunk_vectors (chunk_id, fingerprint, dimensions, vector_i16) VALUES (?1, ?2, ?3, ?4)",
        params![chunk_id, fingerprint, vec.len() as i64, blob],
    )
    .map_err(|e| e.to_string())?;
    db.execute("DELETE FROM embed_queue WHERE chunk_id = ?1", [chunk_id])
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Hybrid / literal / semantic search within one domain index.
#[allow(clippy::too_many_arguments)]
pub fn search_domain(
    db: &Connection,
    domain: &str,
    kind: &str,
    project: Option<&str>,
    query: &str,
    query_vec: Option<(&str, &[f32])>,
    mode: &str,
    limit: usize,
) -> Result<(Vec<MorHit>, String), String> {
    let want_literal = matches!(mode, "hybrid" | "literal");
    let want_semantic = matches!(mode, "hybrid" | "semantic") && query_vec.is_some();

    let mut lexical_ranks: HashMap<i64, usize> = HashMap::new();
    if want_literal {
        for require_all in [true, false] {
            if let Some(expr) = crate::archive::match_expression(query, require_all)
                && let Ok(ids) = fts_query(db, &expr, ARM_POOL)
            {
                for (rank, id) in ids.into_iter().enumerate() {
                    lexical_ranks.entry(id).or_insert(rank + 1);
                }
                if lexical_ranks.len() >= limit {
                    break;
                }
            }
        }
    }

    let mut semantic_scores: HashMap<i64, (usize, f32)> = HashMap::new();
    if want_semantic && let Some((fp, qvec)) = query_vec {
        let mut scored: Vec<(i64, f32)> = Vec::new();
        let mut stmt = db
            .prepare("SELECT chunk_id, dimensions, vector_i16 FROM chunk_vectors WHERE fingerprint = ?1")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([fp], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)? as usize,
                    r.get::<_, Vec<u8>>(2)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        for row in rows.flatten() {
            let (chunk_id, dims, blob) = row;
            if dims == qvec.len() {
                let cos = cosine_i16(qvec, &blob);
                if cos > 0.15 {
                    scored.push((chunk_id, cos));
                }
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (rank, (id, cos)) in scored.into_iter().take(ARM_POOL).enumerate() {
            semantic_scores.insert(id, (rank + 1, cos));
        }
    }

    let used_mode = match (want_literal, want_semantic && !semantic_scores.is_empty()) {
        (true, true) => "hybrid",
        (false, true) => "semantic",
        _ => "literal",
    }
    .to_string();

    let mut all_ids: Vec<i64> = lexical_ranks
        .keys()
        .chain(semantic_scores.keys())
        .copied()
        .collect();
    all_ids.sort_unstable();
    all_ids.dedup();

    let mut hits = Vec::new();
    for chunk_id in all_ids {
        let lex = lexical_ranks.get(&chunk_id).copied();
        let sem = semantic_scores.get(&chunk_id).copied();
        let mut score = 0.0f32;
        if let Some(r) = lex {
            score += 1.0 / (RRF_K + r as f32);
        }
        if let Some((r, cos)) = sem {
            score += 1.0 / (RRF_K + r as f32) + cos * 0.015;
        }
        let match_type = match (lex.is_some(), sem.is_some()) {
            (true, true) => "hybrid",
            (true, false) => "lexical",
            (false, true) => "semantic",
            (false, false) => continue,
        };
        if let Some(hit) = load_hit(
            db,
            domain,
            kind,
            project,
            chunk_id,
            match_type,
            sem.map(|(_, c)| c),
            score,
        )? {
            hits.push(hit);
        }
    }

    hits.sort_by(|a, b| b.rank_score.total_cmp(&a.rank_score));
    hits.truncate(limit);
    Ok((hits, used_mode))
}

fn fts_query(db: &Connection, expr: &str, limit: usize) -> Result<Vec<i64>, String> {
    let mut stmt = db
        .prepare("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?1 ORDER BY bm25(chunks_fts) LIMIT ?2")
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![expr, limit as i64], |r| r.get::<_, i64>(0))
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn load_hit(
    db: &Connection,
    domain: &str,
    kind: &str,
    project: Option<&str>,
    chunk_id: i64,
    match_type: &str,
    cosine: Option<f32>,
    rank_score: f32,
) -> Result<Option<MorHit>, String> {
    let row = db
        .query_row(
            "SELECT c.doc_id, d.source_root, d.rel_path, d.title, c.heading_path, c.symbol, c.start_line, c.end_line, c.text
             FROM chunks c
             JOIN documents d ON d.doc_id = c.doc_id
             WHERE c.chunk_id = ?1",
            [chunk_id],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, i64>(6)? as usize,
                    r.get::<_, i64>(7)? as usize,
                    r.get::<_, String>(8)?,
                ))
            },
        )
        .optional()
        .map_err(|e| e.to_string())?;

    let Some((doc_id, source_root, rel_path, title, heading, symbol, start_line, end_line, text)) = row else {
        return Ok(None);
    };
    let path = if source_root == "project" {
        format!("projects/{rel_path}")
    } else {
        rel_path
    };
    let preview = compact_preview(&text, 280);
    Ok(Some(MorHit {
        domain: domain.to_string(),
        kind: kind.to_string(),
        project: project.map(str::to_string),
        chunk_id,
        doc_id,
        path,
        title,
        heading,
        symbol: (!symbol.is_empty()).then_some(symbol),
        start_line,
        end_line,
        preview,
        match_type: match_type.to_string(),
        cosine,
        rank_score,
    }))
}

/// Read a chunk plus `before` and `after` adjacent chunks from the same document,
/// capped at `max_bytes`.
pub fn get_chunk_window(
    db: &Connection,
    domain: &str,
    chunk_id: i64,
    before: usize,
    after: usize,
    max_bytes: usize,
) -> Result<Option<ChunkWindow>, String> {
    let anchor = db
        .query_row(
            "SELECT c.doc_id, c.ordinal, d.source_root, d.rel_path, d.title, d.origin
             FROM chunks c
             JOIN documents d ON d.doc_id = c.doc_id
             WHERE c.chunk_id = ?1",
            [chunk_id],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)? as usize,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                ))
            },
        )
        .optional()
        .map_err(|e| e.to_string())?;
    let Some((doc_id, ordinal, source_root, rel_path, title, origin)) = anchor else {
        return Ok(None);
    };

    let lo = ordinal.saturating_sub(before.min(6)) as i64;
    let hi = ordinal.saturating_add(after.min(6)) as i64;
    let mut stmt = db
        .prepare(
            "SELECT chunk_id, ordinal, heading_path, symbol, start_line, end_line, text
             FROM chunks
             WHERE doc_id = ?1 AND ordinal BETWEEN ?2 AND ?3
             ORDER BY ordinal ASC",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![doc_id, lo, hi], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)? as usize,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)? as usize,
                r.get::<_, i64>(5)? as usize,
                r.get::<_, String>(6)?,
            ))
        })
        .map_err(|e| e.to_string())?;

    let mut chunks = Vec::new();
    let mut used_bytes = 0usize;
    let mut truncated = false;
    for row in rows {
        let (cid, ord, heading, symbol, sl, el, mut text) = row.map_err(|e| e.to_string())?;
        if used_bytes + text.len() > max_bytes && !chunks.is_empty() {
            truncated = true;
            break;
        }
        if text.len() > max_bytes {
            text = super::chunker::truncate_utf8(&text, max_bytes);
            truncated = true;
        }
        used_bytes += text.len();
        chunks.push(WindowChunk {
            chunk_id: cid,
            ordinal: ord,
            heading,
            symbol: (!symbol.is_empty()).then_some(symbol),
            start_line: sl,
            end_line: el,
            text,
        });
    }

    let start_line = chunks.first().map_or(1, |c| c.start_line);
    let end_line = chunks.last().map_or(1, |c| c.end_line);
    let path = if source_root == "project" {
        format!("projects/{rel_path}")
    } else {
        rel_path
    };

    Ok(Some(ChunkWindow {
        domain: domain.to_string(),
        doc_id,
        path,
        title,
        origin,
        start_line,
        end_line,
        chunks,
        truncated,
    }))
}

fn compact_preview(text: &str, max_chars: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for (i, ch) in flat.chars().enumerate() {
        if i >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

pub fn quantize_i16(vec: &[f32]) -> Vec<u8> {
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    let mut out = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        let q = ((v / norm).clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

pub fn cosine_i16(query_unit: &[f32], blob: &[u8]) -> f32 {
    if blob.len() != query_unit.len() * 2 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    for (q, pair) in query_unit.iter().zip(blob.as_chunks::<2>().0) {
        let v = i16::from_le_bytes(*pair) as f32 / 32767.0;
        dot += *q * v;
    }
    dot
}
