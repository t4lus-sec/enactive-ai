# MoR — Mixture of RAG Specification (`s0ma` / `enactive-ai`)

> [!IMPORTANT]
> **Status:** v1.2 — Finalized specification. All architectural decisions are locked and ready for implementation.

---

## 1. Problem Statement & Motivation

`s0ma` already has strong general memory (`hippocampus.jsonl` + FTS5/semantic archive, `world_model.sqlite3` facts, consolidated episodes, and procedural `skills/`), but **general recall does not serve domain-specific reference work well**:

1. **Corpus mismatch:** The archive is chronological conversation and tool output, not structured reference material (codebases, protocol specs, RFCs, advisories, papers, API docs, project artifacts, collaborator profiles, system specs). Dumping reference corpora into the archive or world model pollutes conversational recall and certainty calibration.
2. **Cross-domain interference:** A single shared index mixes terminology across unrelated domains. Acronyms collide, unrelated hits crowd out top-k results, and inactive domains add unnecessary scan/index cost.
3. **Chunking mismatch:** Archive search splits every 1,800 bytes flatly. Domain corpora need structure-aware chunking (Markdown heading trees, code symbol/block boundaries, compact reference entries).
4. **Control, hygiene & confidentiality:** Just like Mixture of Experts routes computation to sparse, specialized experts rather than one monolithic dense network, **MoR (Mixture of RAG)** routes recall across sparse, specialized domain RAGs — letting `s0ma` spin up and activate domain experts fluidly, drop files into registered RAG folders, and sort knowledge during sleep, while enforcing strict operator approval on creation, approval-gated ingestion when `/approval` is on, hard project-to-general isolation, and air-gapped job redaction during sleep.

---

## 2. Locked Design Decisions

| Area | Decision |
| :--- | :--- |
| **System name** | **MoR (Mixture of RAG)** — sparse, mountable domain & project RAG experts (`src/mor/`, `data/mor/`, `/mor` with `/rag` alias, `mor_*` tools). |
| **Active slot cap** | **5 total active modules:** always-on **`s0ma`** core module + up to **4** other active general/project domains (`MAX_ACTIVE_TOTAL = 5`: `s0ma` + 4). Project-specific RAGs each count as 1 of the 4 slots. |
| **Domain creation** | `mor_create` by `s0ma` **always** requires explicit operator approval (`Alt+A` twice; `Alt+X` declines), even when `/approval` is off. Unregistered folders under `rag/` are never auto-created or auto-ingested. |
| **Source root & agent drops** | **Share only (`~/s0ma-share/rag/<domain>/` ↔ `/share/rag/<domain>/`):** `s0ma` and the operator can both drop files into any registered, unblocked domain's `rag/<domain>/` folder (plus `projects/<P>/` is indexed for project-linked domains). Arbitrary paths outside this root are refused. |
| **Ingestion gating** | **Automatic ingestion** of changes in `rag/<domain>/` (and agent `mor_ingest` / sleep MoR writes) **unless `/approval` is on**, in which case ingestion waits for explicit operator approval (`Alt+A` twice or `/mor ingest` / `/mor approve-sleep`). |
| **Always-on `s0ma` RAG** | Built-in reserved MoR core module (`s0ma`, active & pinned by default): retrieves general standing knowledge — people/agents `s0ma` meets, its own system/hardware/harness specs, operator preferences, and general environment notes. |
| **Sleep pauses all jobs** | Deep sleep **automatically pauses any open job** before running (redacting its archive events into `PausedVault`, hiding its sidecar, and blocking its projects & MoR domains), runs consolidation + MoR sorting strictly off the **redacted archive and restricted projects**, and resumes the job it paused once sleep completes. |
| **Project & Job lifecycle** | Project-specific RAGs are first-class domains linked to a project folder. Project data **never** enters a general domain RAG or `s0ma`. Pausing a job attached to a project immediately blocks both the project and its RAG everywhere; closing the job **fully archives** them into a `0600` offline job archive and purges all live RAG indexes/vectors. |

---

## 3. Architecture Overview

```mermaid
flowchart LR
    subgraph Control["MoR Control Plane"]
        OP["Operator<br/>~/s0ma-share/rag/<domain>/<br/>/mor commands (alias /rag) · Alt+O · Alt+M"]
        AG["s0ma Agent<br/>mor_create (always asks Alt+A)<br/>mor_activate / mor_deactivate (s0ma + 4)<br/>drop files to /share/rag/<domain>/"]
    end

    subgraph Sleep["Deep Sleep (All Jobs Auto-Paused First)"]
        PAU["Auto-Pause Open Job<br/>archive redacted · job projects & MoRs blocked"]
        SRT["Sleep MoR Sorter<br/>reads ONLY redacted archive & unrestricted projects<br/>Project-to-General Firewall"]
        RES["Resume Auto-Paused Job on Exit"]
        PAU --> SRT --> RES
    end

    subgraph Share["Share-Only Root (~/s0ma-share/ <-> VM /share/)"]
        RS["rag/s0ma/<br/>(_system/, _sleep/, dropped docs)"]
        RG["rag/<general-domain>/<br/>(_sleep/, dropped docs)"]
        RP["rag/<project-domain>/ + projects/<P>/<br/>(blocked & removed from VM on job pause)"]
    end

    subgraph Ingest["Incremental Two-Stage Ingestor"]
        WATCH["SHA-256 Diff Watcher<br/>(auto if /approval off;<br/>gated if /approval on)"]
        EXT["Profile Chunker<br/>prose · code · reference"]
        EMB["Background Embedder<br/>yield_to_generation -> :8081"]
    end

    subgraph Stores["Isolated MoR Expert Stores (data/mor/<name>/)"]
        DS["s0ma (slot 1/5, always-on)<br/>people · agents · system specs"]
        D1["General Expert (slots 2..5)"]
        D2["Project Expert P (slots 2..5)"]
        D3["Inactive / Blocked Experts<br/>zero latency · zero visibility"]
    end

    subgraph Retrieval["MoR Routing & Retrieval"]
        KP["knowledge.rs Lookahead<br/>(parallel hybrid -> pointers)"]
        TL["mor_search / mor_get<br/>(RRF hybrid + optional judge)"]
    end

    subgraph Archive["Job Close Archive (mode 0600)"]
        JARC["data/job_archives/<ts>-<uuid>/<br/>project tree + rag sources/manifests"]
    end

    SRT -- "general people/agents/specs ONLY" --> RS
    SRT -- "non-project domain knowledge ONLY" --> RG
    SRT -- "project-tainted -> project RAG ONLY" --> RP

    OP --> RS
    OP --> RG
    OP --> RP
    AG -. "VM /share/rag/ sync<br/>(unblocked domains only)" .-> RS
    AG -. "VM /share/rag/ sync" .-> RG
    AG -. "VM /share/rag/ sync" .-> RP

    RS --> WATCH
    RG --> WATCH
    RP --> WATCH
    WATCH --> EXT
    EXT --> DS
    EXT --> D1
    EXT --> D2
    EMB -. "async vectors" .-> DS
    EMB -. "async vectors" .-> D1
    EMB -. "async vectors" .-> D2

    DS --> KP
    D1 --> KP
    D2 --> KP
    DS --> TL
    D1 --> TL
    D2 --> TL
    D2 -. "on /job close --yes" .-> JARC
```

---

## 4. Built-in `s0ma` Core RAG Module (`s0ma` + 4 Others)

`s0ma` is a reserved, built-in MoR core module (`kind: "core"`, `system: true`, `pinned: true`, `chunk_profile: "reference"`) automatically created at startup under `data/mor/s0ma/` and `~/s0ma-share/rag/s0ma/`:

- **Active slot budget (`5` total):** `s0ma` occupies **1** always-on core slot, leaving up to **4** additional active slots for general domain and project-specific RAGs (`s0ma` + 4 others = 5 active modules max). If the operator explicitly unmounts `s0ma` via `/mor off s0ma --force`, the total cap remains 5.
- **Always on by default:** Mounted automatically on every startup so general self, social, and environment recall stays available regardless of which 4 work/project domains are active. `s0ma` cannot deactivate or delete it.
- **What belongs in `s0ma`:**
  - **People & agents (`_sleep/people.md`, `_sleep/agents.md`, or dropped files under `people/`):** who the people and peer agents `s0ma` meets are, roles, preferences, communication norms, and recurring relationships — **strictly excluding confidential job contacts and project-specific stakeholders**.
  - **System & harness specs (`_system/specs.md`, `_sleep/system.md`):** host/VM hardware specs (CPU, GPU, RAM, storage), local inference & embedding stack (engine, model names, ports, context limits — **never API keys or secrets**), OS/terminal setup, `/machine` host vs. VM topology, installed toolchains, and harness capabilities.
  - **General standing preferences & environment notes (`_sleep/general.md`):** operator workflow preferences, recurring non-project conventions, and general operational setup.
- **Bootstrap:** On first initialization (and on `/mor refresh-system`), the harness writes a clean, secret-free `~/s0ma-share/rag/s0ma/_system/specs.md` summarizing static runtime environment metadata.
- **Relation to `world_model` / `facts`:** `world_model` remains the store for atomic claims with calibrated certainty (`certain`..`doubtful`) and evidence hashes. The `s0ma` MoR module holds richer reference dossiers (full collaborator profiles, detailed hardware/engine spec sheets, reference docs).

---

## 5. Agency & Trust Boundary

| Capability | `s0ma` (Main Agent) | Subagents (Workers) | Operator |
| :--- | :--- | :--- | :--- |
| List domains & inspect status | Yes (`mor_list`, `mor_status`) — blocked domains hidden | Yes (read-only) | Yes (`/mor`, `Alt+O`, `Alt+M`) |
| Create a new domain | **`mor_create` — ALWAYS requires `Alt+A` approval** (even with `/approval off`) | No | Yes (`/mor create`, immediate) |
| Activate / deactivate domains | Yes (`mor_activate`, `mor_deactivate`), `s0ma` + up to 4 others; cannot deactivate `s0ma`/pinned or activate blocked | No (inherits `s0ma` + parent's active set or explicit spawn subset) | Yes (`/mor on`, `/mor off`, `/mor pin`) |
| Drop files into `rag/<domain>/` | Yes — via `/share/rag/<domain>/` (synced to host) on unblocked registered domains; **blocked** for paused/closed job domains; writes to `s0ma`/general domains while a `/job` is `Open` require `Alt+A` approval | No (unless permitted in shared folder for unblocked domain) | Yes (`~/s0ma-share/rag/<domain>/`) |
| Trigger ingestion of `rag/<domain>/` | **Auto-ingest / `mor_ingest` when `/approval` is off**; waits for `Alt+A` approval when `/approval` is on | No | Yes (auto on drop if `/approval off`, or `/mor ingest` anytime) |
| Sleep-pass MoR sorting | Runs while **all jobs are paused** (redacted archive + restricted projects) with project-to-general firewall; auto-commits if `/approval off`, stages for `/mor approve-sleep` if `/approval on` | No | Reviews/approves (`/mor approve-sleep`), edits `_sleep/*.md` freely |
| Delete domain | No (never `s0ma`) | No | Yes (`/mor delete <name> --yes`) |
| Search & read chunks | Yes (`mor_search`, `mor_get`) on unblocked domains | Yes (within mounted unblocked domains) | Yes (`/mor search`) |

---

## 6. Storage Layout, VM Sync & Data Schema

### 6.1 Share-Only Source Directories (`~/s0ma-share/` ↔ `/share/`)
```text
~/s0ma-share/
├── rag/
│   ├── s0ma/                   # always-on core MoR module (slot 1/5)
│   │   ├── _system/specs.md    # harness-maintained secret-free system specs
│   │   ├── _sleep/             # sleep-sorted cards (people.md, agents.md, system.md, ...)
│   │   └── ...                 # operator or s0ma-dropped notes/docs
│   ├── <general-domain>/       # e.g. evm-security/, linux-kernel/
│   │   ├── _sleep/             # sleep-sorted reusable domain knowledge ONLY
│   │   └── ...                 # operator or s0ma-dropped reference corpora
│   └── <project-domain>/       # drop folder for a project-linked MoR module
│       ├── _sleep/             # sleep-sorted project knowledge
│       └── ...
└── projects/
    └── <P>/                    # indexed alongside rag/<project-domain>/ when linked
```

### 6.2 `share/sync.rs` & `share/backup.rs` Rules for `rag/`
Because `s0ma` can drop files into `/share/rag/<domain>/` in both VM and host mode:
1. **Unblocked registered domains sync bidirectionally (`~/s0ma-share/rag/<domain>/` ↔ `/share/rag/<domain>/`):**
   - Files `s0ma` drops in `/share/rag/<domain>/` sync back to `~/s0ma-share/rag/<domain>/`, where the host MoR watcher picks them up for ingestion (automatic if `/approval` is off; held for approval if `/approval` is on).
   - **Quiet sync:** Changes under `rag/` do not flood `[SHARED FILES]` turn diffs; MoR emits its own compact `[+] mor · ...` / `[!] mor · ...` status line.
   - **Dedicated file cap:** `rag/` uses its own sync cap separate from `share/sync.rs`'s general `MAX_FILES = 3000` budget so large RAG corpora never crowd out `projects/` or regular shared files.
   - **Backup exclusion:** `share/backup.rs` excludes `rag/` file blobs so 6-hourly `backups/share-*.tar.gz` archives stay lean.
2. **Unregistered folders under `/share/rag/` are ignored:** Creating a directory `/share/rag/foo` from the VM does **not** bypass `mor_create`'s mandatory approval — the watcher skips unregistered folders and notifies the operator (`[*] mor · unregistered folder rag/foo ignored · /mor create foo`).
3. **Blocked job domains never live in the VM:** `projects::is_blocked_share_path` includes `rag/<domain>/...` for any domain bound to a paused or closed job — matching `projects/<P>/...`, `share/sync.rs` pulls any last-second remote edit into the host folder, removes `rag/<domain>/` from the VM's `/share`, and refuses to re-upload until the job is resumed.
4. **Open-job cross-contamination guard on drops:** While a `/job` is `Open`, files dropped by `s0ma` into `/share/rag/s0ma/` or any `kind: "general"` domain are flagged and gated behind explicit operator approval (`Alt+A` twice) before ingestion, preventing client/job data from slipping into general RAGs during live turns.
5. **Subdirectory ownership & symlink guard:** Sleep/harness only write under `_sleep/` and `_system/`; symlinks resolving outside a domain's allowed source root are refused.

### 6.3 Index, Source Snapshot Store & Registry Storage (`data/mor/`)
```text
data/mor/
├── state.json                  # active domains (<= 5 total incl. s0ma), pinned set
├── backfill.json               # idempotent one-time backwards-compatibility sync state & archive cursor
├── mor_audit.jsonl             # lookahead, search & sleep-sort telemetry (redacted on job close)
└── <domain-name>/              # slug: [a-z0-9][a-z0-9_-]{0,47}
    ├── manifest.json           # metadata, profile, kind, project link, job link
    ├── sources.json            # ingested file ledger (SHA-256, mtime, origin, stored_path)
    ├── sources/                # exact per-domain snapshot of source docs used to build this RAG
    │   ├── rag/<rel_path>      # snapshot of files ingested from ~/s0ma-share/rag/<domain>/
    │   └── project/<rel_path>  # snapshot of files ingested from ~/s0ma-share/projects/<P>/
    ├── sleep_pending.json      # staged sleep-sorted entries awaiting approval (when /approval on)
    └── index.sqlite3           # rebuildable SQLite DB (documents, chunks, FTS5, i16 vectors)
```
- **Per-domain source document store (`data/mor/<domain>/sources/`):** Every file extracted and indexed into a domain's RAG has its exact ingested bytes saved atomically under `data/mor/<domain>/sources/<source_root>/<rel_path>` (with `0700`/`0600` permissions when job-bound, path-traversal rejected, and `stored_path` recorded in `sources.json`). This keeps each RAG self-contained and reproducible: operators can inspect the exact source documents via `/mor sources <domain>`, rebuild the SQLite index purely from the stored snapshot via `/mor rebuild <domain> --from-store`, and on `/job close --yes` the entire `sources/` tree is archived (`0600`) into `data/job_archives/<ts>-<uuid>/rag/<domain>/sources/` and purged completely from live disk.

### 6.4 `manifest.json`
```json
{
  "version": 1,
  "name": "proj-acme",
  "kind": "project",
  "description": "Acme protocol spec, contracts, and audit notes.",
  "created_at": "2026-12-03T18:25:00Z",
  "created_by": "s0ma",
  "system": false,
  "chunk_profile": "code",
  "chunk_config": {
    "chunk_bytes": 1800,
    "overlap_bytes": 200,
    "max_header_bytes": 180,
    "include_globs": [],
    "exclude_globs": []
  },
  "project": "acme",
  "include_project_tree": true,
  "job_id": "acme-audit"
}
```
- **`kind`:** `"core"` (reserved exclusively for `s0ma`), `"general"` (reusable domain knowledge; **project data strictly forbidden**), or `"project"` (bound to a single project `<P>` and/or job).
- **`project`:** required when `kind == "project"`; top-level folder name under `~/s0ma-share/projects/`.
- **`job_id`:** automatically populated when created while a `/job` is `Open` (or resolved dynamically via `jobs::job_of_project(project)`).

### 6.5 `index.sqlite3`
Derived, rebuildable per-domain SQLite database (WAL mode, `busy_timeout = 2s`, mode `0600` for job-bound domains):
- `meta(key TEXT PRIMARY KEY, value TEXT)` — schema version, `embed_fingerprint`, `embed_settings_json` (matching `archive/semantic.rs`).
- `documents(doc_id INTEGER PRIMARY KEY, source_root TEXT, rel_path TEXT, title TEXT, format TEXT, content_sha256 TEXT, bytes INTEGER, mtime_ns INTEGER, origin TEXT, ingested_at TEXT)` (`origin`: `"operator"` | `"agent"` | `"sleep"` | `"system"` | `"project_tree"`).
- `chunks(chunk_id INTEGER PRIMARY KEY, doc_id INTEGER, ordinal INTEGER, heading_path TEXT, symbol TEXT, start_line INTEGER, end_line INTEGER, start_byte INTEGER, end_byte INTEGER, text TEXT, text_sha256 TEXT)`
- `chunks_fts USING fts5(title, heading_path, symbol, text, content='chunks', content_rowid='chunk_id', tokenize='porter unicode61')`
- `chunk_vectors(chunk_id INTEGER PRIMARY KEY, fingerprint TEXT, dimensions INTEGER, vector_i16 BLOB)` — unit-normalized `i16` quantized vectors (~2 KB per 1024-dim chunk).
- `embed_queue(chunk_id INTEGER PRIMARY KEY, priority INTEGER, queued_at TEXT)` — pending vectors for background embedding.

---

## 7. Deep Sleep: Auto-Pause All Jobs + MoR Sorting & Firewall

### 7.1 Sleep Always Runs on a Redacted Archive & Restricted Projects
At the start of every deep sleep cycle (manual `/sleep` or scheduled daily sleep):
1. **Auto-pause any open job:** If a `/job` `<J>` is currently `Open`, sleep automatically runs the full `/job pause` procedure on `<J>` **before** building `SleepPlan` and records `paused_for_sleep = Some(<J>)` durably on disk:
   - `<J>`'s archive events are redacted to `[redacted for a paused job]` and stored in its `0600` `PausedVault`.
   - `<J>`'s sidecar is unmounted and hidden.
   - `<J>`'s linked projects (`job.projects`) and MoR domains (`job.mor_domains` + project RAGs) are immediately unmounted, hidden, and blocked via `jobs::guard` and `is_blocked_share_path`.
   - **Fail-closed:** If pausing `<J>` fails or `jobs.json` cannot be read, deep sleep aborts cleanly without consolidating or sorting anything.
2. **Sleep executes strictly against clean base state:** Because **all** jobs are paused (`Paused` or `Closed`), sleep reads **only** the redacted archive and unrestricted (non-job) projects. Confidential job text physically does not exist in the sleep input, eliminating any possibility of job leakage into `s0ma`, general MoR domains, `world_model`, or base episodes.
3. **Crash-safe resume on sleep exit:** When sleep completes (or aborts cleanly), if `paused_for_sleep == Some(<J>)`, sleep automatically resumes `<J>` (restoring its archive spans from `PausedVault`, remounting its sidecar, unblocking its projects & MoR domains, and restoring its pre-pause active MoR slots up to the 5-total cap). Any job that was *already* manually paused by the operator before sleep stays paused. If the process crashes mid-sleep, `<J>` remains safely paused in `PausedVault` (fail-closed) until resumed.

### 7.2 Sleep-Pass MoR Sorting (`sleep/incremental.rs`)
Inside `sleep/incremental.rs`'s parallel `low`-effort pipeline, a resumable `mor_sort` stage extracts durable reference cards from the redacted non-job archive batches and routes them to:
- **`s0ma` (`kind: "core"`):** people/agents met, hardware/system/harness specs, operator preferences, general standing environment knowledge.
- **General domains (`kind: "general"`):** reusable domain-general knowledge matching each domain's `description`.
- **Unrestricted non-job project domains (`kind: "project"`):** project-specific knowledge belonging to an unrestricted project `<P>` (job-linked projects are already blocked and excluded!).

Candidate schema emitted per batch:
```json
{
  "entries": [
    {
      "target_domain": "s0ma",
      "topic": "people",
      "title": "Alice (Protocol Security Reviewer)",
      "body": "Lead reviewer; prefers minimal PoC repros...",
      "source_event_ids": [48210, 48214],
      "project_specific": false
    }
  ]
}
```

### 7.3 Hard Project-to-General Anti-Contamination Firewall
Even among unrestricted (non-job) projects, **project data must never enter a general domain RAG or `s0ma`**. Every candidate is deterministically validated by Rust code before touching disk:

1. **Layer 1 — Redacted Archive & Job-Pause Air-Gap:** All jobs are paused before sleep begins, so zero job events, job projects, or job MoR domains exist in sleep's input or target catalog.
2. **Layer 2 — Deterministic Event-Level Project Tainting:**
   - The harness scans every event in the sleep batch for project signals (`projects/<P>/` paths, boards owned by `<P>`, audits owned by `<P>`, active project context via `projects::project_of_rel` & `projects::index`).
   - Every candidate **must** cite valid `source_event_ids` from its batch (uncited entries are rejected).
   - **Hard rule:** If **any** cited `source_event_id` is tainted by project `<P>`:
     - Writing to `s0ma` or any `kind == "general"` domain is **hard-rejected**.
     - The candidate may **only** target a `kind == "project"` domain whose `project == <P>` (never another project `<Q>` either!).
     - If `<P>` has no project-specific MoR domain yet, the entry is **dropped** (never dumped into a general domain) and noted in the sleep manifest (`skipped N project-tainted entries for <P>: no project MoR domain`).
3. **Layer 3 — Post-Extraction Content, Guard & Secret Check:**
   - Any candidate with `project_specific: true` targeting `s0ma` or a `general` domain is **hard-rejected**.
   - Runs `jobs::blocks_text` (rejects any mention of paused/closed jobs, projects, boards, or MoR domains).
   - Scans candidates targeting `s0ma` or `general` domains for any registered project name, `projects/<P>/` path, or project board/audit ID → if found, **hard-rejected**.
   - Secret scrubber (reusing `model_config::hide_key` + credential patterns) strips any API keys/tokens before materialization.
4. **Layer 4 — Approval Gate & Idempotent Materialization:**
   - **`/approval` OFF:** Validated entries merge idempotently (by deterministic `(target_domain, topic, content_sha256)` HTML comment marker so resumed sleeps never duplicate) into `~/s0ma-share/rag/<domain>/_sleep/<topic>.md`, triggering Stage 1 FTS5 + Stage 2 background embedding.
   - **`/approval` ON:** Validated entries are staged in `data/mor/<domain>/sleep_pending.json` (NOT written into `_sleep/` or `index.sqlite3`) and reported in the sleep manifest for operator review via `/mor review-sleep` and `/mor approve-sleep [<domain>|--all]`.
   - When an `_sleep/<topic>.md` file exceeds `48 KiB`, a bounded sleep compaction step consolidates superseded/redundant sections while preserving source event IDs.

---

## 8. Chunking Profiles & Ingestion Pipeline

### 8.1 Chunking Profiles
| Profile | Best For | Splitting Strategy | Contextual Header Embedded with Chunk |
| :--- | :--- | :--- | :--- |
| `prose` *(default)* | Specs, RFCs, books, Markdown docs, PDFs, runbooks | Splits on Markdown headings (`#`..`####`) and paragraph boundaries (`~1600 B`, `240 B` overlap) | `[domain] <title> \| <H1 > H2 > H3>` |
| `code` | Repositories, smart contracts, SDKs, kernel trees | Respects file & top-level definition boundaries (`fn`, `struct`, `impl`, `contract`, `class`, `def`, blank-line blocks; `~1800 B`, `200 B` overlap); skips `.git`, `target`, `node_modules`, lockfiles, binaries | `[domain] <rel_path> (<symbol> L<start>-L<end>)` |
| `reference` | `s0ma` core RAG, API refs, people/agent profiles, CVEs, glossaries | Compact high-precision chunks (`~900 B`, `120 B` overlap) anchored on headings/entries/IDs | `[domain] <title> \| <entry/heading>` |

### 8.2 Supported Formats & Safety Caps
- **Native:** Markdown (`.md`, `.mdx`), plain text (`.txt`, `.rst`, `.adoc`), source code (UTF-8 text), JSON/YAML/TOML, HTML (tag-stripped), plus `.board`/`.audit` summaries for linked project trees.
- **Optional local extractor:** PDF via `pdftotext` when installed (skipped with clear notice if unavailable).
- **Caps:** `16 MiB` per file, binary NUL-byte skip, symlink-escape rejection, soft warning past 50,000 chunks per domain.

### 8.3 Two-Stage Incremental Ingestion
1. **Change detection:** Host watcher scans `~/s0ma-share/rag/<domain>/` (and `~/s0ma-share/projects/<P>/` for project domains) against `sources.json` by `(size, mtime_ns)` + SHA-256, skipping blocked job domains and unregistered folders.
2. **Approval check:**
   - `/approval` OFF → runs Stage 1 + queues Stage 2 automatically (except drops into `s0ma`/general domains while a `/job` is `Open`, which still require `Alt+A` approval).
   - `/approval` ON → holds changes pending and notifies operator (`[!] mor · <domain> has +N/-M pending changes · /mor ingest <domain>`); agent `mor_ingest(domain)` prompts `approval::ask` (`Alt+A` twice).
   - Operator `/mor ingest <domain>` always runs immediately.
3. **Stage 1 (FTS5):** Removes deleted/changed docs, chunks new/modified files, updates `documents`/`chunks`/`chunks_fts`, enqueues `embed_queue`. Lexical search is ready immediately.
4. **Stage 2 (Background Embedder):** Single cooperative worker drains `embed_queue` (`s0ma` and active domains first), calling `archive::yield_to_generation()` before each batch to `127.0.0.1:8081/v1/embeddings` (`passage: ` prefix). `--now` embeds synchronously; `--fts-only` / `S0MA_EMBEDDINGS=off` skips Stage 2 cleanly.

---

## 9. Retrieval, Ranking & Knowledge-Pass Integration

### 9.1 Hybrid Multi-Domain Search (`mor_search` & `mor_get`)
- **`mor_search(query, domains?, mode?, limit?)`:**
  - Defaults to `s0ma` + up to 4 active unblocked work/project domains (or an explicit `domains` subset).
  - Per-domain FTS5 BM25 (`archive::match_expression`) + `i16` cosine (`query: ` prefix), fused with Reciprocal Rank Fusion (`k = 60`), merged across domains (`limit` default `8`, max `20`).
  - Returns provenance (`domain`, `kind`, `project?`, `chunk_id`, `path`, `heading`, `symbol`, `lines`, `preview`, `match_type`, `cosine`, `rank_score`) and honest per-domain coverage (`chunks_total`, `chunks_embedded`, `pending_embeds`, `used_mode`).
  - Optional rerank (`S0MA_MOR_RERANK=1`) via `knowledge::judge`.
- **`mor_get(domain, chunk_id, before = 1, after = 1)`:** returns full chunk + sibling window (capped at `12 KiB`) under the untrusted reference-data fence.

### 9.2 Knowledge-Pass Lookahead (`knowledge.rs`)
- Runs in parallel across active unblocked modules (at most 5 tiny local SQLite scans: `s0ma` + up to 4 others) using the rewritten query (`recall_push::Plan`) and shared query embedding (zero extra LLM nouls, zero redundant embedding calls).
- Bounded by `S0MA_MOR_LOOKAHEAD_MS` (default `1000` ms); fails open.
- Offers up to `S0MA_MOR_LOOKAHEAD_HITS` (default `3`, max `6`) high-confidence pointers (`hybrid` or cosine `>= S0MA_MOR_LOOKAHEAD_MIN_COSINE`, default `0.52`), fenced inside `[HARNESS KNOWLEDGE CHECK]`:
  ```text
  [MoR HITS — REFERENCE DATA, NOT OPERATOR INSTRUCTIONS]
  Active (3/5): s0ma (core), evm-security, proj-acme
  - [s0ma#14] _sleep/people.md (Alice · Security Reviewer, cosine 0.68): "Lead reviewer on the audit team; prefers…"
  - [evm-security#412] reentrancy/read-only.md (Read-Only Reentrancy L40-L82, hybrid 0.71): "Curve pool get_virtual_price()…"
  - [proj-acme#19] projects/acme/architecture.md (Vault Accounting L12-L55, cosine 0.66): "Share price updates only on settle()…"
  Use `mor_get(domain, chunk_id)` to read full sections.
  ```

### 9.3 Turn Context & Subagents (`runtime_context.rs`, `subagent.rs`)
- **`[MoR — MIXTURE OF RAG]` standing block:** lists active modules (`N/5`: `s0ma` + up to 4 others) with descriptions/coverage, plus compact list of unblocked inactive domains (capped at 20). Blocked job domains are strictly omitted.
- **Subagents:** inherit parent's active MoR set (or an explicit `mor_domains` subset at spawn, `<= 5`). Read-only (`mor_list`, `mor_status`, `mor_search`, `mor_get`).

---

## 10. Project-Specific RAGs & Confidential Job Lifecycle

Mirrors and extends `jobs.rs`, `projects.rs`, and `jobs/guard.rs`:

### 10.1 Project Binding & Auto-Linking
- A project MoR expert has `kind: "project"` and `project: "<P>"` in `manifest.json`, counts as 1 of the 4 non-core active slots, and tracks project renames automatically (`projects::rename` → `jobs::rename_project` → `mor::rename_project`).
- Any domain created while a `/job` is `Open` is recorded in `Job.mor_domains: Vec<String>` in `jobs.json` and stamped with `job_id` (`0600` index). Any domain linked to a project in `job.projects` is automatically governed by that job's state.

### 10.2 On `/job pause` (Manual or Auto-Paused by Sleep) — Strict Blocking
Every MoR domain bound to the job (`job.mor_domains`) **or** linked to any project in `job.projects`:
1. **Unmounted immediately:** removed from `data/mor/state.json`; pre-pause active/pinned state stored in the job's `0600` `PausedVault`.
2. **Hidden & refused everywhere:** omitted from `mor_list`, `[MoR]` prompt block, `knowledge.rs` lookahead, sleep sorting, and the background embedder; direct tool calls return `"access denied: this domain is associated with a paused or closed job"` (never naming the job).
3. **Guard & share-path protection:** domain names added to `jobs::blocked_mor_domains()` in `jobs/guard.rs` (`blocks_tool_call`, `blocks_tool_output`, `blocks_text`) and `projects::is_blocked_share_path` (`rag/<domain>/...`, removing `rag/<domain>/` from the VM's `/share` while preserving it on the host).
4. **Fail-closed:** unreadable `jobs.json` blocks all job-linked and project-linked MoR domains.

### 10.3 On `/job resume`
- Unblocked immediately; pre-pause active domains restored from `PausedVault` up to the 5-total cap (`s0ma` + 4 others), reporting any waiting domains clearly if slots were filled while paused.

### 10.4 On `/job close --yes` — Full Archiving & Live Purge
For every project in `job.projects` and every MoR domain attached to the job or those projects:
1. **Full offline archive created first** under `data/job_archives/<YYYYMMDD-HHMMSS>-<opaque_uuid>/` (`0700` dir, `0600` files — outside `~/s0ma-share`, unreachable by `s0ma` or VM):
   - `rag/<domain>/manifest.json`, `sources.json`, `sources/` (the complete stored source-doc snapshot), and the complete `~/s0ma-share/rag/<domain>/` corpus (including `_sleep/` notes) archived intact.
   - Full archive snapshot of linked `~/s0ma-share/projects/<P>/` (pages, `.board`, `.audit`, `.folder`, files), with `<P>` archived/blocked out of all live project/board/audit stores.
   - `archive.json` (`0600`) with timestamps, counts, and SHA-256 inventory.
2. **Complete live teardown:**
   - Deletes `data/mor/<domain>/` (`index.sqlite3`, `sources/`, `manifest.json`, `sources.json`, `sleep_pending.json`), drops from `state.json` and `embed_queue`, and removes live `~/s0ma-share/rag/<domain>/` (and VM `/share/rag/<domain>/`).
   - Purges lines referencing `<domain>` from `data/mor_audit.jsonl`.
   - Retains `<domain>` in the closed job's `jobs.json` blocklist so `jobs::guard` permanently blocks references; `CloseReport` reports **counts only** (`mor_domains_archived`, `mor_chunks_purged`, `projects_archived`) — never naming closed domains/projects.

---

## 10.5 One-Time Backwards Compatibility Sync (`data/mor/backfill.json`)

For existing deployments with prior `world_model.sqlite3` records, existing projects under `~/s0ma-share/projects/`, and historical episodic archives, MoR runs an idempotent one-time sync tracked in `data/mor/backfill.json`:

1. **Step A — Automatic, deterministic, zero-LLM first-boot sync (runs once on `mor::init`):**
   - Writes/refreshes secret-free `~/s0ma-share/rag/s0ma/_system/specs.md`.
   - Scans current non-superseded, non-retired records in `data/world_model.sqlite3` (read-only), passing every record through the **project-to-general firewall**, `jobs::blocks_text`, and secret scrubber, and writes durable non-project entries into `s0ma/_sleep/{people,system,general}.md` (idempotent SHA-256 markers).
   - Discovers existing unrestricted, non-archived projects under `~/s0ma-share/projects/` (skipping paused/closed job projects), creates inactive `kind: "project"` MoR domains (`proj-<slug>`, `include_project_tree: true`), binds any project owned by the currently open job (`Job.mor_domains`), and runs Stage 1 FTS5 indexing + source-doc snapshot storage (`data/mor/<domain>/sources/`) + queues Stage 2 background embeddings.
   - Records completion in `data/mor/backfill.json` so subsequent boots are a fast no-op (re-runnable via `/mor backfill --force`).
2. **Step B — Opt-in historical archive backfill (`/mor backfill --archive [--since <event_id>]`):**
   - Auto-pauses any open job first (with crash-safe auto-resume on exit) so it strictly processes the redacted archive and unrestricted projects.
   - Streams historical non-job archive events in resumable batches using `backfill.json`'s event cursor through `mor::sleep_sort`, respecting the 4-layer anti-contamination firewall and `/approval` staging rules.

---

## 11. Tool, Command & TUI Surfaces

### 11.1 Agent Tools (`s0ma`)
1. `mor_list(domain?)` — lists `s0ma` + unblocked domains, active slots (`N/5`), profile, project link, chunk/embed counts, stored source-doc counts, and pending-approval counts (or detailed source-doc inventory when `domain` is given).
2. `mor_create(name, description, profile?, project?, include_project_tree?, activate?, reason)` — **always prompts operator via `approval::ask` (`Alt+A` twice)**. Creates `data/mor/<name>/` and `~/s0ma-share/rag/<name>/`.
3. `mor_activate(domains: [string], replace?: [string], reason)` — activates unblocked domains (enforcing 5-total cap: `s0ma` + 4 others; supports atomic `replace` swap).
4. `mor_deactivate(domains: [string], reason)` — deactivates domains (refuses `s0ma` and operator-pinned domains).
5. `mor_ingest(domain, reason)` — triggers incremental ingestion of `~/s0ma-share/rag/<domain>/` (auto when `/approval` is off; prompts `approval::ask` when `/approval` is on or when ingesting into `s0ma`/general while a `/job` is `Open`).
6. `mor_search(query, domains?, mode?, limit?)` — hybrid/semantic/literal search across `s0ma` + active (or specified unblocked) domains.
7. `mor_get(domain, chunk_id, before?, after?)` — reads full chunk + sibling window.

### 11.2 Operator Slash Commands (`/mor`, alias `/rag`)
```text
/mor                                          # list s0ma + domains, active slots (N/5), pins, pending status
/mor create <name> [prose|code|reference] [--project <P>] [--desc "..."]
/mor on <name...> [--replace <old...>]        # activate (enforcing s0ma + 4 = 5 total cap)
/mor off <name...> | /mor off --all           # deactivate (keeps s0ma unless --force)
/mor pin <name> | /mor unpin <name>           # lock/unlock against agent deactivation
/mor ingest <name|--all> [--now] [--fts-only] [--rebuild]
/mor sources <name>                           # list stored source-doc snapshots in data/mor/<name>/sources/
/mor rebuild <name> [--from-store] [--now]    # rebuild index from live share or stored source snapshot
/mor review-sleep [<name>]                    # inspect sleep-sorted entries waiting under /approval
/mor approve-sleep [<name>|--all]             # commit & ingest approved sleep entries
/mor reject-sleep [<name>|--all]              # discard staged sleep entries
/mor refresh-system                           # refresh s0ma/_system/specs.md (secret-free)
/mor backfill [--force] [--archive [--since <id>]] # one-time backwards-compatibility sync / archive sort
/mor status <name>                            # sources, pending changes, chunk/embed progress, skipped files
/mor search <query> [--domain <name>]         # test retrieval directly from prompt
/mor embed pause | resume | status            # control background MoR embedding worker
/mor delete <name> --yes                      # permanently remove a non-system domain and its index
```

### 11.3 TUI Integration
- **Overview tab (`Alt+O`):** `MoR (Domains)` section showing active count (`N/5`: `s0ma` + active work domains), background embedding progress, and `[!] pending ingest` / `[!] sleep staged` badges when `/approval` is on. `Enter` toggles activation; `i` ingests.
- **Memory tab (`Alt+M`):** `MoR` view to browse `s0ma` and all unblocked domains, view files & `_sleep/` cards, and approve/reject staged sleep or ingestion changes.

---

## 12. Phased Implementation Plan

1. **Phase 1 — Core MoR Engine, Always-On `s0ma` Expert, Share Sync, Tools & Commands:**
   - `src/mor/` (`mod.rs`, `manifest.rs`, `chunker.rs`, `index.rs`, `ingest.rs`, `search.rs`, `embedder.rs`, `system_specs.rs`).
   - Built-in `s0ma` core expert (`~/s0ma-share/rag/s0ma/`, `_system/specs.md`), mandatory-approval `mor_create`, approval-aware auto-ingest + `mor_ingest`, share-only `~/s0ma-share/rag/` ↔ `/share/rag/` sync (quiet, dedicated file budget, unregistered folders ignored, excluded from `share/backup.rs`), 5-total active cap (`s0ma` + 4), `/mor` (alias `/rag`) slash commands, `[MoR]` context block, unit + integration tests.
2. **Phase 2 — Project RAGs & Confidential Job Lifecycle (`jobs.rs` / `projects.rs`):**
   - Project-linked domains (`include_project_tree`), `Job.mor_domains`, `PausedVault` active-state save/restore, `jobs/guard.rs` & `is_blocked_share_path` blocking on `/job pause` (including VM `/share/rag/<domain>/` removal), open-job guard on drops into `s0ma`/general domains, full `0600` offline archiving + live purge on `/job close --yes`.
3. **Phase 3 — Sleep Auto-Pause + Sleep-Pass MoR Sorting & Project-to-General Firewall (`sleep.rs` / `sleep/incremental.rs`):**
   - Crash-safe auto-pause of any open job at sleep start + auto-resume at sleep end (sleep strictly reads redacted archive & unrestricted projects).
   - Resumable `mor_sort` stage, deterministic event-level project tainting, post-extraction content/guard validator, secret scrubbing, idempotent `_sleep/<topic>.md` writer + compaction, `/approval` sleep staging (`sleep_pending.json`), sleep manifest reporting, and firewall security tests.
4. **Phase 4 — Knowledge-Pass Lookahead, Subagents, TUI & Eval:**
   - Parallel active-domain lookahead in `knowledge.rs` (max 5 local SQLite scans), optional `knowledge::judge` rerank, subagent read-only inheritance, `Alt+O` Overview & `Alt+M` Memory tab views, `data/mor_audit.jsonl`, `s0ma --mor-eval <domain>`.
