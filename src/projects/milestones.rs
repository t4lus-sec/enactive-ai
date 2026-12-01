//! Project milestones stored directly in each project's root `index.md`,
//! with dates auto-populated by the harness in the operator's time zone
//! (`clock::today`).
//!
//! Each project's `index.md` keeps a standard Markdown table under
//! `## Milestones`:
//!
//! ```markdown
//! ## Milestones
//!
//! | ID | Milestone | Status | Created | Started | Due | Done |
//! | --- | --- | --- | --- | --- | --- | --- |
//! | m1 | Auth & session layer | done | 2026-11-12 | 2026-11-12 | 2026-11-18 | 2026-11-17 |
//! | m2 | Billing export | active | 2026-11-18 | 2026-11-20 | 2026-12-04 | — |
//! ```
//!
//! All surrounding prose, headings, and other sections in `index.md` stay
//! untouched. Dates are auto-populated on structured mutations (`/milestone`,
//! the agent `milestone` tool, and the Projects tab), on `page_write`, and
//! during `projects::scan` whenever a hand-edited table leaves IDs or status
//! dates blank (or uses shortcuts like `today`, `tomorrow`, `+7d`).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use serde_json::{Value, json};

use super::tree;

const EMPTY_CELL: &str = "—";
const HISTORY_KEPT: usize = 20;
const MAX_TITLE_CHARS: usize = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Planned,
    Active,
    Blocked,
    Done,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Self::Planned => "planned",
            Self::Active => "active",
            Self::Blocked => "blocked",
            Self::Done => "done",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "planned" | "plan" | "todo" | "open" | "pending" => Ok(Self::Planned),
            "active" | "in_progress" | "in-progress" | "wip" | "started" | "working" => {
                Ok(Self::Active)
            }
            "blocked" | "hold" | "paused" | "waiting" => Ok(Self::Blocked),
            "done" | "complete" | "completed" | "finished" | "closed" => Ok(Self::Done),
            other => Err(format!(
                "unknown status '{other}' (use planned, active, blocked, or done)"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Milestone {
    pub id: String,
    pub title: String,
    pub status: Status,
    pub created: Option<String>,
    pub started: Option<String>,
    pub due: Option<String>,
    pub completed: Option<String>,
}

impl Milestone {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "title": self.title,
            "status": self.status.label(),
            "created": self.created,
            "started": self.started,
            "due": self.due,
            "done": self.completed,
        })
    }
}

// ------------------------------------------------------------------ markdown parsing & rendering

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Col {
    Id,
    Title,
    Status,
    Created,
    Started,
    Due,
    Completed,
    Other,
}

#[derive(Clone, Debug)]
struct TableSpan {
    /// Index of the header line in `lines`.
    start: usize,
    /// Exclusive end index of the table in `lines`.
    end: usize,
    /// Whether the original table already had all 7 canonical columns.
    canonical_columns: bool,
    rows: Vec<Milestone>,
}

#[derive(Clone, Debug)]
struct SectionSpan {
    /// Index of the `## Milestones` heading line in `lines`.
    heading_line: usize,
    /// Exclusive end index of the section (next heading of same/higher level, or EOF).
    section_end: usize,
    table: Option<TableSpan>,
}

fn fence_delim(line: &str) -> Option<(char, usize)> {
    let trimmed = line.trim_start();
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    (count >= 3).then_some((first, count))
}

fn heading_info(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start();
    let hashes = trimmed.chars().take_while(|&c| c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    Some((hashes, title))
}

fn split_cells(line: &str) -> Vec<String> {
    let trimmed = line.trim();
    let inner = trimmed.strip_prefix('|').unwrap_or(trimmed);
    let inner = strip_unescaped_trailing_pipe(inner);
    let mut cells = Vec::new();
    let mut current = String::new();
    let mut chars = inner.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'|') {
            chars.next();
            current.push('|');
        } else if c == '|' {
            cells.push(current.trim().to_string());
            current.clear();
        } else {
            current.push(c);
        }
    }
    cells.push(current.trim().to_string());
    cells
}

fn strip_unescaped_trailing_pipe(s: &str) -> &str {
    if !s.ends_with('|') {
        return s;
    }
    let without = &s[..s.len() - 1];
    let backslashes = without.chars().rev().take_while(|&c| c == '\\').count();
    if backslashes % 2 == 1 { s } else { without }
}

fn is_separator_row(line: &str) -> bool {
    if !line.contains('|') {
        return false;
    }
    let cells = split_cells(line);
    if cells.is_empty() {
        return false;
    }
    cells.iter().all(|cell| {
        let c = cell.trim();
        let c = c.strip_prefix(':').unwrap_or(c);
        let c = c.strip_suffix(':').unwrap_or(c);
        !c.is_empty() && c.chars().all(|ch| ch == '-')
    })
}

fn classify_column(header: &str) -> Col {
    match header.trim().to_ascii_lowercase().as_str() {
        "id" | "#" => Col::Id,
        "milestone" | "title" | "name" | "item" => Col::Title,
        "status" | "state" => Col::Status,
        "created" | "added" | "opened" => Col::Created,
        "started" | "start" => Col::Started,
        "due" | "target" | "deadline" => Col::Due,
        "done" | "completed" | "finished" | "closed" => Col::Completed,
        _ => Col::Other,
    }
}

fn clean_cell(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "-" | "--" | "---" | "—" | "–" | "n/a" | "none" | "tbd" => None,
        _ => Some(trimmed.to_string()),
    }
}

fn escape_cell(text: &str) -> String {
    text.replace(['\r', '\n'], " ")
        .replace('|', "\\|")
        .trim()
        .to_string()
}

fn find_section(lines: &[&str]) -> Option<SectionSpan> {
    let mut fence: Option<(char, usize)> = None;
    let mut heading: Option<(usize, usize)> = None;
    let mut section_end = lines.len();

    for (idx, line) in lines.iter().enumerate() {
        if let Some((fc, flen)) = fence {
            if let Some((c, len)) = fence_delim(line)
                && c == fc
                && len >= flen
                && line.trim().chars().all(|ch| ch == fc)
            {
                fence = None;
            }
            continue;
        }
        if let Some(delim) = fence_delim(line) {
            fence = Some(delim);
            continue;
        }
        if let Some((level, title)) = heading_info(line) {
            if let Some((_, hlevel)) = heading {
                if level <= hlevel {
                    section_end = idx;
                    break;
                }
            } else if (level == 2 || level == 3) && title.eq_ignore_ascii_case("milestones") {
                heading = Some((idx, level));
            }
        }
    }

    let (heading_line, _) = heading?;
    let table = find_table_in_slice(lines, heading_line + 1, section_end);
    Some(SectionSpan {
        heading_line,
        section_end,
        table,
    })
}

fn find_table_in_slice(lines: &[&str], from: usize, to: usize) -> Option<TableSpan> {
    let mut fence: Option<(char, usize)> = None;
    let mut i = from;
    while i + 1 < to {
        let line = lines[i];
        if let Some((fc, flen)) = fence {
            if let Some((c, len)) = fence_delim(line)
                && c == fc
                && len >= flen
                && line.trim().chars().all(|ch| ch == fc)
            {
                fence = None;
            }
            i += 1;
            continue;
        }
        if let Some(delim) = fence_delim(line) {
            fence = Some(delim);
            i += 1;
            continue;
        }
        if line.contains('|') && is_separator_row(lines[i + 1]) {
            let headers = split_cells(line);
            let cols: Vec<Col> = headers.iter().map(|h| classify_column(h)).collect();
            if cols.contains(&Col::Title) {
                let canonical = cols
                    == [
                        Col::Id,
                        Col::Title,
                        Col::Status,
                        Col::Created,
                        Col::Started,
                        Col::Due,
                        Col::Completed,
                    ];
                let mut rows = Vec::new();
                let mut end = i + 2;
                while end < to {
                    let row_line = lines[end];
                    if row_line.trim().is_empty()
                        || !row_line.contains('|')
                        || heading_info(row_line).is_some()
                        || fence_delim(row_line).is_some()
                    {
                        break;
                    }
                    let cells = split_cells(row_line);
                    if let Some(m) = row_from_cells(&cols, &cells) {
                        rows.push(m);
                    }
                    end += 1;
                }
                return Some(TableSpan {
                    start: i,
                    end,
                    canonical_columns: canonical,
                    rows,
                });
            }
        }
        i += 1;
    }
    None
}

fn row_from_cells(cols: &[Col], cells: &[String]) -> Option<Milestone> {
    let mut id = String::new();
    let mut title = String::new();
    let mut status_raw: Option<String> = None;
    let mut created: Option<String> = None;
    let mut started: Option<String> = None;
    let mut due: Option<String> = None;
    let mut completed: Option<String> = None;

    for (col, cell) in cols.iter().zip(cells.iter()) {
        match col {
            Col::Id => {
                if let Some(v) = clean_cell(cell) {
                    id = v;
                }
            }
            Col::Title => {
                if let Some(v) = clean_cell(cell) {
                    title = v;
                }
            }
            Col::Status => status_raw = clean_cell(cell),
            Col::Created => created = clean_cell(cell),
            Col::Started => started = clean_cell(cell),
            Col::Due => due = clean_cell(cell),
            Col::Completed => completed = clean_cell(cell),
            Col::Other => {}
        }
    }

    if title.is_empty() {
        return None;
    }

    let status = match status_raw.as_deref() {
        Some(raw) => Status::parse(raw).unwrap_or(Status::Planned),
        None if completed.is_some() => Status::Done,
        None if started.is_some() => Status::Active,
        None => Status::Planned,
    };

    Some(Milestone {
        id,
        title,
        status,
        created,
        started,
        due,
        completed,
    })
}

/// Parse milestones from a project root `index.md`.
pub fn parse_markdown(markdown: &str) -> Vec<Milestone> {
    let lines: Vec<&str> = markdown.lines().collect();
    find_section(&lines)
        .and_then(|sec| sec.table)
        .map(|t| t.rows)
        .unwrap_or_default()
}

fn resolve_date_cell(cell: Option<String>, base: NaiveDate) -> Option<String> {
    let raw = cell?;
    match crate::clock::parse_date_from(&raw, base) {
        Ok(normalized) => Some(normalized),
        // Preserve custom non-date labels the operator explicitly wrote (e.g. "Q4 2026").
        Err(_) => Some(raw),
    }
}

fn parse_m_number(id: &str) -> Option<u64> {
    let rest = id.strip_prefix('m').or_else(|| id.strip_prefix('M'))?;
    if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    rest.parse().ok()
}

/// Auto-populate missing IDs, relative date shortcuts, and status-driven dates
/// (`Created`, `Started`, `Done`) using `base` as today's calendar date.
pub fn auto_populate(milestones: &mut [Milestone], base: NaiveDate) {
    let today = base.format("%Y-%m-%d").to_string();
    let mut used: HashSet<String> = HashSet::new();
    let mut next_num: u64 = 1;

    for m in milestones.iter() {
        if let Some(n) = parse_m_number(&m.id) {
            next_num = next_num.max(n.saturating_add(1));
        }
    }

    for m in milestones.iter_mut() {
        m.title = m.title.replace(['\r', '\n'], " ").trim().to_string();

        let id_clean = m.id.trim().to_string();
        if id_clean.is_empty() || !used.insert(id_clean.to_ascii_lowercase()) {
            while used.contains(&format!("m{next_num}")) {
                next_num = next_num.saturating_add(1);
            }
            let assigned = format!("m{next_num}");
            next_num = next_num.saturating_add(1);
            used.insert(assigned.clone());
            m.id = assigned;
        } else {
            m.id = id_clean;
        }

        m.created = resolve_date_cell(m.created.take(), base);
        m.started = resolve_date_cell(m.started.take(), base);
        m.due = resolve_date_cell(m.due.take(), base);
        m.completed = resolve_date_cell(m.completed.take(), base);

        if m.created.is_none() {
            m.created = Some(today.clone());
        }

        match m.status {
            Status::Planned | Status::Blocked => {
                m.completed = None;
            }
            Status::Active => {
                if m.started.is_none() {
                    m.started = Some(today.clone());
                }
                m.completed = None;
            }
            Status::Done => {
                if m.started.is_none() {
                    m.started = Some(today.clone());
                }
                if m.completed.is_none() {
                    m.completed = Some(today.clone());
                }
            }
        }
    }
}

fn render_table(milestones: &[Milestone]) -> Vec<String> {
    fn cell(v: &Option<String>) -> &str {
        v.as_deref().unwrap_or(EMPTY_CELL)
    }
    let mut out = Vec::with_capacity(milestones.len() + 2);
    out.push("| ID | Milestone | Status | Created | Started | Due | Done |".to_string());
    out.push("| --- | --- | --- | --- | --- | --- | --- |".to_string());
    for m in milestones {
        out.push(format!(
            "| {} | {} | {} | {} | {} | {} | {} |",
            escape_cell(&m.id),
            escape_cell(&m.title),
            m.status.label(),
            escape_cell(cell(&m.created)),
            escape_cell(cell(&m.started)),
            escape_cell(cell(&m.due)),
            escape_cell(cell(&m.completed)),
        ));
    }
    out
}

/// Update (or insert/remove) the `## Milestones` table in `markdown`, keeping
/// all surrounding prose and sections intact.
pub fn apply_milestones(markdown: &str, milestones: &[Milestone]) -> String {
    let ending = if markdown.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let lines: Vec<&str> = markdown.lines().collect();

    if let Some(sec) = find_section(&lines) {
        if let Some(table) = sec.table {
            if milestones.is_empty() {
                // Keep the heading if there is prose outside the table in this section.
                let has_prose_before = lines[sec.heading_line + 1..table.start]
                    .iter()
                    .any(|l| !l.trim().is_empty());
                let has_prose_after = lines[table.end..sec.section_end]
                    .iter()
                    .any(|l| !l.trim().is_empty());

                let mut rebuilt: Vec<String> = Vec::new();
                if has_prose_before || has_prose_after {
                    rebuilt.extend(lines[..table.start].iter().map(|s| (*s).to_string()));
                    while rebuilt.last().is_some_and(|l| l.trim().is_empty()) {
                        rebuilt.pop();
                    }
                    let rest = &lines[table.end..];
                    let first_non_empty = rest.iter().position(|l| !l.trim().is_empty());
                    if let Some(offset) = first_non_empty {
                        if !rebuilt.is_empty() {
                            rebuilt.push(String::new());
                        }
                        rebuilt.extend(rest[offset..].iter().map(|s| (*s).to_string()));
                    }
                } else {
                    rebuilt.extend(lines[..sec.heading_line].iter().map(|s| (*s).to_string()));
                    while rebuilt.last().is_some_and(|l| l.trim().is_empty()) {
                        rebuilt.pop();
                    }
                    let rest = &lines[sec.section_end..];
                    let first_non_empty = rest.iter().position(|l| !l.trim().is_empty());
                    if let Some(offset) = first_non_empty {
                        if !rebuilt.is_empty() {
                            rebuilt.push(String::new());
                        }
                        rebuilt.extend(rest[offset..].iter().map(|s| (*s).to_string()));
                    }
                }
                return join_lines(rebuilt, ending);
            }

            let mut rebuilt: Vec<String> = Vec::new();
            rebuilt.extend(lines[..table.start].iter().map(|s| (*s).to_string()));
            rebuilt.extend(render_table(milestones));
            rebuilt.extend(lines[table.end..].iter().map(|s| (*s).to_string()));
            return join_lines(rebuilt, ending);
        }

        if milestones.is_empty() {
            return markdown.to_string();
        }
        // Section heading exists, but no table yet: insert right below the heading.
        let mut rebuilt: Vec<String> = Vec::new();
        rebuilt.extend(lines[..=sec.heading_line].iter().map(|s| (*s).to_string()));
        rebuilt.push(String::new());
        rebuilt.extend(render_table(milestones));
        let rest = &lines[sec.heading_line + 1..];
        let first_non_empty = rest.iter().position(|l| !l.trim().is_empty());
        if let Some(offset) = first_non_empty {
            rebuilt.push(String::new());
            rebuilt.extend(rest[offset..].iter().map(|s| (*s).to_string()));
        }
        return join_lines(rebuilt, ending);
    }

    if milestones.is_empty() {
        return markdown.to_string();
    }

    let mut rebuilt: Vec<String> = lines.iter().map(|s| (*s).to_string()).collect();
    while rebuilt.last().is_some_and(|l| l.trim().is_empty()) {
        rebuilt.pop();
    }
    if !rebuilt.is_empty() {
        rebuilt.push(String::new());
    }
    rebuilt.push("## Milestones".to_string());
    rebuilt.push(String::new());
    rebuilt.extend(render_table(milestones));
    join_lines(rebuilt, ending)
}

fn join_lines(lines: Vec<String>, ending: &str) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut out = lines.join(ending);
    out.push_str(ending);
    out
}

/// Normalize a `page_write` targeting a top-level project's root `index.md`:
///
/// - If `incoming` includes a milestone table, historical `Created` / `Started`
///   (and `Done` for still-done rows) dates from `before` are protected, and any
///   missing IDs or status-transition dates are auto-populated from `base`.
/// - If `incoming` omits the milestone table while `before` had milestones, the
///   existing milestones are re-attached so prose rewrites never drop them.
///
/// Returns `(normalized_markdown, preserved_missing_table)`.
pub fn normalize_page_write(
    before: Option<&str>,
    incoming: &str,
    base: NaiveDate,
) -> (String, bool) {
    let before_rows = before.map(parse_markdown).unwrap_or_default();
    let incoming_lines: Vec<&str> = incoming.lines().collect();
    let incoming_table = find_section(&incoming_lines).and_then(|s| s.table);

    if let Some(table) = incoming_table {
        let prev_by_id: HashMap<String, &Milestone> = before_rows
            .iter()
            .map(|m| (m.id.to_ascii_lowercase(), m))
            .collect();
        let mut rows = table.rows;
        for row in &mut rows {
            if let Some(prev) = prev_by_id.get(&row.id.to_ascii_lowercase()) {
                if prev.created.is_some() {
                    row.created = prev.created.clone();
                }
                if prev.started.is_some() {
                    row.started = prev.started.clone();
                }
                if prev.status == Status::Done
                    && row.status == Status::Done
                    && prev.completed.is_some()
                {
                    row.completed = prev.completed.clone();
                }
            }
        }
        auto_populate(&mut rows, base);
        return (apply_milestones(incoming, &rows), false);
    }

    if !before_rows.is_empty() {
        let mut rows = before_rows;
        auto_populate(&mut rows, base);
        return (apply_milestones(incoming, &rows), true);
    }

    (incoming.to_string(), false)
}

// ------------------------------------------------------------------ filesystem helpers

fn clean_project_arg(raw: &str) -> Result<String, String> {
    let mut p = raw.trim().trim_start_matches('/');
    for prefix in ["share/projects/", "projects/"] {
        p = p.strip_prefix(prefix).unwrap_or(p);
    }
    p = p.trim_end_matches('/');
    if let Some(stem) = p.strip_suffix("/index.md") {
        p = stem;
    }
    if p.is_empty() || p.starts_with('.') || p == ".." {
        return Err("give a project folder name".into());
    }
    if let Some((top, _)) = p.split_once('/') {
        return Err(format!(
            "milestones live in a project's root index.md (use '{top}', not '{p}')"
        ));
    }
    Ok(p.to_string())
}

fn project_index_path(project: &str) -> Result<(String, PathBuf), String> {
    let project = clean_project_arg(project)?;
    let root = super::root().ok_or("projects are off here")?;
    let dir = root.join(&project);
    if !dir.is_dir() {
        let available = existing_projects(&root);
        let hint = if available.is_empty() {
            String::new()
        } else {
            format!(" (projects: {})", available.join(", "))
        };
        return Err(format!("no project '{project}'{hint}"));
    }
    Ok((project, dir.join(tree::PAGE)))
}

fn existing_projects(root: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| e.file_name().to_str().map(str::to_owned))
        .filter(|name| !name.starts_with('.'))
        .collect();
    out.sort_by_key(|a| a.to_ascii_lowercase());
    out
}

fn write_index(
    project: &str,
    path: &Path,
    before: Option<&str>,
    updated: &str,
    keep_history: bool,
) -> Result<(), String> {
    if before == Some(updated) {
        return Ok(());
    }
    if keep_history && let (Some(before), Some(root)) = (before, super::root()) {
        let page = format!("{project}/{}", tree::PAGE);
        let dir = root.join(".s0ma").join("history").join(&page);
        let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
        if std::fs::create_dir_all(&dir).is_ok()
            && std::fs::write(dir.join(format!("{stamp}.md")), before).is_ok()
        {
            let mut versions: Vec<_> = std::fs::read_dir(&dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .collect();
            versions.sort();
            for old in versions
                .iter()
                .take(versions.len().saturating_sub(HISTORY_KEPT))
            {
                let _ = std::fs::remove_file(old);
            }
        }
    }
    crate::util::write_atomic(path, updated).map_err(|e| e.to_string())
}

fn read_or_default(project: &str, path: &Path) -> (Option<String>, String) {
    match std::fs::read_to_string(path) {
        Ok(text) => (Some(text.clone()), text),
        Err(_) => (None, format!("# {project}\n")),
    }
}

fn check_not_open_unsaved(project: &str) -> Result<(), String> {
    let shared = format!("projects/{project}/{}", tree::PAGE);
    if crate::tabs::editor_has(&crate::share::share_dir(), &shared) == Some(true) {
        return Err(format!(
            "the operator has {project}/{} open with unsaved changes: save or close it first",
            tree::PAGE
        ));
    }
    Ok(())
}

// ------------------------------------------------------------------ public operations

/// List milestones parsed from `<project>/index.md`.
pub fn list(project: &str) -> Result<Vec<Milestone>, String> {
    let (_, path) = project_index_path(project)?;
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(Vec::new());
    };
    Ok(parse_markdown(&text))
}

/// List milestones for all top-level projects that have at least one milestone.
pub fn list_all(include_blocked: bool) -> Vec<(String, Vec<Milestone>)> {
    let Some(root) = super::root() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for project in existing_projects(&root) {
        if !include_blocked && super::is_blocked_project(&project) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(root.join(&project).join(tree::PAGE)) else {
            continue;
        };
        let rows = parse_markdown(&text);
        if !rows.is_empty() {
            out.push((project, rows));
        }
    }
    out
}

/// Compact summary badge for the Projects tree right column (e.g. `2/4 done`,
/// `1/3 · due 12-04`, or `0/2 · m1 active`).
pub fn summary_badge(project: &str) -> Option<String> {
    let path = super::abs(&format!("{project}/{}", tree::PAGE))?;
    let text = std::fs::read_to_string(&path).ok()?;
    let rows = parse_markdown(&text);
    if rows.is_empty() {
        return None;
    }
    let total = rows.len();
    let done = rows.iter().filter(|m| m.status == Status::Done).count();
    if done == total {
        return Some(format!("{done}/{total} done"));
    }
    let next_due = rows
        .iter()
        .filter(|m| m.status != Status::Done)
        .filter_map(|m| m.due.as_deref())
        .min();
    if let Some(due) = next_due {
        let short = due
            .strip_prefix("20")
            .and_then(|s| s.get(3..))
            .unwrap_or(due);
        return Some(format!("{done}/{total} · due {short}"));
    }
    if let Some(active) = rows.iter().find(|m| m.status == Status::Active) {
        return Some(format!("{done}/{total} · {} active", active.id));
    }
    Some(format!("{done}/{total} planned"))
}

/// Add a milestone to `<project>/index.md`, auto-populating its ID and dates.
pub fn add(
    project: &str,
    title: &str,
    status: Status,
    due: Option<&str>,
    keep_history: bool,
) -> Result<Milestone, String> {
    let title = title.replace(['\r', '\n'], " ").trim().to_string();
    if title.is_empty() {
        return Err("milestone title is empty".into());
    }
    if title.chars().count() > MAX_TITLE_CHARS {
        return Err(format!(
            "milestone title must be at most {MAX_TITLE_CHARS} characters"
        ));
    }
    let base = crate::clock::today_date();
    let due_parsed = match due.map(str::trim).filter(|s| !s.is_empty()) {
        Some(spec) => Some(crate::clock::parse_date_from(spec, base)?),
        None => None,
    };
    let (project, path) = project_index_path(project)?;
    check_not_open_unsaved(&project)?;
    let (before, text) = read_or_default(&project, &path);
    let mut rows = parse_markdown(&text);
    rows.push(Milestone {
        id: String::new(),
        title,
        status,
        created: None,
        started: None,
        due: due_parsed,
        completed: None,
    });
    auto_populate(&mut rows, base);
    let added = rows.last().cloned().ok_or("failed to add milestone")?;
    let updated = apply_milestones(&text, &rows);
    write_index(&project, &path, before.as_deref(), &updated, keep_history)?;
    Ok(added)
}

fn find_index(rows: &[Milestone], id: &str) -> Result<usize, String> {
    let needle = id.trim();
    if needle.is_empty() {
        return Err("give a milestone id (e.g. m1)".into());
    }
    rows.iter()
        .position(|m| m.id.eq_ignore_ascii_case(needle))
        .ok_or_else(|| format!("no milestone '{needle}'"))
}

/// Transition a milestone's status, auto-populating `Started` / `Done` dates.
pub fn set_status(
    project: &str,
    id: &str,
    status: Status,
    keep_history: bool,
) -> Result<Milestone, String> {
    let base = crate::clock::today_date();
    let (project, path) = project_index_path(project)?;
    check_not_open_unsaved(&project)?;
    let (before, text) = read_or_default(&project, &path);
    let mut rows = parse_markdown(&text);
    let idx = find_index(&rows, id)?;
    rows[idx].status = status;
    auto_populate(&mut rows, base);
    let item = rows[idx].clone();
    let updated = apply_milestones(&text, &rows);
    write_index(&project, &path, before.as_deref(), &updated, keep_history)?;
    Ok(item)
}

/// Set or clear a milestone's due date.
pub fn set_due(
    project: &str,
    id: &str,
    due: Option<&str>,
    keep_history: bool,
) -> Result<Milestone, String> {
    let base = crate::clock::today_date();
    let due_parsed = match due.map(str::trim).filter(|s| !s.is_empty()) {
        Some(spec)
            if matches!(
                spec.to_ascii_lowercase().as_str(),
                "clear" | "none" | "-" | "—"
            ) =>
        {
            None
        }
        Some(spec) => Some(crate::clock::parse_date_from(spec, base)?),
        None => None,
    };
    let (project, path) = project_index_path(project)?;
    check_not_open_unsaved(&project)?;
    let (before, text) = read_or_default(&project, &path);
    let mut rows = parse_markdown(&text);
    let idx = find_index(&rows, id)?;
    rows[idx].due = due_parsed;
    auto_populate(&mut rows, base);
    let item = rows[idx].clone();
    let updated = apply_milestones(&text, &rows);
    write_index(&project, &path, before.as_deref(), &updated, keep_history)?;
    Ok(item)
}

/// Rename a milestone's title.
pub fn rename(
    project: &str,
    id: &str,
    new_title: &str,
    keep_history: bool,
) -> Result<Milestone, String> {
    let title = new_title.replace(['\r', '\n'], " ").trim().to_string();
    if title.is_empty() {
        return Err("milestone title is empty".into());
    }
    if title.chars().count() > MAX_TITLE_CHARS {
        return Err(format!(
            "milestone title must be at most {MAX_TITLE_CHARS} characters"
        ));
    }
    let base = crate::clock::today_date();
    let (project, path) = project_index_path(project)?;
    check_not_open_unsaved(&project)?;
    let (before, text) = read_or_default(&project, &path);
    let mut rows = parse_markdown(&text);
    let idx = find_index(&rows, id)?;
    rows[idx].title = title;
    auto_populate(&mut rows, base);
    let item = rows[idx].clone();
    let updated = apply_milestones(&text, &rows);
    write_index(&project, &path, before.as_deref(), &updated, keep_history)?;
    Ok(item)
}

/// Remove a milestone from `<project>/index.md`.
pub fn remove(project: &str, id: &str, keep_history: bool) -> Result<Milestone, String> {
    let base = crate::clock::today_date();
    let (project, path) = project_index_path(project)?;
    check_not_open_unsaved(&project)?;
    let (before, text) = read_or_default(&project, &path);
    let mut rows = parse_markdown(&text);
    let idx = find_index(&rows, id)?;
    let removed = rows.remove(idx);
    auto_populate(&mut rows, base);
    let updated = apply_milestones(&text, &rows);
    write_index(&project, &path, before.as_deref(), &updated, keep_history)?;
    Ok(removed)
}

/// Scan every top-level project's `index.md` and auto-populate any milestone
/// table that has missing IDs, relative date shortcuts, or status-implied
/// dates. Never rewrites files that are already populated or open with unsaved
/// edits in the operator's editor.
pub fn sync_all(root: &Path) {
    let base = crate::clock::today_date();
    let share_dir = crate::share::share_dir();
    for project in existing_projects(root) {
        let path = root.join(&project).join(tree::PAGE);
        if !path.is_file() {
            continue;
        }
        let shared = format!("projects/{project}/{}", tree::PAGE);
        if crate::tabs::editor_has(&share_dir, &shared) == Some(true) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        let Some(table) = find_section(&lines).and_then(|s| s.table) else {
            continue;
        };
        if table.rows.is_empty() {
            continue;
        }
        let mut populated = table.rows.clone();
        auto_populate(&mut populated, base);
        if table.canonical_columns && populated == table.rows {
            continue;
        }
        let updated = apply_milestones(&text, &populated);
        if updated != text {
            let _ = crate::util::write_atomic(&path, updated);
        }
    }
}

// ------------------------------------------------------------------ operator slash command

const HELP: &str = "\
Milestones: tracked with auto-populated dates in each project's root index.md.

  /milestone [list] [project]                         list milestones (all projects, or one)
  /milestone add <project> <title> [--due <date>] [--active|--blocked|--done]
                                                      add a milestone (auto-stamps Created/Started/Done)
  /milestone start <project> <id>                     mark active (auto-stamps Started)
  /milestone done <project> <id>                      mark done (auto-stamps Done)
  /milestone block <project> <id>                     mark blocked
  /milestone reopen <project> <id>                    reopen as active (clears Done)
  /milestone plan <project> <id>                      return to planned (clears Done)
  /milestone due <project> <id> <date|clear>          set or clear due date
  /milestone rename <project> <id> <title>            change a milestone's title
  /milestone rm <project> <id>                        remove a milestone

Dates accept YYYY-MM-DD, today, tomorrow, +Nd (e.g. +7d), or +Nw (e.g. +2w) in your /tz zone.
Hand-edited tables under `## Milestones` in index.md also have missing IDs and dates filled in automatically.";

/// Handle `/milestone ...` and `/milestones ...` commands at the operator prompt.
pub fn handle_operator_command(command: &str) -> Option<Result<String, String>> {
    let trimmed = command.trim();
    let rest = if trimmed == "/milestone" || trimmed == "/milestones" {
        ""
    } else if let Some(r) = trimmed.strip_prefix("/milestone ") {
        r.trim()
    } else {
        trimmed.strip_prefix("/milestones ")?.trim()
    };

    Some(dispatch(rest))
}

fn dispatch(rest: &str) -> Result<String, String> {
    if rest.is_empty() {
        return format_list_all();
    }
    let (sub, args) = rest
        .split_once(char::is_whitespace)
        .map(|(s, a)| (s, a.trim()))
        .unwrap_or((rest, ""));

    match sub {
        "help" | "-h" | "--help" => Ok(HELP.to_string()),
        "list" | "ls" => {
            if args.is_empty() {
                format_list_all()
            } else {
                format_list_one(args)
            }
        }
        "add" => {
            let (project, tail) = split_first(
                args,
                "usage: /milestone add <project> <title> [--due <date>] [--active]",
            )?;
            let (title, status, due) = parse_add_args(tail)?;
            let item = add(project, &title, status, due.as_deref(), false)?;
            Ok(format!(
                "[milestone] {project}: added {} ({}) — {}",
                item.id,
                format_dates(&item),
                item.title
            ))
        }
        "start" => {
            let (project, id) = split_two(args, "usage: /milestone start <project> <id>")?;
            let item = set_status(project, id, Status::Active, false)?;
            Ok(format!(
                "[milestone] {project}: {} active ({}) — {}",
                item.id,
                format_dates(&item),
                item.title
            ))
        }
        "done" | "complete" => {
            let (project, id) = split_two(args, "usage: /milestone done <project> <id>")?;
            let item = set_status(project, id, Status::Done, false)?;
            Ok(format!(
                "[milestone] {project}: {} done ({}) — {}",
                item.id,
                format_dates(&item),
                item.title
            ))
        }
        "block" => {
            let (project, id) = split_two(args, "usage: /milestone block <project> <id>")?;
            let item = set_status(project, id, Status::Blocked, false)?;
            Ok(format!(
                "[milestone] {project}: {} blocked ({}) — {}",
                item.id,
                format_dates(&item),
                item.title
            ))
        }
        "reopen" => {
            let (project, id) = split_two(args, "usage: /milestone reopen <project> <id>")?;
            let item = set_status(project, id, Status::Active, false)?;
            Ok(format!(
                "[milestone] {project}: {} reopened ({}) — {}",
                item.id,
                format_dates(&item),
                item.title
            ))
        }
        "plan" => {
            let (project, id) = split_two(args, "usage: /milestone plan <project> <id>")?;
            let item = set_status(project, id, Status::Planned, false)?;
            Ok(format!(
                "[milestone] {project}: {} planned ({}) — {}",
                item.id,
                format_dates(&item),
                item.title
            ))
        }
        "due" => {
            let (project, rest2) = split_first(
                args,
                "usage: /milestone due <project> <id> <YYYY-MM-DD|clear>",
            )?;
            let (id, due_raw) = split_first(
                rest2,
                "usage: /milestone due <project> <id> <YYYY-MM-DD|clear>",
            )?;
            let item = set_due(project, id, Some(due_raw), false)?;
            let due_said = item.due.as_deref().unwrap_or("cleared");
            Ok(format!(
                "[milestone] {project}: {} due {due_said} — {}",
                item.id, item.title
            ))
        }
        "rename" | "edit" => {
            let (project, rest2) =
                split_first(args, "usage: /milestone rename <project> <id> <title>")?;
            let (id, title) =
                split_first(rest2, "usage: /milestone rename <project> <id> <title>")?;
            let item = rename(project, id, title, false)?;
            Ok(format!(
                "[milestone] {project}: {} renamed — {}",
                item.id, item.title
            ))
        }
        "rm" | "remove" | "delete" => {
            let (project, id) = split_two(args, "usage: /milestone rm <project> <id>")?;
            let item = remove(project, id, false)?;
            Ok(format!(
                "[milestone] {project}: removed {} — {}",
                item.id, item.title
            ))
        }
        // Convenience: `/milestone <project>` lists that project's milestones.
        other if args.is_empty() => format_list_one(other),
        other => Err(format!(
            "[milestone] unknown subcommand '{other}'. Try /milestone help."
        )),
    }
}

fn split_first<'a>(text: &'a str, usage: &str) -> Result<(&'a str, &'a str), String> {
    let trimmed = text.trim();
    let (first, rest) = trimmed
        .split_once(char::is_whitespace)
        .ok_or_else(|| usage.to_string())?;
    let rest = rest.trim();
    if first.is_empty() || rest.is_empty() {
        return Err(usage.to_string());
    }
    Ok((first, rest))
}

fn split_two<'a>(text: &'a str, usage: &str) -> Result<(&'a str, &'a str), String> {
    let (a, b) = split_first(text, usage)?;
    if b.contains(char::is_whitespace) {
        return Err(usage.to_string());
    }
    Ok((a, b))
}

/// Parse `<title> [--due <date>] [--active|--planned|--blocked|--done]` from
/// either the operator command or the Projects tab inline input.
pub fn parse_add_args(raw: &str) -> Result<(String, Status, Option<String>), String> {
    let mut title_parts: Vec<&str> = Vec::new();
    let mut status = Status::Planned;
    let mut due: Option<String> = None;

    let mut tokens = raw.split_whitespace().peekable();
    while let Some(tok) = tokens.next() {
        match tok {
            "--due" | "-d" => {
                let value = tokens
                    .next()
                    .ok_or("--due needs a date (e.g. --due 2026-12-15 or --due +7d)")?;
                due = Some(value.to_string());
            }
            "--active" | "--start" => status = Status::Active,
            "--planned" => status = Status::Planned,
            "--blocked" => status = Status::Blocked,
            "--done" => status = Status::Done,
            _ if tok.starts_with("--due=") => {
                due = Some(tok.trim_start_matches("--due=").to_string());
            }
            _ => title_parts.push(tok),
        }
    }

    let title = title_parts.join(" ");
    if title.is_empty() {
        return Err("milestone title is empty".into());
    }
    Ok((title, status, due))
}

fn format_dates(m: &Milestone) -> String {
    let mut parts = Vec::new();
    if let Some(c) = &m.created {
        parts.push(format!("created {c}"));
    }
    if let Some(s) = &m.started {
        parts.push(format!("started {s}"));
    }
    if let Some(d) = &m.due {
        parts.push(format!("due {d}"));
    }
    if let Some(done) = &m.completed {
        parts.push(format!("done {done}"));
    }
    parts.join(", ")
}

fn format_list_one(project: &str) -> Result<String, String> {
    let project = clean_project_arg(project)?;
    let rows = list(&project)?;
    if rows.is_empty() {
        return Ok(format!(
            "[milestone] {project}: no milestones yet (/milestone add {project} <title> [--due YYYY-MM-DD])"
        ));
    }
    let done = rows.iter().filter(|m| m.status == Status::Done).count();
    let mut out = format!("[milestone] {project} ({done}/{} done):\n", rows.len());
    for m in &rows {
        out.push_str(&format!(
            "  {}  [{}]  {}  ({})\n",
            m.id,
            m.status.label(),
            m.title,
            format_dates(m)
        ));
    }
    Ok(out.trim_end().to_string())
}

fn format_list_all() -> Result<String, String> {
    if super::root().is_none() {
        return Err("projects are off here".into());
    }
    let all = list_all(true);
    if all.is_empty() {
        return Ok("[milestone] no milestones in any project yet (/milestone add <project> <title> [--due YYYY-MM-DD])".into());
    }
    let mut out = String::from("[milestone]\n");
    for (project, rows) in all {
        let done = rows.iter().filter(|m| m.status == Status::Done).count();
        out.push_str(&format!("  {project} ({done}/{} done)\n", rows.len()));
        for m in &rows {
            out.push_str(&format!(
                "    {}  [{}]  {}  ({})\n",
                m.id,
                m.status.label(),
                m.title,
                format_dates(m)
            ));
        }
    }
    Ok(out.trim_end().to_string())
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    fn d(y: i32, m: u32, day: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(y, m, day).unwrap()
    }

    #[test]
    fn parses_auto_populates_and_preserves_surrounding_prose() {
        let raw = "\
# acme

Overview paragraph before milestones.

## Milestones

| Milestone | Status | Due |
| --- | --- | --- |
| Auth & session | done | 2026-11-18 |
| Billing \\| export | active | +7d |
| Launch | | tomorrow |

Notes under milestones stay untouched.

## Architecture

Some architecture prose.
";
        let mut rows = parse_markdown(raw);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1].title, "Billing | export");

        auto_populate(&mut rows, d(2026, 11, 30));
        assert_eq!(rows[0].id, "m1");
        assert_eq!(rows[0].status, Status::Done);
        assert_eq!(rows[0].created.as_deref(), Some("2026-11-30"));
        assert_eq!(rows[0].started.as_deref(), Some("2026-11-30"));
        assert_eq!(rows[0].due.as_deref(), Some("2026-11-18"));
        assert_eq!(rows[0].completed.as_deref(), Some("2026-11-30"));

        assert_eq!(rows[1].id, "m2");
        assert_eq!(rows[1].status, Status::Active);
        assert_eq!(rows[1].started.as_deref(), Some("2026-11-30"));
        assert_eq!(rows[1].due.as_deref(), Some("2026-12-07"));
        assert_eq!(rows[1].completed, None);

        assert_eq!(rows[2].id, "m3");
        assert_eq!(rows[2].status, Status::Planned);
        assert_eq!(rows[2].started, None);
        assert_eq!(rows[2].due.as_deref(), Some("2026-12-01"));

        let rendered = apply_milestones(raw, &rows);
        assert!(rendered.contains("Overview paragraph before milestones."));
        assert!(rendered.contains("Notes under milestones stay untouched."));
        assert!(rendered.contains("## Architecture\n\nSome architecture prose."));
        assert!(rendered.contains(
            "| m2 | Billing \\| export | active | 2026-11-30 | 2026-11-30 | 2026-12-07 | — |"
        ));

        // Round-trip is lossless.
        let reparsed = parse_markdown(&rendered);
        assert_eq!(reparsed, rows);
    }

    #[test]
    fn ignores_milestones_heading_inside_code_fence() {
        let raw = "# proj\n\n```markdown\n## Milestones\n\n| Milestone | Status |\n| --- | --- |\n| Fake | done |\n```\n";
        assert!(parse_markdown(raw).is_empty());

        let mut rows = vec![Milestone {
            id: String::new(),
            title: "Real milestone".into(),
            status: Status::Planned,
            created: None,
            started: None,
            due: None,
            completed: None,
        }];
        auto_populate(&mut rows, d(2026, 11, 30));
        let rendered = apply_milestones(raw, &rows);
        assert!(rendered.contains("| Fake | done |"), "code fence untouched");
        assert_eq!(parse_markdown(&rendered).len(), 1);
        assert_eq!(parse_markdown(&rendered)[0].title, "Real milestone");
    }

    #[test]
    fn page_write_normalization_protects_dates_and_preserves_omitted_table() {
        let initial = apply_milestones(
            "# proj\n\nIntro.\n",
            &[Milestone {
                id: "m1".into(),
                title: "First".into(),
                status: Status::Active,
                created: Some("2026-11-10".into()),
                started: Some("2026-11-12".into()),
                due: Some("2026-11-25".into()),
                completed: None,
            }],
        );

        // Agent rewrites prose and forgets to include ## Milestones: preserved!
        let (kept, preserved) = normalize_page_write(
            Some(&initial),
            "# proj\n\nUpdated intro.\n",
            d(2026, 11, 30),
        );
        assert!(preserved);
        assert!(kept.contains("Updated intro."));
        let rows = parse_markdown(&kept);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].created.as_deref(), Some("2026-11-10"));

        // Agent tries to alter Created/Started and flips m1 to done + adds a new row.
        let edited = "\
# proj

## Milestones

| ID | Milestone | Status | Created | Started | Due | Done |
| --- | --- | --- | --- | --- | --- | --- |
| m1 | First | done | 2026-01-01 | 2026-01-02 | 2026-11-25 | — |
| | Second | active | | | +5d | |
";
        let (normalized, preserved) = normalize_page_write(Some(&initial), edited, d(2026, 11, 30));
        assert!(!preserved);
        let rows = parse_markdown(&normalized);
        assert_eq!(rows.len(), 2);
        // Historical dates protected; Done stamped with today.
        assert_eq!(rows[0].created.as_deref(), Some("2026-11-10"));
        assert_eq!(rows[0].started.as_deref(), Some("2026-11-12"));
        assert_eq!(rows[0].completed.as_deref(), Some("2026-11-30"));
        // New row assigned m2 with today's dates and resolved +5d.
        assert_eq!(rows[1].id, "m2");
        assert_eq!(rows[1].created.as_deref(), Some("2026-11-30"));
        assert_eq!(rows[1].started.as_deref(), Some("2026-11-30"));
        assert_eq!(rows[1].due.as_deref(), Some("2026-12-05"));
    }

    #[test]
    fn removing_last_milestone_cleans_up_empty_section() {
        let initial = apply_milestones(
            "# proj\n\nOverview.\n",
            &[Milestone {
                id: "m1".into(),
                title: "Only one".into(),
                status: Status::Planned,
                created: Some("2026-11-30".into()),
                started: None,
                due: None,
                completed: None,
            }],
        );
        let cleaned = apply_milestones(&initial, &[]);
        assert_eq!(cleaned, "# proj\n\nOverview.\n");
    }
}
