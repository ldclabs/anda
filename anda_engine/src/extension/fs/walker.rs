//! Workspace-safe file walking, brace expansion, and `.gitignore` filtering.

use glob::{MatchOptions, Pattern};
use std::path::{Path, PathBuf};

/// Maximum brace expansions allowed for a single glob pattern.
const MAX_BRACE_EXPANSIONS: usize = 64;

/// Expands non-nested or nested `{a,b,c}` brace alternatives in a glob pattern.
///
/// Unmatched braces or expansions exceeding [`MAX_BRACE_EXPANSIONS`] return the
/// original pattern unchanged so hostile patterns cannot blow up memory or CPU.
pub(crate) fn expand_braces(pattern: &str) -> Vec<String> {
    let mut results = vec![pattern.to_string()];
    loop {
        let mut expanded_any = false;
        let mut next = Vec::new();
        for current in &results {
            if let Some((prefix, body, suffix)) = find_innermost_brace(current) {
                let alternatives = split_brace_alternatives(body);
                if alternatives.len() >= 2 {
                    if next.len().saturating_add(alternatives.len()) > MAX_BRACE_EXPANSIONS {
                        return vec![pattern.to_string()];
                    }
                    for alt in alternatives {
                        next.push(format!("{prefix}{alt}{suffix}"));
                    }
                    expanded_any = true;
                    continue;
                }
            }
            next.push(current.clone());
        }
        results = next;
        if !expanded_any {
            break;
        }
    }
    results
}

fn find_innermost_brace(input: &str) -> Option<(&str, &str, &str)> {
    let mut last_open: Option<usize> = None;
    let mut chars = input.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '\\' => {
                // Skip escaped character.
                let _ = chars.next();
            }
            '{' => last_open = Some(idx),
            '}' => {
                if let Some(open) = last_open {
                    return Some((&input[..open], &input[open + 1..idx], &input[idx + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn split_brace_alternatives(body: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut chars = body.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '\\' => {
                let _ = chars.next();
            }
            ',' => {
                parts.push(&body[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(&body[start..]);
    parts
}

/// A single compiled `.gitignore` rule scoped to the directory where it was defined.
#[derive(Debug, Clone)]
struct IgnoreRule {
    /// Directory relative to workspace root (empty for workspace root `.gitignore`).
    base_rel: String,
    negated: bool,
    dir_only: bool,
    anchored: bool,
    patterns: Vec<Pattern>,
}

/// Stack of `.gitignore` rules loaded from a workspace directory hierarchy.
#[derive(Debug, Clone, Default)]
pub(crate) struct GitIgnoreMatcher {
    rules: Vec<IgnoreRule>,
}

impl GitIgnoreMatcher {
    /// Loads a `.gitignore` file from `dir` (whose workspace-relative path is `base_rel`).
    pub(crate) fn load_dir(&mut self, dir: &Path, base_rel: &str) {
        let gitignore_path = dir.join(".gitignore");
        let Ok(meta) = std::fs::symlink_metadata(&gitignore_path) else {
            return;
        };
        if !meta.file_type().is_file() || meta.len() > 256 * 1024 {
            return;
        }
        let Ok(bytes) = super::access::read_bounded(&gitignore_path, 256 * 1024) else {
            return;
        };
        let Ok(content) = std::str::from_utf8(&bytes) else {
            return;
        };
        for raw_line in content.lines() {
            if let Some(rule) = parse_gitignore_line(raw_line, base_rel) {
                self.rules.push(rule);
            }
        }
    }

    /// Returns whether `rel_path` (normalized with `/`, relative to workspace root) is ignored.
    pub(crate) fn is_ignored(&self, rel_path: &str, is_dir: bool) -> bool {
        let rel = rel_path.trim_matches('/');
        if rel.is_empty() {
            return false;
        }
        // `.git` is always ignored by default.
        if rel.split('/').any(|part| part == ".git") {
            return true;
        }

        let mut ignored = false;
        let opts = MatchOptions {
            case_sensitive: !cfg!(windows),
            require_literal_separator: true,
            require_literal_leading_dot: false,
        };
        for rule in &self.rules {
            if rule.dir_only && !is_dir {
                continue;
            }
            let scoped = if rule.base_rel.is_empty() {
                rel
            } else if let Some(rest) = rel.strip_prefix(&rule.base_rel) {
                let Some(rest) = rest.strip_prefix('/') else {
                    continue;
                };
                rest
            } else {
                continue;
            };

            let matched = if rule.anchored {
                rule.patterns.iter().any(|p| p.matches_with(scoped, opts))
            } else {
                let basename = scoped.rsplit('/').next().unwrap_or(scoped);
                rule.patterns
                    .iter()
                    .any(|p| p.matches_with(basename, opts) || p.matches_with(scoped, opts))
            };

            if matched {
                ignored = !rule.negated;
            }
        }
        ignored
    }

    /// Returns whether any ancestor directory of `rel_path` (or `rel_path` itself) is ignored.
    pub(crate) fn is_path_or_ancestor_ignored(&self, rel_path: &str, is_dir: bool) -> bool {
        let rel = rel_path.trim_matches('/');
        if rel.is_empty() {
            return false;
        }
        let mut prefix = String::new();
        let parts: Vec<&str> = rel.split('/').collect();
        for (i, part) in parts.iter().enumerate() {
            if i > 0 {
                prefix.push('/');
            }
            prefix.push_str(part);
            let segment_is_dir = if i + 1 < parts.len() { true } else { is_dir };
            if self.is_ignored(&prefix, segment_is_dir) {
                return true;
            }
        }
        false
    }
}

fn parse_gitignore_line(raw: &str, base_rel: &str) -> Option<IgnoreRule> {
    let line = raw.strip_suffix('\r').unwrap_or(raw);
    let trimmed_end = line.trim_end_matches([' ', '\t']);
    if trimmed_end.is_empty() || trimmed_end.starts_with('#') {
        return None;
    }

    let (negated, rest) = match trimmed_end.strip_prefix('!') {
        Some(rest) => (true, rest),
        None => (false, trimmed_end),
    };
    let rest = if rest.starts_with("\\#") || rest.starts_with("\\!") {
        &rest[1..]
    } else {
        rest
    };

    let (dir_only, rest) = match rest.strip_suffix('/') {
        Some(rest) => (true, rest),
        None => (false, rest),
    };
    if rest.is_empty() {
        return None;
    }

    let (leading_slash, rest) = match rest.strip_prefix('/') {
        Some(rest) => (true, rest),
        None => (false, rest),
    };
    if rest.is_empty() {
        return None;
    }

    let anchored = leading_slash || rest.contains('/');
    let mut patterns = Vec::new();
    for variant in expand_double_star_variants(rest) {
        if let Ok(pat) = Pattern::new(&variant) {
            patterns.push(pat);
        }
    }
    if patterns.is_empty() {
        return None;
    }

    Some(IgnoreRule {
        base_rel: base_rel.trim_matches('/').to_string(),
        negated,
        dir_only,
        anchored,
        patterns,
    })
}

/// Expands `**/` zero-directory variants so `glob::Pattern` with `require_literal_separator`
/// matches zero-segment paths (`**/foo` -> `foo`, `src/**/*.ts` -> `src/*.ts`).
fn expand_double_star_variants(pattern: &str) -> Vec<String> {
    const MAX_VARIANTS: usize = 16;
    let mut variants = vec![pattern.to_string()];
    let mut idx = 0;
    while idx < variants.len() && variants.len() < MAX_VARIANTS {
        let current = variants[idx].clone();
        idx += 1;
        if let Some(stripped) = current.strip_prefix("**/")
            && !stripped.is_empty()
            && !variants.iter().any(|v| v == stripped)
            && variants.len() < MAX_VARIANTS
        {
            variants.push(stripped.to_string());
        }
        if let Some(pos) = current.find("/**/") {
            let collapsed = format!("{}/{}", &current[..pos], &current[pos + 4..]);
            if !variants.iter().any(|v| v == &collapsed) && variants.len() < MAX_VARIANTS {
                variants.push(collapsed);
            }
        }
        if let Some(stripped) = current.strip_suffix("/**")
            && !stripped.is_empty()
            && !variants.iter().any(|v| v == stripped)
            && variants.len() < MAX_VARIANTS
        {
            variants.push(stripped.to_string());
        }
    }
    variants
}

/// Checks whether a normalized workspace-relative path matches any compiled glob pattern.
pub(crate) fn compile_relative_globs(pattern: &str) -> Result<Vec<Pattern>, String> {
    let mut compiled = Vec::new();
    for expanded in expand_braces(pattern.trim()) {
        let normalized = expanded.replace('\\', "/");
        let normalized = normalized.strip_prefix("./").unwrap_or(&normalized);
        let pat = Pattern::new(normalized)
            .map_err(|err| format!("Invalid glob pattern {expanded:?}: {err}"))?;
        compiled.push(pat);
        for variant in expand_double_star_variants(normalized).into_iter().skip(1) {
            if let Ok(alt) = Pattern::new(&variant) {
                compiled.push(alt);
            }
        }
    }
    Ok(compiled)
}

pub(crate) fn matches_any_glob(patterns: &[Pattern], rel_path: &str) -> bool {
    let opts = MatchOptions {
        case_sensitive: !cfg!(windows),
        require_literal_separator: true,
        require_literal_leading_dot: false,
    };
    let basename = rel_path.rsplit('/').next().unwrap_or(rel_path);
    patterns.iter().any(|pat| {
        if pat.as_str().contains('/') {
            pat.matches_with(rel_path, opts)
        } else {
            pat.matches_with(basename, opts) || pat.matches_with(rel_path, opts)
        }
    })
}

/// Matches a workspace-relative path against root-anchored glob patterns (`search_file` semantics).
pub(crate) fn matches_anchored_glob(patterns: &[Pattern], rel_path: &str) -> bool {
    let opts = MatchOptions {
        case_sensitive: !cfg!(windows),
        require_literal_separator: true,
        require_literal_leading_dot: false,
    };
    patterns.iter().any(|pat| pat.matches_with(rel_path, opts))
}

/// Loads `.gitignore` rules along the ancestor directories from `workspace` down to `dir`.
pub(crate) fn load_gitignore_for_dir(workspace: &Path, dir: &Path) -> GitIgnoreMatcher {
    let mut matcher = GitIgnoreMatcher::default();
    let Ok(rel) = dir.strip_prefix(workspace) else {
        matcher.load_dir(workspace, "");
        return matcher;
    };
    matcher.load_dir(workspace, "");
    let mut current = workspace.to_path_buf();
    let mut rel_str = String::new();
    for component in rel.components() {
        current.push(component.as_os_str());
        if !rel_str.is_empty() {
            rel_str.push('/');
        }
        rel_str.push_str(&component.as_os_str().to_string_lossy());
        matcher.load_dir(&current, &rel_str);
    }
    matcher
}

/// Returns whether a glob pattern explicitly references a dot-prefixed component (such as `.git/`).
pub(crate) fn pattern_mentions_dot_dir(pattern: &str) -> bool {
    pattern
        .replace('\\', "/")
        .split('/')
        .any(|segment| segment.starts_with('.') && segment != "." && segment != "..")
}

/// One entry visited while walking a workspace directory tree.
pub(crate) struct WalkedEntry {
    pub(crate) resolved_path: Option<PathBuf>,
    pub(crate) rel_path: String,
    pub(crate) is_dir: bool,
    pub(crate) is_file: bool,
}

/// Options configuring workspace directory traversal in [`collect_workspace_entries`].
pub(crate) struct WalkOptions<'a> {
    pub(crate) start_rel_override: Option<&'a str>,
    pub(crate) include_ignored: bool,
    pub(crate) max_dir_slashes: Option<usize>,
    pub(crate) max_scanned: usize,
}

/// Walks files and directories under `start_dir` (inside `resolved_workspace`), pruning
/// `.git` and `.gitignore`-matched directories before descending, loading nested `.gitignore`
/// files, and skipping symlinks whose targets escape `resolved_workspace`.
pub(crate) fn collect_workspace_entries<F>(
    resolved_workspace: &Path,
    start_dir: &Path,
    options: WalkOptions<'_>,
    cancellation: &anda_core::CancellationToken,
    mut on_entry: F,
) -> Result<bool, String>
where
    F: FnMut(WalkedEntry) -> Result<bool, String>,
{
    let WalkOptions {
        start_rel_override,
        include_ignored,
        max_dir_slashes,
        max_scanned,
    } = options;
    let initial_matcher = if include_ignored {
        GitIgnoreMatcher::default()
    } else {
        load_gitignore_for_dir(resolved_workspace, start_dir)
    };
    let mut stack: Vec<(PathBuf, String, GitIgnoreMatcher)> = Vec::new();
    let start_rel = match start_rel_override {
        Some(rel) => rel.trim_matches('/').to_string(),
        None => start_dir
            .strip_prefix(resolved_workspace)
            .ok()
            .filter(|rel| !rel.as_os_str().is_empty())
            .map(super::normalize_relative_path)
            .unwrap_or_default(),
    };
    stack.push((start_dir.to_path_buf(), start_rel, initial_matcher));

    let mut scanned = 0usize;
    let mut visited_dirs = std::collections::HashSet::new();
    if let Ok(canon) = std::fs::canonicalize(start_dir) {
        visited_dirs.insert(canon);
    }

    while let Some((dir, rel_dir, matcher)) = stack.pop() {
        if cancellation.is_cancelled() {
            return Err("search cancelled".to_string());
        }
        let Ok(read_dir) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = read_dir.filter_map(Result::ok).collect();
        entries.sort_by_key(|entry| entry.file_name());

        let mut subdirs = Vec::new();
        for entry in entries {
            scanned += 1;
            if scanned > max_scanned {
                return Ok(true);
            }
            if cancellation.is_cancelled() {
                return Err("search cancelled".to_string());
            }

            let path = entry.path();
            let file_name = entry.file_name().to_string_lossy().into_owned();
            let rel_path = if rel_dir.is_empty() {
                file_name
            } else {
                format!("{rel_dir}/{file_name}")
            };

            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let is_symlink = file_type.is_symlink();
            let (resolved_path, is_dir, is_file) = if is_symlink {
                match std::fs::canonicalize(&path) {
                    Ok(resolved) => {
                        if super::ensure_path_in_workspace(resolved_workspace, &resolved).is_err() {
                            continue;
                        }
                        let Ok(meta) = std::fs::metadata(&resolved) else {
                            continue;
                        };
                        (Some(resolved), meta.is_dir(), meta.is_file())
                    }
                    // Dangling symlink inside workspace: cannot leak an external target,
                    // exposed only to entry callers (never descended into or read as a file).
                    Err(_) => (None, false, false),
                }
            } else {
                (Some(path.clone()), file_type.is_dir(), file_type.is_file())
            };

            if !include_ignored && matcher.is_ignored(&rel_path, is_dir) {
                continue;
            }

            let descend_target = resolved_path.clone();
            if !on_entry(WalkedEntry {
                resolved_path,
                rel_path: rel_path.clone(),
                is_dir,
                is_file,
            })? {
                return Ok(false);
            }

            if is_dir
                && max_dir_slashes.is_none_or(|limit| rel_path.matches('/').count() < limit)
                && let Some(target_path) = descend_target
            {
                let Ok(canon) = std::fs::canonicalize(&target_path) else {
                    continue;
                };
                if super::ensure_path_in_workspace(resolved_workspace, &canon).is_err()
                    || !visited_dirs.insert(canon)
                {
                    continue;
                }
                let mut child_matcher = matcher.clone();
                if !include_ignored {
                    child_matcher.load_dir(&target_path, &rel_path);
                }
                subdirs.push((target_path, rel_path, child_matcher));
            }
        }

        // Push in reverse so stack pop visits directories in alphabetical order.
        for subdir in subdirs.into_iter().rev() {
            stack.push(subdir);
        }
    }

    Ok(false)
}

/// Walks files under `start_dir` (inside `resolved_workspace`), skipping symlinks escaping
/// `resolved_workspace` and respecting `.gitignore` unless `include_ignored` is true.
pub(crate) fn collect_workspace_files<F>(
    resolved_workspace: &Path,
    start_dir: &Path,
    include_ignored: bool,
    max_scanned: usize,
    cancellation: &anda_core::CancellationToken,
    mut on_file: F,
) -> Result<bool, String>
where
    F: FnMut(PathBuf, String) -> Result<bool, String>,
{
    collect_workspace_entries(
        resolved_workspace,
        start_dir,
        WalkOptions {
            start_rel_override: None,
            include_ignored,
            max_dir_slashes: None,
            max_scanned,
        },
        cancellation,
        |entry| {
            if entry.is_file
                && let Some(target_path) = entry.resolved_path
            {
                on_file(target_path, entry.rel_path)
            } else {
                Ok(true)
            }
        },
    )
}
