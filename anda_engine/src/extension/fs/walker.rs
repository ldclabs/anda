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
        let Ok(bytes) = super::access::read_searchable(&gitignore_path, 256 * 1024) else {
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

/// Compiled workspace-relative glob alternatives, shared by both search tools.
///
/// A bare name pattern (no `/`, such as `*.rs`) matches entry names at any depth.
/// A pattern with a `/`, including a leading `./`, is anchored at the workspace root.
#[derive(Debug, Clone)]
pub(crate) struct RelativeGlobs {
    patterns: Vec<(Pattern, bool)>,
}

impl RelativeGlobs {
    /// Compiles every brace alternative of `pattern`.
    pub(crate) fn compile(pattern: &str) -> Result<Self, String> {
        let mut patterns = Vec::new();
        for expanded in expand_braces(pattern.trim()) {
            Self::compile_alternative(&expanded, is_bare_name_pattern(&expanded), &mut patterns)?;
        }
        Ok(Self { patterns })
    }

    /// Compiles one brace-free alternative whose anchoring the caller already decided.
    pub(crate) fn compile_one(pattern: &str, any_depth: bool) -> Result<Self, String> {
        let mut patterns = Vec::new();
        Self::compile_alternative(pattern, any_depth, &mut patterns)?;
        Ok(Self { patterns })
    }

    fn compile_alternative(
        pattern: &str,
        any_depth: bool,
        patterns: &mut Vec<(Pattern, bool)>,
    ) -> Result<(), String> {
        let normalized = pattern.replace('\\', "/");
        let normalized = normalized.strip_prefix("./").unwrap_or(&normalized);
        let compiled = Pattern::new(normalized)
            .map_err(|err| format!("Invalid glob pattern {pattern:?}: {err}"))?;
        patterns.push((compiled, any_depth));
        for variant in expand_double_star_variants(normalized).into_iter().skip(1) {
            if let Ok(variant) = Pattern::new(&variant) {
                patterns.push((variant, false));
            }
        }
        Ok(())
    }

    /// Whether a normalized workspace-relative path matches any alternative.
    pub(crate) fn matches(&self, rel_path: &str) -> bool {
        let opts = MatchOptions {
            case_sensitive: !cfg!(windows),
            require_literal_separator: true,
            require_literal_leading_dot: false,
        };
        let name = rel_path.rsplit('/').next().unwrap_or(rel_path);
        self.patterns.iter().any(|(pattern, any_depth)| {
            pattern.matches_with(rel_path, opts) || (*any_depth && pattern.matches_with(name, opts))
        })
    }
}

/// Whether a brace-free pattern names entries without saying where they are.
pub(crate) fn is_bare_name_pattern(pattern: &str) -> bool {
    !pattern.contains(['/', '\\'])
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
    /// Excluded by an ignore rule. Ignored directories are reported but never entered.
    pub(crate) ignored: bool,
}

/// Entries a search left out because of ignore rules, so an empty result is not
/// mistaken for proof of absence.
#[derive(Debug, Default)]
pub(crate) struct IgnoredEntries {
    // Several roots or brace alternatives can visit the same entry.
    seen: std::collections::HashSet<String>,
    examples: Vec<String>,
}

impl IgnoredEntries {
    const MAX_EXAMPLES: usize = 3;

    pub(crate) fn record(&mut self, rel_path: &str, is_dir: bool) {
        // Git's own directory is in nearly every workspace and is never the answer.
        if rel_path == ".git" || rel_path.ends_with("/.git") {
            return;
        }
        if self.seen.insert(rel_path.to_string()) && self.examples.len() < Self::MAX_EXAMPLES {
            self.examples
                .push(format!("{rel_path}{}", if is_dir { "/" } else { "" }));
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.seen.len()
    }

    /// A one-line note for empty results, or `None` when nothing was left out.
    pub(crate) fn note(&self) -> Option<String> {
        let count = self.count();
        (count > 0).then(|| {
            format!(
                "Not searched: {} ignored {} ({}{}). Name one in the path or pattern, or set include_ignored=true, to search it.",
                count,
                if count == 1 { "entry" } else { "entries" },
                self.examples.join(", "),
                if count > self.examples.len() {
                    ", ..."
                } else {
                    ""
                },
            )
        })
    }
}

/// Options configuring workspace directory traversal in [`collect_workspace_entries`].
pub(crate) struct WalkOptions<'a> {
    pub(crate) start_rel_override: Option<&'a str>,
    pub(crate) include_ignored: bool,
    pub(crate) max_dir_slashes: Option<usize>,
    pub(crate) max_scanned: usize,
}

/// Walks files and directories under `start_dir` (inside `resolved_workspace`), reporting
/// `.git` and `.gitignore`-matched entries as ignored without descending into them, loading
/// nested `.gitignore` files, and skipping symlinks whose targets escape `resolved_workspace`.
/// `start_dir` itself is always walked, even when an ignore rule matches it.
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

            let ignored = !include_ignored && matcher.is_ignored(&rel_path, is_dir);
            let descend_target = resolved_path.clone();
            if !on_entry(WalkedEntry {
                resolved_path,
                rel_path: rel_path.clone(),
                is_dir,
                is_file,
                ignored,
            })? {
                return Ok(false);
            }
            if ignored {
                continue;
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
