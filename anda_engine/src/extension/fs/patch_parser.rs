//! Strict, bounded parser for the familiar apply_patch text format.

use anda_core::BoxError;

#[derive(Debug)]
pub(super) struct Patch {
    pub path: String,
    pub action: Action,
}
#[derive(Debug)]
pub(super) enum Action {
    Add(String),
    Delete,
    Update {
        destination: Option<String>,
        chunks: Vec<Chunk>,
    },
}
#[derive(Debug, Default)]
pub(super) struct Chunk {
    pub context: Option<String>,
    // For a zero-length unified-diff range, the old line number counts lines
    // *before* the insertion. Plain @@ insertions retain their append semantics.
    insert_after: Option<usize>,
    pub old: Vec<String>,
    pub new: Vec<String>,
    pub eof: bool,
}

pub(super) fn parse(text: &str) -> Result<Vec<Patch>, BoxError> {
    if text.len() > 1024 * 1024 {
        return Err("Patch exceeds 1 MiB".into());
    }
    // Whitespace around the envelope carries no meaning; lines inside it stay exact.
    let lines = text.trim().lines().collect::<Vec<_>>();
    if lines.first() != Some(&"*** Begin Patch") || lines.last() != Some(&"*** End Patch") {
        return Err("Expected *** Begin Patch and *** End Patch markers".into());
    }
    let mut index = 1;
    let mut patches = Vec::new();
    while index + 1 < lines.len() {
        let header = lines[index];
        index += 1;
        let (path, action) = if let Some(path) = header.strip_prefix("*** Add File: ") {
            let mut content = String::new();
            while index + 1 < lines.len() && !lines[index].starts_with("*** ") {
                content.push_str(
                    lines[index]
                        .strip_prefix('+')
                        .ok_or("Added lines must start with +")?,
                );
                content.push('\n');
                index += 1;
            }
            (path, Action::Add(content))
        } else if let Some(path) = header.strip_prefix("*** Delete File: ") {
            (path, Action::Delete)
        } else if let Some(path) = header.strip_prefix("*** Update File: ") {
            let destination = lines
                .get(index)
                .and_then(|line| line.strip_prefix("*** Move to: "))
                .map(str::to_owned);
            if destination.is_some() {
                index += 1;
            }
            let mut chunks = Vec::new();
            while index + 1 < lines.len() && lines[index].starts_with("@@") {
                let header = lines[index];
                index += 1;
                let mut chunk = Chunk::default();
                while index + 1 < lines.len()
                    && !lines[index].starts_with("@@")
                    && !lines[index].starts_with("*** ")
                {
                    let line = lines[index];
                    index += 1;
                    if line.is_empty() {
                        // An empty context line whose leading space was stripped.
                        chunk.old.push(String::new());
                        chunk.new.push(String::new());
                    } else if let Some(line) = line.strip_prefix(' ') {
                        chunk.old.push(line.to_owned());
                        chunk.new.push(line.to_owned());
                    } else if let Some(line) = line.strip_prefix('-') {
                        chunk.old.push(line.to_owned());
                    } else if let Some(line) = line.strip_prefix('+') {
                        chunk.new.push(line.to_owned());
                    } else {
                        return Err("Patch lines must start with a space, + or -".into());
                    }
                }
                if lines.get(index) == Some(&"*** End of File") {
                    chunk.eof = true;
                    index += 1;
                }
                if chunk.old.is_empty() && chunk.new.is_empty() {
                    return Err("Empty update chunk".into());
                }
                parse_hunk_header(header, &mut chunk)?;
                chunks.push(chunk);
                if chunks.len() > 256 {
                    return Err("Too many update chunks".into());
                }
            }
            if chunks.is_empty() {
                return Err("Update requires at least one @@ chunk".into());
            }
            (
                path,
                Action::Update {
                    destination,
                    chunks,
                },
            )
        } else {
            return Err(format!("Invalid patch header: {header}").into());
        };
        if path.is_empty() || path.len() > 4096 || path.contains('\0') {
            return Err("Invalid patch path".into());
        }
        patches.push(Patch {
            path: path.to_owned(),
            action,
        });
        if patches.len() > 32 {
            return Err("A patch may touch at most 32 source files".into());
        }
    }
    if patches.is_empty() {
        return Err("Patch contains no file changes".into());
    }
    Ok(patches)
}

/// Match exact line content, ignoring only line terminators. Ambiguity is an error.
pub(super) fn update(file_path: &str, text: &str, chunks: &[Chunk]) -> Result<String, BoxError> {
    let raw = text.split_inclusive('\n').take(200_001).collect::<Vec<_>>();
    if raw.len() > 200_000 {
        return Err(format!("{file_path}: patch file exceeds the 200000-line budget").into());
    }
    let lines = raw
        .iter()
        .map(|line| {
            line.strip_suffix('\n')
                .unwrap_or(line)
                .strip_suffix('\r')
                .unwrap_or(line.strip_suffix('\n').unwrap_or(line))
        })
        .collect::<Vec<_>>();
    let mut replacements = Vec::new();
    let mut cursor = 0;
    let mut projected = text.len();
    for (hunk_idx, chunk) in chunks.iter().enumerate() {
        let hunk_no = hunk_idx + 1;
        if let Some(context) = &chunk.context {
            let mut found = (cursor..lines.len())
                .filter(|&i| lines[i] == context)
                .collect::<Vec<_>>();
            // Fall back to trimmed-line matching when exact indentation differs,
            // still requiring a unique anchor.
            if found.is_empty() {
                let trimmed_ctx = context.trim();
                found = (cursor..lines.len())
                    .filter(|&i| lines[i].trim() == trimmed_ctx)
                    .collect::<Vec<_>>();
            }
            if found.is_empty() {
                return Err(format!(
                    "{file_path}, hunk #{hunk_no}: context header {context:?} not found after line {}",
                    cursor + 1
                )
                .into());
            }
            if found.len() > 1 {
                let matched = found
                    .iter()
                    .take(10)
                    .map(|i| (i + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "{file_path}, hunk #{hunk_no}: context header {context:?} is ambiguous (matched lines {matched}); include a more specific anchor or surrounding lines"
                )
                .into());
            }
            cursor = found[0] + 1;
        }
        let index = if chunk.old.is_empty() {
            let index = chunk.insert_after.unwrap_or(lines.len());
            if index < cursor || index > lines.len() || (chunk.eof && index != lines.len()) {
                return Err(format!(
                    "{file_path}, hunk #{hunk_no}: invalid insertion after line {index}; include exact surrounding lines"
                ).into());
            }
            index
        } else {
            if chunk.old.len() > lines.len() {
                return Err(format!(
                    "{file_path}, hunk #{hunk_no}: patch context was not found (hunk has {} lines, file has {})",
                    chunk.old.len(),
                    lines.len()
                )
                .into());
            }
            let found = (cursor..=lines.len() - chunk.old.len())
                .filter(|&start| {
                    (!chunk.eof || start + chunk.old.len() == lines.len())
                        && lines[start..start + chunk.old.len()]
                            .iter()
                            .zip(&chunk.old)
                            .all(|(a, b)| *a == b)
                })
                .take(10)
                .collect::<Vec<_>>();
            if found.is_empty() {
                let hint = nearest_hunk_hint(&lines[cursor..], cursor, &chunk.old);
                return Err(format!(
                    "{file_path}, hunk #{hunk_no}: patch context was not found after line {}{hint}",
                    cursor + 1
                )
                .into());
            }
            if found.len() > 1 {
                let matched = found
                    .iter()
                    .map(|i| (i + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "{file_path}, hunk #{hunk_no}: patch context is ambiguous (matched lines {matched}); include more exact surrounding lines"
                )
                .into());
            }
            found[0]
        };
        let ending = raw
            .get(index)
            .or_else(|| raw.last())
            .filter(|line| line.ends_with("\r\n"))
            .map_or("\n", |_| "\r\n");
        let mut replacement = chunk.new.join(ending);
        if !chunk.new.is_empty()
            && (index + chunk.old.len() < lines.len()
                || text.ends_with('\n')
                || chunk.old.is_empty())
        {
            replacement.push_str(ending);
        }
        if chunk.old.is_empty() && index == lines.len() && !text.is_empty() && !text.ends_with('\n')
        {
            replacement.insert_str(0, ending);
        }
        let removed: usize = raw[index..index + chunk.old.len()]
            .iter()
            .map(|line| line.len())
            .sum();
        projected = projected
            .saturating_sub(removed)
            .saturating_add(replacement.len());
        if projected as u64 > super::MAX_FILE_SIZE_BYTES {
            return Err(format!("{file_path}: patch result exceeds maximum file size").into());
        }
        replacements.push((index, chunk.old.len(), replacement));
        cursor = index + chunk.old.len();
    }
    let mut out = String::with_capacity(projected);
    let mut cursor = 0;
    for (index, count, replacement) in replacements {
        for line in &raw[cursor..index] {
            out.push_str(line);
        }
        out.push_str(&replacement);
        cursor = index + count;
    }
    for line in &raw[cursor..] {
        out.push_str(line);
    }
    Ok(out)
}

/// Parses an `@@` hunk header, tolerating standard unified-diff `@@ -a,b +c,d @@ [anchor]`
/// headers that models frequently emit alongside the `apply_patch` `@@ [anchor]` syntax.
fn parse_hunk_header(header: &str, chunk: &mut Chunk) -> Result<(), BoxError> {
    if header == "@@" {
        return Ok(());
    }
    let rest = header
        .strip_prefix("@@ ")
        .ok_or("Invalid patch context header")?;
    if rest.trim().is_empty() {
        return Ok(());
    }
    if let Some((range, trailing)) = rest.split_once(" @@")
        && is_unified_diff_range(range)
    {
        if chunk.old.is_empty() {
            let position = range
                .split_whitespace()
                .next()
                .and_then(|span| span.strip_prefix('-'))
                .and_then(|span| span.strip_suffix(",0"))
                .ok_or("Insertion requires a zero-length old range or exact context lines")?;
            chunk.insert_after = Some(position.parse()?);
        }
        let anchor = trailing.trim();
        chunk.context = (!anchor.is_empty()).then(|| anchor.to_owned());
    } else {
        chunk.context = Some(rest.to_owned());
    }
    Ok(())
}

fn is_unified_diff_range(range: &str) -> bool {
    let mut parts = range.split_whitespace();
    let (Some(old_part), Some(new_part), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let valid_span = |part: &str, prefix: char| {
        part.strip_prefix(prefix).is_some_and(|span| {
            let mut nums = span.split(',');
            let first = nums
                .next()
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
            let second = match nums.next() {
                Some(n) => !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()),
                None => true,
            };
            first && second && nums.next().is_none()
        })
    };
    valid_span(old_part, '-') && valid_span(new_part, '+')
}

fn nearest_hunk_hint(lines: &[&str], cursor: usize, old: &[String]) -> String {
    let Some(needle) = old.iter().map(|s| s.trim()).find(|s| !s.is_empty()) else {
        return String::new();
    };
    let mut hints = Vec::new();
    for (offset, line) in lines.iter().enumerate() {
        if line.trim() == needle {
            hints.push(format!("L{}: {}", cursor + offset + 1, line));
            if hints.len() >= 3 {
                break;
            }
        }
    }
    if hints.is_empty() {
        String::new()
    } else {
        format!(
            "; nearest trimmed match(es): [{}] (check exact indentation/context)",
            hints.join(" | ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn chunks(patch: &str) -> Vec<Chunk> {
        let mut parsed = parse(&format!(
            "*** Begin Patch\n*** Update File: file\n{patch}\n*** End Patch"
        ))
        .unwrap();
        match parsed.remove(0).action {
            Action::Update { chunks, .. } => chunks,
            _ => unreachable!(),
        }
    }

    #[test]
    fn updates_preserve_missing_newline_and_match_eof_exactly() {
        assert_eq!(
            update("file", "before", &chunks("@@\n-before\n+after")).unwrap(),
            "after"
        );
        assert_eq!(
            update(
                "file",
                "same\nother\nsame\n",
                &chunks("@@\n-same\n+last\n*** End of File")
            )
            .unwrap(),
            "same\nother\nlast\n"
        );
        let err = update("file", "    indented\n", &chunks("@@\n-indented\n+wrong")).unwrap_err();
        assert!(err.to_string().contains("file, hunk #1"));
        assert!(err.to_string().contains("L1:"));
        assert_eq!(
            update("file", "a\r\nb\r\n", &chunks("@@\n a\n-b\n+c")).unwrap(),
            "a\r\nc\r\n"
        );
    }

    #[test]
    fn pure_unified_insertions_respect_the_declared_position() {
        assert_eq!(
            update("file", "one\ntwo\n", &chunks("@@ -1,0 +2 @@\n+middle")).unwrap(),
            "one\nmiddle\ntwo\n"
        );
        assert_eq!(
            update("file", "one\ntwo", &chunks("@@ -0,0 +1 @@\n+first")).unwrap(),
            "first\none\ntwo"
        );
        assert!(update("file", "one\n", &chunks("@@ -2,0 +3 @@\n+bad")).is_err());
    }

    #[test]
    fn tolerates_unified_diff_hunk_headers_and_trimmed_context_anchors() {
        let src = "fn keep() {}\n    fn target() {\n        old();\n    }\n";
        assert_eq!(
            update(
                "src/lib.rs",
                src,
                &chunks("@@ -2,3 +2,3 @@ fn target() {\n-        old();\n+        new();")
            )
            .unwrap(),
            "fn keep() {}\n    fn target() {\n        new();\n    }\n"
        );
        assert_eq!(
            update(
                "src/lib.rs",
                src,
                &chunks("@@ -2,3 +2,3 @@\n-        old();\n+        new();")
            )
            .unwrap(),
            "fn keep() {}\n    fn target() {\n        new();\n    }\n"
        );
        // Trailing whitespace after `@@` is treated as an empty header, not a blank-line anchor.
        assert_eq!(
            update("src/lib.rs", "a\n\n\nb\n", &chunks("@@   \n-b\n+c")).unwrap(),
            "a\n\n\nc\n"
        );
    }

    #[test]
    fn blank_context_lines_and_envelope_whitespace_are_accepted() {
        assert_eq!(
            update("file", "a\n\nb\n", &chunks("@@\n a\n\n-b\n+c")).unwrap(),
            "a\n\nc\n"
        );
        assert!(parse("\n*** Begin Patch\n*** Delete File: file\n*** End Patch\n\n").is_ok());
    }
}
