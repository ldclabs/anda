//! Bounded model-facing output, independent of process capture and log retention.

use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Default combined stdout/stderr budget for the session shell tools.
pub const DEFAULT_OUTPUT_BYTES: usize = 32 * 1024;

/// A bounded text preview with explicit omission metadata.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct OutputPreview {
    /// Text retaining both the beginning and end when truncated.
    pub text: String,
    /// Bytes omitted from the supplied decoded text.
    pub omitted_bytes: usize,
}

/// Limits decoded text without splitting grapheme clusters.
///
/// Uses a tail-weighted split (25% head / 75% tail) because build, test, and
/// command diagnostics overwhelmingly appear at the end of output, and aligns
/// cuts to line boundaries when possible. The omission marker counts against
/// the budget; very small budgets may contain only a marker.
pub fn preview_output(text: &str, max_bytes: usize) -> OutputPreview {
    if text.len() <= max_bytes {
        return OutputPreview {
            text: text.to_owned(),
            omitted_bytes: 0,
        };
    }
    const MARKER: &str = "\n... [output omitted] ...\n";
    if max_bytes < MARKER.len() {
        return OutputPreview {
            text: MARKER[..max_bytes].to_owned(),
            omitted_bytes: text.len(),
        };
    }
    let available = max_bytes - MARKER.len();
    // Keep 25% head (command header/initial error) and 75% tail (final diagnostics),
    // ensuring at least 1/4 budget for head when small budgets need both sides.
    let head_target = (available / 4).max(available.min(32) / 2);
    let mut head = crate::grapheme_safe_cutoff(text, head_target);
    if let Some(nl) = text[..head].rfind('\n')
        && nl >= head / 2
    {
        head = nl;
    }

    let tail_budget = available.saturating_sub(head);
    let mut tail = text.len();
    for (index, _) in text.grapheme_indices(true).rev() {
        if text.len() - index > tail_budget {
            break;
        }
        tail = index;
    }
    if tail < text.len()
        && let Some(rel_nl) = text[tail..].find('\n')
        && rel_nl + 1 < (text.len() - tail) / 2
    {
        tail += rel_nl + 1;
    }

    OutputPreview {
        text: format!("{}{MARKER}{}", &text[..head], &text[tail..]),
        omitted_bytes: tail.saturating_sub(head),
    }
}

/// Strips ANSI terminal escape sequences (CSI, OSC, 2-byte ESC) and folds
/// carriage-return (`\r`) progress-bar overwrites into clean plain text for
/// model consumption while preserving normal line breaks.
pub fn sanitize_terminal_output(text: &str) -> String {
    if !text.contains('\x1b') && !text.contains('\r') {
        return text.to_owned();
    }

    let mut stripped = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    // CSI sequence ends with a final byte in 0x40..=0x7E.
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    // OSC sequence ends with BEL (\x07) or ST (\x1b\\).
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        stripped.push(ch);
    }

    if !stripped.contains('\r') {
        return stripped;
    }

    let mut out = String::with_capacity(stripped.len());
    let mut line = String::new();
    let mut chars = stripped.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                    out.push_str(&line);
                    out.push('\n');
                    line.clear();
                } else {
                    // In-place carriage return (e.g. progress bar overwrite).
                    line.clear();
                }
            }
            '\n' => {
                out.push_str(&line);
                out.push('\n');
                line.clear();
            }
            _ => line.push(ch),
        }
    }
    out.push_str(&line);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_keeps_error_tail_and_respects_every_budget() {
        let text = format!("START{}FAILED", "👩‍💻e\u{301}".repeat(100));
        for budget in 0..text.len() {
            let preview = preview_output(&text, budget);
            assert!(preview.text.len() <= budget);
            assert!(preview.omitted_bytes > 0);
        }
        let preview = preview_output(&text, 100);
        assert!(preview.text.starts_with("START"));
        assert!(preview.text.ends_with("FAILED"));
        assert!(!preview.text.contains('\u{fffd}'));
    }

    #[test]
    fn preview_prefers_tail_and_aligns_line_boundaries() {
        let lines: String = (1..=200).map(|i| format!("line-{i:03}\n")).collect();
        let preview = preview_output(&lines, 300);
        assert!(preview.text.len() <= 300);
        assert!(preview.text.starts_with("line-001\n"));
        assert!(preview.text.ends_with("line-200\n"));
        let (head, tail) = preview
            .text
            .split_once("\n... [output omitted] ...\n")
            .unwrap();
        assert!(tail.len() > head.len(), "tail should receive larger budget");
    }

    #[test]
    fn sanitize_terminal_output_strips_ansi_and_collapses_progress_cr() {
        let raw = "\x1b[32mCompiling\x1b[0m foo\r\nDownloading 10%\rDownloading 50%\rDownloading 100%\n\x1b]0;title\x07done\n";
        assert_eq!(
            sanitize_terminal_output(raw),
            "Compiling foo\nDownloading 100%\ndone\n"
        );
    }
}
