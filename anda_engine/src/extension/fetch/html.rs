//! Lightweight, bounded HTML-to-Markdown and plain-text extraction for web fetches.
//!
//! Strips non-content elements (`<script>`, `<style>`, `<noscript>`, `<template>`,
//! `<svg>`, HTML comments) and converts structural HTML into compact Markdown or
//! plain text so agents spend context budget on readable content rather than raw
//! markup boilerplate.

/// Extracts readable Markdown (or plain text when `markdown == false`) from raw HTML.
pub(crate) fn extract_html(html: &str, markdown: bool) -> String {
    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut out = String::with_capacity(len.min(64 * 1024));
    let mut title = String::new();
    let mut in_title = false;
    let mut in_pre = false;
    let mut link_href: Option<String> = None;
    let mut link_text = String::new();

    while i < len {
        if bytes[i] == b'<'
            && !bytes
                .get(i + 1)
                .is_some_and(|b| b.is_ascii_alphabetic() || matches!(b, b'/' | b'!' | b'?'))
        {
            // A comparison such as "x < 10" is text, including in code samples.
            if in_title {
                title.push('<');
            } else if link_href.is_some() {
                link_text.push('<');
            } else {
                out.push('<');
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'<' {
            // HTML comment: <!-- ... -->
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                } else {
                    break;
                }
            }

            // Find closing '>' respecting quoted attribute values.
            let Some(tag_end) = find_tag_end(html, i) else {
                break;
            };
            let raw_tag = html[i + 1..tag_end].trim();
            i = tag_end + 1;

            if raw_tag.is_empty() || raw_tag.starts_with('!') || raw_tag.starts_with('?') {
                continue;
            }

            let is_closing = raw_tag.starts_with('/');
            let is_self_closing = !is_closing && raw_tag.ends_with('/');
            let tag_body = raw_tag.trim_start_matches('/').trim_end_matches('/').trim();
            let tag_name_end = tag_body
                .find(|c: char| c.is_ascii_whitespace() || c == '/')
                .unwrap_or(tag_body.len());
            let tag_name = tag_body[..tag_name_end].to_ascii_lowercase();
            let attrs = &tag_body[tag_name_end..];

            if !is_closing
                && matches!(
                    tag_name.as_str(),
                    "script" | "style" | "noscript" | "template" | "svg"
                )
            {
                if is_self_closing {
                    continue;
                }
                let close_pat = format!("</{tag_name}");
                let mut search_from = i;
                let mut found_end = None;
                while let Some(pos) = find_ascii_case_insensitive(&html[search_from..], &close_pat)
                {
                    let after_close = search_from + pos + close_pat.len();
                    let next_byte = bytes.get(after_close).copied();
                    if matches!(next_byte, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/')) {
                        if let Some(gt) = html[after_close..].find('>') {
                            found_end = Some(after_close + gt + 1);
                        }
                        break;
                    }
                    search_from = after_close;
                }
                if let Some(next_i) = found_end {
                    i = next_i;
                } else {
                    break;
                }
                continue;
            }

            match tag_name.as_str() {
                "title" => {
                    in_title = !is_closing;
                }
                "pre" => {
                    flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                    if !is_closing {
                        ensure_blank_line(&mut out);
                        if markdown {
                            out.push_str("```\n");
                        }
                        in_pre = true;
                    } else if in_pre {
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        if markdown {
                            out.push_str("```\n\n");
                        } else {
                            out.push('\n');
                        }
                        in_pre = false;
                    }
                }
                "code" if !in_pre && markdown => {
                    let target = if link_href.is_some() {
                        &mut link_text
                    } else {
                        &mut out
                    };
                    target.push('`');
                }
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                    flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                    if !is_closing {
                        ensure_blank_line(&mut out);
                        if markdown {
                            let level = tag_name.as_bytes()[1].saturating_sub(b'0') as usize;
                            for _ in 0..level {
                                out.push('#');
                            }
                            out.push(' ');
                        }
                    } else {
                        ensure_blank_line(&mut out);
                    }
                }
                "p" | "div" | "section" | "article" | "main" | "header" | "footer" | "aside"
                | "nav" | "blockquote" | "table" | "ul" | "ol" | "dl" => {
                    flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                    if tag_name == "blockquote" && !is_closing && markdown {
                        ensure_newline(&mut out);
                        out.push_str("> ");
                    } else if matches!(tag_name.as_str(), "p" | "article" | "section" | "table") {
                        ensure_blank_line(&mut out);
                    } else {
                        ensure_newline(&mut out);
                    }
                }
                "br" => {
                    if link_href.is_some() {
                        link_text.push(' ');
                    } else {
                        out.push('\n');
                    }
                }
                "hr" => {
                    flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                    ensure_blank_line(&mut out);
                    if markdown {
                        out.push_str("---\n\n");
                    }
                }
                "li" => {
                    flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                    if !is_closing {
                        ensure_newline(&mut out);
                        out.push_str("- ");
                    } else {
                        ensure_newline(&mut out);
                    }
                }
                "tr" => {
                    flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                    ensure_newline(&mut out);
                }
                "td" | "th" => {
                    flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                    if !is_closing
                        && !out.is_empty()
                        && !out.ends_with('\n')
                        && !out.ends_with("| ")
                    {
                        out.push_str(" | ");
                    }
                }
                "a" if markdown => {
                    if !is_closing {
                        flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                        if let Some(href) = extract_attr(attrs, "href")
                            && !href.is_empty()
                            && !href.starts_with("javascript:")
                            && !href.starts_with('#')
                        {
                            link_href = Some(decode_entities(&href));
                            link_text.clear();
                        }
                    } else {
                        flush_link(&mut out, &mut link_href, &mut link_text, markdown);
                    }
                }
                _ => {}
            }
            continue;
        }

        // Plain text slice up to the next '<'.
        let next_lt = html[i..].find('<').map_or(len, |pos| i + pos);
        let decoded = decode_entities(&html[i..next_lt]);
        i = next_lt;

        if in_title {
            title.push_str(&decoded);
        } else if in_pre {
            out.push_str(&decoded);
        } else if link_href.is_some() {
            append_collapsed_text(&mut link_text, &decoded);
        } else {
            append_collapsed_text(&mut out, &decoded);
        }
    }

    flush_link(&mut out, &mut link_href, &mut link_text, markdown);

    let normalized_body = normalize_lines(&out);
    let normalized_title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    let body_first_line = normalized_body
        .lines()
        .next()
        .unwrap_or("")
        .trim_start_matches('#')
        .trim();
    if !normalized_title.is_empty() && body_first_line != normalized_title {
        if markdown {
            if normalized_body.is_empty() {
                format!("# {normalized_title}")
            } else {
                format!("# {normalized_title}\n\n{normalized_body}")
            }
        } else if normalized_body.is_empty() {
            normalized_title
        } else {
            format!("{normalized_title}\n\n{normalized_body}")
        }
    } else {
        normalized_body
    }
}

fn find_tag_end(html: &str, start: usize) -> Option<usize> {
    let mut quote: Option<u8> = None;
    let bytes = html.as_bytes();
    let mut idx = start + 1;
    while idx < bytes.len() {
        let b = bytes[idx];
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(idx),
            None => {}
        }
        idx += 1;
    }
    None
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return None;
    }
    h.windows(n.len())
        .position(|window| window.eq_ignore_ascii_case(n))
}

fn extract_attr(attrs: &str, name: &str) -> Option<String> {
    let lower = attrs.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let needle = format!("{name}=");
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(&needle) {
        let pos = search_from + rel;
        let boundary_ok = pos == 0 || bytes[pos - 1].is_ascii_whitespace();
        search_from = pos + needle.len();
        if !boundary_ok {
            continue;
        }
        let rest = attrs[search_from..].trim_start();
        if let Some(stripped) = rest.strip_prefix('"') {
            let end = stripped.find('"')?;
            return Some(stripped[..end].trim().to_string());
        } else if let Some(stripped) = rest.strip_prefix('\'') {
            let end = stripped.find('\'')?;
            return Some(stripped[..end].trim().to_string());
        } else {
            let end = rest
                .find(|c: char| c.is_ascii_whitespace() || c == '>')
                .unwrap_or(rest.len());
            return Some(rest[..end].trim().to_string());
        }
    }
    None
}

fn flush_link(out: &mut String, href: &mut Option<String>, text: &mut String, markdown: bool) {
    let Some(url) = href.take() else {
        return;
    };
    let label = text.trim().to_string();
    text.clear();
    if label.is_empty() {
        return;
    }
    if markdown && label != url {
        out.push_str(&format!("[{label}]({url})"));
    } else {
        out.push_str(&label);
    }
}

fn ensure_newline(out: &mut String) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

fn ensure_blank_line(out: &mut String) {
    if out.is_empty() {
        return;
    }
    if out.ends_with("\n\n") {
        return;
    }
    if out.ends_with('\n') {
        out.push('\n');
    } else {
        out.push_str("\n\n");
    }
}

fn append_collapsed_text(out: &mut String, text: &str) {
    let mut prev_ws = out.ends_with([' ', '\n', '\t']) || out.is_empty();
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
}

fn normalize_lines(input: &str) -> String {
    let mut lines = Vec::new();
    let mut blank_run = 0usize;
    let mut in_fence = false;
    for raw in input.lines() {
        if raw.trim_start().starts_with("```") {
            in_fence = !in_fence;
            blank_run = 0;
            lines.push(raw.trim_end().to_string());
            continue;
        }
        if in_fence {
            lines.push(raw.to_string());
            continue;
        }
        let line = raw.trim();
        if line.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_run = 0;
            lines.push(line.to_string());
        }
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

fn decode_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        if let Some(semi) = rest.as_bytes()[1..]
            .iter()
            .take(13)
            .position(|b| *b == b';')
        {
            let entity = &rest[1..1 + semi];
            if let Some(decoded) = decode_one_entity(entity) {
                out.push_str(&decoded);
                rest = &rest[2 + semi..];
                continue;
            }
        }
        out.push('&');
        rest = &rest[1..];
    }
    out.push_str(rest);
    out
}

fn decode_one_entity(entity: &str) -> Option<String> {
    match entity {
        "amp" => Some("&".into()),
        "lt" => Some("<".into()),
        "gt" => Some(">".into()),
        "quot" => Some("\"".into()),
        "apos" | "#39" => Some("'".into()),
        "nbsp" => Some(" ".into()),
        "mdash" => Some("—".into()),
        "ndash" => Some("–".into()),
        "hellip" => Some("…".into()),
        _ if entity.starts_with("#x") || entity.starts_with("#X") => {
            u32::from_str_radix(&entity[2..], 16)
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string())
        }
        _ if entity.starts_with('#') => entity[1..]
            .parse::<u32>()
            .ok()
            .and_then(char::from_u32)
            .map(|c| c.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_comparisons_and_plain_ampersands() {
        let html = "<p>1 < 2 && 4 > 3 &amp; 5</p><pre>x < 10</pre>";
        let text = extract_html(html, true);
        assert!(text.contains("1 < 2 && 4 > 3 & 5"), "{text}");
        assert!(text.contains("x < 10"), "{text}");
    }

    #[test]
    fn extracts_markdown_and_strips_script_style_svg_boilerplate() {
        let html = r#"
        <!doctype html>
        <html>
          <head>
            <title>Anda Docs &amp; Guide</title>
            <style>body { color: red; }</style>
            <script>window.__DATA__ = {"secret": 1};</script>
          </head>
          <body>
            <!-- hidden comment -->
            <svg><path d="M0 0 L10 10"/></svg>
            <h2>Overview</h2>
            <p>Read the <a href="https://example.com/spec">spec</a> carefully.</p>
            <ul><li>First &lt;item&gt;</li><li>Second</li></ul>
            <pre><code>fn main() {}</code></pre>
          </body>
        </html>
        "#;
        let md = extract_html(html, true);
        assert!(md.contains("# Anda Docs & Guide"), "{md}");
        assert!(md.contains("## Overview"), "{md}");
        assert!(md.contains("[spec](https://example.com/spec)"), "{md}");
        assert!(md.contains("- First <item>"), "{md}");
        assert!(md.contains("```\nfn main() {}\n```"), "{md}");
        assert!(!md.contains("window.__DATA__"), "{md}");
        assert!(!md.contains("color: red"), "{md}");
        assert!(!md.contains("hidden comment"), "{md}");
        assert!(!md.contains("M0 0"), "{md}");

        let plain = extract_html(html, false);
        assert!(plain.contains("Anda Docs & Guide"), "{plain}");
        assert!(plain.contains("Read the spec carefully."), "{plain}");
        assert!(!plain.contains("[spec]("), "{plain}");
    }

    #[test]
    fn handles_self_closing_skipped_tags_data_href_and_duplicate_title() {
        let html = r#"
        <html>
          <head><title>Release Notes</title></head>
          <body>
            <h1>Release Notes</h1>
            <svg width="16" height="16"/>
            <script src="/app.js" />
            <p>See <a data-href="https://wrong.invalid" href="https://example.com/real">real link</a>.</p>
          </body>
        </html>
        "#;
        let md = extract_html(html, true);
        assert_eq!(
            md.matches("# Release Notes").count(),
            1,
            "title should not duplicate matching h1: {md}"
        );
        assert!(
            md.contains("[real link](https://example.com/real)"),
            "self-closing tags and data-href must not eat content or hijack href: {md}"
        );
        assert!(!md.contains("wrong.invalid"), "{md}");
    }
}
