//! Reads back the complete text of a tool output the model received shortened.

use crate::{
    context::{BaseCtx, CallableDispatch, READ_OUTPUT_NAME},
    extension::{
        deserialize_null_default, match_preview, match_preview_range, presented_call,
        tool_definition,
    },
    hook::DynToolHook,
};
use anda_core::{
    BoxError, FunctionDefinition, Json, Resource, Tool, ToolEffect, ToolOutput, ToolPresentation,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Text returned by one call.
const MAX_PAGE_BYTES: usize = 32 * 1024;
/// Reserve room for the byte range and next offset inside the runner's output guard.
const PAGE_HEADER_BYTES: usize = 96;
/// Matches returned by one search.
const MAX_MATCHES: usize = 50;
/// Text shown around each match.
const MATCH_PREVIEW_BYTES: usize = 300;

/// Arguments for [`ReadOutputTool`].
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct ReadOutputArgs {
    /// Output ID from the truncation notice.
    pub id: String,
    /// Byte position to start from: 0 for the beginning, or `next_offset` of the previous call.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    #[schemars(with = "Option<usize>")]
    pub offset: usize,
    /// Text to find, ignoring case. Returns each match with its byte position instead of a page.
    #[serde(default)]
    pub query: Option<String>,
}

/// Result of [`ReadOutputTool`].
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ReadOutputOutput {
    /// Output ID that was read.
    pub id: String,
    /// Size of the complete output.
    pub total_bytes: usize,
    /// The page, or the matches as `position: text` lines. Matches that one preview shows
    /// share its line, as `position, position: text`.
    pub text: String,
    /// Matches in `text`, for a search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matches: Option<usize>,
    /// Position to continue from when more is left.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
}

/// Typed hook for `read_output` calls.
pub type ReadOutputHook = DynToolHook<ReadOutputArgs, ReadOutputOutput>;

/// Lets the model read or search tool output that was shortened or folded away.
///
/// Register it and offer it to the agent like any other tool. Truncation notices then name an
/// output ID instead of only saying that the host has the rest. Outputs are kept in memory by
/// the runner that produced them, up to 16 MiB, and are shared with its
/// [handoff](crate::context::CompletionRunner::handoff) successor.
#[derive(Debug, Clone, Default)]
pub struct ReadOutputTool;

impl ReadOutputTool {
    /// Function name used when registering this tool.
    pub const NAME: &'static str = READ_OUTPUT_NAME;

    /// Creates the tool.
    pub fn new() -> Self {
        Self
    }
}

impl Tool<BaseCtx> for ReadOutputTool {
    type Args = ReadOutputArgs;
    type Output = ReadOutputOutput;

    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        "Read or search the complete text of an earlier tool output that was truncated or omitted. Pass the id from its notice; use query to find a part, or offset to page through it 32 KiB at a time. Outputs last for the current run.".to_string()
    }

    fn definition(&self) -> FunctionDefinition {
        tool_definition::<Self::Args>(self.name(), self.description())
    }

    fn effect(&self, _args: &Json) -> ToolEffect {
        ToolEffect::ReadOnly
    }

    async fn call(
        &self,
        ctx: BaseCtx,
        args: Self::Args,
        _resources: Vec<Resource>,
    ) -> Result<ToolOutput<Self::Output>, BoxError> {
        let ctx = &ctx;
        presented_call(ctx, args, |args| async move {
            let id = args.id.trim();
            let dispatch = ctx.get_state::<CallableDispatch>();
            let text = dispatch
                .as_ref()
                .and_then(|dispatch| dispatch.retained_output(ctx, id))
                .ok_or_else(|| {
                    format!(
                        "Output {id:?} is not available. Outputs are kept only while the run that produced them lasts, and the oldest are dropped first. Call the original tool again with narrower arguments."
                    )
                })?;
            let start = text.floor_char_boundary(args.offset.min(text.len()));
            let budget = dispatch
                .and_then(|dispatch| dispatch.max_tool_output_bytes)
                .map_or(MAX_PAGE_BYTES, |limit| limit.saturating_sub(PAGE_HEADER_BYTES).clamp(32, MAX_PAGE_BYTES));
            let query = args.query.filter(|query| !query.trim().is_empty());
            let mut output = match &query {
                Some(query) => search(&text, start, query, budget)?,
                None => page(&text, start, budget),
            };
            output.id = id.to_string();
            output.total_bytes = text.len();
            Ok(ToolOutput {
                model_output: Some(present(&output, start)),
                ..ToolOutput::new(output)
            })
        })
        .await
    }
}

fn page(text: &str, start: usize, budget: usize) -> ReadOutputOutput {
    let page = crate::extension::fs::inline_text_prefix(&text[start..], budget);
    let end = start + page.len();
    ReadOutputOutput {
        next_offset: (end < text.len()).then_some(end),
        text: page.to_string(),
        ..Default::default()
    }
}

/// Finds matches by position, because minified JSON puts all of them on one line.
fn search(
    text: &str,
    start: usize,
    query: &str,
    budget: usize,
) -> Result<ReadOutputOutput, BoxError> {
    let regex = regex::RegexBuilder::new(&regex::escape(query))
        .case_insensitive(true)
        .build()?;
    let mut found = String::new();
    // Previewed text waits for the positions of the other matches it shows.
    let mut preview = String::new();
    let mut shown_end = 0;
    let mut matches = 0;
    let mut next_offset = None;
    let mut position = start;
    let width = MATCH_PREVIEW_BYTES.min(budget - 16);
    while let Some(hit) = regex.find_at(text, position) {
        if matches >= MAX_MATCHES {
            next_offset = Some(hit.start());
            break;
        }
        if hit.end() <= shown_end {
            let next = format!(", {}", hit.start());
            if found.len() + next.len() + preview.len() > budget {
                next_offset = Some(hit.start());
                break;
            }
            found.push_str(&next);
            matches += 1;
            position = hit.end();
            continue;
        }
        // Bound the context scan even for a whole response on a single line.
        let left = text.floor_char_boundary(hit.start().saturating_sub(width));
        let right = text.ceil_char_boundary((hit.end() + width).min(text.len()));
        let line_start = text[left..hit.start()]
            .rfind('\n')
            .map_or(left, |at| left + at + 1);
        let line_end = text[hit.end()..right]
            .find('\n')
            .map_or(right, |at| hit.end() + at);
        let line = &text[line_start..line_end];
        let in_line = hit.start() - line_start..hit.end() - line_start;
        let next_preview = format!(": {}", match_preview(line, in_line.clone(), width).trim());
        let mut next = hit.start().to_string();
        if matches > 0 {
            next.insert(0, '\n');
            if found.len() + preview.len() + next.len() + next_preview.len() > budget {
                next_offset = Some(hit.start());
                break;
            }
        }
        found.push_str(&preview);
        found.push_str(&next);
        preview = next_preview;
        shown_end = line_start + match_preview_range(line, in_line, width).end;
        matches += 1;
        position = hit.end();
    }
    found.push_str(&preview);
    Ok(ReadOutputOutput {
        matches: Some(matches),
        text: found,
        next_offset,
        ..Default::default()
    })
}

fn present(output: &ReadOutputOutput, start: usize) -> ToolPresentation {
    let mut header = match output.matches {
        Some(0) => format!("no matches from byte {start} of {}", output.total_bytes),
        Some(count) => format!("{count} matches, by byte position"),
        None => format!(
            "bytes {start}..{} of {}",
            start + output.text.len(),
            output.total_bytes
        ),
    };
    if let Some(next) = output.next_offset {
        header.push_str(&format!("; pass offset={next} for more"));
    }
    ToolPresentation {
        text: format!("[{header}]\n{}", output.text),
        media: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_cover_the_whole_text_once() {
        let text = "一行内容 with words\n".repeat(5_000);
        let (mut start, mut joined) = (0, String::new());
        loop {
            let output = page(&text, start, MAX_PAGE_BYTES);
            assert!(output.text.len() <= MAX_PAGE_BYTES);
            joined.push_str(&output.text);
            match output.next_offset {
                Some(next) => start = next,
                None => break,
            }
        }
        assert_eq!(joined, text);
    }

    #[test]
    fn search_reports_adjacent_hits_and_keeps_literal_spaces() {
        let output = search("x X x\nx", 0, "x", MAX_PAGE_BYTES).unwrap();
        assert_eq!(output.matches, Some(4));
        assert_eq!(output.text, "0, 2, 4: x X x\n6: x");
        let output = search("item 24\nitem 2 end", 0, "item 2 ", MAX_PAGE_BYTES).unwrap();
        assert_eq!(output.matches, Some(1));
        assert!(output.text.starts_with("8: item 2 end"));
    }

    #[test]
    fn a_dense_line_is_previewed_once_and_every_page_fits() {
        // Repeating the preview for each hit would return far more than the text itself.
        let dense = "error ".repeat(40);
        let output = search(&dense, 0, "error", MAX_PAGE_BYTES).unwrap();
        assert_eq!((output.matches, output.next_offset), (Some(40), None));
        assert!(output.text.len() < 2 * dense.len(), "{}", output.text);

        // Small budgets still move forward and report each match exactly once.
        let long = "中 error ".repeat(400);
        for budget in [32, 100, 1000] {
            let (mut start, mut total) = (0, 0);
            loop {
                let output = search(&long, start, "error", budget).unwrap();
                assert!(output.text.len() <= budget, "{budget}: {}", output.text);
                total += output.matches.unwrap();
                match output.next_offset {
                    Some(next) => {
                        assert!(next > start, "{budget}");
                        start = next;
                    }
                    None => break,
                }
            }
            assert_eq!(total, 400, "{budget}");
        }
    }

    #[test]
    fn search_finds_every_distant_match_even_on_one_line() {
        let filler = "x".repeat(1_000);
        let text = format!("{{\"Needle\":1,{filler}\"needle\":2}}");
        let output = search(&text, 0, "needle", MAX_PAGE_BYTES).unwrap();
        assert_eq!(output.matches, Some(2));
        assert!(output.text.starts_with("2: {\"Needle\":1"));

        let many = "needle\n".repeat(MAX_MATCHES + 5);
        let first = search(&many, 0, "NEEDLE", MAX_PAGE_BYTES).unwrap();
        assert_eq!(first.matches, Some(MAX_MATCHES));
        let rest = search(&many, first.next_offset.unwrap(), "needle", MAX_PAGE_BYTES).unwrap();
        assert_eq!((rest.matches, rest.next_offset), (Some(5), None));
        // The query is literal text, never a pattern.
        assert_eq!(
            search("a.c abc", 0, "a.c", MAX_PAGE_BYTES).unwrap().matches,
            Some(1)
        );
    }
}
