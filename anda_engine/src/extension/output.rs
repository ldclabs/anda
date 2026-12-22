//! Reads back the complete text of a tool output the model received shortened.

use crate::{
    context::{BaseCtx, CallableDispatch, READ_OUTPUT_NAME},
    extension::{deserialize_null_default, match_preview, presented_call, tool_definition},
    hook::DynToolHook,
};
use anda_core::{
    BoxError, FunctionDefinition, Json, Resource, Tool, ToolEffect, ToolOutput, ToolPresentation,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Text returned by one call.
const MAX_PAGE_BYTES: usize = 32 * 1024;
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
    /// The page, or one `position: text` line per match.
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
            let text = ctx
                .get_state::<CallableDispatch>()
                .and_then(|dispatch| dispatch.retained_output(ctx, id))
                .ok_or_else(|| {
                    format!(
                        "Output {id:?} is not available. Outputs are kept only while the run that produced them lasts, and the oldest are dropped first. Call the original tool again with narrower arguments."
                    )
                })?;
            let start = text.floor_char_boundary(args.offset.min(text.len()));
            let query = args.query.filter(|query| !query.trim().is_empty());
            let mut output = match &query {
                Some(query) => search(&text, start, query)?,
                None => page(&text, start),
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

fn page(text: &str, start: usize) -> ReadOutputOutput {
    let mut page = text[start..].to_string();
    let more = crate::extension::fs::truncate_inline_text(&mut page, MAX_PAGE_BYTES);
    ReadOutputOutput {
        next_offset: more.then_some(start + page.len()),
        text: page,
        ..Default::default()
    }
}

/// Finds matches by position, because minified JSON puts all of them on one line.
fn search(text: &str, start: usize, query: &str) -> Result<ReadOutputOutput, BoxError> {
    let regex = regex::RegexBuilder::new(&regex::escape(query.trim()))
        .case_insensitive(true)
        .build()?;
    let mut lines = Vec::new();
    let mut next_offset = None;
    let mut position = start;
    while let Some(hit) = regex.find_at(text, position) {
        if lines.len() >= MAX_MATCHES {
            next_offset = Some(hit.start());
            break;
        }
        let line_start = text[..hit.start()].rfind('\n').map_or(0, |at| at + 1);
        let line_end = text[hit.end()..]
            .find('\n')
            .map_or(text.len(), |at| hit.end() + at);
        let preview = match_preview(
            &text[line_start..line_end],
            hit.start() - line_start..hit.end() - line_start,
            MATCH_PREVIEW_BYTES,
        );
        lines.push(format!("{}: {}", hit.start(), preview.trim()));
        // The preview already shows what follows the match on the same line.
        let shown = text.ceil_char_boundary((hit.end() + MATCH_PREVIEW_BYTES / 2).min(text.len()));
        position = line_end.min(shown).max(hit.end());
    }
    Ok(ReadOutputOutput {
        matches: Some(lines.len()),
        text: lines.join("\n"),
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
            let output = page(&text, start);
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
    fn search_finds_every_distant_match_even_on_one_line() {
        let filler = "x".repeat(1_000);
        let text = format!("{{\"Needle\":1,{filler}\"needle\":2}}");
        let output = search(&text, 0, "needle").unwrap();
        assert_eq!(output.matches, Some(2));
        assert!(output.text.starts_with("2: {\"Needle\":1"));

        let many = "needle\n".repeat(MAX_MATCHES + 5);
        let first = search(&many, 0, "NEEDLE").unwrap();
        assert_eq!(first.matches, Some(MAX_MATCHES));
        let rest = search(&many, first.next_offset.unwrap(), "needle").unwrap();
        assert_eq!((rest.matches, rest.next_offset), (Some(5), None));
        // The query is literal text, never a pattern.
        assert_eq!(search("a.c abc", 0, "a.c").unwrap().matches, Some(1));
    }
}
