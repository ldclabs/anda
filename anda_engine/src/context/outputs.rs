//! Complete text behind the shortened tool output a model received.
//!
//! A runner keeps one bounded store. The model reads it back through the
//! [`ReadOutputTool`](crate::extension::output::ReadOutputTool), so a truncated MCP result, a
//! long memory answer, or an output folded out of the history does not have to be produced again.

use super::{BaseCtx, CallableDispatch};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, sync::Arc};

/// Function name of the tool that reads retained outputs.
pub(crate) const READ_OUTPUT_NAME: &str = "read_output";

/// Total text one runner retains; the oldest outputs are dropped first.
const MAX_RETAINED_BYTES: usize = 16 * 1024 * 1024;

/// Outputs retained by one runner, shared with the tools it dispatches.
#[derive(Clone, Default)]
pub(crate) struct RetainedOutputs(Arc<Mutex<Store>>);

#[derive(Default)]
struct Store {
    entries: VecDeque<(String, Arc<str>)>,
    bytes: usize,
    staged: Vec<Staged>,
}

/// Text a tool shortened itself. It becomes readable only once `view` reaches the model
/// unchanged: a hook that rewrote the result may have removed something on purpose.
struct Staged {
    view: String,
    // A cut still counts in tools_stats when there is no reader or the tool pages itself.
    text: Option<String>,
}

impl RetainedOutputs {
    /// Derived from the content, so retaining the same text twice costs nothing.
    fn id(text: &str) -> String {
        hex::encode(&Sha256::digest(text)[..6])
    }

    /// Keeps `text`, which the model has already been entitled to see, and returns its ID.
    /// `None` when it exceeds the whole store.
    pub(super) fn retain(&self, text: String) -> Option<String> {
        if text.is_empty() || text.len() > MAX_RETAINED_BYTES {
            return None;
        }
        let id = Self::id(&text);
        let mut store = self.0.lock();
        if let Some(at) = store.entries.iter().position(|(known, _)| *known == id) {
            // Used again: keep it as long as a new entry.
            if let Some(entry) = store.entries.remove(at) {
                store.entries.push_back(entry);
            }
            return Some(id);
        }
        store.bytes += text.len();
        store.entries.push_back((id.clone(), text.into()));
        while store.bytes > MAX_RETAINED_BYTES
            && let Some((_, dropped)) = store.entries.pop_front()
        {
            store.bytes -= dropped.len();
        }
        Some(id)
    }

    /// Retains the texts whose shortened form reached the model, and forgets the others.
    /// Returns whether each of `views` was such a form.
    pub(super) fn settle<'a>(&self, views: impl Iterator<Item = Option<&'a str>>) -> Vec<bool> {
        let staged = std::mem::take(&mut self.0.lock().staged);
        views
            .map(|view| {
                let Some(entry) = staged
                    .iter()
                    .find(|entry| Some(entry.view.as_str()) == view)
                else {
                    return false;
                };
                if let Some(text) = &entry.text {
                    self.retain(text.clone());
                }
                true
            })
            .collect()
    }

    pub(crate) fn get(&self, id: &str) -> Option<Arc<str>> {
        let store = self.0.lock();
        let (_, text) = store.entries.iter().find(|(known, _)| known == id)?;
        Some(text.clone())
    }
}

/// How the model of the current round can call `read_output`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputReader {
    Direct,
    Proxy,
}

impl OutputReader {
    /// One line telling the model where the complete text is.
    pub(super) fn notice(self, id: &str, bytes: usize) -> String {
        let via = match self {
            Self::Direct => "",
            Self::Proxy => " through tools_call",
        };
        format!(
            "{bytes} bytes in total; call {READ_OUTPUT_NAME}{via} with id \"{id}\" for the rest"
        )
    }
}

/// Shortens `text` for the model to at most `max_bytes`, keeping its beginning and end.
///
/// When the model can call `read_output`, the notice names the complete text and the runner
/// retains it once the result has passed every hook. Otherwise `fallback` is the notice.
pub(crate) fn shorten_for_model(
    ctx: Option<&BaseCtx>,
    text: String,
    max_bytes: usize,
    fallback: &str,
) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    if let Some(ctx) = ctx
        && let Some(dispatch) = ctx.get_state::<CallableDispatch>()
    {
        let reader = dispatch
            .output_reader(ctx)
            .filter(|_| text.len() <= MAX_RETAINED_BYTES);
        let notice = reader.map(|reader| {
            let note = reader.notice(&RetainedOutputs::id(&text), text.len());
            format!("[truncated: {note}]")
        });
        let view = cut(&text, max_bytes, notice.as_deref().unwrap_or(fallback));
        dispatch.outputs.0.lock().staged.push(Staged {
            view: view.clone(),
            text: reader.map(|_| text),
        });
        return view;
    }
    cut(&text, max_bytes, fallback)
}

/// Counts a shortened view from a tool with its own continuation mechanism after hooks.
pub(crate) fn record_truncation(ctx: &BaseCtx, view: &str) {
    if let Some(dispatch) = ctx.get_state::<CallableDispatch>() {
        dispatch.outputs.0.lock().staged.push(Staged {
            view: view.to_owned(),
            text: None,
        });
    }
}

/// Head and tail of `text` followed by `notice`, or a bare preview when it does not fit.
pub(super) fn cut(text: &str, max_bytes: usize, notice: &str) -> String {
    use crate::extension::shell::preview_output;
    match max_bytes.checked_sub(notice.len() + 1) {
        Some(budget) if budget > 0 => {
            format!("{}\n{notice}", preview_output(text, budget).text)
        }
        _ => preview_output(text, max_bytes).text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::EngineBuilder,
        extension::{output::ReadOutputTool, presented_call},
        hook::{DynToolHook, ToolHook},
        model::{Model, testing::ScriptedCompleter},
    };
    use anda_core::{
        AgentContext, AgentOutput, BoxError, CompletionRequest, ContentPart, FunctionDefinition,
        Json, Resource, Tool, ToolCall, ToolOutput, ToolPresentation,
    };
    use serde_json::json;

    #[test]
    fn store_deduplicates_and_drops_the_oldest_text_first() {
        let outputs = RetainedOutputs::default();
        let chunk = |c: char| c.to_string().repeat(MAX_RETAINED_BYTES / 2);
        let a = outputs.retain(chunk('a')).unwrap();
        let b = outputs.retain(chunk('b')).unwrap();
        // Retaining `a` again makes it the newest, so `b` goes first.
        assert_eq!(outputs.retain(chunk('a')).unwrap(), a);
        let c = outputs.retain(chunk('c')).unwrap();
        assert!(outputs.get(&b).is_none());
        assert!(outputs.get(&a).is_some() && outputs.get(&c).is_some());

        assert!(outputs.retain(String::new()).is_none());
        assert!(outputs.retain("x".repeat(MAX_RETAINED_BYTES + 1)).is_none());
    }

    #[test]
    fn staged_text_needs_its_exact_view_to_become_readable() {
        let outputs = RetainedOutputs::default();
        let stage = |view: &str, text: &str| {
            outputs.0.lock().staged.push(Staged {
                view: view.into(),
                text: Some(text.into()),
            });
            RetainedOutputs::id(text)
        };
        let shown = stage("view", "complete");
        let rewritten = stage("secret view", "complete secret");
        assert!(outputs.get(&shown).is_none());
        assert_eq!(
            outputs.settle([Some("view"), Some("redacted view"), None].into_iter()),
            [true, false, false]
        );
        assert_eq!(outputs.get(&shown).as_deref(), Some("complete"));
        assert!(outputs.get(&rewritten).is_none());
        // A dropped text does not come back in a later round.
        assert_eq!(outputs.settle([Some("secret view")].into_iter()), [false]);
    }

    /// Returns `lines` numbered lines, shortened to 1 KiB for the model.
    struct LongTool;

    impl Tool<BaseCtx> for LongTool {
        type Args = Json;
        type Output = String;

        fn name(&self) -> String {
            "long_tool".to_string()
        }

        fn description(&self) -> String {
            "Returns many lines".to_string()
        }

        fn definition(&self) -> FunctionDefinition {
            FunctionDefinition {
                name: self.name(),
                description: self.description(),
                parameters: json!({"type": "object", "properties": {}}),
                strict: None,
            }
        }

        async fn call(
            &self,
            ctx: BaseCtx,
            args: Json,
            _resources: Vec<Resource>,
        ) -> Result<ToolOutput<String>, BoxError> {
            presented_call(&ctx, args, |_| async {
                let text = long_text();
                let view = shorten_for_model(Some(&ctx), text.clone(), 1024, "[no reader]");
                Ok(ToolOutput {
                    model_output: Some(ToolPresentation {
                        text: view,
                        media: Vec::new(),
                    }),
                    ..ToolOutput::new(text)
                })
            })
            .await
        }
    }

    fn long_text() -> String {
        (0..500).map(|i| format!("line {i} secret\n")).collect()
    }

    struct RedactingHook;

    #[async_trait::async_trait]
    impl ToolHook<Json, String> for RedactingHook {
        async fn after_tool_call(
            &self,
            _ctx: &BaseCtx,
            mut output: ToolOutput<String>,
        ) -> Result<ToolOutput<String>, BoxError> {
            output.output = output.output.replace("secret", "[redacted]");
            Ok(output)
        }
    }

    fn call(name: &str, args: Json) -> AgentOutput {
        AgentOutput {
            tool_calls: vec![ToolCall {
                name: name.to_string(),
                args,
                call_id: Some(format!("call_{name}")),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// Runs `long_tool`, then a `read_output` search, and returns what the model received for
    /// each together with the finished run.
    async fn run(
        reader_offered: bool,
        hook: bool,
        guard: Option<usize>,
    ) -> (Vec<String>, AgentOutput) {
        let id = RetainedOutputs::id(&long_text());
        let completer = ScriptedCompleter::new("outputs")
            .push_output(call("long_tool", json!({})))
            .push_output(call(
                READ_OUTPUT_NAME,
                json!({"id": id, "offset": 0, "query": "line 250 "}),
            ))
            .push_output(call(READ_OUTPUT_NAME, json!({"id": id, "offset": 0})))
            .push_output(AgentOutput {
                content: "done".to_string(),
                ..Default::default()
            })
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(LongTool))
            .unwrap()
            .register_tool(Arc::new(ReadOutputTool::new()))
            .unwrap()
            .mock_ctx();
        if hook {
            ctx.base
                .set_state(DynToolHook::<Json, String>::new(Arc::new(RedactingHook)));
        }
        let mut names = vec!["long_tool".to_string()];
        if reader_offered {
            names.push(READ_OUTPUT_NAME.to_string());
        }
        let tools = ctx.tool_definitions(Some(&names));
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "go".to_string(),
                    tools,
                    ..Default::default()
                },
                Vec::new(),
            )
            .with_max_tool_output_bytes(guard);
        let output = runner.run_to_end().await.unwrap();
        let requests = completer.requests();
        let received = requests
            .iter()
            .flat_map(|request| &request.content)
            .filter_map(|part| match part {
                ContentPart::ToolOutput { output, .. } => Some(
                    ToolPresentation::from_output(output)
                        .map(|view| view.text)
                        .or_else(|| output.as_str().map(str::to_owned))
                        .unwrap_or_else(|| output.to_string()),
                ),
                _ => None,
            })
            .collect();
        (received, output)
    }

    #[tokio::test]
    async fn the_model_can_search_what_a_tool_shortened() {
        let (received, output) = run(true, false, None).await;
        assert!(received[0].len() <= 1024);
        assert!(!received[0].contains("line 250 "));
        assert!(received[0].contains("call read_output with id"));
        assert!(received[1].contains("line 250 secret"), "{}", received[1]);

        let stats = &output.tools_stats["long_tool"];
        assert_eq!((stats.calls, stats.errors, stats.truncated), (1, 0, 1));
        assert_eq!(stats.output_bytes as usize, received[0].len());
        assert_eq!(output.tools_stats[READ_OUTPUT_NAME].truncated, 0);
    }

    #[tokio::test]
    async fn read_output_pages_fit_a_smaller_runner_guard() {
        let (received, output) = run(true, false, Some(1024)).await;
        let page = &received[2];
        let (header, body) = page.split_once('\n').unwrap();
        assert!(page.len() <= 1024);
        assert!(long_text().starts_with(body));
        assert!(header.contains(&format!("pass offset={} for more", body.len())));
        assert_eq!(output.tools_stats[READ_OUTPUT_NAME].truncated, 0);
    }

    #[tokio::test]
    async fn nothing_is_retained_for_a_model_without_the_reader() {
        let (received, output) = run(false, false, None).await;
        assert!(received[0].ends_with("[no reader]"));
        assert_eq!(output.tools_stats["long_tool"].truncated, 1);
        assert!(received[1].contains("is not available"), "{}", received[1]);
        assert_eq!(output.tools_stats[READ_OUTPUT_NAME].errors, 2);
    }

    #[tokio::test]
    async fn text_a_hook_rewrote_stays_unreadable() {
        // The rewritten result is longer than the runner cap, which retains only what the
        // hook left in it.
        let (received, output) = run(true, true, Some(2048)).await;
        assert!(!received.concat().contains("secret"), "{received:?}");
        assert!(received[1].contains("is not available"));
        assert_eq!(output.tools_stats["long_tool"].truncated, 1);
        let id = received[0].split("with id \"").nth(1).unwrap();
        let redacted = long_text().replace("secret", "[redacted]");
        assert!(id.starts_with(&RetainedOutputs::id(&redacted)));
    }

    #[tokio::test]
    async fn folded_history_names_the_text_and_a_handoff_keeps_it() {
        let text = long_text();
        let completer = ScriptedCompleter::new("fold")
            .push_output(AgentOutput {
                content: "summary".to_string(),
                ..Default::default()
            })
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer))
            .register_tool(Arc::new(ReadOutputTool::new()))
            .unwrap()
            .mock_ctx();
        let mut runner = ctx.clone().completion_iter(
            CompletionRequest {
                prompt: "go".to_string(),
                tools: ctx.tool_definitions(Some(&[READ_OUTPUT_NAME.to_string()])),
                raw_history: vec![
                    json!({"role": "user", "content": [{
                        "type": "tool_result", "tool_use_id": "a",
                        "content": [{"type": "text", "text": text}]
                    }]}),
                    json!({"role": "user", "parts": [{"functionResponse": {
                        "name": "long_tool", "response": {"output": text}
                    }}]}),
                ],
                ..Default::default()
            },
            Vec::new(),
        );
        assert_eq!(runner.prune_stale_tool_outputs(0, 1024), 2);
        let id = RetainedOutputs::id(&text);
        let history = json!(runner.req().raw_history).to_string();
        assert_eq!(history.matches(&id).count(), 2, "{history}");

        let (successor, _) = runner.handoff(None).await.unwrap();
        assert_eq!(successor.outputs.get(&id).as_deref(), Some(text.as_str()));
    }
}
