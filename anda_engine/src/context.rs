//! Execution context system for Anda agents and tools.
//!
//! Contexts carry the runtime capabilities exposed to [`anda_core`] agents and
//! tools: caller identity, request metadata, cancellation, scoped cache, object
//! storage, HTTP calls, and per-session state. Contexts are
//! hierarchical so each agent or tool receives a scoped namespace while sharing
//! the same underlying runtime resources.

mod agent;
mod base;
mod cache;
mod compaction;
mod dispatch;
mod engine;
mod http_client;
mod outputs;
mod runner;
mod tool;

#[cfg(test)]
pub(crate) mod test_fixtures;

pub use agent::*;
pub use base::*;
pub use compaction::{
    COMPACT_CONTEXT_TOOL, COMPACTION_CONTINUE_PROMPT, CompactContextArgs, SelfCompaction,
};
pub use dispatch::{CallableDispatch, RequestCatalog, RequestToolCatalog};
pub use engine::*;
pub(crate) use http_client::HttpClient;
pub(crate) use outputs::{READ_OUTPUT_NAME, record_truncation, shorten_for_model};
pub use runner::*;
pub use tool::*;
