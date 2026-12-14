//! Conversations over time, over the crate's [`Conversation`](riglite::conversation::Conversation):
//! - [`recent`](crate::memory::recent): which newest messages a request sends.
//! - [`CompactionPolicy`](crate::memory::CompactionPolicy),
//!   [`apply_summary`](crate::memory::apply_summary),
//!   [`undo_summary`](crate::memory::undo_summary): compacting a long conversation.
//! - [`load`](crate::memory::load), [`save`](crate::memory::save),
//!   [`Session`](crate::memory::Session), [`Writer`](crate::memory::Writer): saving and
//!   resuming, in the one format [`FORMAT`](crate::memory::FORMAT). Reading is strict: a
//!   session of another format, or that does not read whole, is refused and nothing is
//!   written. [`load_async`](crate::memory::load_async) and
//!   [`save_async`](crate::memory::save_async) keep a conversation in any
//!   [`AsyncStore`](crate::memory::AsyncStore), such as a database or IndexedDB.
//! - [`history`](crate::memory::history), [`as_of`](crate::memory::as_of): how a conversation
//!   got where it is.
//! - [`rewrite`](crate::memory::rewrite) (what it promises is on it): rewriting a saved
//!   session.
//! - [`SessionMeta`](crate::memory::SessionMeta),
//!   [`read_conversation`](crate::memory::read_conversation): what a session list shows, read
//!   without folding every log.
//! - [`Store`](crate::memory::Store), [`MemoryStore`](crate::memory::MemoryStore): where a
//!   session is kept, plus [`Files`](crate::memory::Files) and
//!   [`PluginFiles`](crate::memory::PluginFiles) for named files on their own. Every
//!   [`Store`](crate::memory::Store) is an [`AsyncStore`](crate::memory::AsyncStore), its
//!   calls done when made. A log write appends only if the log is as long as the writer read
//!   it, the store checking and writing in one step, so of two saves that read one log the
//!   second is refused ([`SessionError::Changed`](crate::memory::SessionError::Changed)) and
//!   writes nothing to it. `conformance` (feature `test-utils`) checks a store against the
//!   contract.
//!
//! ```
//! use riglite::message::Message;
//! use riglite::memory::recent::{LastMessages, view};
//! use riglite::memory::{MemoryStore, load, save};
//!
//! let store = MemoryStore::default();
//! let mut conversation = load(&store, "user-123")?;
//! conversation.extend([Message::user("My name is Alice."), Message::assistant("Hi Alice!")]);
//! save(&store, "user-123", &mut conversation)?;
//!
//! let resumed = load(&store, "user-123")?;
//! assert_eq!(resumed, conversation);
//! assert_eq!(view(resumed.messages(), &LastMessages(1)).len(), 1);
//! # Ok::<(), riglite::memory::SessionError>(())
//! ```
//!
//! [`Conversation`]: riglite::conversation::Conversation

mod blobs;
mod compaction;
#[cfg(any(test, feature = "test-utils"))]
pub mod conformance;
mod fork;
mod format;
mod listing;
mod meta;
pub mod recent;
mod rewrite;
mod saved;
mod session;
mod store;
mod tokens;
mod writer;

pub use blobs::BLOBS;
pub use compaction::{
    AFTER_OVERFLOW, COMPACTED, ClearPlan, ClearToolOutputs, Cleared, CompactReason, Compacted,
    CompactionPolicy, CutPolicy, DEFAULT_TAIL_TOKENS, MAX_TAIL_SHARE_PERCENT, MIN_TAIL_TOKENS,
    MIN_TAIL_TURNS, NearWindow, Summarized, Summarizer, SummaryCut, SummaryError, SummaryLimits,
    SummaryPlan, SummaryPrompts, SummaryState, TrackArgument, TrackedSet, Uncompacted, UndoError,
    WindowCut, apply_summary, checkpoint_output_budget, estimate_tokens, is_output_notes,
    known_limits, output_reserve, overhead, plan_cut, region_limit, reserve, should_compact,
    summarized_in_log, summarized_prefix, summary_author, summary_in, summary_state, tail_budget,
    tail_ceiling, undo_summary, usable_window,
};
pub use format::{FORMAT, LogRewrite, Repair, SESSION, SessionError, Stamp};
pub use listing::read_conversation;
pub use meta::{META, SessionMeta, excerpt, title_of};
pub use recent::{LastMessages, Recent, TokenBudget};
pub use rewrite::{
    Messages, Place, Rewrite, Rewritten, RewrittenLog, Strings, map_strings, rewrite, rewrite_file,
};
pub use saved::{CURRENT, MODEL, TITLE};
pub use session::{
    LogRecord, SavedAgent, Session, Unreadable, as_of, history, load, load_async, save, save_async,
};
pub use store::{
    AsyncStore, Files, LogWriteError, MemoryStore, PLUGINS, PluginFiles, Store, check_log_name,
    check_name,
};
pub use tokens::{
    ATTACHMENT_TOKENS, Anchor, HeuristicTokenCounter, OUTPUT_MARGIN, Prepared, RequestStart,
    TokenCounter, next_request_tokens,
};
pub use writer::Writer;
