//! How much of a model's window a request may spend, and how much of it a
//! compaction may keep.
//!
//! A fixed token count is wrong in both directions: twenty thousand tokens is
//! a rounding error on a six-hundred-thousand-token window and most of a
//! sixty-five-thousand-token one. Every size here is derived from the window
//! the model actually has, and a configured value is held to a share of it so
//! the same session moving to a smaller model does not compact on every step.
//!
//! The fixed cost of a request — the system prompt and the tool definitions —
//! appears in no message, so a tail sized against the raw window is sized
//! against space that is not there. [`overhead`] measures it from the
//! provider's own count of the last request against the text that request
//! carried, and [`usable_window`] is what is left.
//!
//! ```
//! use riglite::memory::{tail_budget, usable_window};
//!
//! // Unknown window: the standing default, or what the caller configured.
//! assert_eq!(tail_budget(0, 0), 20_000);
//! assert_eq!(tail_budget(0, 8_000), 8_000);
//!
//! // Known window: a share of it, so the tail fits the model in hand.
//! assert_eq!(usable_window(600_000, 0), 600_000);
//! assert_eq!(tail_budget(600_000, 0), 90_000);
//! assert_eq!(tail_budget(65_536, 0), 9_830);
//! ```

use crate::catalog::ModelSpec;

/// Tokens of the newest conversation a compaction keeps verbatim when the
/// model's window is unknown and nothing is configured.
pub const DEFAULT_TAIL_TOKENS: u64 = 20_000;

/// A window above this leaves a fixed reserve enough headroom.
pub const LARGE_WINDOW_THRESHOLD: u64 = 200_000;

/// That fixed reserve.
pub const LARGE_WINDOW_RESERVE: u64 = 20_000;

/// The reserve used for smaller windows, where a fixed buffer is either most
/// of the window or noise.
pub const SMALL_WINDOW_PERCENT: u64 = 20;

/// The share of a window a single pending completion may claim before
/// compaction is asked to make room for it. Without a cap, a model whose
/// default `max_tokens` is generous would compact every session at that
/// fraction of the window.
pub const MAX_OUTPUT_RESERVE_PERCENT: u64 = 25;

/// The share of a model's window a retained tail may claim when nothing is
/// configured.
pub const TAIL_PERCENT: u64 = 15;

/// The smallest tail ever retained, below which the model is left with no
/// working set at all.
pub const MIN_TAIL_TOKENS: u64 = 4_096;

/// The share of a window a configured tail is capped at. A tail sized for a
/// large model would otherwise fill most of a smaller one after a model
/// switch, and every step would compact again.
pub const MAX_CONFIGURED_TAIL_PERCENT: u64 = 25;

/// The share of the transcript being compacted a retained tail may claim, so a
/// compaction always replaces at least as much as it keeps.
pub const MAX_TAIL_SHARE_PERCENT: u64 = 50;

/// How many recent user turns a compaction keeps when they fit.
///
/// A preference, not a guarantee: one agentic turn routinely runs to a hundred
/// tool calls, and treating the floor as unconditional lets a single turn
/// swallow the whole budget, which is how a compaction ends up keeping
/// everything it meant to free.
pub const MIN_TAIL_TURNS: usize = 2;

/// The share of a window the fixed part of a request may be charged with.
/// Tool definitions and a system prompt are genuinely large, but an overhead
/// measured from a stale usage report should not be allowed to eat the window.
pub const MAX_OVERHEAD_PERCENT: u64 = 50;

/// The smallest output budget a checkpoint request is given. Below this the
/// summary is not worth its latency.
pub const MIN_CHECKPOINT_TOKENS: u64 = 1_024;

/// The largest output budget a checkpoint request asks for. A checkpoint that
/// needs more is transcribing the session rather than distilling it.
pub const MAX_CHECKPOINT_TOKENS: u64 = 8_192;

/// The share of a window the text being summarized may claim. The rest holds
/// the system prompt, the tool definitions, and the checkpoint being written.
pub const REGION_PERCENT: u64 = 60;

/// `percent` of `tokens`, rounded down, without overflowing on a large count.
pub(crate) fn percent_of(tokens: u64, percent: u64) -> u64 {
    tokens.saturating_mul(percent) / 100
}

/// The tokens of a model whose request size is known, or 0 when it is not.
fn limit_of(spec: Option<&ModelSpec>) -> u64 {
    spec.and_then(ModelSpec::input_limit)
        .map(u64::from)
        .unwrap_or(0)
}

/// The most tokens recent conversation a compaction keeps verbatim: an explicit
/// configuration wins up to [`MAX_CONFIGURED_TAIL_PERCENT`] of the window,
/// otherwise [`TAIL_PERCENT`] of it. Either way at least [`MIN_TAIL_TOKENS`],
/// and [`DEFAULT_TAIL_TOKENS`] when the window is unknown and nothing is
/// configured. A configured 0 is read as "nothing configured".
pub fn tail_budget(window: u64, configured: u64) -> u64 {
    if window == 0 {
        return if configured > 0 {
            configured
        } else {
            DEFAULT_TAIL_TOKENS
        };
    }
    if configured > 0 {
        let cap = percent_of(window, MAX_CONFIGURED_TAIL_PERCENT).max(MIN_TAIL_TOKENS);
        return configured.min(cap);
    }
    percent_of(window, TAIL_PERCENT).max(MIN_TAIL_TOKENS)
}

/// The most a retained tail of `tail` tokens may grow to. Honoring
/// [`MIN_TAIL_TURNS`] is a preference bounded by it: without a ceiling one
/// agentic turn can stand in for the whole budget.
pub fn tail_ceiling(tail: u64) -> u64 {
    tail.saturating_mul(2)
}

/// The part of a request no message accounts for — the system prompt and the
/// tool definitions — measured from `reported` request tokens the provider
/// counted against `estimated` tokens of the conversation that request
/// carried.
///
/// Returning 0 when either side is unknown keeps the caller's arithmetic
/// honest instead of inventing a constant, and a figure above
/// [`MAX_OVERHEAD_PERCENT`] of the window is almost always a usage report from
/// a larger earlier request, such as a model swap, so it is capped rather than
/// allowed to starve the tail.
pub fn overhead(reported: u64, estimated: u64, window: u64) -> u64 {
    if reported == 0 || estimated == 0 {
        return 0;
    }
    let overhead = reported.saturating_sub(estimated);
    if overhead == 0 {
        return 0;
    }
    match window {
        0 => overhead,
        window => overhead.min(percent_of(window, MAX_OVERHEAD_PERCENT)),
    }
}

/// How much of a window conversation text may occupy once the fixed cost of a
/// request is subtracted: never less than half the window, so a wild overhead
/// measurement degrades gracefully.
pub fn usable_window(window: u64, overhead: u64) -> u64 {
    if window == 0 {
        return 0;
    }
    window.saturating_sub(overhead).max(window / 2)
}

/// The tokens a pending completion needs kept free: `max_output_tokens`, capped
/// at [`MAX_OUTPUT_RESERVE_PERCENT`] of the window. 0 when no completion is
/// pending, or when the window is unknown and nothing can be said.
pub fn output_reserve(window: u64, max_output_tokens: u64) -> u64 {
    if window == 0 || max_output_tokens == 0 {
        return 0;
    }
    max_output_tokens.min(percent_of(window, MAX_OUTPUT_RESERVE_PERCENT))
}

/// The tokens that must stay free before another round trip is worth
/// attempting.
///
/// `max_output_tokens` is the completion the next request will ask for:
/// providers reject a request outright when prompt plus `max_tokens` exceeds
/// the window, so a pending completion that does not fit has to be paid for
/// before the cliff edge rather than at it.
pub fn reserve(window: u64, max_output_tokens: u64) -> u64 {
    if window == 0 {
        return 0;
    }
    let mut reserve = percent_of(window, SMALL_WINDOW_PERCENT);
    if window > LARGE_WINDOW_THRESHOLD {
        reserve = LARGE_WINDOW_RESERVE;
    }
    reserve.max(output_reserve(window, max_output_tokens))
}

/// Whether enough of the window is used that the next round trip is at risk.
///
/// An unknown window disables automatic compaction, which keeps custom and
/// local models from being summarized away on their first turn.
pub fn should_compact(used: u64, window: u64, max_output_tokens: u64) -> bool {
    if window == 0 {
        return false;
    }
    window.saturating_sub(used) <= reserve(window, max_output_tokens)
}

/// The `max_tokens` a summarization request should ask for, and whether the
/// window could not even afford [`MIN_CHECKPOINT_TOKENS`].
///
/// Left unset, the provider applies its own default, and a model whose default
/// is generous can push prompt plus completion past the context window. A
/// request to summarize a nearly full session is then rejected for being too
/// long, which is exactly the failure compaction exists to prevent. The
/// reserve for future turns is deliberately not subtracted here: this request
/// only has to fit itself.
pub fn checkpoint_output_budget(window: u64, prompt: u64, model_default: u64) -> (u64, bool) {
    let mut budget = MAX_CHECKPOINT_TOKENS;
    if model_default > 0 && model_default < budget {
        budget = model_default;
    }
    let mut tight = false;
    if window > 0 {
        let room = window.saturating_sub(prompt);
        if room < budget {
            budget = room;
        }
        tight = budget < MIN_CHECKPOINT_TOKENS;
    }
    (budget.max(MIN_CHECKPOINT_TOKENS), tight)
}

/// The largest transcript region a single summarization request may carry, or
/// 0 when the window is unknown and nothing can be said.
///
/// A region larger than the request can carry is truncated by some servers
/// rather than rejected, which writes a checkpoint that never saw most of what
/// it replaced. A caller above this limit summarizes the pruned view instead.
pub fn region_limit(window: u64) -> u64 {
    if window == 0 {
        return 0;
    }
    percent_of(window, REGION_PERCENT)
}

impl ModelSpec {
    /// The window a request to this model is budgeted against: its input limit
    /// when known, else 0.
    ///
    /// [`input_limit`](Self::input_limit) is the right size here rather than
    /// the context window, because compaction is about what a request may
    /// send.
    pub fn request_window(&self) -> u64 {
        limit_of(Some(self))
    }
}

#[cfg(test)]
mod tests;
