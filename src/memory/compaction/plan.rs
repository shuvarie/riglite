//! Where a compaction cuts a conversation.
//!
//! `cut_at` walks back from the newest message until it has kept enough and
//! cuts before a reply, which is right for the shape it assumes. A planning
//! pass over a real session wants three more claims:
//!
//! - the tail is a *preference*, held under a ceiling, so one agentic turn
//!   cannot stand in for the whole budget;
//! - a compaction never keeps more than it replaces, or it frees nothing;
//! - when a single turn is too large to keep whole, the cut goes inside it
//!   rather than swallowing the budget — and when even that is impossible, the
//!   caller is told instead of promised a budget that was not honored.
//!
//! [`plan_cut`] states all three, and never separates a tool call from its
//! result either way.
//!
//! ```
//! use std::sync::Arc;
//!
//! use riglite::memory::{CutPolicy, HeuristicTokenCounter, plan_cut};
//! use riglite::message::Message;
//!
//! let messages: Vec<Arc<Message>> = (0..8)
//!     .map(|turn| Arc::new(Message::user(format!("turn {turn} {}", "x".repeat(400)))))
//!     .collect();
//! let cut = plan_cut(
//!     &messages,
//!     0,
//!     CutPolicy::new(200),
//!     &HeuristicTokenCounter::default(),
//! )
//! .expect("a transcript over its tail budget has a cut");
//! assert!(cut.index() > 0);
//! assert_eq!(cut.summarized(), cut.index());
//! assert!(!cut.split_turn());
//! ```

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::catalog::ModelSpec;
use crate::memory::TokenCounter;
use crate::message::{CallId, Message, UserContent};

use super::budget::{self, percent_of};

/// How much of a conversation a compaction keeps, and how far it may bend the
/// preference to do so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutPolicy {
    /// The budget of most recent conversation retained verbatim.
    keep_recent_tokens: u64,
    /// Recent user turns retained when they fit under the ceiling.
    min_tail_turns: usize,
    /// How large the retained tail may grow while honoring
    /// [`min_tail_turns`](Self::min_tail_turns). Zero means twice
    /// `keep_recent_tokens`.
    max_tail_tokens: u64,
}

impl CutPolicy {
    /// A policy keeping `keep_recent_tokens` verbatim, with
    /// [`MIN_TAIL_TURNS`](crate::memory::MIN_TAIL_TURNS) as the preference and
    /// no ceiling of its own.
    pub fn new(keep_recent_tokens: u64) -> Self {
        Self {
            keep_recent_tokens,
            min_tail_turns: super::MIN_TAIL_TURNS,
            max_tail_tokens: 0,
        }
    }

    /// A policy for `spec`, keeping [`tail_budget`](crate::memory::tail_budget)
    /// of it: a configured value up to a share of the window, else a share of
    /// the window.
    pub fn from_spec(spec: Option<&ModelSpec>, configured: u64) -> Self {
        let window = spec.map(ModelSpec::request_window).unwrap_or(0);
        Self::new(budget::tail_budget(window, configured))
    }

    /// This policy keeping `turns` recent user turns when they fit; 0 keeps
    /// whole turns only as far as the budget reaches.
    #[must_use = "the setting applies to the returned value"]
    pub fn min_tail_turns(mut self, turns: usize) -> Self {
        self.min_tail_turns = turns;
        self
    }

    /// This policy allowing the tail to grow to `tokens` while honoring the
    /// turn floor; 0 means twice the tail budget.
    #[must_use = "the setting applies to the returned value"]
    pub fn max_tail_tokens(mut self, tokens: u64) -> Self {
        self.max_tail_tokens = tokens;
        self
    }

    /// The tokens of recent conversation kept verbatim.
    pub fn keep_recent_tokens(&self) -> u64 {
        self.keep_recent_tokens
    }

    /// The most the tail may claim, before the share of the transcript is
    /// taken into account.
    pub fn ceiling(&self) -> u64 {
        match self.max_tail_tokens {
            0 => budget::tail_ceiling(self.keep_recent_tokens),
            tokens => tokens,
        }
    }
}

/// Where a compaction of a conversation should cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowCut {
    index: usize,
    summarized: usize,
    kept: usize,
    kept_tokens: u64,
    split_turn: bool,
    ceiling: u64,
}

impl WindowCut {
    /// Where the retained tail begins. Messages before it are summarized;
    /// messages from it on are kept exactly as they are.
    pub fn index(&self) -> usize {
        self.index
    }

    /// How many messages are summarized.
    pub fn summarized(&self) -> usize {
        self.summarized
    }

    /// How many messages are kept verbatim.
    pub fn kept(&self) -> usize {
        self.kept
    }

    /// The estimated size of the retained tail.
    pub fn kept_tokens(&self) -> u64 {
        self.kept_tokens
    }

    /// Whether the tail begins inside a user turn rather than at a turn
    /// boundary, which happens only when no whole-turn tail fits the ceiling.
    /// The summarized region still ends where every tool call has its result,
    /// so nothing is orphaned.
    pub fn split_turn(&self) -> bool {
        self.split_turn
    }

    /// The most the tail was allowed to claim, after the share of the
    /// transcript was taken into account.
    pub fn ceiling(&self) -> u64 {
        self.ceiling
    }

    /// Whether the retained tail is larger than the policy allows. It is
    /// possible when no safe boundary inside an oversized turn would leave a
    /// working set worth keeping, and callers should surface it rather than
    /// pretend the budget was honored.
    pub fn over_ceiling(&self) -> bool {
        self.kept_tokens > self.ceiling
    }
}

/// Where compacting `messages` should cut: the first message kept, with what
/// each side of the cut holds.
///
/// `from` is how many leading messages are summarized already
/// ([`summarized_prefix`](crate::memory::summarized_prefix)), so a new
/// compaction folds the earlier summary in rather than reading past it.
///
/// The cut prefers a user turn boundary, keeping the summarized region a whole
/// number of turns, and holds to that whenever the result fits the ceiling.
/// When the smallest whole-turn tail does not fit, it cuts at the nearest safe
/// boundary inside the turn instead: a long-running turn with hundreds of tool
/// calls would otherwise be retained entire, and "keep 8k of recent work"
/// would mean "keep 25k", which is how compaction stops freeing anything.
///
/// Either way a cut never separates a tool call from its result.
///
/// `None` when nothing is worth compacting: the whole transcript already fits
/// the retained tail, or no legal cut point exists ahead of it.
pub fn plan_cut(
    messages: &[Arc<Message>],
    from: usize,
    policy: CutPolicy,
    counter: &impl TokenCounter,
) -> Option<WindowCut> {
    let len = messages.len();
    if policy.keep_recent_tokens == 0 || from + 1 >= len {
        return None;
    }

    let boundaries = valid_cuts(messages, from);
    if boundaries.is_empty() {
        return None;
    }

    // One pass of estimates, so every range below is a subtraction rather than
    // a rescan. A session can hold three thousand messages and a compaction
    // should not have to revisit each of them once per candidate cut.
    let prefix = prefix_estimates(messages, counter);
    let total = prefix.last().copied().unwrap_or_default();
    let kept = |at: usize| total.saturating_sub(prefix.get(at).copied().unwrap_or_default());

    // Land on the first turn boundary at or after the point where the running
    // total from the end reaches the budget.
    let mut cut = None;
    for at in (from..len).rev() {
        if kept(at) >= policy.keep_recent_tokens {
            cut = Some(snap_forward(&boundaries, at));
            break;
        }
    }
    // The whole transcript fits inside the tail budget, so summarizing it
    // would trade fidelity for no space at all.
    let mut cut = cut?;

    // Widen to honor the turn floor, but only while the tail stays inside its
    // ceiling. The ceiling is also taken as a share of what is actually there:
    // when compaction fires early the window-sized tail can cover nearly the
    // whole transcript, and the checkpoint would replace a couple of messages.
    let ceiling = policy
        .ceiling()
        .min(percent_of(kept(from), budget::MAX_TAIL_SHARE_PERCENT));
    while policy.min_tail_turns > 0
        && count_turns(messages.get(cut..).unwrap_or_default()) < policy.min_tail_turns
    {
        let Some(previous) = snap_backward(&boundaries, cut) else {
            break;
        };
        if previous >= cut || kept(previous) > ceiling {
            break;
        }
        cut = previous;
    }

    // The ceiling is a post-condition, not only a limit on widening: the cut
    // above can land before a turn far larger than the budget, and honoring
    // that silently is the overshoot this whole path exists to stop.
    let mut split_turn = false;
    if kept(cut) > ceiling {
        let inner = tighten(&safe_cuts(messages), cut, &kept, ceiling);
        if inner > cut {
            cut = inner;
            split_turn = messages
                .get(cut)
                .is_some_and(|message| !starts_turn(message));
        }
    }

    if cut <= from {
        return None;
    }

    Some(WindowCut {
        index: cut,
        summarized: cut - from,
        kept: len - cut,
        kept_tokens: kept(cut),
        split_turn,
        ceiling,
    })
}

/// Moves a cut forward to the first safe boundary that fits the ceiling.
///
/// Boundaries arrive in order and a later cut always keeps less, so the first
/// one that fits is also the one that keeps the most context while still
/// honoring the ceiling. Returns the original cut when nothing inside the turn
/// fits: a working set that is too large beats a working set that is gone.
fn tighten(safe: &[usize], cut: usize, kept: &impl Fn(usize) -> u64, ceiling: u64) -> usize {
    for &boundary in safe {
        if boundary <= cut {
            continue;
        }
        if kept(boundary) <= ceiling {
            return boundary;
        }
    }
    cut
}

/// Every index that begins a step: a point where each tool call already made
/// has its result on the same side of the cut.
///
/// A call and its result live in separate messages, so an arbitrary interior
/// index would strand a result without its call and the provider would reject
/// the request. Turn boundaries satisfy this by construction.
fn safe_cuts(messages: &[Arc<Message>]) -> Vec<usize> {
    let mut pending: BTreeSet<CallId> = BTreeSet::new();
    let mut cuts = Vec::with_capacity(messages.len());
    for (at, message) in messages.iter().enumerate() {
        if at > 0 && pending.is_empty() {
            cuts.push(at);
        }
        match message.as_ref() {
            Message::Assistant(reply) => {
                for call in reply.tool_calls() {
                    pending.insert(call.id.clone());
                }
            }
            Message::User { content } => {
                for item in content {
                    if let UserContent::ToolResult(result) = item {
                        pending.remove(&result.call);
                    }
                }
            }
            Message::System { .. } => {}
        }
    }
    cuts
}

/// The running estimate of `messages[..i]`, so the size of any range is a
/// subtraction.
fn prefix_estimates(messages: &[Arc<Message>], counter: &impl TokenCounter) -> Vec<u64> {
    let mut prefix: Vec<u64> = Vec::with_capacity(messages.len() + 1);
    prefix.push(0);
    for message in messages {
        let total = prefix
            .last()
            .copied()
            .unwrap_or_default()
            .saturating_add(counter.count(message) as u64);
        prefix.push(total);
    }
    prefix
}

/// The indices a compaction prefers to cut at: every message that starts a
/// fresh user turn, which keeps the summarized region a whole number of turns
/// and leaves every tool call with the results that follow it.
fn valid_cuts(messages: &[Arc<Message>], from: usize) -> Vec<usize> {
    messages
        .iter()
        .enumerate()
        .skip(from + 1)
        .filter(|(_, message)| starts_turn(message))
        .map(|(at, _)| at)
        .collect()
}

/// Whether `message` opens a new user turn.
///
/// A user message carrying tool results is not one: this format answers a
/// reply's calls in user messages of their own, so counting those as turns
/// would make every tool exchange a turn boundary and the turn floor
/// meaninglessly easy to meet.
fn starts_turn(message: &Message) -> bool {
    match message {
        Message::User { content } => !content
            .iter()
            .any(|item| matches!(item, UserContent::ToolResult(_))),
        Message::System { .. } | Message::Assistant(_) => false,
    }
}

/// The first cut at or after `at`, falling back to the last known cut when the
/// budget runs out past every boundary.
fn snap_forward(cuts: &[usize], at: usize) -> usize {
    for &cut in cuts {
        if cut >= at {
            return cut;
        }
    }
    *cuts.last().unwrap_or(&at)
}

/// The last cut strictly before `at`, or `None`.
fn snap_backward(cuts: &[usize], at: usize) -> Option<usize> {
    cuts.iter().copied().rfind(|&cut| cut < at)
}

/// How many user turns `messages` opens.
fn count_turns(messages: &[Arc<Message>]) -> usize {
    messages
        .iter()
        .filter(|message| starts_turn(message))
        .count()
}

#[cfg(test)]
mod tests;
