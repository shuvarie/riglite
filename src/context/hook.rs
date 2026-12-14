use std::sync::{Arc, Mutex, PoisonError};

use crate::agent::agent::{
    AgentHook, CompletionCallAction, CompletionCallEvent, HookContext, ModelTurnAction,
    ModelTurnFinished,
};
use crate::agent::run::patch::RequestPatch;
use crate::completion::Message;
use crate::completion::Usage;
use crate::wasm_compat::WasmCompatSend;

use super::{Budget, TrimPlan, estimate};

/// What an attempt that reported usage read, and the request it read it from.
#[derive(Debug, Clone, Copy)]
struct Anchor {
    /// Request tokens the provider reported for that attempt: exact.
    request_tokens: u64,
    /// Estimated size of the request it read. `None` for a seeded anchor, which
    /// names usage from a session restored off disk and cannot know the size
    /// that produced it; the forecast then holds at the reported count until an
    /// attempt is measured.
    baseline: Option<u64>,
}

/// Keeps every request inside a [`Budget`] before it is sent.
///
/// The hook forecasts the next request from the last attempt's reported usage
/// plus the change since: a provider's own count of what it read is exact,
/// while the messages added after it are only an [`estimate`]. Before any
/// attempt has reported usage it falls back to the estimate of the whole
/// request, so a run's first turn is still bounded.
///
/// When the forecast does not fit, the hook patches the history with a
/// [`TrimPlan`]. A turn whose tail and preamble alone exceed the window is
/// stopped rather than sent: no trim can make it fit.
///
/// ```
/// use riglite::context::{Budget, ContextHook};
///
/// let hook = ContextHook::new(Budget::new(200_000));
/// assert_eq!(hook.budget().window(), 200_000);
/// ```
#[derive(Debug)]
pub struct ContextHook {
    budget: Budget,
    /// The last attempt that reported usage. `None` until one does.
    anchor: Mutex<Option<Anchor>>,
    /// Estimated size of the request currently in flight, set when it is
    /// decided and consumed when the attempt reports its usage.
    in_flight: Mutex<Option<u64>>,
}

impl Clone for ContextHook {
    /// A clone carries the anchor over, so a hook cloned into a run keeps the
    /// usage already measured for it.
    fn clone(&self) -> Self {
        Self {
            budget: self.budget,
            anchor: Mutex::new(self.anchored()),
            in_flight: Mutex::new(None),
        }
    }
}

impl ContextHook {
    /// A hook enforcing `budget`.
    pub fn new(budget: Budget) -> Self {
        Self {
            budget,
            anchor: Mutex::new(None),
            in_flight: Mutex::new(None),
        }
    }

    /// The budget it enforces.
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// The plan this hook would apply to `history`.
    pub fn plan(&self, history: &[Arc<Message>]) -> TrimPlan {
        TrimPlan::of(history, &self.budget)
    }

    /// Request tokens the last attempt reported, once one has.
    pub fn anchored_request_tokens(&self) -> Option<u64> {
        self.anchored().map(|anchor| anchor.request_tokens)
    }

    /// Forecast from `request_tokens` before any attempt reports usage, as a
    /// session restored off disk does from its last stored
    /// [`Usage::request_tokens`].
    ///
    /// Without a seed a restored session's first request is forecast from the
    /// character heuristic alone, which under-counts a conversation the
    /// provider has already measured. A count the window could not hold is
    /// dropped rather than armed: no single request reads more than the
    /// window, so such a figure describes an aggregate, and seeding from it
    /// would stop every resumed run.
    #[must_use = "the setting applies to the returned value"]
    pub fn anchored_at(mut self, request_tokens: u64) -> Self {
        if request_tokens > 0 && request_tokens <= self.budget.window() {
            self.anchor = Mutex::new(Some(Anchor {
                request_tokens,
                baseline: None,
            }));
        }
        self
    }

    /// [`Self::anchored_at`], from a stored usage.
    #[must_use = "the setting applies to the returned value"]
    pub fn anchored_from(self, usage: Usage) -> Self {
        match usage.request_tokens() {
            Some(tokens) => self.anchored_at(tokens),
            None => self,
        }
    }

    fn anchored(&self) -> Option<Anchor> {
        *self.anchor.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The size estimate of `prompt` and `history` together.
    fn size(prompt: &Message, history: &[Arc<Message>]) -> u64 {
        estimate(history).saturating_add(estimate(std::slice::from_ref(&Arc::new(prompt.clone()))))
    }

    /// The tokens a request of `size` is forecast to take.
    fn forecast(&self, size: u64) -> u64 {
        match self.anchored() {
            // The anchor is exact for what that attempt read. What was added
            // since is only estimated, so the delta is the estimated growth,
            // and a history that shrank never credits tokens back: a stale
            // high forecast trims a turn early, a low one overflows.
            Some(anchor) => anchor.request_tokens.saturating_add(
                anchor
                    .baseline
                    .map_or(0, |baseline| size.saturating_sub(baseline)),
            ),
            None => size,
        }
    }
}

impl AgentHook for ContextHook {
    fn name(&self) -> Option<String> {
        Some(format!("context-budget/{}", self.budget.window()))
    }

    async fn on_completion_call(
        &self,
        _ctx: &HookContext,
        event: CompletionCallEvent<'_>,
    ) -> CompletionCallAction {
        let size = Self::size(event.prompt, event.history);
        let sent = self.forecast(size);

        if self.budget.fits(sent) {
            // The attempt reports its own usage next; the size it is being
            // sent at is what the next forecast measures the change against.
            *self
                .in_flight
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(size);
            return CompletionCallAction::Continue;
        }

        let plan = TrimPlan::of(event.history, &self.budget);
        if plan.is_unchanged() {
            return CompletionCallAction::stop_with(
                crate::error::ErrorKind::ContextOverflow,
                format!(
                    "the request takes about {sent} tokens, which this {} token budget cannot \
                     hold: the tail and preamble alone leave no room to trim",
                    self.budget.window()
                ),
            );
        }
        // Stubbing old tool results is the only rewrite this hook makes when a
        // caller forbids dropping messages, and a history that still does not fit
        // after it is stopped rather than sent short: a request carrying less than
        // the conversation holds is how a resumed turn stops making sense.
        if !self.budget.allows_drop() && !self.budget.fits(plan.tokens()) {
            return CompletionCallAction::stop_with(
                crate::error::ErrorKind::ContextOverflow,
                format!(
                    "the request still takes about {} tokens after stubbing old tool results, \
                     which this {} token budget cannot hold, and dropping messages is not \
                     allowed",
                    plan.tokens(),
                    self.budget.window()
                ),
            );
        }
        tracing::debug!(
            target: "riglite",
            stubbed = plan.stubbed(),
            dropped = plan.dropped(),
            tokens = plan.tokens(),
            "trimmed the request to its context budget"
        );
        // What is sent is the trimmed history, not the one measured above, so
        // that is the size the next forecast measures growth against.
        *self
            .in_flight
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(plan.tokens());
        CompletionCallAction::patch(RequestPatch::new().history(plan.into_history()))
    }

    fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> impl std::future::Future<Output = ModelTurnAction> + WasmCompatSend {
        let reported = event.usage.request_tokens();
        async move {
            // A provider that reports no input count leaves the anchor alone:
            // replacing it with zero would make the next forecast a pure
            // estimate again, discarding what an earlier attempt measured.
            let Some(request_tokens) = reported else {
                return ModelTurnAction::Continue;
            };
            let baseline = *self
                .in_flight
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *self.anchor.lock().unwrap_or_else(PoisonError::into_inner) = Some(Anchor {
                request_tokens,
                baseline,
            });
            ModelTurnAction::Continue
        }
    }
}
