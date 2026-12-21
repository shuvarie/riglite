//! How a tool's calls are scheduled within one reply's batch.
//!
//! A batch is bounded by the run's `tool_concurrency`: calls past the bound
//! wait for a slot. A tool whose work is long and does not touch the
//! workspace — handing a task to another agent, say — declares itself
//! [`Unbounded`](Scheduling::Unbounded) so its calls start with the batch and
//! neither queue behind nor hold back their siblings.
//!
//! ```
//! use riglite::tool::Scheduling;
//!
//! assert_eq!(Scheduling::default(), Scheduling::Pooled);
//! ```

/// How the calls of one tool are scheduled within one assistant reply's batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scheduling {
    /// The call counts against the run's `tool_concurrency`: it waits for a
    /// slot when the batch's bound is taken (the default).
    #[default]
    Pooled,
    /// The call starts with the batch and never waits for a slot, whatever
    /// `tool_concurrency` is: a sibling's long run does not delay it, and it
    /// does not delay its siblings.
    Unbounded,
}
