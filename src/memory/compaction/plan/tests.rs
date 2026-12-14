use super::*;
use crate::memory::HeuristicTokenCounter;
use crate::message::{
    AssistantContent, AssistantMessage, ToolCall, ToolFunction, ToolName, ToolResult,
    ToolResultContent,
};

fn user(text: &str) -> Arc<Message> {
    Arc::new(Message::user(text))
}

fn reply(text: &str) -> Arc<Message> {
    Arc::new(Message::assistant(text))
}

/// Text worth about `tokens` tokens: the default heuristic counts four bytes a
/// token, before the per-message overhead.
fn padded(tokens: usize) -> String {
    "x".repeat(tokens.saturating_mul(4))
}

fn call(id: &str) -> Arc<Message> {
    Arc::new(Message::Assistant(AssistantMessage::new(vec![
        AssistantContent::ToolCall(ToolCall::new(
            CallId::from_wire(id),
            ToolFunction::new(
                ToolName::new("read").expect("a tool name"),
                crate::serde_json::json!({}),
            ),
        )),
    ])))
}

fn answered(id: &str, output: &str) -> Arc<Message> {
    Arc::new(Message::User {
        content: vec![UserContent::ToolResult(ToolResult {
            is_error: false,
            call: CallId::from_wire(id),
            name: ToolName::new("read").expect("a tool name"),
            content: vec![ToolResultContent::text(output)],
        })],
    })
}

/// `count` turns, each a question of about `tokens` tokens and a short answer.
fn turns(count: usize, tokens: usize) -> Vec<Arc<Message>> {
    let mut messages = Vec::with_capacity(count.saturating_mul(2));
    for turn in 0..count {
        messages.push(user(&format!("turn {turn} {}", padded(tokens))));
        messages.push(reply("done"));
    }
    messages
}

/// One turn whose tool loop is longer than any whole-turn tail can afford.
fn one_long_turn(steps: usize) -> Vec<Arc<Message>> {
    let mut messages = vec![user("first"), reply("ok"), user("second")];
    for step in 0..steps {
        messages.push(call(&format!("c{step}")));
        messages.push(answered(&format!("c{step}"), &padded(200)));
    }
    messages.push(reply("done"));
    messages
}

fn total_tokens(messages: &[Arc<Message>]) -> u64 {
    prefix_estimates(messages, &HeuristicTokenCounter::default())
        .last()
        .copied()
        .unwrap_or_default()
}

fn starts_at(messages: &[Arc<Message>], at: usize) -> bool {
    messages.get(at).is_some_and(|message| starts_turn(message))
}

fn turns_kept(messages: &[Arc<Message>], cut: usize) -> usize {
    count_turns(messages.get(cut..).unwrap_or_default())
}

/// Every call before the cut has its result before the cut, and every result
/// before the cut has its call before it: the pairing invariant, stated as a
/// property of whatever cut comes back.
fn assert_pairs_intact(messages: &[Arc<Message>], cut: usize, shape: &str) {
    let mut calls: Vec<(CallId, usize)> = Vec::new();
    let mut results: Vec<(CallId, usize)> = Vec::new();
    for (at, message) in messages.iter().enumerate() {
        match message.as_ref() {
            Message::Assistant(reply) => {
                calls.extend(reply.tool_calls().map(|call| (call.id.clone(), at)));
            }
            Message::User { content } => {
                results.extend(content.iter().filter_map(|item| match item {
                    UserContent::ToolResult(result) => Some((result.call.clone(), at)),
                    _ => None,
                }));
            }
            Message::System { .. } => {}
        }
    }
    for (id, at) in &calls {
        if *at >= cut {
            continue;
        }
        assert!(
            results
                .iter()
                .any(|(answer, answered_at)| answer == id && *answered_at < cut),
            "{shape}: the call {id:?} at {at} is cut from its result by {cut}"
        );
    }
    for (id, at) in &results {
        if *at >= cut {
            continue;
        }
        assert!(
            calls
                .iter()
                .any(|(ask, asked_at)| ask == id && *asked_at < cut),
            "{shape}: the result {id:?} at {at} is cut from its call by {cut}"
        );
    }
}

fn cut_with(messages: &[Arc<Message>], policy: CutPolicy) -> WindowCut {
    plan_cut(messages, 0, policy, &HeuristicTokenCounter::default())
        .expect("a transcript over its tail budget has a cut")
}

/// Splitting a turn is a remedy for an oversized turn, not a new default.
#[test]
fn a_whole_turn_tail_is_preferred() {
    let messages = turns(8, 400);
    let cut = cut_with(&messages, CutPolicy::new(400));
    assert!(starts_at(&messages, cut.index()), "the cut lands on a turn");
    assert!(!cut.split_turn());
    assert!(cut.summarized() >= 1);
    assert!(cut.kept() >= 2, "the whole newest turn is kept");
    assert!(!cut.over_ceiling());
}

/// Honoring the turn floor is a preference bounded by the ceiling: without the
/// bound a single agentic turn stands in for the whole budget.
#[test]
fn the_turn_floor_cannot_break_the_ceiling() {
    let messages = turns(10, 400);
    // The ceiling affords one of these turns and not two, so the floor stops
    // after the one instead of taking both.
    let cut = cut_with(&messages, CutPolicy::new(100).max_tail_tokens(600));
    assert_eq!(turns_kept(&messages, cut.index()), 1);
    assert!(cut.kept_tokens() <= 600, "{}", cut.kept_tokens());
    assert!(!cut.split_turn());
}

/// A compaction always replaces at least as much as it keeps, or it frees
/// nothing: the window-sized tail can otherwise cover nearly the whole
/// transcript when compaction fires early.
#[test]
fn a_compaction_replaces_at_least_half() {
    let messages = turns(20, 400);
    let cut = cut_with(&messages, CutPolicy::new(total_tokens(&messages) / 4));
    assert!(
        cut.summarized() >= cut.kept(),
        "{} summarized against {} kept",
        cut.summarized(),
        cut.kept()
    );
}

/// A long-running turn with hundreds of tool calls would otherwise be retained
/// entire, and "keep a little of the recent work" would mean "keep it all".
#[test]
fn a_turn_too_large_to_keep_whole_is_split() {
    let messages = one_long_turn(20);
    let cut = cut_with(&messages, CutPolicy::new(300));
    assert!(cut.split_turn(), "no whole-turn tail fits the ceiling");
    assert!(!starts_at(&messages, cut.index()));
    assert!(!cut.over_ceiling());
    assert!(cut.kept_tokens() <= cut.ceiling());
    assert_pairs_intact(&messages, cut.index(), "one long turn");
}

/// A single message larger than the ceiling cannot be cut at all, and claiming
/// otherwise would hide the one case a caller needs told.
#[test]
fn a_single_oversized_message_is_reported_rather_than_promised() {
    let mut messages = vec![user("first"), reply("ok"), user("second")];
    messages.push(reply(&padded(4_000)));
    let cut = cut_with(&messages, CutPolicy::new(100));
    assert!(cut.over_ceiling());
    assert!(
        !cut.split_turn(),
        "there is no interior boundary in a message"
    );
}

/// Summarizing a transcript that already fits trades fidelity for no space.
#[test]
fn a_transcript_inside_its_tail_is_left_alone() {
    let messages = turns(3, 100);
    let counter = HeuristicTokenCounter::default();
    assert!(plan_cut(&messages, 0, CutPolicy::new(1_000_000), &counter).is_none());
    assert!(plan_cut(&messages, 0, CutPolicy::new(0), &counter).is_none());
    assert!(plan_cut(&[], 0, CutPolicy::new(100), &counter).is_none());
    // One message ahead of `from` is not a conversation to compact.
    assert!(plan_cut(&messages, messages.len() - 1, CutPolicy::new(100), &counter).is_none());
}

/// An earlier summary is folded in rather than read past: the head a new
/// checkpoint replaces starts at `from`.
#[test]
fn an_earlier_summary_is_folded_in() {
    let messages = turns(6, 400);
    let cut = plan_cut(
        &messages,
        2,
        CutPolicy::new(400),
        &HeuristicTokenCounter::default(),
    )
    .expect("a cut");
    assert!(cut.index() > 2);
    assert_eq!(cut.summarized(), cut.index() - 2);
    assert_eq!(cut.kept(), messages.len() - cut.index());
}

/// This format answers a reply's calls in user messages of their own, so a
/// tool result must not read as a turn boundary.
#[test]
fn a_tool_result_is_not_a_turn_boundary() {
    let messages = vec![
        user("go"),
        call("c1"),
        answered("c1", "ok"),
        user("again"),
        reply("done"),
    ];
    assert_eq!(valid_cuts(&messages, 0), vec![3]);
    assert_eq!(count_turns(&messages), 2);
}

/// The pairing invariant over the shapes a session actually takes.
#[test]
fn no_cut_separates_a_call_from_its_result() {
    let shapes = [
        ("even turns", turns(6, 300)),
        ("one long turn", one_long_turn(6)),
        (
            "single exchange",
            vec![user("go"), call("c1"), answered("c1", "ok")],
        ),
    ];
    for (name, messages) in shapes {
        for tail in [50_u64, 200, 600, 5_000] {
            if let Some(cut) = plan_cut(
                &messages,
                0,
                CutPolicy::new(tail),
                &HeuristicTokenCounter::default(),
            ) {
                assert_pairs_intact(&messages, cut.index(), name);
            }
        }
    }
}
