use super::*;
use crate::providers::registry::ProviderId;

fn spec(window: u32, input: Option<u32>) -> ModelSpec {
    let vendor = ProviderId::catalog("ollama").expect("a known vendor");
    let spec = ModelSpec::new(vendor, "test").with_context_window(window);
    match input {
        Some(tokens) => spec.with_max_input_tokens(tokens),
        None => spec,
    }
}

/// A tail follows the window rather than a constant: a fixed twenty thousand
/// tokens is a rounding error on a large window and most of a small one.
#[test]
fn the_tail_follows_the_window() {
    assert_eq!(tail_budget(65_536, 0), 9_830);
    assert_eq!(tail_budget(128_000, 0), 19_200);
    assert_eq!(tail_budget(600_000, 0), 90_000);
    // A window too small for the share still leaves a working set.
    assert_eq!(tail_budget(20_000, 0), MIN_TAIL_TOKENS);
}

/// An explicit configuration wins, up to a share of the window: a tail sized
/// for a large model would otherwise fill most of a smaller one after a model
/// switch, and every step would compact again.
#[test]
fn a_configured_tail_is_capped_at_a_share_of_the_window() {
    assert_eq!(tail_budget(128_000, 8_000), 8_000);
    assert_eq!(tail_budget(128_000, 100_000), 32_000);
    assert_eq!(tail_budget(600_000, 400_000), 150_000);
}

/// A configured 0 is "nothing configured", not "keep nothing".
#[test]
fn an_unknown_window_falls_back_to_the_default_tail() {
    assert_eq!(tail_budget(0, 0), DEFAULT_TAIL_TOKENS);
    assert_eq!(tail_budget(0, 8_000), 8_000);
}

#[test]
fn the_ceiling_is_twice_the_tail() {
    assert_eq!(tail_ceiling(20_000), 40_000);
    assert_eq!(tail_ceiling(0), 0);
}

#[test]
fn overhead_is_measured_rather_than_guessed() {
    assert_eq!(overhead(40_000, 25_000, 200_000), 15_000);
    // A reported count at or below the estimate says nothing about the
    // invisible part, so it contributes nothing.
    assert_eq!(overhead(25_000, 25_000, 200_000), 0);
    assert_eq!(overhead(1_000, 5_000, 200_000), 0);
    // Either side unknown: no figure rather than an invented one.
    assert_eq!(overhead(0, 25_000, 200_000), 0);
    assert_eq!(overhead(40_000, 0, 200_000), 0);
}

/// A usage report from a larger earlier request, such as a model swap, must
/// not be allowed to eat the window.
#[test]
fn overhead_is_capped_at_half_the_window() {
    assert_eq!(overhead(1_000_000, 10_000, 200_000), 100_000);
    // An unknown window caps nothing.
    assert_eq!(overhead(40_000, 10_000, 0), 30_000);
}

#[test]
fn the_usable_window_never_falls_below_half() {
    assert_eq!(usable_window(600_000, 0), 600_000);
    assert_eq!(usable_window(200_000, 15_000), 185_000);
    assert_eq!(usable_window(100_000, 90_000), 50_000);
    assert_eq!(usable_window(0, 15_000), 0);
}

/// The reserve covers the completion the next request will ask for, because a
/// provider rejects a request whose prompt plus `max_tokens` exceeds the
/// window.
#[test]
fn the_reserve_covers_the_pending_completion() {
    assert_eq!(reserve(128_000, 0), 25_600);
    assert_eq!(reserve(600_000, 0), LARGE_WINDOW_RESERVE);
    assert_eq!(reserve(128_000, 30_000), 30_000);
    // A generous completion is held to a share of the window.
    assert_eq!(reserve(128_000, 1_000_000), 32_000);
    assert_eq!(reserve(0, 30_000), 0);
}

#[test]
fn an_unknown_window_disables_automatic_compaction() {
    assert!(!should_compact(0, 0, 0));
    assert!(!should_compact(100_000, 128_000, 0));
    assert!(should_compact(105_000, 128_000, 0));
    // The pending completion brings the cliff edge closer.
    assert!(should_compact(100_000, 128_000, 30_000));
}

#[test]
fn a_checkpoint_request_is_budgeted() {
    assert_eq!(checkpoint_output_budget(200_000, 10_000, 0), (8_192, false));
    // A model whose own default is lower keeps it.
    assert_eq!(
        checkpoint_output_budget(200_000, 10_000, 2_000),
        (2_000, false)
    );
    // Room left below the floor: the request is still sent, and flagged.
    assert_eq!(checkpoint_output_budget(200_000, 199_000, 0), (1_024, true));
    assert_eq!(checkpoint_output_budget(200_000, 200_000, 0), (1_024, true));
    assert_eq!(
        checkpoint_output_budget(200_000, 190_000, 0),
        (8_192, false)
    );
    // Nothing known: the largest checkpoint worth writing.
    assert_eq!(checkpoint_output_budget(0, 10_000, 0), (8_192, false));
}

#[test]
fn the_region_limit_is_a_share_of_the_window() {
    assert_eq!(region_limit(200_000), 120_000);
    assert_eq!(region_limit(0), 0);
}

/// The plan is budgeted against what a request may send, which is the input
/// limit when the provider caps it below the window.
#[test]
fn the_request_window_prefers_the_input_limit() {
    assert_eq!(spec(131_072, None).request_window(), 131_072);
    assert_eq!(spec(131_072, Some(100_000)).request_window(), 100_000);
    assert_eq!(spec(0, None).request_window(), 0);
}
