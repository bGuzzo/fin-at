// TODO Review

use tch::Kind;
use tch::Tensor;

const HEAD_WIDTH_AXIS: i64 = 3;
const SEQUENCE_AXIS: i64 = 2;
const LAST_AXIS: i64 = -1;
const PAIR_STRIDE: i64 = 2;

/// Apply RoPE with positions 0, 1, 2, ... along the sequence.
/// Only relative offsets matter, so the origin is irrelevant.
/// Ref: https://arxiv.org/abs/2104.09864
pub fn apply_rotary(
    // [batch, heads, sequence, head_width]
    states: &Tensor,
) -> Tensor {
    validate_rotary_inputs(states);

    let head_width: i64 = states.size()[HEAD_WIDTH_AXIS as usize];

    // [sequence]
    let positions: Tensor = build_positions(states);
    // [sequence, half_width]
    let phases: Tensor = build_phases(states, &positions, head_width);
    let cosine_phases: Tensor = phases.cos().to_kind(states.kind());
    let sine_phases: Tensor = phases.sin().to_kind(states.kind());

    // [batch, heads, sequence, half_width]
    let even_states: Tensor = states.slice(HEAD_WIDTH_AXIS, Some(0), None, PAIR_STRIDE);
    let odd_states: Tensor = states.slice(HEAD_WIDTH_AXIS, Some(1), None, PAIR_STRIDE);
    let rotated_even_states: Tensor = &even_states * &cosine_phases - &odd_states * &sine_phases;
    let rotated_odd_states: Tensor = &even_states * &sine_phases + &odd_states * &cosine_phases;

    // [batch, heads, sequence, head_width]
    Tensor::stack(&[rotated_even_states, rotated_odd_states], LAST_AXIS).flatten(-2, LAST_AXIS)
}

/// [sequence]
fn build_positions(states: &Tensor) -> Tensor {
    let sequence: i64 = states.size()[SEQUENCE_AXIS as usize];
    Tensor::arange_start(0, sequence, (Kind::Int64, states.device()))
}

/// Build the (sequence, width / 2) phase table for each adjacent feature pair.
fn build_phases(states: &Tensor, positions: &Tensor, head_width: i64) -> Tensor {
    let half_width: i64 = head_width / PAIR_STRIDE;

    // [half_width]
    let exponents: Tensor = Tensor::arange_start(0, half_width, (Kind::Float, states.device()))
        * PAIR_STRIDE as f64
        / head_width as f64;
    let frequencies: Tensor = Tensor::pow_scalar(10000.0, &exponents.neg());

    // [sequence, half_width]
    let scaled: Tensor = positions
        .to_kind(Kind::Float)
        .unsqueeze(LAST_AXIS)
        .to_device(states.device())
        * &frequencies;

    log::debug!(
        "Applied rotary phases: head_width={}, half_width={}, sequence={}.",
        head_width,
        half_width,
        positions.size()[0]
    );

    scaled
}

/// Reject inputs that cannot produce a valid rotation.
fn validate_rotary_inputs(states: &Tensor) {
    let dimensions: Vec<i64> = states.size();

    assert!(
        dimensions.len() == 4,
        "Rotary states need batch, heads, sequence, and width dimensions."
    );
    assert!(
        dimensions[HEAD_WIDTH_AXIS as usize] >= 2
            && dimensions[HEAD_WIDTH_AXIS as usize] % PAIR_STRIDE == 0,
        "Rotary states need a positive, even head width."
    );
}
