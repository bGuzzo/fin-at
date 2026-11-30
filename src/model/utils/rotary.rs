use tch::Kind;
use tch::Tensor;

const HEAD_WIDTH_AXIS: i64 = 3;
const LAST_AXIS: i64 = -1;
const PAIR_STRIDE: i64 = 2;

/// Apply RoPE with the positions the caller supplies, without gaps.
/// The Fin-DT caller uses history [-Tin, -1] then forecast [0, Tout - 1].
/// Ref: https://arxiv.org/abs/2104.09864
pub fn apply_rotary(
    // [batch, heads, sequence, head_width]
    states: &Tensor,
    // [sequence]
    positions: &Tensor,
) -> Tensor {
    validate_rotary_inputs(states, positions);

    let head_width: i64 = states.size()[HEAD_WIDTH_AXIS as usize];
    // [sequence, half_width]
    let phases: Tensor = build_phases(states, positions, head_width);

    // [sequence, half_width]
    let cosine_phases: Tensor = phases.cos().to_kind(states.kind());
    let sine_phases: Tensor = phases.sin().to_kind(states.kind());

    // [batch, heads, sequence, half_width]
    let even_states: Tensor = states.slice(HEAD_WIDTH_AXIS, Some(0), None, PAIR_STRIDE);
    let odd_states: Tensor = states.slice(HEAD_WIDTH_AXIS, Some(1), None, PAIR_STRIDE);

    // [batch, heads, sequence, half_width]
    let rotated_even_states: Tensor = &even_states * &cosine_phases - &odd_states * &sine_phases;
    let rotated_odd_states: Tensor = &even_states * &sine_phases + &odd_states * &cosine_phases;
    Tensor::stack(&[rotated_even_states, rotated_odd_states], LAST_AXIS).flatten(-2, LAST_AXIS)
}

/// Build the (sequence, width / 2) phase table for each adjacent feature pair.
fn build_phases(states: &Tensor, positions: &Tensor, head_width: i64) -> Tensor {
    let half_width: i64 = head_width / PAIR_STRIDE;

    // [half_width]
    let exponents: Tensor = Tensor::arange_start(0, half_width, (Kind::Float, states.device()))
        * PAIR_STRIDE as f64
        / head_width as f64;
    // [half_width]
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
fn validate_rotary_inputs(states: &Tensor, positions: &Tensor) {
    let dimensions: Vec<i64> = states.size();
    let position_dimensions: Vec<i64> = positions.size();

    assert!(
        dimensions.len() == 4,
        "Rotary states need batch, heads, sequence, and width dimensions."
    );
    assert!(
        dimensions[HEAD_WIDTH_AXIS as usize] >= 2
            && dimensions[HEAD_WIDTH_AXIS as usize] % PAIR_STRIDE == 0,
        "Rotary states need a positive, even head width."
    );
    assert!(
        position_dimensions.len() == 1,
        "Rotary positions need one dimension."
    );
    assert!(
        position_dimensions[0] == dimensions[2],
        "Rotary positions must match the sequence length."
    );
}
