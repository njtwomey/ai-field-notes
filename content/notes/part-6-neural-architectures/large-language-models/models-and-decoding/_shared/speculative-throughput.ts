/**
 * The throughput formulas of speculative decoding (Leviathan, Kalman and Matias 2023), for the speculative-decoding
 * note. They stand in for missing engine functions (OMAI_ENGINE_GAPS.md, models-and-decoding-2): the engine's
 * `speculativeAlgorithm` reports the empirical counts of a run but not the closed forms they are compared with.
 */

/**
 * The expected tokens per target call when each of γ draft tokens is accepted independently with probability α:
 * (1 − α^{γ+1}) / (1 − α), and γ + 1 at α = 1.
 *
 * @param alpha - The acceptance rate α in [0, 1].
 * @param gamma - Draft tokens per round γ (a positive integer).
 * @returns The expected tokens emitted per target call.
 */
export const expectedTokensPerCall = (alpha: number, gamma: number) =>
  alpha >= 1 - 1e-9 ? gamma + 1 : (1 - alpha ** (gamma + 1)) / (1 - alpha)

/**
 * The expected speed-up over plain decoding when one draft call costs a fraction c of a target call: the expected
 * tokens per call divided by the cost of a round, γ c + 1 target calls.
 *
 * @param alpha - The acceptance rate α in [0, 1].
 * @param gamma - Draft tokens per round γ.
 * @param cost - The cost c of a draft call relative to a target call.
 * @returns The expected speed-up.
 */
export const speculativeSpeedUp = (alpha: number, gamma: number, cost: number) =>
  expectedTokensPerCall(alpha, gamma) / (gamma * cost + 1)
