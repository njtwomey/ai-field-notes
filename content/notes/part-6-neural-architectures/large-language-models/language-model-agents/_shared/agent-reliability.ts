/**
 * The reliability model of the tool-use note: an agent's task takes n steps, each step is right with probability q,
 * and a check after each step catches a wrong step with probability d and retries it, at most r times. A wrong step
 * that the check misses, or that is still wrong after the last retry, fails the task.
 */

/** Per-step figures of the model: the chance a step ends right, and the attempts it takes on average. */
export interface StepReliability {
  /** Probability that the step ends right (after any retries). */
  readonly success: number
  /** Expected number of attempts of the step. */
  readonly attempts: number
}

/**
 * Attempt j + 1 of a step happens when the first j attempts were all wrong and all caught, with probability
 * ((1 - q) d)^j, so the expected attempts are the sum of those terms for j = 0 … r and the step ends right with
 * probability q times that sum.
 *
 * @param q - Probability that one attempt is right, in [0, 1].
 * @param d - Probability that the check catches a wrong attempt, in [0, 1].
 * @param r - Most retries per step (a non-negative integer; 0 means no retries).
 * @returns The step's success probability and expected attempts.
 */
export function stepReliability(q: number, d: number, r: number): StepReliability {
  const caught = (1 - q) * d
  let attempts = 0
  let term = 1
  for (let j = 0; j <= r; j++) {
    attempts += term
    term *= caught
  }
  return { success: q * attempts, attempts }
}

/** Task success over horizons 1 … nMax: every step must end right. */
export function taskSuccessCurve(stepSuccess: number, nMax: number): { n: number[]; success: number[] } {
  const n = Array.from({ length: nMax }, (_, i) => i + 1)
  return { n, success: n.map((k) => stepSuccess ** k) }
}
