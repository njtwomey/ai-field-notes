/**
 * The cost of dithering on a chain of N states (the depth argument of the exploration chapter's index note): from every
 * state, "right" moves one state right and "left" returns to the start, and the first reward waits at the right end, N
 * right moves from the start. A behaviour that moves right with probability p in every state needs on average
 * E(N) = (p^-N - 1) / (1 - p) steps to get there; the note derives it from E_k = 1 + p E_{k+1} + (1 - p) E_0.
 */

/** Expected steps from the start until the right end of an N-state chain is first reached, moving right w.p. p. */
export function expectedStepsToEnd(n: number, pRight: number): number {
  if (pRight >= 1) return n
  if (pRight <= 0) return Infinity
  return (Math.pow(pRight, -n) - 1) / (1 - pRight)
}
