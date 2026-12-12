/**
 * A toy model of how a reader recalls one fact (the needle) from a long context, for the note on effective context
 * length. The context of L tokens is cut into passages of {@link PASSAGE} tokens. The reader picks one passage by a
 * softmax over scores: the needle's passage scores its salience s above the rest, and every passage gets a positional
 * bonus that decays with its distance from the start (primacy) and from the end (recency) of the context:
 *
 *   b(u) = a_start exp(-u / w) + a_end exp(-(1 - u) / w),
 *
 * where u in [0, 1] is the passage's position as a fraction of the context and w the width of both bonuses. Recall is the probability that the needle's
 * passage is picked. Longer contexts add distractor passages, and passages far from both ends lose the bonus, which
 * gives the U-shaped recall over depth and the fall with length that needle tests measure. It is a caricature with the
 * two effects built in, not a model of attention.
 */
import { softmax, toFlat } from 'omai-engine/tensor'

/** Tokens per passage. */
export const PASSAGE = 250

/** Parameters of the position-bias reader. */
export interface PositionBias {
  /** Score of the needle's passage above a distractor's, in logits. */
  readonly salience: number
  /** Bonus at the very start of the context, in logits. */
  readonly start: number
  /** Bonus at the very end of the context, in logits. */
  readonly end: number
  /** Width of both bonuses, as a fraction of the context. */
  readonly width: number
}

/** The positional bonus of a passage centred at the fraction u of the context. */
export function positionalBonus(p: PositionBias, u: number): number {
  return p.start * Math.exp(-u / p.width) + p.end * Math.exp(-(1 - u) / p.width)
}

/**
 * The probability that the reader picks the needle's passage.
 *
 * @param p - The reader.
 * @param length - Context length in tokens.
 * @param depth - Where the needle sits, as a fraction of the context from the start (0 to 1).
 * @returns Recall in [0, 1].
 */
export function needleRecall(p: PositionBias, length: number, depth: number): number {
  const n = Math.max(1, Math.round(length / PASSAGE))
  const needle = Math.min(n - 1, Math.max(0, Math.floor(depth * n)))
  const scores = Array.from(
    { length: n },
    (_, i) => positionalBonus(p, (i + 0.5) / n) + (i === needle ? p.salience : 0),
  )
  return toFlat(softmax(scores))[needle] ?? Number.NaN
}

/** Recall over a grid: rows are depths, columns are lengths. */
export function recallGrid(p: PositionBias, lengths: readonly number[], depths: readonly number[]): number[][] {
  return depths.map((d) => lengths.map((l) => needleRecall(p, l, d)))
}

/** The mean of each column of a grid (recall averaged over depths). */
export function meanOverDepths(grid: readonly (readonly number[])[]): number[] {
  const cols = grid[0]?.length ?? 0
  return Array.from(
    { length: cols },
    (_, j) => grid.reduce((s, row) => s + (row[j] ?? 0), 0) / Math.max(1, grid.length),
  )
}

/**
 * The effective length: the longest length whose mean recall passes the threshold, provided every shorter length also
 * passes it (RULER's definition, with a threshold in place of a reference model's score).
 *
 * @returns The length, or 0 when even the shortest fails.
 */
export function effectiveLength(lengths: readonly number[], mean: readonly number[], threshold: number): number {
  let best = 0
  for (let j = 0; j < lengths.length; j++) {
    if ((mean[j] ?? 0) < threshold) break
    best = lengths[j] ?? best
  }
  return best
}
