/**
 * MADE's connectivity masks (Germain et al., 2015) for the figures of the NADE and MADE note, from the engine's
 * `bijectors.madeMasks` with an input ordering and cyclic or randomly drawn hidden degrees, the two choices that
 * order-agnostic and connectivity-agnostic training resample. A hidden unit of degree m sees the inputs and hidden units
 * of degree at most m, and the output of an input of degree k sees the hidden units of degree below k.
 */
import { bijectors } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

export type Ordering = 'natural' | 'reversed' | 'random'
export type DegreeRule = 'cyclic' | 'random'

/** A MADE network's degrees, masks and the dependencies they imply. */
export interface MadeConnectivity {
  /** The degree of each input: its position (1 … d) in the ordering. Output i has the degree of input i. */
  readonly order: number[]
  /** The degrees of the units of each hidden layer. */
  readonly hidden: number[][]
  /** One 0/1 mask per weight matrix, `[in][out]`: inputs to the first hidden layer, …, last hidden layer to outputs. */
  readonly masks: number[][][]
  /** `depends[i][j]` is true when output i is a function of input j. */
  readonly depends: boolean[][]
  /** Kept and total weights over all the masked matrices. */
  readonly kept: number
  readonly total: number
}

/**
 * The connectivity of a MADE with d inputs and the given hidden widths: the engine's `madeMasks` with the paths through
 * the masks counted.
 *
 * @param d - The number of inputs (at least 2).
 * @param widths - The widths of the hidden layers.
 * @param options - The input ordering and the rule for hidden degrees, with the seed of the random choices.
 * @returns Degrees, masks and dependencies.
 */
export function madeConnectivity(
  d: number,
  widths: readonly number[],
  options: { readonly ordering: Ordering; readonly degrees: DegreeRule; readonly seed: number },
): MadeConnectivity {
  const made = bijectors.madeMasks(d, widths, {
    ordering: options.ordering,
    degrees: options.degrees,
    key: keyFromPath(options.seed, 1),
  })
  const masks = made.masks.map((m) => toArray(m) as number[][])
  // Paths through the masks: reach[j][u] is true when unit u of the current layer depends on input j.
  let reach: boolean[][] = Array.from({ length: d }, (_, j) => Array.from({ length: d }, (_, u) => u === j))
  for (const m of masks)
    reach = reach.map((row) => (m[0] ?? []).map((_, v) => row.some((on, u) => on && (m[u]?.[v] ?? 0) === 1)))
  const depends = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => reach[j]?.[i] ?? false))
  const kept = masks.reduce((s, m) => s + m.flat().reduce((a, b) => a + b, 0), 0)
  const total = masks.reduce((s, m) => s + m.length * (m[0]?.length ?? 0), 0)
  return { order: made.inputDegrees, hidden: made.hiddenDegrees, masks, depends, kept, total }
}
