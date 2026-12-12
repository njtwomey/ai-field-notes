/**
 * MADE's connectivity masks (Germain et al., 2015) for the figures of the NADE and MADE note. The engine's
 * `madeMasks(d, hidden)` (omai-engine/dists, `bijectors.madeMasks`) gives the masks for the natural input order with
 * hidden degrees assigned cyclically; this module adds an input ordering and randomly drawn hidden degrees, the two
 * choices that order-agnostic and connectivity-agnostic training resample, and stands in for those options of the
 * engine function (see OMAI_ENGINE_GAPS.md). The rule is the engine's: a hidden unit of degree m sees the inputs and
 * hidden units of degree at most m, and the output of an input of degree k sees the hidden units of degree below k.
 */
import { bijectors } from 'omai-engine/dists'
import { keyFromPath, permutation, randint } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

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

const maskFrom = (inDeg: readonly number[], outDeg: readonly number[], output: boolean): number[][] =>
  inDeg.map((a) => outDeg.map((b) => ((output ? b > a : b >= a) ? 1 : 0)))

/**
 * The connectivity of a MADE with d inputs and the given hidden widths.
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
  const { ordering, degrees, seed } = options
  const order =
    ordering === 'natural'
      ? Array.from({ length: d }, (_, i) => i + 1)
      : ordering === 'reversed'
        ? Array.from({ length: d }, (_, i) => d - i)
        : Array.from(toFlat(permutation(keyFromPath(seed, 1), d)), (p) => p + 1)
  let masks: number[][][]
  let hidden: number[][]
  if (ordering === 'natural' && degrees === 'cyclic') {
    masks = bijectors.madeMasks(d, widths).map((m) => toArray(m) as number[][])
    hidden = widths.map((h) => Array.from({ length: h }, (_, k) => (k % (d - 1)) + 1))
  } else {
    hidden = []
    let below = order
    widths.forEach((h, l) => {
      // MADE's rule: a hidden degree is drawn from [min of the layer below, d − 1], so no unit is cut off.
      const low = Math.min(...below)
      const layer =
        degrees === 'cyclic'
          ? Array.from({ length: h }, (_, k) => (k % (d - 1)) + 1)
          : Array.from(toFlat(randint(keyFromPath(seed, 2, l), [h], low, d)), Number)
      hidden.push(layer)
      below = layer
    })
    const levels = [order, ...hidden]
    masks = hidden.map((layer, l) => maskFrom(levels[l] ?? [], layer, false))
    masks.push(maskFrom(hidden[hidden.length - 1] ?? order, order, true))
  }
  // Paths through the masks: reach[j][u] is true when unit u of the current layer depends on input j.
  let reach: boolean[][] = Array.from({ length: d }, (_, j) => Array.from({ length: d }, (_, u) => u === j))
  for (const m of masks)
    reach = reach.map((row) => (m[0] ?? []).map((_, v) => row.some((on, u) => on && (m[u]?.[v] ?? 0) === 1)))
  const depends = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => reach[j]?.[i] ?? false))
  const kept = masks.reduce((s, m) => s + m.flat().reduce((a, b) => a + b, 0), 0)
  const total = masks.reduce((s, m) => s + m.length * (m[0]?.length ?? 0), 0)
  return { order, hidden, masks, depends, kept, total }
}
