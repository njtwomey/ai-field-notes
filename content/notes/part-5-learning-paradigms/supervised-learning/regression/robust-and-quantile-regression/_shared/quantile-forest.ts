/**
 * Quantile regression forests (Meinshausen 2006) read off a fitted omai random forest. Stands in for a missing engine
 * `quantileForest` (see OMAI_ENGINE_GAPS.md): the forest, its leaf map `apply` and the weighted quantile come from
 * omai-engine; the co-membership weights are composed here.
 */

import { weightedQuantile } from 'omai-engine/learn'
import { type Tensor, type TensorLike, toFlat } from 'omai-engine/tensor'

/** What a quantile forest needs from a fitted forest: the leaf each row reaches in each tree, `[m, trees]`. */
export interface LeafMap {
  readonly apply: (x: TensorLike) => Tensor
}

/**
 * The forest weights of the training rows for each new row: tree t gives every training row in the new row's leaf the
 * weight 1 / (rows in that leaf), and the forest averages over trees. Each row of the result sums to 1.
 */
export function forestWeights(forest: LeafMap, xTrain: number[][], xNew: number[][]): Float64Array[] {
  const trainLeaves = toFlat(forest.apply(xTrain))
  const newLeaves = toFlat(forest.apply(xNew))
  const n = xTrain.length
  const trees = trainLeaves.length / Math.max(1, n)
  // Per tree: leaf id -> the training rows in it.
  const members: Map<number, number[]>[] = Array.from({ length: trees }, () => new Map())
  for (let i = 0; i < n; i++)
    for (let t = 0; t < trees; t++) {
      const leaf = trainLeaves[i * trees + t] ?? 0
      const list = members[t]?.get(leaf)
      if (list) list.push(i)
      else members[t]?.set(leaf, [i])
    }
  return xNew.map((_, r) => {
    const w = new Float64Array(n)
    for (let t = 0; t < trees; t++) {
      const rows = members[t]?.get(newLeaves[r * trees + t] ?? -1) ?? []
      for (const i of rows) w[i] = (w[i] ?? 0) + 1 / (rows.length * trees)
    }
    return w
  })
}

/**
 * Conditional quantiles from a quantile regression forest: for each new row, the weighted quantiles of the training
 * targets under the forest weights (the smallest target whose cumulative weight reaches the level). Returns one array
 * per level, each with one value per new row.
 */
export function forestQuantiles(
  forest: LeafMap,
  xTrain: number[][],
  yTrain: readonly number[],
  xNew: number[][],
  levels: readonly number[],
): number[][] {
  const weights = forestWeights(forest, xTrain, xNew)
  return levels.map((q) => weights.map((w) => weightedQuantile(yTrain, w, q)))
}
