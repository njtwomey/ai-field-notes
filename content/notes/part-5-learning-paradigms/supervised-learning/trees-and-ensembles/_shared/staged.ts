/**
 * Raw predictions of a fitted gradient-boosting model after every stage, accumulated one tree at a time with omai's
 * `treeOutputs`. omai's own `stagedDecisionFunction` recomputes each prefix from scratch, which is quadratic in the
 * number of stages (about a second for 100 rows and 400 stages); this pass is linear (see OMAI_ENGINE_GAPS.md).
 */
import type { GradientBoostingParams } from 'omai-engine/ensembles'
import { toFlat } from 'omai-engine/tensor'
import { treeOutputs } from 'omai-engine/trees'

/** `out[m]`: the raw prediction of every row after m stages, from `out[0]` (the initial constant) to all stages. */
export function stagedRaw(params: GradientBoostingParams, x: readonly (readonly number[])[]): Float64Array[] {
  const f = new Float64Array(x.length).fill(params.init[0] ?? 0)
  const rows = x.map((r) => [...r])
  const out = [Float64Array.from(f)]
  for (const stage of params.stages) {
    const tree = stage[0]
    if (tree === undefined) break
    const o = toFlat(treeOutputs(tree, rows))
    for (let i = 0; i < f.length; i++) f[i] += params.learningRate * o[i]
    out.push(Float64Array.from(f))
  }
  return out
}
