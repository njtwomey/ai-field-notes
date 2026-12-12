/**
 * Raw predictions of a fitted gradient-boosting model (regression or binary classification) after every stage, with
 * the initial constant as stage 0. omai's `stagedDecisionFunction` gives the stages after the first tree.
 */
import type { GradientBoostingParams } from 'omai-engine/ensembles'
import type { TensorLike } from 'omai-engine/tensor'

/** What {@link stagedRaw} reads from a fitted model. */
export interface StagedModel {
  readonly params: GradientBoostingParams
  readonly stagedDecisionFunction: (x: TensorLike) => Float64Array[]
}

/** `out[m]`: the raw prediction of every row after m stages, from `out[0]` (the initial constant) to all stages. */
export function stagedRaw(model: StagedModel, x: readonly (readonly number[])[]): Float64Array[] {
  const rows = x.map((r) => [...r])
  return [new Float64Array(rows.length).fill(model.params.init[0] ?? 0), ...model.stagedDecisionFunction(rows)]
}
