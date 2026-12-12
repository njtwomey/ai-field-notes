/**
 * Pedagogical rule extraction in its simplest form, after TREPAN (Craven and Shavlik 1996) without its node-by-node
 * sampling: fit a model of the input distribution to the training rows, draw query inputs from it, label them with the
 * black box, and grow a CART tree (omai `decisionTreeClassifier`) on the labelled training rows and queries.
 *
 * Two models of the inputs: TREPAN's, one Gaussian kernel density estimate per feature sampled independently (omai
 * `gaussianKde` on each column, so the queries follow the marginals and ignore the dependence between features), or
 * one joint Gaussian kernel density estimate (a smoothed bootstrap of the rows).
 *
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md, explanation-by-rules-1): `explain.trepan`, which would
 * also sample at each node under the node's constraints and grow the tree best first.
 */
import { type Key, split } from 'omai-engine/random'
import { gaussianKde } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** How queries are drawn: independent per-feature marginals (TREPAN) or the joint density. */
export type QueryModel = 'marginals' | 'joint'

/** `m` query rows drawn from a kernel density model of the rows (see the module comment). */
export function drawQueries(rows: readonly number[][], m: number, model: QueryModel, key: Key): number[][] {
  if (m <= 0 || rows.length < 2) return []
  const d = rows[0].length
  if (model === 'joint') {
    const z = toFlat(gaussianKde(rows.map((r) => [...r])).resample(key, m))
    return Array.from({ length: m }, (_, i) => Array.from({ length: d }, (_, j) => z[i * d + j]))
  }
  const keys = split(key, d)
  const columns = Array.from({ length: d }, (_, j) => toFlat(gaussianKde(rows.map((r) => r[j])).resample(keys[j], m)))
  return Array.from({ length: m }, (_, i) => columns.map((c) => c[i]))
}
