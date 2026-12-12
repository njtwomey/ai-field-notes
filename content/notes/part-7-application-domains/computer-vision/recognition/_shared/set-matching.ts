/**
 * DETR's bipartite matching of predicted slots to true objects (Carion et al., 2020, section 3.1), composed from engine
 * calls: boxes are converted with `boxConvert`, compared with `generalizedBoxIou`, and the cost matrix is solved by
 * `linearSumAssignment`. It stands in for a set-prediction matcher the engine does not have (OMAI_ENGINE_GAPS.md,
 * recognition-1).
 */
import { generalizedBoxIou } from 'omai-engine/metrics'
import { linearSumAssignment } from 'omai-engine/optim'
import { toArray } from 'omai-engine/tensor'
import { boxConvert, type BoxCoords } from 'omai-engine/vision'

/** A true object: its class and its box as (centre x, centre y, width, height). */
export type Truth = { label: number; box: BoxCoords }
/** A predicted slot: its box (cx, cy, w, h) and class probabilities, the last entry for "no object". */
export type Slot = { box: BoxCoords; probs: readonly number[] }
/** Weights of the three cost terms (DETR: 1, 5 and 2). */
export type MatchWeights = { cls: number; l1: number; giou: number }

/** The cost of matching one truth to one slot, term by term, and the weighted total. */
export type PairCost = { cls: number; l1: number; giou: number; total: number }

/** The matching: for each truth, the slot it is matched to; the cost of every pair; the total of the matched pairs. */
export type Matching = { slotOf: number[]; costs: PairCost[][]; total: number }

/**
 * Match truths to slots one to one at least total cost. The pair cost is −w_cls p̂(c) + w_l1 ‖b − b̂‖₁ − w_giou GIoU(b,
 * b̂), with boxes divided by the image size [width, height] so that the L1 term is in image fractions.
 */
export function matchSlots(
  truths: readonly Truth[],
  slots: readonly Slot[],
  size: readonly [number, number],
  weights: MatchWeights,
): Matching {
  const [W, H] = size
  const norm = (b: BoxCoords): BoxCoords => [b[0] / W, b[1] / H, b[2] / W, b[3] / H]
  const tBoxes = truths.map((t) => norm(t.box))
  const sBoxes = slots.map((s) => norm(s.box))
  const giou = toArray(
    generalizedBoxIou(boxConvert(tBoxes, 'cxcywh', 'xyxy'), boxConvert(sBoxes, 'cxcywh', 'xyxy')),
  ) as number[][]
  const costs = truths.map((t, i) =>
    slots.map((s, j) => {
      const cls = -(s.probs[t.label] ?? 0)
      const l1 = tBoxes[i].reduce((a, v, k) => a + Math.abs(v - sBoxes[j][k]), 0)
      const g = -giou[i][j]
      return { cls, l1, giou: g, total: weights.cls * cls + weights.l1 * l1 + weights.giou * g }
    }),
  )
  const solved = linearSumAssignment(costs.map((row) => row.map((c) => c.total)))
  const slotOf = truths.map(() => -1)
  solved.rowInd.forEach((r, k) => {
    slotOf[r] = solved.colInd[k]
  })
  return { slotOf, costs, total: solved.cost }
}
