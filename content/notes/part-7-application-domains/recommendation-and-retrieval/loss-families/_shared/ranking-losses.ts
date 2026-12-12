/**
 * Ranking losses of one list, as functions of the item scores s and graded relevance labels rel (0 = irrelevant).
 * Each returns the loss and its gradient with respect to every score, so a figure can show where each family pushes.
 * Pairwise and lambda losses sum over the pairs (i, j) with rel_i > rel_j. The losses are omai-engine's, summed over
 * the list; the gradients come from reverse-mode autodiff.
 */

import { grad } from 'omai-engine/autodiff'
import {
  binaryCrossEntropyWithLogits,
  lambdaRank,
  listMle,
  listNet,
  mse,
  pairwiseHinge,
  rankNet,
  softmaxRanking,
} from 'omai-engine/losses'
import { item, mul, tensor, toFlat, type Value } from 'omai-engine/tensor'
export type LossId =
  'pointwise-bce' | 'pointwise-mse' | 'ranknet' | 'hinge' | 'lambdarank' | 'listnet' | 'listmle' | 'softmax'

export type LossValue = { loss: number; grad: number[] }

export const LOSSES: Record<LossId, { label: string; family: 'pointwise' | 'pairwise' | 'listwise' }> = {
  'pointwise-bce': { label: 'pointwise: binary cross-entropy', family: 'pointwise' },
  'pointwise-mse': { label: 'pointwise: squared error on grades', family: 'pointwise' },
  ranknet: { label: 'pairwise: logistic (RankNet, BPR)', family: 'pairwise' },
  hinge: { label: 'pairwise: hinge (RankSVM)', family: 'pairwise' },
  lambdarank: { label: 'pairwise: LambdaRank (ΔNDCG-weighted)', family: 'pairwise' },
  softmax: { label: 'listwise: softmax cross-entropy', family: 'listwise' },
  listnet: { label: 'listwise: ListNet (top-one)', family: 'listwise' },
  listmle: { label: 'listwise: ListMLE (Plackett–Luce)', family: 'listwise' },
}

/** Positions (0 = top) of each item when sorted by score, ties broken by index. */
export function ranks(s: number[]): number[] {
  const order = s.map((_, i) => i).sort((a, b) => s[b] - s[a] || a - b)
  const pos = Array<number>(s.length)
  order.forEach((item, r) => (pos[item] = r))
  return pos
}

const gain = (rel: number) => 2 ** rel - 1
const discount = (rank: number) => 1 / Math.log2(rank + 2)

/** NDCG of the ranking that the scores induce, over the whole list (ties broken by index). */
export function ndcg(s: number[], rel: number[]): number {
  const pos = ranks(s)
  const dcg = rel.reduce((a, r, i) => a + gain(r) * discount(pos[i]), 0)
  const ideal = [...rel].sort((a, b) => b - a).reduce((a, r, k) => a + gain(r) * discount(k), 0)
  return ideal > 0 ? dcg / ideal : 0
}

/** The loss of one list as a differentiable function of the scores. */
function objective(id: LossId, rel: number[]): (s: Value) => Value {
  const sum = { reduction: 'sum' } as const
  switch (id) {
    case 'pointwise-bce':
      return (s) =>
        binaryCrossEntropyWithLogits(
          s,
          rel.map((r) => (r > 0 ? 1 : 0)),
          sum,
        )
    case 'pointwise-mse':
      return (s) => mul(mse(s, rel, sum), 0.5)
    case 'ranknet':
      return (s) => rankNet(s, rel, sum)
    case 'hinge':
      return (s) => pairwiseHinge(s, rel, sum)
    case 'lambdarank':
      // RankNet's pair loss weighted by the change in NDCG from swapping the two items; the weights are constants.
      return (s) => lambdaRank(s, rel, sum)
    case 'softmax': {
      // Cross-entropy between the labels normalised to sum to one and the softmax of the scores.
      const total = rel.reduce((a, b) => a + b, 0)
      const target = rel.map((r) => (total > 0 ? r / total : 1 / rel.length))
      return (s) => softmaxRanking(s, target, sum)
    }
    case 'listnet':
      // ListNet's top-one probabilities: the target is the softmax of the labels themselves.
      return (s) => listNet(s, rel, sum)
    case 'listmle':
      // Negative log-likelihood, under Plackett–Luce, of the permutation that sorts by relevance (ties by index).
      return (s) => listMle(s, rel, sum)
  }
}

export function rankingLoss(id: LossId, s: number[], rel: number[]): LossValue {
  const f = objective(id, rel)
  const scores = tensor(s)
  return { loss: item(f(scores)), grad: toFlat(grad(f)(scores)) }
}
