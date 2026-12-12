import { dirichlet } from 'omai-engine/dists'
import { type Key } from 'omai-engine/random'
import {
  add,
  argmax,
  div,
  equal,
  greater,
  less,
  matmul,
  mul,
  reshape,
  stack,
  sub,
  sum,
  tensor,
  toFlat,
  where,
  type TensorLike,
} from 'omai-engine/tensor'

/** The prior strength s of the pseudo-observation z₀ = 0 (baycomp's default). */
const PRIOR = 0.5

/**
 * Posterior draws of the Dirichlet-process weights of the Bayesian signed-rank test on q differences: s on the
 * pseudo-observation z₀ = 0 and 1 on each difference, `[samples, q + 1]`.
 */
export function signedRankWeights(q: number, key: Key, samples: number): TensorLike {
  return dirichlet([PRIOR, ...new Array<number>(q).fill(1)]).sample(key, [samples])
}

/**
 * The Bayesian signed-rank test (Benavoli et al., 2017, as baycomp's SignedRankTest) from posterior draws W of the
 * Dirichlet-process weights on the atoms z₀ = 0, z₁, …, z_q: each draw gives θ_left = Σᵢⱼ wᵢwⱼ 1[(zᵢ + zⱼ)/2 < −r],
 * θ_right likewise above r (a Walsh average on an end of the rope counts half) and θ_rope = 1 − θ_left − θ_right.
 * The posterior probability of each outcome is the share of draws in which its θ is the largest (ties to the first).
 */
export function signedRank(z: readonly number[], W: TensorLike, rope: number) {
  const q = z.length
  const atoms = tensor([0, ...z])
  const walsh = div(add(reshape(atoms, [q + 1, 1]), reshape(atoms, [1, q + 1])), 2)
  const side = (beyond: TensorLike, end: number) => add(where(beyond, 1, 0), where(equal(walsh, end), 0.5, 0))
  const theta = (M: TensorLike) => sum(mul(matmul(W, M), W), 1)
  const left = theta(side(less(walsh, -rope), -rope))
  const right = theta(side(greater(walsh, rope), rope))
  const middle = where(greater(sub(sub(1, left), right), 0), sub(sub(1, left), right), 0)
  const draws = stack([left, middle, right], 1)
  const winner = toFlat(argmax(draws, 1))
  const share = (c: number) => winner.filter((w) => w === c).length / winner.length
  return { pLeft: share(0), pRope: share(1), pRight: share(2), draws: toFlat(draws) }
}
