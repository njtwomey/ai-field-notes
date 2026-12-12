/**
 * Weak-label risks and label generators for the positive-unlabelled and partial-label notes, composed from omai-engine
 * calls. The engine has the positive-unlabelled risk (`puRisk`) and the `positiveUnlabelled` and `clusterAssumption`
 * generators; the other functions here stand in for engine functions that do not exist yet (OMAI_ENGINE_GAPS.md,
 * section positive-unlabelled-and-partial-labels-1):
 *
 * - `complementaryLabels` and `complementaryRisk`: uniform complementary labels and the unbiased risk of Ishida et
 *   al. (2019), with the per-class max correction.
 * - `candidateSets`, `clplLoss`, `naivePartialLoss` and `prodenLoss`, `prodenWeights`: candidate label sets of a
 *   given ambiguity degree, the convex loss for partial labels of Cour et al. (2011), the loss that treats every
 *   candidate as positive, and the progressive identification of Lv et al. (2020).
 * - `similarPairs` and `similarUnlabelledRisk`: similar pairs drawn as in Bao et al. (2018) and their unbiased SU risk.
 *
 * Matrices of scores are `[n, K]` row-major; masks are 0/1 tensors of the same shape.
 */
import { choice, foldIn, randint, uniform, type Key } from 'omai-engine/random'
import {
  add,
  div,
  fromStorage,
  logSoftmax,
  maximum,
  mean,
  mul,
  neg,
  softplus,
  sub,
  sum,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'

/** A row-major `[rows, cols]` float tensor from plain numbers. */
export function matrixOf(values: ArrayLike<number>, rows: number, cols: number): Tensor {
  return fromStorage(Float64Array.from(values), [rows, cols], 'float64')
}

// ---------------------------------------------------------------------------------------------------------------------
// Complementary labels

/**
 * One complementary label per row, uniform over the K − 1 classes other than the true one (the assumption of Ishida
 * et al. 2017): a draw u from {0, …, K − 2} is shifted past the true class.
 */
export function complementaryLabels(y: readonly number[], classes: number, key: Key): number[] {
  const u = toFlat(randint(key, [y.length], 0, classes - 1))
  return y.map((label, i) => (u[i] >= label ? u[i] + 1 : u[i]))
}

/** The parts of the complementary-label risk. */
export interface ComplementaryRisk {
  /** The risk estimate: the unbiased sum of the per-class terms, or the sum of their positive parts. */
  readonly risk: Value
  /** The per-class terms R̂_k = mean_i ℓ(k, g(x_i)) − (K − 1)/n Σ_{i: ȳ_i = k} ℓ(k, g(x_i)), shape [K]. */
  readonly perClass: Value
}

/**
 * The complementary-label risk of Ishida et al. (2019) with the softmax cross-entropy ℓ(k, g) = −log softmax(g)_k:
 * R̂ = Σ_k R̂_k, an unbiased estimate of the ordinary risk under uniform complementary labels. `max` replaces each
 * per-class term by max(0, R̂_k), the non-negative correction; each R̂_k estimates the non-negative risk on class k.
 */
export function complementaryRisk(
  logits: Value,
  complementary: readonly number[],
  classes: number,
  correction: 'none' | 'max' = 'none',
): ComplementaryRisk {
  const n = complementary.length
  const loss = neg(logSoftmax(logits, 1))
  const mask = new Float64Array(n * classes)
  complementary.forEach((k, i) => (mask[i * classes + k] = 1))
  const onLabel = div(sum(mul(loss, matrixOf(mask, n, classes)), 0), n)
  const perClass = sub(mean(loss, 0), mul(onLabel, classes - 1))
  const risk = correction === 'max' ? sum(maximum(perClass, 0)) : sum(perClass)
  return { risk, perClass }
}

// ---------------------------------------------------------------------------------------------------------------------
// Partial labels

/** How distractor labels join a candidate set. */
export type DistractorMode = 'uniform' | 'paired'

/**
 * Candidate sets of ambiguity degree q as a 0/1 mask [n, K]: the true label is always in the set. `uniform`: every
 * wrong label joins independently with probability q (a common benchmark protocol).
 * `paired`: only the next class, (y + 1) mod K, joins, with probability q. Both have ambiguity degree ε = q.
 */
export function candidateSets(
  y: readonly number[],
  classes: number,
  q: number,
  mode: DistractorMode,
  key: Key,
): Float64Array {
  const n = y.length
  const u = toFlat(uniform(key, [n, classes]))
  const mask = new Float64Array(n * classes)
  for (let i = 0; i < n; i++)
    for (let k = 0; k < classes; k++) {
      const distractor = mode === 'uniform' ? k !== y[i] : k === (y[i] + 1) % classes
      mask[i * classes + k] = k === y[i] || (distractor && u[i * classes + k] < q) ? 1 : 0
    }
  return mask
}

/**
 * The convex loss for partial labels (CLPL, Cour et al. 2011) with the logistic ψ(u) = log(1 + e^(−u)), averaged over
 * rows: ψ(mean of the candidates' scores) + Σ over non-candidates of ψ(−score).
 */
export function clplLoss(scores: Value, mask: Tensor): Value {
  const size = sum(mask, 1)
  const average = div(sum(mul(scores, mask), 1), size)
  const outside = sum(mul(softplus(scores), sub(1, mask)), 1)
  return mean(add(softplus(neg(average)), outside))
}

/** The naive one-against-all loss that treats every candidate as a positive: Σ_{a∈S} ψ(g_a) + Σ_{a∉S} ψ(−g_a). */
export function naivePartialLoss(scores: Value, mask: Tensor): Value {
  const inside = sum(mul(softplus(neg(scores)), mask), 1)
  const outside = sum(mul(softplus(scores), sub(1, mask)), 1)
  return mean(add(inside, outside))
}

/** The PRODEN loss (Lv et al. 2020): the cross-entropy against weights over the candidates, −Σ_k w_ik log p_ik. */
export function prodenLoss(scores: Value, weights: Tensor): Value {
  return mean(neg(sum(mul(weights, logSoftmax(scores, 1)), 1)))
}

/**
 * PRODEN's weights: the model's probabilities renormalised over each candidate set (the first weights are uniform over
 * the set: pass probabilities that are all equal).
 */
export function prodenWeights(probabilities: ArrayLike<number>, mask: ArrayLike<number>, classes: number): Tensor {
  const n = mask.length / classes
  const w = new Float64Array(mask.length)
  for (let i = 0; i < n; i++) {
    let total = 0
    for (let k = 0; k < classes; k++) total += mask[i * classes + k] * probabilities[i * classes + k]
    for (let k = 0; k < classes; k++)
      w[i * classes + k] = total > 0 ? (mask[i * classes + k] * probabilities[i * classes + k]) / total : 0
  }
  return matrixOf(w, n, classes)
}

// ---------------------------------------------------------------------------------------------------------------------
// Similar and unlabelled pairs

/**
 * Similar pairs from a labelled pool, drawn as Bao et al. (2018) define them: a pair is positive with probability
 * π²/(π² + (1 − π)²), then two different rows of that class are drawn uniformly. Returns the two row indices of each
 * pair and its hidden class (1 or 0).
 */
export function similarPairs(
  y: readonly number[],
  prior: number,
  pairs: number,
  key: Key,
): { first: number[]; second: number[]; cls: number[] } {
  const share = (prior * prior) / (prior * prior + (1 - prior) * (1 - prior))
  const u = toFlat(uniform(foldIn(key, 0), [pairs]))
  const rows = [0, 1].map((c) => y.flatMap((v, i) => (v === c ? [i] : [])))
  const first: number[] = []
  const second: number[] = []
  const cls: number[] = []
  for (let p = 0; p < pairs; p++) {
    const c = u[p] < share ? 1 : 0
    const pool = rows[c]
    const [a, b] = toFlat(choice(foldIn(key, p + 1), pool.length, 2, { replace: false }))
    first.push(pool[a])
    second.push(pool[b])
    cls.push(c)
  }
  return { first, second, cls }
}

/** The parts of the SU risk. */
export interface SimilarUnlabelledRisk {
  readonly risk: Value
  /** π_S times the mean of L_S over the points of the similar pairs. */
  readonly similarPart: Value
  /** The mean of L_U over the unlabelled points. */
  readonly unlabelledPart: Value
}

/**
 * The SU risk of Bao et al. (2018, Theorem 1 with the minimum-variance form of Theorem 2) with the logistic loss
 * ℓ(z) = log(1 + e^(−z)) for a positive and ℓ(−z) for a negative: with π_S = π² + (1 − π)²,
 * R = π_S mean_{x in pairs} L_S(f(x)) + mean_{x in U} L_U(f(x)), L_S(z) = (ℓ(z) − ℓ(−z))/(2π − 1) and
 * L_U(z) = (−(1 − π) ℓ(z) + π ℓ(−z))/(2π − 1). Needs π ≠ 1/2.
 *
 * @param pairScores - f at both points of every similar pair (2 n_S values).
 * @param unlabelledScores - f at the unlabelled points.
 * @param prior - The assumed class prior π of the positive class.
 */
export function similarUnlabelledRisk(
  pairScores: Value,
  unlabelledScores: Value,
  prior: number,
): SimilarUnlabelledRisk {
  const scale = 1 / (2 * prior - 1)
  const piS = prior * prior + (1 - prior) * (1 - prior)
  const lossPos = (z: Value) => softplus(neg(z))
  const lossNeg = (z: Value) => softplus(z)
  const similarPart = mul(mean(mul(sub(lossPos(pairScores), lossNeg(pairScores)), scale)), piS)
  const unlabelledPart = mean(
    mul(add(mul(lossPos(unlabelledScores), -(1 - prior)), mul(lossNeg(unlabelledScores), prior)), scale),
  )
  return { risk: add(similarPart, unlabelledPart), similarPart, unlabelledPart }
}
