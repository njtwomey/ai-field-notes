/**
 * Closed forms and small numerical integrals for the test-time compute figures of the reasoning chapter: coverage
 * (pass@n), the accuracy of a majority vote, of resampling against a binary verifier, of best-of-N under a reward
 * model whose scores are a two-component normal mixture, and of rounds of self-revision as a two-state Markov chain.
 * Composed from omai-engine calls (`binomial` probabilities, `ndtr`, `normalPdf`, `lgamma`, `trapezoid`).
 */
import { binomial } from 'omai-engine/dists'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { lgamma, ndtr, normalPdf } from 'omai-engine/numerics/special'
import { item, toFlat, type Tensor } from 'omai-engine/tensor'

const flat = (v: unknown): number[] => [...toFlat(v as Tensor)]

/** Coverage (pass@n): the probability that at least one of n independent samples, each correct with probability p, is correct. */
export const coverage = (p: number, n: number): number => (p >= 1 ? 1 : -Math.expm1(n * Math.log1p(-p)))

/**
 * The probability that the most common answer among k independent samples is correct, ties broken uniformly at random.
 * Each sample is correct with probability p; otherwise it gives one of m wrong answers, each with probability
 * (1 − p)/m. Stands in for a missing engine function (see OMAI_ENGINE_GAPS.md, reasoning-and-test-time-compute-1).
 *
 * Given c correct samples, the w = k − c wrong ones fall uniformly into m cells. The chance that no cell exceeds c, with
 * t cells tied at c, is computed by Poissonisation: m independent Poisson(w / m) counts conditioned on their sum w are
 * that multinomial, so the event's probability is a convolution of truncated Poisson probabilities divided by the
 * Poisson(w) probability of w. Every term stays between 0 and 1, so k can run into the hundreds.
 */
export function majorityVoteAccuracy(k: number, p: number, m: number): number {
  if (k < 1) return 0
  if (m < 1 || p >= 1) return p >= 1 ? 1 : 0
  const counts = Array.from({ length: k + 1 }, (_, c) => c)
  const weights = flat(binomial(k, p).prob(counts))
  let acc = 0
  for (let c = 1; c <= k; c++) {
    const wc = weights[c] ?? 0
    if (wc === 0) continue
    const w = k - c
    if (w === 0) {
      acc += wc
      continue
    }
    const lambda = w / m
    // Poisson(lambda) probabilities of 0 … min(c, w).
    const top = Math.min(c, w)
    const pois = new Array<number>(top + 1)
    pois[0] = Math.exp(-lambda)
    for (let j = 1; j <= top; j++) pois[j] = (pois[j - 1] * lambda) / j
    const below = pois.slice(0, Math.min(c, w + 1))
    // powers[n][i]: probability that n cells, each below c, hold i wrong samples in total.
    const powers: number[][] = [Array.from({ length: w + 1 }, (_, i) => (i === 0 ? 1 : 0))]
    for (let n = 1; n <= m; n++) {
      const prev = powers[n - 1]
      const next = new Array<number>(w + 1).fill(0)
      for (let i = 0; i <= w; i++) {
        const a = prev[i]
        if (a === 0) continue
        for (let j = 0; j < below.length && i + j <= w; j++) next[i + j] += a * below[j]
      }
      powers.push(next)
    }
    const logTotal = -w + w * Math.log(w) - item(lgamma(w + 1))
    let inner = 0
    let choose = 1
    for (let t = 0; t <= m; t++) {
      if (t > 0) choose = (choose * (m - t + 1)) / t
      if (t * c > w) break
      const tie = t === 0 ? 1 : (pois[c] ?? 0) ** t
      inner += (choose * tie * (powers[m - t][w - t * c] ?? 0)) / (1 + t)
    }
    acc += wc * inner * Math.exp(-logTotal)
  }
  return acc
}

/** The limit of the majority vote as k grows: 1 when p beats each wrong answer, (1 − p)/m, and 0 when it does not. */
export const majorityVoteLimit = (p: number, m: number): number => (p > (1 - p) / m ? 1 : p === (1 - p) / m ? NaN : 0)

/**
 * Resampling against a binary verifier: draw n samples, keep those the verifier accepts and return one of them at
 * random; when none is accepted, return one of the n at random. The verifier accepts a correct sample with probability
 * tpr and a wrong one with probability fpr.
 */
export function verifierSelectionAccuracy(n: number, p: number, tpr: number, fpr: number): number {
  const a = p * tpr
  const b = (1 - p) * fpr
  const none = (1 - a - b) ** n
  const accepted = a + b > 0 ? a / (a + b) : 0
  const fallback = 1 - a - b > 0 ? (p * (1 - tpr)) / (1 - a - b) : 0
  return (1 - none) * accepted + none * fallback
}

/** The ceiling of resampling against a verifier as n grows: the verifier's precision, p tpr / (p tpr + (1 − p) fpr). */
export const verifierCeiling = (p: number, tpr: number, fpr: number): number => {
  const a = p * tpr
  const b = (1 - p) * fpr
  return a + b > 0 ? a / (a + b) : 0
}

/**
 * A reward model's scores on sampled answers: a correct answer scores N(separation, 1) and a wrong one
 * N(0, wrongSpread²). A spread above 1 gives wrong answers a heavier upper tail than correct ones.
 */
export interface ScoreModel {
  /** The chance that one sample is correct. */
  readonly p: number
  /** The mean score of a correct answer, in units of its standard deviation. */
  readonly separation: number
  /** The standard deviation of a wrong answer's score. */
  readonly wrongSpread: number
}

/** The score grid of a model: wide enough for the maximum of a few thousand samples. */
export function scoreGrid(model: ScoreModel, points = 2401): number[] {
  const lo = -7 * Math.max(1, model.wrongSpread)
  const hi = Math.max(model.separation, 0) + 7 * Math.max(1, model.wrongSpread)
  return Array.from({ length: points }, (_, i) => lo + ((hi - lo) * i) / (points - 1))
}

/** The densities of a correct and of a wrong answer's score on a grid, each weighted by its share of samples. */
export function scoreDensities(model: ScoreModel, xs: readonly number[]): { correct: number[]; wrong: number[] } {
  const { p, separation: d, wrongSpread: s } = model
  const correct = flat(normalPdf(xs.map((x) => x - d))).map((v) => p * v)
  const wrong = flat(normalPdf(xs.map((x) => x / s))).map((v) => ((1 - p) * v) / s)
  return { correct, wrong }
}

/** What best-of-N returns for each n: the chance that the top-scored of n samples is correct, and its mean score. */
export interface BestOfNCurve {
  readonly n: number[]
  /** P(the highest-scored of n samples is correct). */
  readonly accuracy: number[]
  /** The mean score of the highest-scored sample (the proxy reward of the pick). */
  readonly score: number[]
}

/**
 * Best-of-N under a score model. A sample is the pick when its score x beats the other n − 1, so
 * P(pick correct) = n ∫ p φ(x − d) F(x)^(n − 1) dx with F the mixture's distribution function, and the pick's mean
 * score is n ∫ x f(x) F(x)^(n − 1) dx. Both integrals use the trapezoidal rule on {@link scoreGrid}.
 */
export function bestOfNCurve(model: ScoreModel, ns: readonly number[]): BestOfNCurve {
  const { p, separation: d, wrongSpread: s } = model
  const xs = scoreGrid(model)
  const { correct, wrong } = scoreDensities(model, xs)
  const cdfC = flat(ndtr(xs.map((x) => x - d)))
  const cdfW = flat(ndtr(xs.map((x) => x / s)))
  const F = xs.map((_, i) => p * cdfC[i] + (1 - p) * cdfW[i])
  const accuracy: number[] = []
  const score: number[] = []
  for (const n of ns) {
    const pow = F.map((f) => (n === 1 ? 1 : f ** (n - 1)))
    accuracy.push(
      n *
        item(
          trapezoid(
            xs.map((_, i) => correct[i] * pow[i]),
            { x: xs },
          ),
        ),
    )
    score.push(
      n *
        item(
          trapezoid(
            xs.map((x, i) => x * (correct[i] + wrong[i]) * pow[i]),
            { x: xs },
          ),
        ),
    )
  }
  return { n: [...ns], accuracy, score }
}

/**
 * Accuracy over rounds of self-revision as a two-state Markov chain: a wrong answer becomes right with probability
 * fix, a right one becomes wrong with probability spoil. a_(t+1) = a_t (1 − spoil) + (1 − a_t) fix, which tends to
 * fix / (fix + spoil).
 */
export function refinementAccuracy(start: number, fix: number, spoil: number, rounds: number): number[] {
  const out = [start]
  for (let r = 1; r <= rounds; r++) {
    const a = out[r - 1]
    out.push(a * (1 - spoil) + (1 - a) * fix)
  }
  return out
}

/** The fixed point of {@link refinementAccuracy}: fix / (fix + spoil), or the start when neither moves. */
export const refinementLimit = (start: number, fix: number, spoil: number): number =>
  fix + spoil > 0 ? fix / (fix + spoil) : start
