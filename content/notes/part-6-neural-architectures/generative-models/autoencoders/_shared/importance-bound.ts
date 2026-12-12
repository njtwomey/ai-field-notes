/**
 * The importance-weighted bound of a one-dimensional linear-Gaussian latent model, for the figure of
 * importance-weighted-autoencoder, composed from engine calls: prior p(z) = N(0, 1), decoder p(x | z) = N(w z, s²), a
 * Gaussian encoder q(z | x) = N(m, r²) chosen by the reader, and for each K the Monte Carlo estimate of
 * L_K = E[log (1/K) Σ_k p(x, z_k) / q(z_k | x)] over repeated sets of K draws (`normal` log densities from
 * omai-engine/dists, draws from omai-engine/random, the bound from `importanceWeightedBound` in omai-engine/losses). The log evidence
 * log p(x) = log N(x; 0, w² + s²) and the exact posterior are closed forms.
 */
import { normal } from 'omai-engine/dists'
import { importanceWeightedBound } from 'omai-engine/losses'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, mul, slice, sub, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** The model and the encoder. */
export interface BoundInput {
  /** The observation. */
  readonly x: number
  /** Decoder weight w and noise s. */
  readonly weight: number
  readonly noise: number
  /** Encoder mean and standard deviation. */
  readonly mean: number
  readonly sd: number
  /** The largest number of samples K. */
  readonly kMax: number
  /** Independent sets of K draws per estimate. */
  readonly repeats: number
  readonly seed: number
}

/** The bound against K and one set of draws with their weights. */
export interface BoundStudy {
  readonly ks: number[]
  /** Mean of the estimate of L_K over the repeats, and its standard deviation. */
  readonly bound: number[]
  readonly spread: number[]
  /** L_1 = ELBO in closed form. */
  readonly elbo: number
  readonly logEvidence: number
  readonly posteriorMean: number
  readonly posteriorSd: number
  /** The first repeat's K_max draws, and their self-normalised weights over the first K of them for K = kMax. */
  readonly draws: number[]
  readonly logWeights: number[]
}

/** The K values shown: 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, … up to kMax. */
export function kGrid(kMax: number): number[] {
  const out: number[] = []
  for (let decade = 1; decade <= kMax; decade *= 10)
    for (const m of [1, 1.5, 2, 3, 5, 7]) {
      const k = Math.round(m * decade)
      if (k <= kMax && !out.includes(k)) out.push(k)
    }
  if (!out.includes(kMax)) out.push(kMax)
  return out.sort((a, b) => a - b)
}

/**
 * The importance-weighted bound for each K, by Monte Carlo with common draws across K.
 *
 * @param input - The model, the encoder and the sampling budget.
 * @returns The bound against K, the closed forms and one set of draws.
 */
export function importanceBoundStudy(input: BoundInput): BoundStudy {
  const { x, weight: w, noise: s, mean: m, sd: r } = input
  const kMax = Math.max(1, Math.round(input.kMax))
  const repeats = Math.max(2, Math.round(input.repeats))
  const eps = new Generator(keyFromPath(input.seed, 0)).normal([repeats, kMax])
  const z = add(mul(eps, r), m)
  // log w = log p(z) + log p(x | z) − log q(z | x)  [repeats, kMax]
  const logW: Value = sub(add(normal(0, 1).logProb(z), normal(mul(z, w), s).logProb(x)), normal(m, r).logProb(z))
  const ks = kGrid(kMax)
  const bound: number[] = []
  const spread: number[] = []
  for (const k of ks) {
    const est = Array.from(
      toFlat(importanceWeightedBound(slice(logW, [0, 0], [repeats, k]), { reduction: 'none' })),
    ).map((v) => -v)
    const mu = est.reduce((a, b) => a + b, 0) / est.length
    bound.push(mu)
    spread.push(Math.sqrt(est.reduce((a, b) => a + (b - mu) ** 2, 0) / (est.length - 1)))
  }
  const v = w * w + s * s
  const logEvidence = Number(toFlat(normal(0, Math.sqrt(v)).logProb(tensor([x])))[0])
  // ELBO = E_q[log p(x | z)] + E_q[log p(z)] − E_q[log q(z)], each a Gaussian expectation in closed form.
  const expectedSq = (x - w * m) ** 2 + w * w * r * r
  const elbo =
    -0.5 * Math.log(2 * Math.PI * s * s) -
    expectedSq / (2 * s * s) -
    0.5 * Math.log(2 * Math.PI) -
    (m * m + r * r) / 2 +
    0.5 * Math.log(2 * Math.PI * Math.E * r * r)
  const precision = 1 + (w * w) / (s * s)
  const rows = toArray(z) as number[][]
  const logRows = toArray(logW) as number[][]
  return {
    ks,
    bound,
    spread,
    elbo,
    logEvidence,
    posteriorMean: (w * x) / (s * s) / precision,
    posteriorSd: Math.sqrt(1 / precision),
    draws: rows[0] ?? [],
    logWeights: logRows[0] ?? [],
  }
}
