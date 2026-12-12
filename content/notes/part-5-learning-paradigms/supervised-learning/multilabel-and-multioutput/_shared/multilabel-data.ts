/**
 * Synthetic multilabel and multioutput data for the figures of this chapter, composed from omai-engine draws. Each
 * generator states the rule that makes its labels, so a caption can quote the truth: which labels depend on which,
 * how frequent each label is, and the rank of the coefficient matrix.
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import { type Tensor, toFlat } from 'omai-engine/tensor'

const flat = (t: Tensor): number[] => Array.from(toFlat(t), Number)

/** Rows of features with a 0/1 label matrix (or a real output matrix), as plain arrays. */
export interface MultiRows {
  readonly x: number[][]
  readonly y: number[][]
}

/**
 * Three labels with a tunable dependence. Features are three independent standard normals. Label 1 is
 * `[x1 + noise e1 > 0]` and label 2 is `[x2 + noise e2 > 0]`. With probability `dependence` a row's label 3 is the
 * AND of its labels 1 and 2 (noise included); otherwise it is `[x3 + noise e3 > 0]`. At dependence 0 the labels are
 * independent given x; at 1, label 3 is a function of the other two labels, which no linear rule in x reproduces.
 */
export function andLabels(seed: number, part: number, n: number, dependence: number, noise = 0.5): MultiRows {
  const g = new Generator(keyFromPath(seed, part))
  const z = flat(g.normal([n, 3]))
  const e = flat(g.normal([n, 3]))
  const u = flat(g.uniform([n]))
  const x: number[][] = []
  const y: number[][] = []
  for (let i = 0; i < n; i++) {
    const xi = [z[3 * i], z[3 * i + 1], z[3 * i + 2]]
    const l1 = xi[0] + noise * e[3 * i] > 0 ? 1 : 0
    const l2 = xi[1] + noise * e[3 * i + 1] > 0 ? 1 : 0
    const l3 = u[i] < dependence ? l1 * l2 : xi[2] + noise * e[3 * i + 2] > 0 ? 1 : 0
    x.push(xi)
    y.push([l1, l2, l3])
  }
  return { x, y }
}

/** The prevalences of the four labels of {@link frequencyLabels}; the last is set by the caller. */
export const FREQUENT_PREVALENCE = [0.5, 0.3, 0.15] as const

const LATENT = 4
const REFERENCE_ROWS = 20000

/** The four latent label scores of a row: one curved, three linear. */
function frequencyScores(x: readonly number[], e: readonly number[], noise: number): number[] {
  return [
    x[0] * x[0] + x[1] * x[1] + noise * e[0],
    (x[0] + x[1]) / Math.SQRT2 + noise * e[1],
    x[2] + noise * e[2],
    x[3] + noise * e[3],
  ]
}

/**
 * Four labels of very different frequency. Features are four independent standard normals; each label is a latent
 * score above a cut. Label 1 has a curved boundary (`x1^2 + x2^2`), which a nearest-neighbour rule can follow and a
 * linear one cannot; labels 2, 3 and 4 have linear boundaries (`(x1 + x2) / sqrt(2)`, `x3`, `x4`). The prevalences are
 * 0.5, 0.3, 0.15 and `rare`; the cuts are quantiles of the scores on a fixed reference sample of 20,000 rows.
 */
export function frequencyLabels(seed: number, part: number, n: number, rare: number, noise = 0.5): MultiRows {
  const prevalence = [...FREQUENT_PREVALENCE, rare]
  const ref = new Generator(keyFromPath(0, 999))
  const rz = flat(ref.normal([REFERENCE_ROWS, LATENT]))
  const re = flat(ref.normal([REFERENCE_ROWS, LATENT]))
  const refScores: number[][] = Array.from({ length: LATENT }, () => [])
  for (let i = 0; i < REFERENCE_ROWS; i++) {
    const s = frequencyScores(
      rz.slice(LATENT * i, LATENT * i + LATENT),
      re.slice(LATENT * i, LATENT * i + LATENT),
      noise,
    )
    for (let j = 0; j < LATENT; j++) refScores[j].push(s[j])
  }
  const cuts = prevalence.map((p, j) => quantile(refScores[j], 1 - p))
  const g = new Generator(keyFromPath(seed, part))
  const z = flat(g.normal([n, LATENT]))
  const e = flat(g.normal([n, LATENT]))
  const x: number[][] = []
  const y: number[][] = []
  for (let i = 0; i < n; i++) {
    const xi = z.slice(LATENT * i, LATENT * i + LATENT)
    const s = frequencyScores(xi, e.slice(LATENT * i, LATENT * i + LATENT), noise)
    x.push(xi)
    y.push(s.map((v, j) => (v > cuts[j] ? 1 : 0)))
  }
  return { x, y }
}

/** A fixed low-rank coefficient matrix and the rows it generates, for multioutput regression. */
export interface LowRankRows extends MultiRows {
  /** The true coefficients `[p][q]`. */
  readonly coef: number[][]
}

/**
 * Outputs driven by a few shared signals: `Y = X B + E` with `X` standard normal `[n, p]`, `B = A C^T` of rank
 * `rank` (`A` `[p, rank]` and `C` `[q, rank]` standard normal, drawn once per seed, scaled so that each output's
 * signal variance is about 1) and `E` independent normal noise with standard deviation `noise`.
 */
export function lowRankOutputs(
  seed: number,
  part: number,
  n: number,
  options: { readonly p: number; readonly q: number; readonly rank: number; readonly noise: number },
): LowRankRows {
  const { p, q, rank, noise } = options
  const gb = new Generator(keyFromPath(seed, 0))
  const a = flat(gb.normal([p, rank]))
  const c = flat(gb.normal([q, rank]))
  const scale = 1 / Math.sqrt(p * rank)
  const coef = Array.from({ length: p }, (_, i) =>
    Array.from({ length: q }, (_, j) => {
      let s = 0
      for (let r = 0; r < rank; r++) s += a[i * rank + r] * c[j * rank + r]
      return s * scale
    }),
  )
  const g = new Generator(keyFromPath(seed, part))
  const z = flat(g.normal([n, p]))
  const e = flat(g.normal([n, q], 0, noise))
  const x: number[][] = []
  const y: number[][] = []
  for (let i = 0; i < n; i++) {
    const xi = z.slice(p * i, p * i + p)
    x.push(xi)
    y.push(
      Array.from({ length: q }, (_, j) => {
        let s = e[q * i + j]
        for (let k = 0; k < p; k++) s += xi[k] * coef[k][j]
        return s
      }),
    )
  }
  return { x, y, coef }
}
