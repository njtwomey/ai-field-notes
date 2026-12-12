/**
 * The optimism study of OptimismStudy.tsx, run in the stage worker and composed from engine calls. One fixed design of
 * n inputs uniform on [−1, 1] is drawn once, then `repeats` training sets of fresh noise; each fitting procedure is a
 * linear smoother S (least squares or ridge on the monomials, through `pinv` or `solve`; k nearest neighbours,
 * through `cdist` and `argsort`), or the best of M orthonormal noise features (`qr`). Every value of a sweep reuses
 * the same design and noise (common random numbers). The degrees of freedom from theory are tr S, or for the best of M
 * the expected maximum of M χ²₁ variables, ∫ 2u (1 − erf(u/√2)^M) du (`simpson`, `erf`).
 */
import { cdist } from 'omai-engine/numerics/geometry'
import { pinv, qr, solve } from 'omai-engine/numerics/linalg'
import { polyvander } from 'omai-engine/numerics/polynomial'
import { simpson } from 'omai-engine/numerics/quadrature'
import { erf } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mean, variance } from 'omai-engine/stats'
import {
  add,
  argsort,
  eye,
  item,
  linspace,
  matmul,
  mul,
  pow,
  sub,
  toArray,
  toFlat,
  transpose,
} from 'omai-engine/tensor'

export type Family = 'polynomial' | 'ridge' | 'knn' | 'best-of-noise-features'

export interface SweepInput {
  readonly seed: number
  readonly family: Family
  readonly values: readonly number[]
  /** The degree of the ridge family's polynomial. */
  readonly degree: number
  readonly target: 'sine' | 'zero'
  readonly noise: number
  readonly n: number
  readonly repeats: number
}

/** The averages of the study for each value of a sweep, one entry per value. */
export interface OptimismSweep {
  readonly values: number[]
  readonly trainError: number[]
  readonly inSampleError: number[]
  readonly extraSampleError: number[]
  readonly optimism: number[]
  readonly covariancePenalty: number[]
  readonly df: number[]
  readonly optimismSe: number[]
  readonly dfSe: number[]
  readonly referenceDf: number[]
}

/** Points of the grid on [−1, 1] that averages the extra-sample error over x. */
const GRID = 201

/** A linear smoother: S maps the targets to the fitted values, G to the fit on the grid. */
interface Smoother {
  readonly S: number[][]
  readonly G: number[][]
  readonly trace: number
}

/** Least squares (minimum-norm when underdetermined) or ridge on the monomials 1, x, …, x^degree. */
function polynomialSmoother(x: number[], at: number[], degree: number, ridge: number): Smoother {
  const phi = polyvander(x, degree)
  const W = ridge > 0 ? solve(add(matmul(transpose(phi), phi), mul(eye(degree + 1), ridge)), transpose(phi)) : pinv(phi)
  const S = toArray(matmul(phi, W)) as number[][]
  return { S, G: toArray(matmul(polyvander(at, degree), W)) as number[][], trace: S.reduce((a, r, i) => a + r[i], 0) }
}

/** The k-nearest-neighbour average: weight 1/k on the k inputs nearest each point (ties to the lower index). */
function knnSmoother(x: number[], at: number[], k: number): Smoother {
  const n = x.length
  const kk = Math.min(k, n)
  const column = (v: number[]) => v.map((u) => [u])
  const rows = (points: number[]) => {
    const order = toArray(argsort(cdist(column(points), column(x)), 1)) as number[][]
    return order.map((o) => {
      const row = new Array<number>(n).fill(0)
      for (const j of o.slice(0, kk)) row[j] = 1 / kk
      return row
    })
  }
  const S = rows(x)
  return { S, G: rows(at), trace: S.reduce((a, r, i) => a + r[i], 0) }
}

/** The study of one fitting procedure on the fixed design. */
function study(
  input: SweepInput,
  design: { x: number[]; fx: number[]; at: number[]; fAt: number[]; Z: number[][] | null; E: number[][] },
  value: number,
) {
  const { family, noise, n, repeats, target } = input
  const { fx, fAt, E } = design
  const sigma2 = noise * noise
  const meanF2 = mean(fAt.map((v) => v * v))
  const train: number[] = []
  const inSample: number[] = []
  const extra: number[] = []
  const cov: number[] = []
  let referenceDf: number
  const record = (y: number[], yHat: number[], yHat0: number[], e: number[], extraBias: number) => {
    train.push(mean(y.map((v, i) => (v - yHat[i]) ** 2)))
    inSample.push(sigma2 + mean(fx.map((v, i) => (v - yHat[i]) ** 2)))
    extra.push(sigma2 + extraBias)
    cov.push(yHat.reduce((a, v, i) => a + (v - yHat0[i]) * e[i], 0))
  }
  if (family !== 'best-of-noise-features') {
    const smoother =
      family === 'knn'
        ? knnSmoother(design.x, design.at, value)
        : family === 'ridge'
          ? polynomialSmoother(design.x, design.at, input.degree, value)
          : polynomialSmoother(design.x, design.at, value, 0)
    const Y = E.map((e) => e.map((v, i) => fx[i] + v))
    const fitted = toArray(matmul(Y, transpose(smoother.S))) as number[][]
    const onGrid = toArray(matmul(Y, transpose(smoother.G))) as number[][]
    const fitted0 = toFlat(
      matmul(
        smoother.S,
        fx.map((v) => [v]),
      ),
    )
    for (let r = 0; r < repeats; r++)
      record(Y[r], fitted[r], fitted0, E[r], mean(fAt.map((v, g) => (v - onGrid[r][g]) ** 2)))
    referenceDf = smoother.trace
  } else {
    const Z = design.Z as number[][]
    const M = value
    // The best of the first M features: the one most correlated with y, fitted through the origin.
    const best = (y: number[]) => {
      const d = Array.from({ length: M }, (_, j) => Z.reduce((a, row, i) => a + row[j] * y[i], 0))
      const j = d.reduce((b, v, i) => (v * v > d[b] * d[b] ? i : b), 0)
      const b = d[j] / n
      return { fitted: Z.map((row) => b * row[j]), b }
    }
    const fitted0 = best(fx).fitted
    for (let r = 0; r < repeats; r++) {
      const y = E[r].map((v, i) => fx[i] + v)
      const fit = best(y)
      // A fresh feature value is independent of x with mean 0 and variance 1.
      record(y, fit.fitted, fitted0, E[r], meanF2 + fit.b * fit.b)
    }
    const u = toFlat(linspace(0, 14, 4001))
    const g = toFlat(mul(mul(u, 2), sub(1, pow(erf(mul(u, Math.SQRT1_2)), M))))
    referenceDf = target === 'zero' ? item(simpson(g, { dx: 14 / 4000 })) : NaN
  }
  const gap = inSample.map((v, i) => v - train[i])
  const se = (a: number[]) => Math.sqrt(variance(a, { ddof: 1 }) / a.length)
  const sumCov = mean(cov)
  return {
    trainError: mean(train),
    inSampleError: mean(inSample),
    extraSampleError: mean(extra),
    optimism: mean(gap),
    covariancePenalty: (2 * sumCov) / n,
    df: sumCov / sigma2,
    optimismSe: se(gap),
    dfSe: se(cov) / sigma2,
    referenceDf,
  }
}

/** The sweep for one family of fits, from the keys under `optimism-of-the-training-error/<seed>`. */
export function sweep(input: SweepInput, progress: (fraction: number) => void): OptimismSweep {
  const { seed, n, repeats, noise, target, family, values } = input
  const key = (...path: (string | number)[]) => keyFromPath(0, 'optimism-of-the-training-error', seed, ...path)
  const f = (v: number) => (target === 'zero' ? 0 : Math.sin(Math.PI * v))
  const x = toFlat(sub(mul(new Generator(key('x')).uniform([n]), 2), 1))
  const at = toFlat(linspace(-1, 1, GRID))
  // Orthonormal noise features scaled to squared norm n, as many as the largest M swept.
  const M = family === 'best-of-noise-features' ? Math.max(...values) : 0
  const Z =
    M > 0 ? (toArray(mul(qr(new Generator(key('features')).normal([n, M])).q, Math.sqrt(n))) as number[][]) : null
  const E = toArray(mul(new Generator(key('noise')).normal([repeats, n]), noise)) as number[][]
  const design = { x, fx: x.map(f), at, fAt: at.map(f), Z, E }
  const out = values.map((v, i) => {
    const r = study(input, design, v)
    progress((i + 1) / values.length)
    return r
  })
  const column = (k: keyof (typeof out)[number]) => out.map((r) => r[k])
  return {
    values: [...values],
    trainError: column('trainError'),
    inSampleError: column('inSampleError'),
    extraSampleError: column('extraSampleError'),
    optimism: column('optimism'),
    covariancePenalty: column('covariancePenalty'),
    df: column('df'),
    optimismSe: column('optimismSe'),
    dfSe: column('dfSe'),
    referenceDf: column('referenceDf'),
  }
}
