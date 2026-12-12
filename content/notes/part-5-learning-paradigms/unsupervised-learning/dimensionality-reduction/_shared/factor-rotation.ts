/**
 * Factor rotation for the factor-analysis note, composed from engine calls.
 *
 * - `factorRotationStudy`: a two-factor fit by omai's `factorAnalysis` on standardised data (the mtcars road tests,
 *   or the block-structured `latentFactors` of `./synthetic`), its varimax rotation by omai's `rotateLoadings` and the
 *   angle of that rotation, recovered by `lstsq`.
 * - `varimaxCriterion`: stands in for a missing engine function (see OMAI_ENGINE_GAPS.md, dimensionality-reduction-2).
 *   It is the raw varimax criterion that `rotateLoadings(…, 'varimax')` maximises, which the engine does not expose.
 * - `rotateTwo`, `logLikelihoodAt`: the loadings on axes turned by an angle, and the model's mean log-likelihood with
 *   them (omai's `latentVerbs`), the same at every angle.
 */
import { factorAnalysis, latentVerbs, rotateLoadings } from 'omai-engine/decomposition'
import { mtcarsRegression } from 'omai-engine/datasets'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { lstsq } from 'omai-engine/numerics/linalg'
import { toArray, toFlat } from 'omai-engine/tensor'
import { latentFactors } from './synthetic'

/** Loadings as rows: loadings[m][k] is feature m's loading on factor k. */
export type Loadings = number[][]

/** The data sets of the rotation figure. */
export type RotationData = 'mtcars' | 'blocks'

/**
 * The raw varimax criterion (Kaiser 1958, without his row normalisation): the sum over factors k of the variance, across
 * the d features, of the squared loadings, V = Σ_k [ (1/d) Σ_m W_mk⁴ − ((1/d) Σ_m W_mk²)² ].
 *
 * @param loadings - Loadings `[d, q]` as rows.
 * @returns V, at least 0; larger when each column has a few large loadings and many near zero.
 */
export function varimaxCriterion(loadings: readonly (readonly number[])[]): number {
  const d = loadings.length
  const q = loadings[0]?.length ?? 0
  let total = 0
  for (let k = 0; k < q; k++) {
    let s2 = 0
    let s4 = 0
    for (const row of loadings) {
      const sq = row[k] ** 2
      s2 += sq
      s4 += sq * sq
    }
    total += s4 / d - (s2 / d) ** 2
  }
  return total
}

/**
 * Two-factor loadings read on axes turned by θ: factor 1 along u = (cos θ, sin θ), factor 2 along v = (−sin θ, cos θ),
 * so row w becomes (w·u, w·v). This is W R with R = [[cos θ, −sin θ], [sin θ, cos θ]], an orthogonal matrix.
 */
export function rotateTwo(loadings: readonly (readonly number[])[], theta: number): Loadings {
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  return loadings.map((w) => [w[0] * c + w[1] * s, -w[0] * s + w[1] * c])
}

/** A two-factor fit with its varimax rotation. Angles are in radians. */
export interface RotationStudy {
  /** Feature names, d of them. */
  names: string[]
  /** Standardised rows `[n, d]` the model was fitted to. */
  x: number[][]
  /** The fitted mean (zero up to rounding). */
  mean: number[]
  /** The loadings as the fit returns them, `[d, 2]`. */
  loadings: Loadings
  /** The uniquenesses ψ, d of them. */
  noiseVariance: number[]
  /** The loadings after omai's varimax rotation, `[d, 2]`. */
  varimax: Loadings
  /** The angle θ* in [0, π/2) whose axes carry the varimax loadings (up to the signs and order of the factors). */
  varimaxAngle: number
}

/** The standardised rows and names of a data set: mtcars (mpg and the ten other measurements) or 400 block draws. */
function rows(data: RotationData): { names: string[]; x: number[][] } {
  if (data === 'mtcars') {
    const d = mtcarsRegression()
    const y = toFlat(d.y)
    const x = (toArray(d.x) as number[][]).map((r, i) => [y[i], ...r])
    return { names: ['mpg', ...(d.featureNames ?? [])], x }
  }
  const x = latentFactors(0, { n: 400, d: 8, latent: 2, spread: 1 })
  return { names: x[0].map((_, m) => `x${m + 1}`), x }
}

/**
 * Fit two-factor analysis to the standardised data, rotate the loadings by varimax and find the rotation's angle: the
 * least-squares T with L T = V is (to rounding) the orthogonal matrix of the rotation, and its first column is the
 * direction of the first varimax axis.
 */
export function factorRotationStudy(data: RotationData): RotationStudy {
  const raw = rows(data)
  const x = toArray(standardScaler().fit({ x: raw.x }).transform(raw.x)) as number[][]
  const fit = factorAnalysis.with({ nComponents: 2, maxIter: 1000, tol: 1e-8 }).fit({ x })
  const [c1, c2] = fit.params.components
  const loadings = c1.map((w, m) => [w, c2[m]])
  const varimax = rotateLoadings(loadings, 'varimax')
  const t = toArray(lstsq(loadings, varimax)) as number[][]
  const angle = Math.atan2(t[1][0], t[0][0])
  const quarter = Math.PI / 2
  const varimaxAngle = ((angle % quarter) + quarter) % quarter
  return {
    names: raw.names,
    x,
    mean: fit.params.mean,
    loadings,
    noiseVariance: fit.params.noiseVariance,
    varimax,
    varimaxAngle,
  }
}

/** The mean log-likelihood per row of the fitted model with its loadings turned by θ (omai's `latentVerbs`). */
export function logLikelihoodAt(study: RotationStudy, theta: number): number {
  const turned = rotateTwo(study.loadings, theta)
  return latentVerbs({
    mean: study.mean,
    components: [turned.map((w) => w[0]), turned.map((w) => w[1])],
    noiseVariance: study.noiseVariance,
  }).score({ x: study.x })
}
