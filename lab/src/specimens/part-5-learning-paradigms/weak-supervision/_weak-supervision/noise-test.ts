/**
 * The anchor-point tests for class-conditional label noise (Poyiadzi, Yang, Twomey and Santos-Rodriguez 2022; Yang et
 * al. 2024, the local maximum-likelihood version), composed from omai-engine calls for the lab's noise specimens. The
 * engine has no noise test (see OMAI_ENGINE_GAPS); the fits are omai-engine's Newton method on the (weighted)
 * Bernoulli negative log-likelihood with autodiff derivatives, the inverses `inv`, the normal law `ndtr`/`ndtri`,
 * the anchors' roots `brentq` and the draws seeded omai keys.
 *
 * Labels y ∈ {0, 1}; α = P(ỹ = 0 | y = 1), β = P(ỹ = 1 | y = 0); at an anchor (clean posterior ½) the noisy posterior
 * is (1 − α + β)/2, exactly ½ when α = β. The test is a two-sided z-test of η̄, the mean fitted noisy posterior at k
 * anchors, against ½ with its delta-method (parametric) or sandwich (local) variance v.
 */
import { inv } from 'omai-engine/numerics/linalg'
import { brentq } from 'omai-engine/numerics/roots'
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { newton } from 'omai-engine/optim'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { item, matmul, mul, reshape, sigmoid, softplus, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'

export type NoiseLayout = 'gaussians' | 'xor' | 'asymmetric-xor'
export type NoiseTestModel = 'parametric' | 'local'

/** Each layout's class-1 and class-0 mixture centres (unit covariance, equal priors). */
const CENTRES: Record<NoiseLayout, { one: number[][]; zero: number[][] }> = {
  gaussians: { one: [[1, 1]], zero: [[-1, -1]] },
  xor: {
    one: [
      [2, 2],
      [-2, -2],
    ],
    zero: [
      [-2, 2],
      [2, -2],
    ],
  },
  'asymmetric-xor': {
    one: [
      [4, 4],
      [-2, -2],
    ],
    zero: [
      [-1, 1],
      [1, -1],
    ],
  },
}

const mixture = (x: readonly number[], centres: number[][]) =>
  centres.reduce(
    (s, c) => s + Math.exp(-0.5 * (((x[0] ?? 0) - (c[0] ?? 0)) ** 2 + ((x[1] ?? 0) - (c[1] ?? 0)) ** 2)),
    0,
  ) / centres.length

/** The clean posterior η(x) = P(y = 1 | x) of a layout; ½ where both densities underflow. */
export function layoutPosterior(layout: NoiseLayout): (x: readonly number[]) => number {
  const { one, zero } = CENTRES[layout]
  return (x) => {
    const p = mixture(x, one)
    const q = mixture(x, zero)
    return p + q > 0 ? p / (p + q) : 0.5
  }
}

/** A sample with class-conditional label noise: points [n][2], noisy labels and which were flipped. */
export interface NoisySample {
  readonly x: number[][]
  readonly y: number[]
  readonly flipped: boolean[]
}

/**
 * n points of a layout, the first ⌈n/2⌉ of class 1, each label flipped independently (class 1 with probability α,
 * class 0 with β). The flips use their own key, so the same seed with α = β = 0 gives the clean sample.
 */
export function noisySample(
  seed: number,
  stream: string,
  options: { n: number; layout: NoiseLayout; alpha: number; beta: number },
): NoisySample {
  const { n, layout, alpha, beta } = options
  const { one, zero } = CENTRES[layout]
  const pick = toFlat(uniform(keyFromPath(seed, stream, 'component'), [n]))
  const z = toFlat(normal(keyFromPath(seed, stream, 'x'), [n, 2]))
  const u = toFlat(uniform(keyFromPath(seed, stream, 'flip'), [n]))
  const x: number[][] = []
  const y: number[] = []
  const flipped: boolean[] = []
  for (let i = 0; i < n; i++) {
    const c = i < Math.ceil(n / 2) ? 1 : 0
    const centres = c === 1 ? one : zero
    const m = centres[Math.floor((pick[i] ?? 0) * centres.length)] ?? [0, 0]
    x.push([(m[0] ?? 0) + (z[2 * i] ?? 0), (m[1] ?? 0) + (z[2 * i + 1] ?? 0)])
    const flip = (u[i] ?? 1) < (c === 1 ? alpha : beta)
    flipped.push(flip)
    y.push(flip ? 1 - c : c)
  }
  return { x, y, flipped }
}

/** Half the side of the box [−4, 4]² in which anchors are sought. */
const BOX = 4

/**
 * k anchors of a layout in [−4, 4]²: |η(x) − ½| ≤ δ. With δ = 0, the gaussians layout uses the papers' recipe
 * (u, −u), u ~ U(−4, 4), and the others a root of η − ½ (brentq) on random segments whose ends straddle it; with δ > 0
 * points are drawn uniformly on the box (gaussians: near the line) and kept when they qualify.
 */
export function layoutAnchors(seed: number, stream: string, layout: NoiseLayout, k: number, delta: number): number[][] {
  const eta = layoutPosterior(layout)
  const out: number[][] = []
  const batch = 256
  for (let round = 0; out.length < k && round < 200; round++) {
    const u = toFlat(uniform(keyFromPath(seed, stream, round), [batch, 4], { low: -BOX, high: BOX }))
    for (let r = 0; r < batch && out.length < k; r++) {
      const a = [u[4 * r] ?? 0, u[4 * r + 1] ?? 0]
      const b = [u[4 * r + 2] ?? 0, u[4 * r + 3] ?? 0]
      if (layout === 'gaussians') {
        const v = delta > 0 ? (b[0] ?? 0) / BOX : 0
        const p = [(a[0] ?? 0) + v / Math.SQRT2, -(a[0] ?? 0) + v / Math.SQRT2]
        if (Math.abs(eta(p) - 0.5) <= delta) out.push(p)
        continue
      }
      if (delta > 0) {
        if (Math.abs(eta(a) - 0.5) <= delta) out.push(a)
        continue
      }
      const along = (s: number) => [
        (a[0] ?? 0) + s * ((b[0] ?? 0) - (a[0] ?? 0)),
        (a[1] ?? 0) + s * ((b[1] ?? 0) - (a[1] ?? 0)),
      ]
      const g = (s: number) => eta(along(s)) - 0.5
      if (Math.sign(g(0)) === Math.sign(g(1))) continue
      out.push(along(brentq(g, 0, 1).root))
    }
  }
  return out
}

/** The weighted logistic MLE on a design (rows a_i): Newton's method on Σ w_i [softplus(a_iᵀβ) − y_i a_iᵀβ]. */
function weightedLogistic(design: number[][], y: readonly number[], w: readonly number[]) {
  const q = design[0]?.length ?? 1
  const A = tensor(design)
  const Y = tensor([...y])
  const W = tensor([...w])
  const nll = (b: Value) => {
    const z = reshape(matmul(A, reshape(b, [q, 1])), [-1])
    return sum(mul(W, sub(softplus(z), mul(Y, z))))
  }
  const fit = newton(nll, new Array<number>(q).fill(0), { gradTol: 1e-10, maxIterations: 100 })
  const beta = Array.from(toFlat(fit.x as Value))
  const p = Array.from(toFlat(sigmoid(reshape(matmul(A, reshape(tensor(beta), [q, 1])), [-1]))))
  return { beta, p }
}

/** The inverse of a q × q matrix given as rows. */
const inverse = (m: number[][]) => {
  const q = m.length
  const flat = toFlat(inv(tensor(m)))
  return Array.from({ length: q }, (_, i) => Array.from({ length: q }, (_, j) => flat[i * q + j] ?? 0))
}

/** A local linear logistic fit at one point, with what the covariance between fits needs. */
interface LocalFit {
  readonly estimate: number
  readonly breadInverse: number[][]
  /** Per-point scores s_i = w_i (y_i − p_i) a_i. */
  readonly scores: number[][]
}

/** Local likelihood logistic regression at `at` (Gaussian kernel of bandwidth h, local linear basis). */
function localLogistic(x: readonly number[][], y: readonly number[], at: readonly number[], h: number): LocalFit {
  const design = x.map((p) => [1, (p[0] ?? 0) - (at[0] ?? 0), (p[1] ?? 0) - (at[1] ?? 0)])
  const w = design.map((a) => Math.exp(-0.5 * (((a[1] ?? 0) / h) ** 2 + ((a[2] ?? 0) / h) ** 2)))
  const { beta, p } = weightedLogistic(design, y, w)
  const B = [0, 1, 2].map((j) =>
    [0, 1, 2].map((l) =>
      design.reduce((s, a, i) => s + (w[i] ?? 0) * (p[i] ?? 0) * (1 - (p[i] ?? 0)) * (a[j] ?? 0) * (a[l] ?? 0), 0),
    ),
  )
  return {
    estimate: 1 / (1 + Math.exp(-(beta[0] ?? 0))),
    breadInverse: inverse(B),
    scores: design.map((a, i) => a.map((v) => (w[i] ?? 0) * ((y[i] ?? 0) - (p[i] ?? 0)) * v)),
  }
}

/** cov(β̂₀(a), β̂₀(b)) = [B_a⁻¹ (Σ_i s_ai s_biᵀ) B_b⁻¹]₀₀, the sandwich when a = b. */
function localCovariance(a: LocalFit, b: LocalFit): number {
  const q = a.breadInverse.length
  const C = Array.from({ length: q }, (_, j) =>
    Array.from({ length: q }, (_, l) => a.scores.reduce((s, sa, i) => s + (sa[j] ?? 0) * (b.scores[i]?.[l] ?? 0), 0)),
  )
  let out = 0
  for (let j = 0; j < q; j++)
    for (let l = 0; l < q; l++) out += (a.breadInverse[0]?.[j] ?? 0) * (C[j]?.[l] ?? 0) * (b.breadInverse[l]?.[0] ?? 0)
  return out
}

export interface NoiseTestResult {
  readonly anchorEstimates: readonly number[]
  readonly meanEstimate: number
  /** v, the variance of η̄ under H₀. */
  readonly variance: number
  readonly statistic: number
  readonly pValue: number
}

/** The anchor-point z-test of H₀: α = β on the mean fitted noisy posterior at the anchors. */
export function noiseTest(
  x: readonly number[][],
  y: readonly number[],
  anchors: readonly number[][],
  options: { model: NoiseTestModel; bandwidth: number },
): NoiseTestResult {
  const k = anchors.length
  let estimates: number[]
  let v: number
  if (options.model === 'parametric') {
    const design = x.map((p) => [1, p[0] ?? 0, p[1] ?? 0])
    const { beta, p } = weightedLogistic(
      design,
      y,
      design.map(() => 1),
    )
    // Ĥ = (Xᵀ D X)⁻¹, D = diag(p̂(1 − p̂)); v = x̄ᵀ Ĥ x̄ / 16 with x̄ the mean augmented anchor.
    const info = [0, 1, 2].map((j) =>
      [0, 1, 2].map((l) =>
        design.reduce((s, a, i) => s + (p[i] ?? 0) * (1 - (p[i] ?? 0)) * (a[j] ?? 0) * (a[l] ?? 0), 0),
      ),
    )
    const H = inverse(info)
    const bar = [1, anchors.reduce((s, a) => s + (a[0] ?? 0), 0) / k, anchors.reduce((s, a) => s + (a[1] ?? 0), 0) / k]
    estimates = anchors.map(
      (a) => 1 / (1 + Math.exp(-((beta[0] ?? 0) + (beta[1] ?? 0) * (a[0] ?? 0) + (beta[2] ?? 0) * (a[1] ?? 0)))),
    )
    let quad = 0
    for (let j = 0; j < 3; j++) for (let l = 0; l < 3; l++) quad += (bar[j] ?? 0) * (H[j]?.[l] ?? 0) * (bar[l] ?? 0)
    v = quad / 16
  } else {
    const fits = anchors.map((a) => localLogistic(x, y, a, options.bandwidth))
    estimates = fits.map((f) => f.estimate)
    let total = 0
    for (const a of fits) for (const b of fits) total += localCovariance(a, b)
    v = total / (16 * k * k)
  }
  const mean = estimates.reduce((s, e) => s + e, 0) / k
  const z = (mean - 0.5) / Math.sqrt(v)
  return {
    anchorEstimates: estimates,
    meanEstimate: mean,
    variance: v,
    statistic: z,
    pValue: Math.min(1, 2 * (1 - item(ndtr(Math.abs(z))))),
  }
}

/**
 * The power of the two-sided test at level a (Prop. 3.1, Eq. 11): 1 − [Φ(u₊) − Φ(u₋)], u± = (±z₁₋ₐ/₂√v + h)/√ṽ,
 * h = (β − α)/2 and ṽ = 16[η̃(1 − η̃)]² v with η̃ = (1 − α + β)/2.
 */
export function noiseTestPower(options: { variance: number; alpha: number; beta: number; level?: number }): number {
  const { variance: v, alpha, beta, level = 0.05 } = options
  const z = item(ndtri(1 - level / 2))
  const eta = (1 - alpha + beta) / 2
  const vt = 16 * (eta * (1 - eta)) ** 2 * v
  const h = (beta - alpha) / 2
  return 1 - (item(ndtr((z * Math.sqrt(v) + h) / Math.sqrt(vt))) - item(ndtr((-z * Math.sqrt(v) + h) / Math.sqrt(vt))))
}

/** The settings of a size-and-power simulation. */
export interface NoiseSimulationInput {
  readonly layout: NoiseLayout
  readonly n: number
  readonly repeats: number
  readonly alpha: number
  readonly beta: number
  readonly tau: number
  readonly model: NoiseTestModel
  readonly bandwidth: number
  readonly delta: number
  readonly seed: number
}

export const SIMULATION_KS = [1, 2, 4, 8, 16] as const

/** The p-values of each (k, null | alternative) cell, and the share rejected at 5%. */
export interface NoiseSimulation {
  readonly input: NoiseSimulationInput
  readonly pValues: number[][]
  readonly rejected05: number[]
}

/**
 * For each k, `repeats` datasets under uniform noise τ (the null) and `repeats` under α, β, each with its own k
 * anchors, tested the same way; cells in the order (k = 1 null, k = 1 alternative, k = 2 null, …).
 */
export function noiseSimulation(input: NoiseSimulationInput, progress: (fraction: number) => void): NoiseSimulation {
  const cells = SIMULATION_KS.flatMap((k) => (['null', 'alt'] as const).map((which) => ({ k, which })))
  const total = cells.length * input.repeats
  let done = 0
  const pValues = cells.map(({ k, which }) =>
    Array.from({ length: input.repeats }, (_, r) => {
      const stream = `noise-sim-${which}-${k}-${r}`
      const data = noisySample(input.seed, stream, {
        n: input.n,
        layout: input.layout,
        alpha: which === 'null' ? input.tau : input.alpha,
        beta: which === 'null' ? input.tau : input.beta,
      })
      const anchors = layoutAnchors(input.seed, `${stream}-anchors`, input.layout, k, input.delta)
      const p = noiseTest(data.x, data.y, anchors, { model: input.model, bandwidth: input.bandwidth }).pValue
      done++
      progress(done / total)
      return p
    }),
  )
  return { input, pValues, rejected05: pValues.map((ps) => ps.filter((p) => p < 0.05).length / Math.max(1, ps.length)) }
}
