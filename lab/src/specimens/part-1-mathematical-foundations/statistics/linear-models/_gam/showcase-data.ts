/**
 * Data with known truths for the two GAM showcases, drawn from omai keys and omai laws.
 *
 * - `additiveData`: three features uniform on [0, 1] and a response from a Gaussian, binomial, Poisson or gamma model
 *   under any of its links, with the linear predictor η = a + c [f₁(x₁) + f₂(x₂) + f₃(x₃)] for a periodic f₁, a
 *   monotone f₂ and a wiggly f₃. The truth gives each partial effect on the link scale (centred on the data, as a fitted
 *   smooth is) and the mean at any rows.
 * - `curveData`: one feature uniform on [0, 1] and a response whose law at each x is known: a sine and a bump with
 *   heteroscedastic noise (normal, or a standardised shifted log-normal, so skewed), Poisson counts, binary outcomes and
 *   gamma responses. The truth gives the mean and the τ-expectile of y at any x (the root of
 *   τ E(y − e)₊ = (1 − τ) E(e − y)₊), and the share of the law below it.
 */
import { families, gamma, normal, poisson } from 'omai-engine/dists'
import { brentq } from 'omai-engine/numerics/roots'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

export type LinkName = families.LinkName
export type FamilyName = 'gaussian' | 'binomial' | 'poisson' | 'gamma'

/** The links offered for each family, its canonical (default) link first. */
export const FAMILY_LINKS: Record<FamilyName, readonly LinkName[]> = {
  gaussian: ['identity', 'log', 'inverse'],
  binomial: ['logit', 'probit', 'cloglog', 'cauchit'],
  poisson: ['log', 'identity', 'sqrt'],
  gamma: ['inverse', 'log', 'identity'],
}

/** The family with a link. */
export function familyOf(name: FamilyName, link: LinkName): families.DispersionFamily {
  const l = families.linkByName(link)
  switch (name) {
    case 'gaussian':
      return families.gaussian(l)
    case 'binomial':
      return families.binomial(l)
    case 'poisson':
      return families.poisson(l)
    case 'gamma':
      return families.gamma(l)
  }
}

/** Binomial and Poisson models have a known scale (1); the others estimate it. */
export const knownScaleOf = (name: FamilyName): number | undefined =>
  name === 'binomial' || name === 'poisson' ? 1 : undefined

// ── Additive data ─────────────────────────────────────────────────────────────────────────────────────────────────

/** The three true effects before scaling: periodic, monotone and wiggly. */
export const EFFECTS: readonly ((x: number) => number)[] = [
  (x) => Math.sin(2 * Math.PI * x),
  (x) => Math.tanh(4 * (x - 0.5)),
  (x) => 0.8 * Math.sin(4 * Math.PI * x * x),
]
const EFFECT_TEX = 'sin 2πx₁ + tanh 4(x₂ − ½) + 0.8 sin 4πx₃²'

/** The intercept a and scale c of the linear predictor, chosen so that μ = g⁻¹(η) is valid for every x. */
function predictorScale(family: FamilyName, link: LinkName): { a: number; c: number } {
  switch (link) {
    case 'identity':
      return family === 'gaussian' ? { a: 0, c: 1 } : { a: 4, c: 1 }
    case 'log':
      return { a: 1, c: 0.5 }
    case 'inverse':
      return { a: 1, c: 0.25 }
    case 'sqrt':
      return { a: 2, c: 0.5 }
    case 'logit':
    case 'cauchit':
      return { a: 0, c: 1.5 }
    default:
      return { a: 0, c: 1 }
  }
}

export type AdditiveTruth = {
  /** True partial effect j on the link scale at xs, centred on the data's feature j. */
  partial(j: number, xs: readonly number[]): number[]
  /** The true mean at rows. */
  mean(rows: readonly (readonly number[])[]): number[]
}

export type AdditiveData = {
  rows: number[][]
  y: number[]
  truth: AdditiveTruth
  description: string
}

/**
 * n rows of three features uniform on [0, 1] and a response from the family at μ = g⁻¹(a + c Σ fⱼ(xⱼ)); `noise` is the
 * Gaussian sd or the gamma coefficient of variation (ignored for binomial and Poisson).
 */
export function additiveData(
  seed: number,
  options: { family: FamilyName; link: LinkName; n: number; noise?: number },
): AdditiveData {
  const { family, link, n } = options
  const { a, c } = predictorScale(family, link)
  const g = new Generator(keyFromPath(0, 'gam-showcase', seed))
  const u = toFlat(g.uniform([n, 3]))
  const rows = Array.from({ length: n }, (_, i) => [u[3 * i] ?? 0, u[3 * i + 1] ?? 0, u[3 * i + 2] ?? 0])
  const inverse = families.linkByName(link).inverse
  const etaOf = (r: readonly number[]) => a + c * EFFECTS.reduce((s, f, j) => s + f(r[j] ?? 0), 0)
  const mean = (rs: readonly (readonly number[])[]) => Array.from(toFlat(inverse(rs.map(etaOf))))
  const noise = options.noise ?? 0
  const phi = family === 'gaussian' || family === 'gamma' ? noise * noise : 1
  const y = Array.from(toFlat(familyOf(family, link).distribution(mean(rows), phi).sample(g.nextKey())))
  const centres = EFFECTS.map((f, j) => rows.reduce((s, r) => s + f(r[j] ?? 0), 0) / n)
  const law =
    family === 'gaussian'
      ? `Gaussian with sd ${noise}`
      : family === 'gamma'
        ? `gamma with coefficient of variation ${noise}`
        : family === 'binomial'
          ? 'Bernoulli'
          : 'Poisson'
  return {
    rows,
    y,
    truth: {
      partial: (j, xs) => xs.map((x) => c * ((EFFECTS[j]?.(x) ?? 0) - (centres[j] ?? 0))),
      mean,
    },
    description: `Three features uniform on [0, 1]; η = ${a} + ${c}·[${EFFECT_TEX}], μ = g⁻¹(η) with the ${link} link, and y ${law} at μ (n = ${n}).`,
  }
}

// ── One-feature curves ────────────────────────────────────────────────────────────────────────────────────────────

export type CurveCase = 'sine' | 'skewed' | 'counts' | 'binary' | 'gamma'
export type NoiseShape = 'normal' | 'skewed'

/** Each case's natural family and link. */
export const CURVE_CASES: Record<CurveCase, { family: FamilyName; link: LinkName }> = {
  sine: { family: 'gaussian', link: 'identity' },
  skewed: { family: 'gaussian', link: 'identity' },
  counts: { family: 'poisson', link: 'log' },
  binary: { family: 'binomial', link: 'logit' },
  gamma: { family: 'gamma', link: 'log' },
}

/** The log-normal shape of the skewed noise: ε = (e^{sZ} − m)/v, standardised to mean 0 and sd 1. */
const SKEW = 0.6
const SKEW_MEAN = Math.exp((SKEW * SKEW) / 2)
const SKEW_SD = Math.sqrt((Math.exp(SKEW * SKEW) - 1) * Math.exp(SKEW * SKEW))
const STD = normal(0, 1)
const Phi = (x: number) => item(STD.cdf(x))
const phiOf = (x: number) => item(STD.prob(x))

/** The noise's upper partial moment E(ε − e)₊ and its cdf at e. */
function noiseLaw(shape: NoiseShape): { upper: (e: number) => number; cdf: (e: number) => number } {
  if (shape === 'normal') return { upper: (e) => phiOf(e) - e * (1 - Phi(e)), cdf: Phi }
  return {
    upper: (e) => {
      const k = SKEW_MEAN + SKEW_SD * e
      if (k <= 0) return -e
      const z = Math.log(k) / SKEW
      return (SKEW_MEAN * Phi(SKEW - z) - k * Phi(-z)) / SKEW_SD
    },
    cdf: (e) => {
      const k = SKEW_MEAN + SKEW_SD * e
      return k <= 0 ? 0 : Phi(Math.log(k) / SKEW)
    },
  }
}

/**
 * The τ-expectile of a law with mean m and upper partial moment U(e) = E(y − e)₊: the root of
 * τ U(e) = (1 − τ)(U(e) − m + e), bracketed in [lo, hi].
 */
function expectileOf(tau: number, m: number, upper: (e: number) => number, lo: number, hi: number): number {
  const h = (e: number) => tau * upper(e) - (1 - tau) * (upper(e) - m + e)
  return brentq(h, lo, hi).root
}

export type CurveTruth = {
  /** The mean of y at xs. */
  mean(xs: readonly number[]): number[]
  /** The τ-expectile of y at xs. */
  expectile(xs: readonly number[], tau: number): number[]
  /** The share of the law of y below its τ-expectile, averaged over x uniform on [0, 1]. */
  shareBelow(tau: number): number
}

export type CurveData = { x: number[]; y: number[]; truth: CurveTruth; description: string }

const sine = (x: number) => Math.sin(2 * Math.PI * x)
const bump = (x: number) => 1.5 * Math.exp(-((x - 0.4) ** 2) / (2 * 0.12 ** 2))
const MEAN_GRID = Array.from({ length: 201 }, (_, i) => i / 200)

/**
 * n points of one feature uniform on [0, 1] and a response of the case's law: `hetero` (h) spreads and pinches the noise
 * of the sine and the bump, σ(x) = 0.3 exp(0.3 h cos 3πx); `noise` is the gamma coefficient of variation.
 */
export function curveData(
  seed: number,
  options: { case: CurveCase; n: number; noiseShape?: NoiseShape; hetero?: number; cv?: number },
): CurveData {
  const { n } = options
  const g = new Generator(keyFromPath(0, 'gam-expectile', seed))
  const x = Array.from(toFlat(g.uniform([n])))
  const which = options.case
  if (which === 'sine' || which === 'skewed') {
    const m = which === 'sine' ? sine : bump
    const h = options.hetero ?? 0
    const sd = (v: number) => 0.3 * Math.exp(0.3 * h * Math.cos(3 * Math.PI * v))
    const shape = options.noiseShape ?? (which === 'sine' ? 'normal' : 'skewed')
    const z = toFlat(g.normal([n]))
    const eps = (v: number) => (shape === 'normal' ? v : (Math.exp(SKEW * v) - SKEW_MEAN) / SKEW_SD)
    const y = x.map((v, i) => m(v) + sd(v) * eps(z[i] ?? 0))
    const law = noiseLaw(shape)
    const standard = new Map<number, number>()
    const eTau = (tau: number) => {
      const known = standard.get(tau)
      if (known !== undefined) return known
      const e = expectileOf(tau, 0, law.upper, -12, 12)
      standard.set(tau, e)
      return e
    }
    return {
      x,
      y,
      truth: {
        mean: (xs) => xs.map(m),
        expectile: (xs, tau) => xs.map((v) => m(v) + sd(v) * eTau(tau)),
        shareBelow: (tau) => law.cdf(eTau(tau)),
      },
      description: `y = ${which === 'sine' ? 'sin 2πx' : '1.5 exp(−(x − 0.4)²/0.0288)'} + σ(x) ε with σ(x) = 0.3 exp(${(0.3 * h).toFixed(2)} cos 3πx) and ε ${shape === 'normal' ? 'standard normal' : 'a standardised log-normal (skewed right)'}; x uniform on [0, 1], n = ${n}.`,
    }
  }
  // The GLM cases: the mean at x and the law of y given its mean.
  const cv = options.cv ?? 0.5
  const meanOf =
    which === 'counts'
      ? (v: number) => Math.exp(1 + sine(v))
      : which === 'binary'
        ? (v: number) => 1 / (1 + Math.exp(-2.5 * sine(v)))
        : (v: number) => Math.exp(0.5 + 0.8 * sine(v))
  const { family, link } = CURVE_CASES[which]
  const mu = x.map(meanOf)
  const y = Array.from(
    toFlat(
      familyOf(family, link)
        .distribution(mu, cv * cv)
        .sample(g.nextKey()),
    ),
  )
  const shapeK = 1 / (cv * cv)
  // E(y − e)₊ and P(y < e) for a response of mean μ.
  const upper = (mu: number) => (e: number) => {
    if (which === 'binary') return mu * Math.max(1 - e, 0) + (1 - mu) * Math.max(-e, 0)
    if (which === 'counts') {
      const f = Math.floor(e)
      const cdf = (k: number) => (k < 0 ? 0 : item(poisson(mu).cdf(k)))
      return e < 0 ? mu - e : mu * (1 - cdf(f - 1)) - e * (1 - cdf(f))
    }
    if (e <= 0) return mu - e
    const rate = shapeK / mu
    return mu * (1 - item(gamma(shapeK + 1, rate).cdf(e))) - e * (1 - item(gamma(shapeK, rate).cdf(e)))
  }
  const below = (mu: number, e: number) => {
    if (which === 'binary') return e <= 0 ? 0 : e <= 1 ? 1 - mu : 1
    if (which === 'counts') return e <= 0 ? 0 : item(poisson(mu).cdf(Math.ceil(e) - 1))
    return e <= 0 ? 0 : item(gamma(shapeK, shapeK / mu).cdf(e))
  }
  const expectileAt = (v: number, tau: number) => {
    const mu = meanOf(v)
    if (which === 'binary') return (tau * mu) / (tau * mu + (1 - tau) * (1 - mu))
    return expectileOf(tau, mu, upper(mu), 0, mu * 20 + 20)
  }
  return {
    x,
    y,
    truth: {
      mean: (xs) => xs.map(meanOf),
      expectile: (xs, tau) => xs.map((v) => expectileAt(v, tau)),
      shareBelow: (tau) => MEAN_GRID.reduce((s, v) => s + below(meanOf(v), expectileAt(v, tau)), 0) / MEAN_GRID.length,
    },
    description:
      which === 'counts'
        ? `Poisson counts with mean exp(1 + sin 2πx); x uniform on [0, 1], n = ${n}.`
        : which === 'binary'
          ? `Binary outcomes with P(y = 1) = logistic(2.5 sin 2πx); x uniform on [0, 1], n = ${n}.`
          : `Gamma responses with mean exp(0.5 + 0.8 sin 2πx) and coefficient of variation ${cv}; x uniform on [0, 1], n = ${n}.`,
  }
}
