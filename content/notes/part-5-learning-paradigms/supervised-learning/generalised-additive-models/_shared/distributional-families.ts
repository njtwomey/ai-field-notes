/**
 * The response families of the GAMLSS generative figure, as the figure reads them: validity of natural-scale
 * parameters, mean, variance, quantiles and log-density at many x positions at once. Each is one of omai's GAMLSS
 * families (normal, Student t, Box–Cox Cole–Green, gamma, Poisson), with gamlss.dist's abbreviation. Moments are NaN
 * where they do not exist (Student t with ν ≤ 1; BCCG with −1 ≤ ν < 0, whose upper tail is Pareto of index |ν|) and
 * infinite where the mean exists but the variance does not.
 */
import { families, type Distribution } from 'omai-engine/dists'
import { toFlat } from 'omai-engine/tensor'

export type FamilyName = 'normal' | 'student-t' | 'box-cox-cole-green' | 'gamma' | 'poisson'
export type ParameterName = 'mu' | 'sigma' | 'nu'

/** One family: every evaluation takes the parameters as theta[k][i], parameter k at position i. */
export interface FigureFamily {
  readonly name: FamilyName
  /** gamlss.dist's abbreviation: NO, TF, BCCG, GA, PO. */
  readonly abbreviation: string
  readonly parameters: readonly ParameterName[]
  readonly support: 'real' | 'positive' | 'non-negative-integers'
  /** Whether one position's parameters lie in the parameter space. */
  valid(theta: readonly number[]): boolean
  /** The p-quantile at each position (the smallest count with F ≥ p for Poisson). */
  quantile(p: number, theta: readonly (readonly number[])[]): number[]
  /** The mean at each position (NaN where it does not exist). */
  mean(theta: readonly (readonly number[])[]): number[]
  /** The variance at each position (NaN or ∞ where it does not exist). */
  variance(theta: readonly (readonly number[])[]): number[]
  /** log p(y | θ) at each position (−∞ outside the support). */
  logPdf(y: number, theta: readonly (readonly number[])[]): number[]
}

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))

/** A figure family read from one of omai's GAMLSS families at natural-scale parameters. */
function fromOmai(
  name: FamilyName,
  abbreviation: string,
  parameters: readonly ParameterName[],
  support: FigureFamily['support'],
  family: families.DistributionalFamily,
): FigureFamily {
  // The distribution of one parameter array serves the mean and the variance (BCCG's moments are by quadrature).
  const cache = new WeakMap<object, Distribution>()
  const make = (theta: readonly (readonly number[])[]) => {
    let d = cache.get(theta)
    if (!d) {
      d = family.distribution(theta)
      cache.set(theta, d)
    }
    return d
  }
  return {
    name,
    abbreviation,
    parameters,
    support,
    valid: (theta) => family.valid(theta),
    quantile: (p, theta) => flat(make(theta).ppf(p)),
    mean: (theta) => flat(make(theta).mean()),
    variance: (theta) => flat(make(theta).variance()),
    logPdf: (y, theta) => flat(make(theta).logProb(y)),
  }
}

const FAMILIES: Record<FamilyName, () => FigureFamily> = {
  normal: () => fromOmai('normal', 'NO', ['mu', 'sigma'], 'real', families.gamlssNormal()),
  'student-t': () => fromOmai('student-t', 'TF', ['mu', 'sigma', 'nu'], 'real', families.gamlssStudentT()),
  'box-cox-cole-green': () =>
    fromOmai('box-cox-cole-green', 'BCCG', ['mu', 'sigma', 'nu'], 'positive', families.gamlssBccg()),
  gamma: () => fromOmai('gamma', 'GA', ['mu', 'sigma'], 'positive', families.gamlssGamma()),
  poisson: () => fromOmai('poisson', 'PO', ['mu'], 'non-negative-integers', families.gamlssPoisson()),
}

/** The family by name. */
export function distributionalFamily(name: FamilyName): FigureFamily {
  return FAMILIES[name]()
}

/**
 * Each position's validity, and the parameters with every invalid position replaced by 1s, so a family can be
 * evaluated everywhere and the caller blanks the invalid positions.
 */
export function onValid(
  family: FigureFamily,
  theta: readonly (readonly number[])[],
): { valid: boolean[]; safe: number[][] } {
  const n = theta[0]?.length ?? 0
  const valid = Array.from({ length: n }, (_, i) => family.valid(theta.map((t) => t[i])))
  return { valid, safe: theta.map((t) => t.map((v, i) => (valid[i] ? v : 1))) }
}
