/**
 * The distributions a `distribution` note can show in `DistributionExplorer`: for each id, the family built from the
 * note's parameterisation (`law`, from `omai-engine/dists`, the source of every number: pmf, pdf, cdf, quantiles,
 * moments), the sliders (label, range, default) and the x range to plot. This file holds presentation only.
 *
 * To add a distribution: add an entry here, then write its note from docs/templates/distribution.mdx and place
 * `<DistributionExplorer id="…" />` in it.
 */
import {
  bernoulli,
  beta,
  binomial,
  cauchy,
  chi2,
  exponential,
  fDistribution,
  gamma,
  geometric,
  gumbel,
  hypergeometric,
  inverseGamma,
  laplace,
  logistic,
  logNormal,
  negativeBinomial,
  normal,
  poisson,
  studentT,
  type Distribution,
} from 'omai-engine/dists'
import { item } from 'omai-engine/tensor'

export type ParamSpec = { key: string; label: string; min: number; max: number; step: number; value: number }
export type Params = Record<string, number>

export type DistributionSpec = {
  name: string
  params: ParamSpec[]
  /** The family from `omai-engine/dists`, the source of the numbers. */
  law: (p: Params) => Distribution
  /** The x range to plot for these parameters (integers for a discrete distribution), read from `law`. */
  range: (p: Params) => [number, number]
}

/** A spec whose range is written against the omai family; the law is built only when the range reads it. */
type Entry = Omit<DistributionSpec, 'range'> & { range: (p: Params, law: () => Distribution) => [number, number] }
const entry = (e: Entry): DistributionSpec => ({ ...e, range: (p) => e.range(p, () => e.law(p)) })

const param = (key: string, label: string, min: number, max: number, step: number, value: number): ParamSpec => ({
  key,
  label,
  min,
  max,
  step,
  value,
})
const loc = (label = 'location μ') => param('loc', label, -5, 5, 0.1, 0)
const scale = (label: string) => param('scale', label, 0.1, 5, 0.1, 1)

/** Up to the `u`-quantile, starting just above 0 where the density may be infinite. */
const positive =
  (u: number) =>
  (_: Params, law: () => Distribution): [number, number] => {
    const hi = item(law().ppf(u))
    return [hi * 1e-3, hi]
  }

/** Sliders move independently, so K and n are clamped to the population size N. */
const population = ({ N, K, n }: Params) => ({ N, K: Math.min(K, N), n: Math.min(n, N) })

const specs: Record<string, DistributionSpec> = {
  poisson: entry({
    name: 'Poisson',
    params: [param('lambda', 'rate λ', 0.1, 30, 0.1, 4)],
    law: ({ lambda }) => poisson(lambda),
    range: ({ lambda }) => [0, Math.max(10, Math.ceil(lambda + 5 * Math.sqrt(lambda)))],
  }),
  binomial: entry({
    name: 'Binomial',
    params: [param('n', 'trials n', 1, 200, 1, 20), param('p', 'success probability p', 0.01, 0.99, 0.01, 0.3)],
    law: ({ n, p }) => binomial(n, p),
    range: ({ n }) => [0, n],
  }),
  bernoulli: entry({
    name: 'Bernoulli',
    params: [param('p', 'success probability p', 0, 1, 0.01, 0.3)],
    law: ({ p }) => bernoulli({ probs: p }),
    range: () => [0, 1],
  }),
  geometric: entry({
    name: 'Geometric',
    params: [param('p', 'success probability p', 0.02, 1, 0.01, 0.25)],
    law: ({ p }) => geometric(p),
    range: ({ p }) => [1, p === 1 ? 5 : Math.max(10, Math.ceil(Math.log(0.001) / Math.log(1 - p)))],
  }),
  'negative-binomial': entry({
    name: 'Negative binomial',
    params: [param('r', 'successes r', 0.5, 30, 0.5, 3), param('p', 'success probability p', 0.02, 0.99, 0.01, 0.4)],
    law: ({ r, p }) => negativeBinomial(r, p),
    range: (_, law) => {
      const d = law()
      return [0, Math.max(10, Math.ceil(item(d.mean()) + 5 * item(d.stddev())))]
    },
  }),
  hypergeometric: entry({
    name: 'Hypergeometric',
    params: [
      param('N', 'population N', 2, 200, 1, 50),
      param('K', 'successes in population K', 0, 200, 1, 20),
      param('n', 'draws n', 1, 200, 1, 10),
    ],
    law: (p) => {
      const { N, K, n } = population(p)
      return hypergeometric(N, K, n)
    },
    range: (p) => {
      const { N, K, n } = population(p)
      return [Math.max(0, n - (N - K)), Math.min(n, K)]
    },
  }),
  exponential: entry({
    name: 'Exponential',
    params: [param('rate', 'rate λ', 0.1, 5, 0.1, 1)],
    law: ({ rate }) => exponential(rate),
    range: ({ rate }) => [0, 6 / rate],
  }),
  gaussian: entry({
    name: 'Gaussian',
    params: [param('mu', 'mean μ', -5, 5, 0.1, 0), param('sigma', 'standard deviation σ', 0.1, 5, 0.1, 1)],
    law: ({ mu, sigma }) => normal(mu, sigma),
    range: ({ mu, sigma }) => [mu - 4 * sigma, mu + 4 * sigma],
  }),
  cauchy: entry({
    name: 'Cauchy',
    params: [loc('location x₀'), scale('scale γ')],
    law: ({ loc, scale }) => cauchy(loc, scale),
    range: ({ loc, scale }) => [loc - 10 * scale, loc + 10 * scale],
  }),
  gumbel: entry({
    name: 'Gumbel',
    params: [loc(), scale('scale β')],
    law: ({ loc, scale }) => gumbel(loc, scale),
    range: ({ loc, scale }) => [loc - 3 * scale, loc + 7 * scale],
  }),
  logistic: entry({
    name: 'Logistic',
    params: [loc(), scale('scale s')],
    law: ({ loc, scale }) => logistic(loc, scale),
    range: ({ loc, scale }) => [loc - 8 * scale, loc + 8 * scale],
  }),
  laplace: entry({
    name: 'Laplace',
    params: [loc(), scale('scale b')],
    law: ({ loc, scale }) => laplace(loc, scale),
    range: ({ loc, scale }) => [loc - 6 * scale, loc + 6 * scale],
  }),
  gamma: entry({
    name: 'Gamma',
    params: [param('shape', 'shape α', 0.5, 20, 0.1, 2), param('rate', 'rate β', 0.1, 5, 0.1, 1)],
    law: ({ shape, rate }) => gamma(shape, rate),
    range: positive(0.99),
  }),
  'inverse-gamma': entry({
    name: 'Inverse gamma',
    params: [param('shape', 'shape α', 0.5, 20, 0.1, 3), param('scale', 'scale β', 0.1, 10, 0.1, 2)],
    law: ({ shape, scale }) => inverseGamma(shape, scale),
    // The right tail is polynomial, so stop at the 95th percentile or the plot is mostly empty tail.
    range: positive(0.95),
  }),
  beta: entry({
    name: 'Beta',
    params: [param('a', 'α', 0.2, 20, 0.1, 2), param('b', 'β', 0.2, 20, 0.1, 5)],
    law: ({ a, b }) => beta(a, b),
    // Open interval: for α or β below 1 the density is infinite at an endpoint.
    range: () => [0.002, 0.998],
  }),
  'student-t': entry({
    name: 'Student t',
    params: [param('nu', 'degrees of freedom ν', 0.5, 30, 0.5, 3)],
    law: ({ nu }) => studentT(nu, 0, 1),
    range: () => [-6, 6],
  }),
  'log-normal': entry({
    name: 'Log-normal',
    params: [param('mu', 'log-mean μ', -2, 2, 0.1, 0), param('sigma', 'log-standard deviation σ', 0.1, 2, 0.05, 0.5)],
    law: ({ mu, sigma }) => logNormal(mu, sigma),
    range: ({ mu }, law) => [0.001 * Math.exp(mu), item(law().ppf(0.98))],
  }),
  'chi-squared': entry({
    name: 'χ²',
    params: [param('k', 'degrees of freedom k', 1, 50, 1, 4)],
    law: ({ k }) => chi2(k),
    range: positive(0.995),
  }),
  f: entry({
    name: 'F',
    params: [
      param('d1', 'numerator degrees of freedom d₁', 1, 50, 1, 5),
      param('d2', 'denominator degrees of freedom d₂', 1, 50, 1, 10),
    ],
    law: ({ d1, d2 }) => fDistribution(d1, d2),
    range: (p, law) => {
      const [lo, hi] = positive(0.98)(p, law)
      return [lo, Math.min(hi, 8)]
    },
  }),
}

export function distributionSpec(id: string): DistributionSpec {
  const d = specs[id]
  if (!d) throw new Error(`unknown distribution "${id}" (see site/src/components/widgets/distribution-specs.ts)`)
  return d
}
