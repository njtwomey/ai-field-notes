import * as D from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { linspace, tensor, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import { useCallback, useMemo, useState } from 'react'
import { cartesian, density, distributionRange, ecdfCurve, heatmap, histogram, lines, pmf } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  Equation,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'

const SEED = 1
/** A Value as numbers. */
const numbers = (v: Value): number[] => toFlat(v as Tensor)
const num = (v: Value) => numbers(v)[0] ?? NaN
const grid = (lo: number, hi: number, n: number) => toFlat(linspace(lo, hi, n))
/** A summary that a family may not have in closed form: NaN when the engine has none. */
const maybe = (f: () => Value): number => {
  try {
    return num(f())
  } catch {
    return NaN
  }
}

type ParamSpec = { label: string; min: number; max: number; value: number; step?: number; integer?: boolean }
type Family = { params: ParamSpec[]; make: (...v: number[]) => D.Distribution; discrete?: boolean }

const FAMILIES: Record<string, Family> = {
  Normal: {
    params: [
      { label: 'loc μ', min: -3, max: 3, value: 0 },
      { label: 'scale σ', min: 0.1, max: 3, value: 1 },
    ],
    make: (m = 0, s = 1) => D.normal(m, s),
  },
  LogNormal: {
    params: [
      { label: 'μ', min: -1, max: 1.5, value: 0 },
      { label: 'σ', min: 0.1, max: 1.5, value: 0.5 },
    ],
    make: (m = 0, s = 1) => D.logNormal(m, s),
  },
  StudentT: {
    params: [
      { label: 'df ν', min: 0.5, max: 30, value: 3, step: 0.1 },
      { label: 'loc μ', min: -3, max: 3, value: 0 },
      { label: 'scale σ', min: 0.2, max: 3, value: 1 },
    ],
    make: (v = 3, m = 0, s = 1) => D.studentT(v, m, s),
  },
  Cauchy: {
    params: [
      { label: 'loc', min: -3, max: 3, value: 0 },
      { label: 'scale', min: 0.1, max: 3, value: 1 },
    ],
    make: (m = 0, s = 1) => D.cauchy(m, s),
  },
  Laplace: {
    params: [
      { label: 'loc', min: -3, max: 3, value: 0 },
      { label: 'scale b', min: 0.1, max: 3, value: 1 },
    ],
    make: (m = 0, s = 1) => D.laplace(m, s),
  },
  Logistic: {
    params: [
      { label: 'loc', min: -3, max: 3, value: 0 },
      { label: 'scale s', min: 0.1, max: 3, value: 1 },
    ],
    make: (m = 0, s = 1) => D.logistic(m, s),
  },
  Uniform: {
    params: [
      { label: 'low', min: -3, max: 0, value: -1 },
      { label: 'high', min: 0.1, max: 4, value: 2 },
    ],
    make: (a = 0, b = 1) => D.uniform(a, b),
  },
  Exponential: { params: [{ label: 'rate λ', min: 0.1, max: 5, value: 1 }], make: (r = 1) => D.exponential(r) },
  Gamma: {
    params: [
      { label: 'shape α', min: 0.2, max: 12, value: 2 },
      { label: 'rate β', min: 0.2, max: 5, value: 1 },
    ],
    make: (a = 2, b = 1) => D.gamma(a, b),
  },
  InverseGamma: {
    params: [
      { label: 'shape α', min: 0.5, max: 12, value: 3 },
      { label: 'scale β', min: 0.2, max: 5, value: 2 },
    ],
    make: (a = 3, b = 2) => D.inverseGamma(a, b),
  },
  Beta: {
    params: [
      { label: 'a', min: 0.2, max: 10, value: 2 },
      { label: 'b', min: 0.2, max: 10, value: 5 },
    ],
    make: (a = 2, b = 5) => D.beta(a, b),
  },
  ChiSquare: { params: [{ label: 'df k', min: 0.5, max: 30, value: 4, step: 0.1 }], make: (k = 4) => D.chi2(k) },
  Weibull: {
    params: [
      { label: 'shape k', min: 0.3, max: 6, value: 1.5 },
      { label: 'scale λ', min: 0.2, max: 4, value: 1 },
    ],
    make: (k = 1.5, l = 1) => D.weibull(k, l),
  },
  Gumbel: {
    params: [
      { label: 'loc', min: -3, max: 3, value: 0 },
      { label: 'scale', min: 0.1, max: 3, value: 1 },
    ],
    make: (m = 0, s = 1) => D.gumbel(m, s),
  },
  VonMises: {
    params: [
      { label: 'loc μ', min: -3, max: 3, value: 0 },
      { label: 'concentration κ', min: 0, max: 30, value: 2 },
    ],
    make: (m = 0, k = 2) => D.vonMises(m, k),
  },
  TruncatedNormal: {
    params: [
      { label: 'loc μ', min: -3, max: 3, value: 0 },
      { label: 'low (high = low + 2)', min: -4, max: 6, value: 1 },
    ],
    make: (m = 0, lo = 1) => D.truncatedNormal(m, 1, lo, lo + 2),
  },
  Bernoulli: {
    params: [{ label: 'p', min: 0, max: 1, value: 0.3 }],
    make: (p = 0.3) => D.bernoulli({ probs: p }),
    discrete: true,
  },
  Binomial: {
    params: [
      { label: 'n', min: 1, max: 60, value: 20, step: 1, integer: true },
      { label: 'p', min: 0, max: 1, value: 0.3 },
    ],
    make: (n = 20, p = 0.3) => D.binomial(n, p),
    discrete: true,
  },
  Categorical: {
    params: [{ label: 'temperature', min: 0.2, max: 5, value: 1 }],
    make: (t = 1) => D.categorical({ logits: tensor([2, 1, 0.5, 0, -1].map((v) => v / t)) }),
    discrete: true,
  },
  Poisson: {
    params: [{ label: 'rate λ', min: 0.1, max: 30, value: 4, step: 0.1 }],
    make: (l = 4) => D.poisson(l),
    discrete: true,
  },
  Geometric: {
    params: [{ label: 'p', min: 0.05, max: 1, value: 0.3 }],
    make: (p = 0.3) => D.geometric(p),
    discrete: true,
  },
  NegativeBinomial: {
    params: [
      { label: 'r', min: 0.5, max: 20, value: 3 },
      { label: 'p', min: 0.05, max: 1, value: 0.4 },
    ],
    make: (r = 3, p = 0.4) => D.negativeBinomial(r, p),
    discrete: true,
  },
  Hypergeometric: {
    params: [
      { label: 'successes K (N = 50)', min: 0, max: 50, value: 20, step: 1, integer: true },
      { label: 'draws n', min: 1, max: 50, value: 10, step: 1, integer: true },
    ],
    make: (K = 20, n = 10) => D.hypergeometric(50, K, n),
    discrete: true,
  },
  DiscreteUniform: {
    params: [
      { label: 'low', min: -5, max: 5, value: 1, step: 1, integer: true },
      { label: 'size', min: 1, max: 20, value: 6, step: 1, integer: true },
    ],
    make: (a = 1, n = 6) => D.discreteUniform(a, a + n - 1),
    discrete: true,
  },
}
type FamilyName = keyof typeof FAMILIES
const FAMILY_OPTIONS = Object.keys(FAMILIES).map((k) => ({ value: k, label: k }))
const DRAWS = 2000

/**
 * A distribution's density (or mass) over a histogram of 2,000 seeded draws, its cdf against the draws' empirical cdf,
 * and its moments: the lab's distribution panel, drawn with omai-render's density, pmf, histogram and ecdfCurve.
 */
function DistributionView({
  dist,
  range,
  discrete,
  drawKey,
}: {
  dist: D.Distribution
  range: Range
  discrete: boolean
  drawKey: string
}) {
  const t = useTokens()
  const draws = useMemo(() => numbers(dist.sample(keyFromPath(SEED, 'families', drawKey), [DRAWS])), [dist, drawKey])
  const [lo, hi] = discrete ? [Math.floor(range[0]) - 0.5, Math.ceil(range[1]) + 0.5] : range
  const cdf = useMemo(() => {
    if (!discrete) {
      const xs = grid(lo, hi, 241)
      return { x: xs, y: numbers(dist.cdf(tensor(xs))) }
    }
    // A step: F(k) holds on [k, k + 1).
    const ks = Array.from({ length: Math.round(hi - lo) }, (_, i) => Math.ceil(lo) + i)
    const fk = numbers(dist.cdf(tensor(ks)))
    return { x: ks.flatMap((k) => [k, k + 1]), y: fk.flatMap((f) => [f, f]) }
  }, [dist, discrete, lo, hi])
  const buildDensity = useCallback(
    (fig: Figure) => {
      const edges = discrete ? Array.from({ length: Math.round(hi - lo) + 1 }, (_, i) => lo + i) : grid(lo, hi, 41)
      return cartesian(
        [
          histogram(
            draws.filter((v) => v >= lo && v <= hi),
            { bins: edges, density: true, name: `${DRAWS} draws`, colour: t.tab1, opacity: 0.35 },
          ),
          discrete
            ? pmf(dist, { range: [Math.ceil(lo), Math.floor(hi)], name: 'mass', colour: t.tab0 })
            : density(dist, { range: [lo, hi], n: 301, name: 'density', colour: t.tab0 }),
        ],
        { figure: fig, x: { label: 'x', limits: [lo, hi] }, y: { label: discrete ? 'P(X = k)' : 'p(x)' } },
      )
    },
    [dist, draws, discrete, lo, hi, t],
  )
  const buildCdf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'cdf', x: cdf.x, y: cdf.y, colour: t.tab0 }]),
          ecdfCurve(draws, { name: 'empirical cdf of the draws', colour: t.tab1, dash: 'dashed' }),
        ],
        { figure: fig, x: { label: 'x', limits: [lo, hi] }, y: { label: 'F(x)', limits: [0, 1] } },
      ),
    [cdf, draws, lo, hi, t],
  )
  const mean = maybe(() => dist.mean())
  const variance = maybe(() => dist.variance())
  const sampleMean = draws.reduce((a, b) => a + b, 0) / draws.length
  const sampleVariance = draws.reduce((a, b) => a + (b - sampleMean) ** 2, 0) / (draws.length - 1)
  return (
    <div className="flex w-full flex-col gap-2">
      <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-2">
        <div className="min-w-0">
          <ResponsiveChart aspect={1.5} build={buildDensity} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={1.5} build={buildCdf} />
        </div>
      </div>
      <Readouts
        items={[
          { label: 'mean (closed form)', value: formatValue(mean) },
          { label: 'mean of draws', value: formatValue(sampleMean) },
          { label: 'variance (closed form)', value: formatValue(variance) },
          { label: 'variance of draws', value: formatValue(sampleVariance) },
          { label: 'entropy (nats)', value: formatValue(maybe(() => dist.entropy())) },
          { label: 'median (ppf 0.5)', value: formatValue(maybe(() => dist.ppf(0.5))) },
        ]}
      />
    </div>
  )
}

/** The x range of a family at its default parameters, held while its parameters move. */
function familyRange(family: Family): Range {
  try {
    return distributionRange(family.make(...family.params.map((p) => p.value)))
  } catch {
    return [-5, 5]
  }
}

export function FamiliesSpecimen() {
  const defaults = useMemo(
    () => Object.fromEntries(Object.entries(FAMILIES).map(([name, f]) => [name, f.params.map((p) => p.value)])),
    [],
  )
  const { values, set } = useParams({ family: 'Gamma' as FamilyName })
  // Each family remembers its own parameter values while another is shown.
  const [chosen, setChosen] = useState<Record<string, number[]>>(defaults)
  const name = values.family
  const family = FAMILIES[name] ?? (FAMILIES['Gamma'] as Family)
  const params = chosen[name] ?? family.params.map((p) => p.value)
  const key = params.join(',')
  const { d, error } = useMemo(() => {
    try {
      return { d: family.make(...params), error: '' }
    } catch (e) {
      return { d: null, error: e instanceof Error ? e.message : String(e) }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [family, key])
  const range = useMemo(() => familyRange(family), [family])
  const setParam = (i: number, v: number) =>
    setChosen((c) => ({ ...c, [name]: params.map((p, j) => (j === i ? v : p)) }))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={`${name}: density, cdf and draws`}
      purpose="Each family's density (or mass), cdf, sampler and moments come from one object: the draws' histogram and empirical cdf agree with the closed forms for every parameter."
      controls={
        <ControlPanel title="1 · family and parameters" columns={4}>
          <Select label="family" value={name} options={FAMILY_OPTIONS} onChange={(v) => set({ family: v })} />
          {family.params.map((p, i) => (
            <NumberField
              key={`${name}-${i}`}
              label={p.label}
              value={params[i] ?? p.value}
              onChange={(v) => setParam(i, v)}
              min={p.min}
              max={p.max}
              step={p.step ?? (p.max - p.min) / 100}
              {...(p.integer ? { integer: true } : {})}
            />
          ))}
        </ControlPanel>
      }
      caption="omai-engine's dists: the density or mass (line or points) over a histogram of 2,000 seeded draws, the cdf against the empirical cdf of the draws, and the moments from the closed forms (— where the engine has none). The x axis holds while a parameter moves (from the family's default parameters by omai-render's distributionRange); choosing a family refits."
    >
      {d ? (
        <DistributionView dist={d} range={range} discrete={family.discrete === true} drawKey={`${name}:${key}`} />
      ) : (
        <div className="text-sm text-muted-foreground">{error}</div>
      )}
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

const MVN_X = grid(-4, 4, 161)
const MVN_Y = grid(-4, 6, 101)

export function MultivariateNormalSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ rho: 0.7, sd2: 1.5, observed: 1, x1: 0.5 })
  const { rho, sd2, observed, x1: query } = values
  const mvn = useMemo(
    () =>
      D.multivariateNormal(tensor([0, 1]), {
        covariance: [
          [1, rho * sd2],
          [rho * sd2, sd2 * sd2],
        ],
      }),
    [rho, sd2],
  )
  const conditional = useMemo(() => mvn.condition([1], [observed]), [mvn, observed])
  const z = useMemo(() => {
    const pts = MVN_Y.flatMap((y) => MVN_X.map((x) => [x, y]))
    const p = numbers(mvn.prob(tensor(pts)))
    return MVN_Y.map((_, i) => MVN_X.map((_, j) => p[i * MVN_X.length + j] ?? NaN))
  }, [mvn])
  // E[x₁ | x₂] = μ₁ + ρ σ₁/σ₂ (x₂ − μ₂): the line every conditional mean lies on (σ₁ = 1, μ = (0, 1)).
  const regression = useMemo(() => {
    const slope = rho / sd2
    return { x: [slope * (-4 - 1), slope * (6 - 1)], y: [-4, 6] }
  }, [rho, sd2])
  const slice = useMemo(() => {
    // The conditional density against the joint density along the line x₂ = observed, renormalised numerically.
    const joint = numbers(mvn.prob(tensor(MVN_X.map((x) => [x, observed]))))
    const h = (MVN_X[1] ?? 0) - (MVN_X[0] ?? 0)
    const total = joint.reduce((a, b) => a + b, 0) * h
    return {
      cond: numbers(conditional.prob(tensor(MVN_X.map((x) => [x])))),
      joint: joint.map((v) => v / total),
    }
  }, [mvn, conditional, observed])
  const marginal = mvn.marginal([0])
  // Densities at the query point: the joint, the marginal of the observed coordinate, and the conditional.
  const joint = num(mvn.prob(tensor([query, observed])))
  const pObserved = num(mvn.marginal([1]).prob(tensor([observed])))
  const pConditional = num(conditional.prob(tensor([query])))
  const peak = 1.15 / Math.sqrt(2 * Math.PI * (1 - rho * rho))
  const buildJoint = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, { x: MVN_X, y: MVN_Y, ramp: 'blues', label: 'density' }),
          lines([
            { name: 'E[x₁ | x₂]', x: regression.x, y: regression.y, colour: t.tab2, width: 1 },
            { name: 'conditioned on', x: [-4, 4], y: [observed, observed], colour: t.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'x₁', limits: [-4, 4] }, y: { label: 'x₂', limits: [-4, 6] } },
      ),
    [z, regression, observed, t],
  )
  const buildSlice = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'condition([1], x₂): closed form', x: MVN_X, y: slice.cond, colour: t.tab0 },
            { name: 'joint along x₂, renormalised', x: MVN_X, y: slice.joint, colour: t.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'x₁', limits: [-4, 4] }, y: { label: 'p(x₁ | x₂)', limits: [0, peak] } },
      ),
    [slice, peak, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Conditioning a bivariate normal"
      purpose="Conditioning a Gaussian on x₂ gives another Gaussian in closed form, whose density is the joint density sliced at x₂ and divided by p(x₂)."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Equation>
            {tex`p(x_1 \mid x_2) = \frac{p(x_1, x_2)}{p(x_2)} = \frac{${live(joint, { digits: 4 })}}{${live(pObserved, { digits: 4 })}} = ${live(pConditional, { digits: 4, strong: true })}`}
          </Equation>
          <ControlPanel title="1 · the joint" columns={2}>
            <NumberField
              label="correlation ρ"
              value={rho}
              onChange={(v) => set({ rho: v })}
              min={-0.95}
              max={0.95}
              step={0.01}
            />
            <NumberField
              label="sd of x₂"
              value={sd2}
              onChange={(v) => set({ sd2: v })}
              min={0.3}
              max={2.5}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · the query" columns={2}>
            <NumberField
              label="observed x₂"
              value={observed}
              onChange={(v) => set({ observed: v })}
              min={-3}
              max={5}
              step={0.01}
            />
            <NumberField label="query x₁" value={query} onChange={(v) => set({ x1: v })} min={-4} max={4} step={0.01} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'conditional mean', value: formatValue(num(conditional.mean())) },
        { label: 'conditional variance', value: formatValue(num(conditional.variance())) },
        { label: 'closed form 1 − ρ²', value: formatValue(1 - rho * rho) },
        { label: 'marginal variance of x₁', value: formatValue(num(marginal.variance())) },
        { label: 'joint entropy (nats)', value: formatValue(num(mvn.entropy())) },
      ]}
      caption="omai-engine's multivariateNormal with its condition and marginal methods. Drag the query point on the heatmap: its height is the observed x₂ being conditioned on, its position along the line is x₁, where the densities are read (x₁ can also be dragged on the lower chart). The lower chart is the closed-form conditional against the joint along the dashed line, renormalised: they coincide. The thin line is the regression line E[x₁ | x₂], on which every conditional mean lies; the conditional variance 1 − ρ² does not depend on x₂."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 360}
          narrowAspect={1}
          build={buildJoint}
          overlay={
            <DraggablePoints
              points={[[query, observed]]}
              onChange={(p) => {
                const [x, y] = p[0] ?? [query, observed]
                set({ x1: Math.min(4, Math.max(-4, x)), observed: Math.min(5, Math.max(-3, y)) })
              }}
              labels={['(x₁, x₂)']}
            />
          }
        />
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={1.6}
          build={buildSlice}
          overlay={
            <DraggableLine
              axis="x"
              value={query}
              onChange={(v) => set({ x1: v })}
              min={-4}
              max={4}
              step={0.01}
              label="x₁"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

export function MixtureSpecimen() {
  const { values, set } = useParams({ weight: 0.3, gap: 3 })
  const { weight, gap } = values
  const mixture = useMemo(
    () => D.compose.mixture({ probs: [weight, 1 - weight] }, [D.normal(-gap / 2, 0.6), D.normal(gap / 2, 1)]),
    [weight, gap],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A two-component normal mixture"
      purpose="A mixture's density is the weighted sum of its components' (a log-sum-exp in log space) and its cdf the weighted sum of cdfs; its quantile has no closed form and is found numerically."
      controls={
        <ControlPanel title="mixture" columns={2}>
          <NumberField
            label="weight of component 0"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField label="separation" value={gap} onChange={(v) => set({ gap: v })} min={0} max={6} step={0.05} />
        </ControlPanel>
      }
      caption="omai-engine's dists.compose.mixture of N(−gap/2, 0.6²) and N(gap/2, 1). The mean and variance follow from the law of total variance: separating the components adds to the variance even with fixed component variances. The median is the numerical ppf(0.5), and the entropy a numerical integral."
    >
      <DistributionView dist={mixture} range={[-6, 6]} discrete={false} drawKey={`mixture:${weight}:${gap}`} />
    </FigureFrame>
  )
}
