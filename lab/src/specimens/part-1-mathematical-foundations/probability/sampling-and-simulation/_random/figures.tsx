/**
 * Specimens of omai-engine's random module: counter-based keys (key, foldIn, split, keyFromPath), samplers for the
 * continuous and discrete families checked against the matching omai-engine/dists laws, Dirichlet and multivariate
 * normal draws, and replicates that each draw from a key of their own.
 */
import * as D from 'omai-engine/dists'
import { cholesky } from 'omai-engine/numerics/linalg'
import {
  beta,
  binomial,
  chisquare,
  dirichlet,
  exponential,
  foldIn,
  gamma,
  key,
  keyFromPath,
  multivariateNormal,
  normal,
  poisson,
  split,
  studentT,
  uniform,
  type Key,
} from 'omai-engine/random'
import { ecdf, mean, pearson, quantile, tests, variance } from 'omai-engine/stats'
import { item, toFlat } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import { cartesian, heatmap, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  type ReadoutItem,
  useHeldRange,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'

const SIZES = [
  { value: 500, label: '500' },
  { value: 5000, label: '5 000' },
  { value: 50000, label: '50 000' },
]

/** A sampler from omai-engine/random and the distribution (from omai-engine/dists) its draws should follow. */
type Continuous = {
  label: string
  draw: (k: Key, n: number) => number[]
  distribution: D.Distribution
  range?: [number, number]
}

const CONTINUOUS = {
  normal: {
    label: 'normal(1, 2)',
    draw: (k, n) => toFlat(normal(k, [n], { loc: 1, scale: 2 })),
    distribution: D.normal(1, 2),
  },
  exponential: { label: 'exponential(1)', draw: (k, n) => toFlat(exponential(k, [n])), distribution: D.exponential(1) },
  gammaSmall: {
    label: 'gamma(0.5)',
    draw: (k, n) => toFlat(gamma(k, [n], 0.5)),
    distribution: D.gamma(0.5, 1),
    range: [0, 4],
  },
  gamma: { label: 'gamma(3)', draw: (k, n) => toFlat(gamma(k, [n], 3)), distribution: D.gamma(3, 1) },
  betaU: {
    label: 'beta(0.5, 0.5)',
    draw: (k, n) => toFlat(beta(k, [n], 0.5, 0.5)),
    distribution: D.beta(0.5, 0.5),
    range: [0, 1],
  },
  beta: { label: 'beta(2, 5)', draw: (k, n) => toFlat(beta(k, [n], 2, 5)), distribution: D.beta(2, 5), range: [0, 1] },
  studentT: { label: 'Student t(3)', draw: (k, n) => toFlat(studentT(k, [n], 3)), distribution: D.studentT(3) },
  chiSquare: { label: 'χ²(4)', draw: (k, n) => toFlat(chisquare(k, [n], 4)), distribution: D.chi2(4) },
} satisfies Record<string, Continuous>
type ContinuousName = keyof typeof CONTINUOUS

const CONTINUOUS_NAMES = (Object.keys(CONTINUOUS) as ContinuousName[]).map((value) => ({
  value,
  label: CONTINUOUS[value].label,
}))

/**
 * Draws against their law: a density histogram under the exact density, the empirical cdf over the exact cdf, the
 * sample's mean and variance against the law's, and the Kolmogorov–Smirnov distance (stats.kstest).
 */
function useSamplesView(samples: number[], distribution: D.Distribution, range?: [number, number]) {
  const t = useTokens()
  const span = useMemo(
    (): [number, number] => range ?? [quantile(samples, 0.005), quantile(samples, 0.995)],
    [samples, range],
  )
  const curve = useMemo(() => {
    const [lo, hi] = span
    // Open at the ends, where a density can have a pole (gamma(0.5) at 0, beta(0.5, 0.5) at both ends).
    const xs = Array.from({ length: 301 }, (_, i) => lo + ((hi - lo) * (i + 0.5)) / 301)
    return { x: xs, pdf: toFlat(distribution.prob(xs)), cdf: toFlat(distribution.cdf(xs)) }
  }, [span, distribution])
  const empirical = useMemo(() => {
    const e = ecdf(samples)
    return { x: toFlat(e.quantiles), y: toFlat(e.probabilities) }
  }, [samples])
  const summary = useMemo(
    () => ({
      mean: mean(samples),
      variance: variance(samples, { ddof: 1 }),
      ks: tests.kstest(samples, distribution).statistic,
      refMean: item(distribution.mean()),
      refVariance: item(distribution.variance()),
    }),
    [samples, distribution],
  )
  const top = useMemo(() => {
    const sorted = curve.pdf.filter((v) => Number.isFinite(v)).sort((a, b) => a - b)
    // A pole would flatten the plot: cap the axis at the 97th percentile of the density on the grid, with room.
    return 1.4 * (sorted[Math.floor(0.97 * (sorted.length - 1))] ?? 1)
  }, [curve])
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(samples, { bins: 60, range: span, density: true, colour: slot(t, 0), name: 'draws', opacity: 0.6 }),
          lines([{ name: 'density', x: curve.x, y: curve.pdf, colour: t.fg, width: 2 }]),
        ],
        { figure: fig, x: { label: 'x', limits: span }, y: { label: 'density', limits: [0, top] } },
      ),
    [samples, span, curve, top, t],
  )
  const buildCdf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'empirical cdf', x: empirical.x, y: empirical.y, colour: slot(t, 0), step: 'end' }]),
          lines([{ name: 'cdf', x: curve.x, y: curve.cdf, colour: t.fg, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: 'x', limits: span }, y: { label: 'probability', limits: [0, 1] } },
      ),
    [empirical, curve, span, t],
  )
  const items: ReadoutItem[] = [
    { label: 'mean (sample / exact)', value: `${summary.mean.toPrecision(4)} / ${summary.refMean.toPrecision(4)}` },
    {
      label: 'variance (sample / exact)',
      value: `${summary.variance.toPrecision(4)} / ${summary.refVariance.toPrecision(4)}`,
    },
    { label: 'KS distance', value: summary.ks.toPrecision(3) },
    { label: '1.36/√n (5% critical value)', value: (1.36 / Math.sqrt(samples.length)).toPrecision(3) },
  ]
  return { items, buildDensity, buildCdf }
}

export function ContinuousSamplersSpecimen() {
  const { values: v, set } = useParams({ name: 'gammaSmall' as ContinuousName, size: 5000, seed: 0 })
  const d: Continuous = CONTINUOUS[v.name]
  const samples = useMemo(() => d.draw(keyFromPath(v.seed, 'samplers', v.name), v.size), [d, v.name, v.size, v.seed])
  const view = useSamplesView(samples, d.distribution, d.range)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Draws against the density"
      purpose="Each sampler's histogram matches its exact density, and the Kolmogorov–Smirnov distance shrinks like 1/√n as the draws grow."
      controls={
        <>
          <Select label="sampler" value={v.name} options={CONTINUOUS_NAMES} onChange={(name) => set({ name })} />
          <Select label="draws" value={v.size} options={SIZES} onChange={(size) => set({ size })} />
          <NumberField
            label="seed"
            value={v.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={view.items}
      caption={`${d.label}: ${v.size} draws from omai-engine/random, under the density from omai-engine/dists. gamma(0.5) is the hard case: Marsaglia–Tsang needs shape ≥ 1, so a shape below 1 draws gamma(shape + 1) and multiplies by U^(1/shape); the density's pole at 0 is matched. Raise the draws to 50 000 and the KS distance falls by about √10.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart aspect={1.6} narrowAspect={1.3} build={view.buildDensity} />
        <ResponsiveChart aspect={1.2} narrowAspect={1.3} build={view.buildCdf} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

type DiscreteName = 'poisson' | 'binomial'

export function DiscreteSamplersSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ sampler: 'poisson' as DiscreteName, lambda: 12, n: 40, p: 0.3, seed: 0 })
  const samples = useMemo(() => {
    const k = keyFromPath(v.seed, 'discrete', v.sampler)
    return toFlat(v.sampler === 'poisson' ? poisson(k, v.lambda, [5000]) : binomial(k, v.n, v.p, [5000]))
  }, [v.sampler, v.lambda, v.n, v.p, v.seed])
  const distribution = useMemo(
    () => (v.sampler === 'poisson' ? D.poisson(v.lambda) : D.binomial(v.n, v.p)),
    [v.sampler, v.lambda, v.n, v.p],
  )
  const view = useMemo(() => {
    const lo = Math.min(...samples)
    const hi = Math.max(...samples)
    const ks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)
    const counts = new Map<number, number>()
    for (const s of samples) counts.set(s, (counts.get(s) ?? 0) + 1)
    return {
      ks,
      frequency: ks.map((k) => (counts.get(k) ?? 0) / samples.length),
      pmf: toFlat(distribution.prob(ks)),
      mean: mean(samples),
      variance: variance(samples, { ddof: 1 }),
      refMean: item(distribution.mean()),
      refVariance: item(distribution.variance()),
    }
  }, [samples, distribution])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(view.ks, {
            bins: view.ks.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: view.frequency,
            colour: slot(t, 0),
            name: 'relative frequency',
            opacity: 0.7,
          }),
          points([{ name: 'mass function', x: view.ks, y: view.pmf, colour: t.fg, size: 6 }]),
        ],
        {
          figure: fig,
          x: { label: 'k', limits: [(view.ks[0] ?? 0) - 1, (view.ks[view.ks.length - 1] ?? 0) + 1] },
          y: { label: 'probability' },
        },
      ),
    [view, t],
  )
  const title = v.sampler === 'poisson' ? `Poisson(${v.lambda}) draws` : `binomial(${v.n}, ${v.p}) draws`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Poisson and binomial draws against the mass function"
      purpose="Relative frequencies of 5 000 integer draws match the mass function, whichever algorithm the parameters select."
      controls={
        <>
          <Select
            label="sampler"
            value={v.sampler}
            options={[
              { value: 'poisson', label: 'Poisson' },
              { value: 'binomial', label: 'binomial' },
            ]}
            onChange={(sampler) => set({ sampler })}
          />
          {v.sampler === 'poisson' ? (
            <NumberField
              label="λ (Knuth's method below 30, PTRS above)"
              value={v.lambda}
              onChange={(lambda) => set({ lambda })}
              min={0.2}
              max={80}
            />
          ) : (
            <>
              <NumberField label="n" value={v.n} onChange={(n) => set({ n })} min={1} max={400} step={1} integer />
              <NumberField label="p" value={v.p} onChange={(p) => set({ p })} min={0.01} max={0.99} />
            </>
          )}
          <NumberField
            label="seed"
            value={v.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'draws', value: title },
        { label: 'mean (sample / exact)', value: `${view.mean.toPrecision(4)} / ${view.refMean.toPrecision(4)}` },
        {
          label: 'variance (sample / exact)',
          value: `${view.variance.toPrecision(4)} / ${view.refVariance.toPrecision(4)}`,
        },
      ]}
      caption="Poisson uses Knuth's multiplication of uniforms below λ = 30, where few steps are needed, and Hörmann's PTRS rejection sampler above; drag λ across 30 and the frequencies stay on the mass function. Binomial uses geometric waiting times between successes when n·min(p, 1 − p) < 30 and the BTPE rejection sampler otherwise."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

const KEY_LABELS = ['k', 'foldIn(k, 0)', 'foldIn(k, 1)', "path 'x'", 'split(k)[0]', 'key(seed + 1)']

/** Keys whose pairwise correlations the independence specimen shows: k = key(seed) and keys derived from it. */
function namedKeys(seed: number): Key[] {
  const k = key(seed)
  return [k, foldIn(k, 0), foldIn(k, 1), keyFromPath(seed, 'x'), split(k)[0] ?? k, key(seed + 1)]
}

type Pair = 'parent-child' | 'siblings' | 'lag'
const PAIRS: { value: Pair; label: string }[] = [
  { value: 'parent-child', label: 'k vs foldIn(k, 0)' },
  { value: 'siblings', label: 'foldIn(k, 0) vs foldIn(k, 1)' },
  { value: 'lag', label: 'successive draws' },
]
const KEY_INDEX = KEY_LABELS.map((_, i) => i)

export function StreamIndependenceSpecimen() {
  const t = useTokens()
  const { values: pv, set: setPair } = useParams({ pair: 'siblings' as Pair, seed: 0 })
  const { values: cv, set: setCorr } = useParams({ seed: 0 })
  const n = 4000
  const { x, y } = useMemo(() => {
    const k = key(pv.seed)
    if (pv.pair === 'lag') {
      // Successive draws of one key: the uniforms at positions 2i and 2i + 1.
      const u = toFlat(uniform(k, [2 * n]))
      return { x: u.filter((_, i) => i % 2 === 0), y: u.filter((_, i) => i % 2 === 1) }
    }
    const a = pv.pair === 'siblings' ? foldIn(k, 0) : k
    const b = pv.pair === 'siblings' ? foldIn(k, 1) : foldIn(k, 0)
    return { x: toFlat(uniform(a, [n])), y: toFlat(uniform(b, [n])) }
  }, [pv.seed, pv.pair])
  const correlations = useMemo(() => {
    const draws = namedKeys(cv.seed).map((k) => toFlat(uniform(k, [20000])))
    return draws.map((a) => draws.map((b) => (a === b ? 1 : pearson(a, b).statistic)))
  }, [cv.seed])
  // A key is a value: drawing from k leaves k, and every key derived from it, unchanged.
  const unchanged = useMemo(() => {
    const k = key(cv.seed)
    const first = toFlat(uniform(foldIn(k, 1), [2]))
    toFlat(uniform(k, [10000]))
    const again = toFlat(uniform(foldIn(k, 1), [2]))
    return first[0] === again[0] && first[1] === again[1]
  }, [cv.seed])
  let worst = 0
  correlations.forEach((r, i) => r.forEach((c, j) => i !== j && (worst = Math.max(worst, Math.abs(c)))))
  const buildPairs = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'pairs', x, y, colour: slot(t, 0), size: 3, opacity: 0.6 }])], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'first', limits: [0, 1] },
        y: { label: 'second', limits: [0, 1] },
      }),
    [x, y, t],
  )
  const buildCorrelations = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(correlations, {
            x: KEY_INDEX,
            y: KEY_INDEX,
            ramp: 'rdbu',
            range: [-0.05, 0.05],
            centre: 0,
            label: 'correlation',
          }),
        ],
        {
          figure: fig,
          x: {
            label: 'key',
            limits: [-0.5, KEY_LABELS.length - 0.5],
            format: (i) => KEY_LABELS[i] ?? '',
            ticks: { rotate: 30 },
          },
          y: { label: 'key', limits: [-0.5, KEY_LABELS.length - 0.5], format: (i) => KEY_LABELS[i] ?? '' },
        },
      ),
    [correlations],
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Pairs of uniforms"
        purpose="Two keys derived from one seed, or successive draws of one key, give pairs that fill the unit square evenly: no pattern links them."
        controls={
          <>
            <Select label="pairs" value={pv.pair} options={PAIRS} onChange={(pair) => setPair({ pair })} />
            <NumberField
              label="seed"
              value={pv.seed}
              onChange={(seed) => setPair({ seed })}
              min={0}
              max={50}
              step={1}
              integer
            />
          </>
        }
        caption="4 000 pairs. A key and a key folded from it, two siblings and lag-one pairs all look alike: the counter-based Philox generator hashes each key with a counter, so related keys give unrelated numbers."
      >
        <ResponsiveChart aspect={1.3} narrowAspect={1} build={buildPairs} />
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="Correlations between six keys"
        purpose="Keys derived apart are uncorrelated: every off-diagonal correlation is within sampling noise of zero, about 1/√n."
        controls={
          <NumberField
            label="seed"
            value={cv.seed}
            onChange={(seed) => setCorr({ seed })}
            min={0}
            max={50}
            step={1}
            integer
          />
        }
        readouts={[
          { label: 'largest |correlation| between distinct keys', value: worst.toFixed(4) },
          { label: '4/√n', value: (4 / Math.sqrt(20000)).toFixed(4) },
          { label: 'foldIn(k, 1) unchanged after k draws 10 000 uniforms', value: unchanged ? 'yes' : 'NO' },
        ]}
        caption="20 000 uniforms from each key; k is key(seed). The colour scale ends at ±0.05, so the diagonal (1) is saturated and anything visible off it would be a real dependence; the cells are pale. A key is a value, not a stream: drawing from k never changes k or the keys derived from it."
      >
        <ResponsiveChart aspect={1.25} narrowAspect={1} build={buildCorrelations} />
      </FigureFrame>
    </>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

const TRIANGLE_X = [0, 1, 0.5, 0]
const TRIANGLE_Y = [0, 0, Math.sqrt(3) / 2, 0]
/** Barycentric coordinates: corners (0, 0), (1, 0) and (½, √3/2) for components 1, 2 and 3. */
const bary = (q: readonly number[]): [number, number] => [
  (q[1] ?? 0) + (q[2] ?? 0) / 2,
  ((q[2] ?? 0) * Math.sqrt(3)) / 2,
]

export function DirichletSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ a1: 0.4, a2: 2, a3: 5 })
  const { a1, a2, a3 } = v
  const { x, y } = useMemo(() => {
    // 3000 draws in one call: a [3000, 3] tensor, row i the i-th draw.
    const flat = toFlat(dirichlet(keyFromPath(0, 'dirichlet'), [a1, a2, a3], 3000))
    const xy = Array.from({ length: 3000 }, (_, i) => bary(flat.slice(3 * i, 3 * i + 3)))
    return { x: xy.map((q) => q[0]), y: xy.map((q) => q[1]) }
  }, [a1, a2, a3])
  const total = a1 + a2 + a3
  const centre = bary([a1 / total, a2 / total, a3 / total])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'simplex', x: TRIANGLE_X, y: TRIANGLE_Y, colour: t.muted }]),
          points([{ name: 'draws', x, y, colour: slot(t, 0), size: 3, opacity: 0.5 }]),
          points([{ name: 'mean α/Σα', x: [centre[0]], y: [centre[1]], colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'barycentric x', limits: [-0.05, 1.05] },
          y: { label: 'barycentric y', limits: [-0.05, 0.92] },
        },
      ),
    [x, y, centre, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dirichlet(α) draws on the simplex"
      purpose="Each draw is a probability vector, a point in the triangle; concentrations below 1 push draws to the edges and corners, large ones pull them to the mean α/Σα."
      controls={
        <>
          <NumberField label="α₁ (bottom left)" value={a1} onChange={(a) => set({ a1: a })} min={0.02} max={10} />
          <NumberField label="α₂ (bottom right)" value={a2} onChange={(a) => set({ a2: a })} min={0.02} max={10} />
          <NumberField label="α₃ (top)" value={a3} onChange={(a) => set({ a3: a })} min={0.02} max={10} />
        </>
      }
      readouts={[{ label: 'mean α/Σα', value: `(${[a1, a2, a3].map((a) => (a / total).toFixed(3)).join(', ')})` }]}
      caption="3 000 draws. With α₁ = 0.4 many draws hug the edge opposite corner 1 (component 1 near 0) or the corner itself. Set all three to 1 for the uniform distribution on the triangle; raise them together and the cloud tightens about the mean."
    >
      <ResponsiveChart aspect={1.3} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

export function MultivariateNormalSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ s1: 1.5, s2: 0.7, rho: 0.6 })
  const { s1, s2, rho } = v
  const { x, y, ex, ey, L } = useMemo(() => {
    const covariance = [
      [s1 * s1, rho * s1 * s2],
      [rho * s1 * s2, s2 * s2],
    ]
    // The factor the sampler takes: L with covariance = L Lᵀ (numerics/linalg's cholesky).
    const f = toFlat(cholesky(covariance))
    const L = [
      [f[0] ?? 0, 0],
      [f[2] ?? 0, f[3] ?? 0],
    ]
    // 3000 draws in one call: rows z Lᵀ for standard normal z.
    const flat = toFlat(multivariateNormal(keyFromPath(0, 'mvn'), [0, 0], L, 3000))
    // The 2σ ellipse: L applied to a circle of radius 2.
    const angles = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
    return {
      x: flat.filter((_, i) => i % 2 === 0),
      y: flat.filter((_, i) => i % 2 === 1),
      ex: angles.map((a) => 2 * (L[0]?.[0] ?? 0) * Math.cos(a)),
      ey: angles.map((a) => 2 * ((L[1]?.[0] ?? 0) * Math.cos(a) + (L[1]?.[1] ?? 0) * Math.sin(a))),
      L,
    }
  }, [s1, s2, rho])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'draws', x, y, colour: slot(t, 0), size: 3, opacity: 0.5 }]),
          lines([{ name: '2σ ellipse (L · circle)', x: ex, y: ey, colour: t.fg, width: 2 }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-6, 6] }, y: { label: 'x₂', limits: [-6, 6] } },
      ),
    [x, y, ex, ey, t],
  )
  const l = (i: number, j: number) => (L[i]?.[j] ?? 0).toFixed(3)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Draws with the 2σ ellipse"
      purpose="μ + L z turns independent standard normals z into draws with covariance L Lᵀ: the Cholesky factor maps the radius-2 circle onto the 2σ ellipse."
      controls={
        <>
          <NumberField label="σ₁" value={s1} onChange={(s) => set({ s1: s })} min={0.2} max={2.5} />
          <NumberField label="σ₂" value={s2} onChange={(s) => set({ s2: s })} min={0.2} max={2.5} />
          <NumberField label="ρ" value={rho} onChange={(r) => set({ rho: r })} min={-0.99} max={0.99} />
        </>
      }
      readouts={[{ label: 'L', value: `[[${l(0, 0)}, 0], [${l(1, 0)}, ${l(1, 1)}]]` }]}
      caption="3 000 draws with mean 0. The ellipse is L applied to the circle of radius 2, so it holds the same share of the draws as the circle holds of standard normal pairs: 1 − e⁻² ≈ 86.5%."
    >
      <ResponsiveChart aspect={1.3} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

const STEPS = 200
const WALK_KEY = keyFromPath(0, 'walks')
/** Walks computed so far, by index: walk k depends only on its own key, so a computed walk is reused as it is. */
const WALKS = new Map<number, number[]>()
let walkCalls = 0
/** Walk k: STEPS Gaussian steps drawn from foldIn(key('walks'), k). */
function walk(k: number): number[] {
  const cached = WALKS.get(k)
  if (cached) return cached
  walkCalls++
  const z = toFlat(normal(foldIn(WALK_KEY, k), [STEPS]))
  const path = [0]
  for (let i = 0; i < STEPS; i++) path.push((path[i] ?? 0) + (z[i] ?? 0))
  WALKS.set(k, path)
  return path
}
const WALK_STEPS = Array.from({ length: STEPS + 1 }, (_, i) => i)

export function ReplicateSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 5 })
  const n = v.n
  const { paths, computed } = useMemo(() => {
    const before = walkCalls
    const out = Array.from({ length: n }, (_, k) => walk(k))
    return { paths: out, computed: walkCalls - before }
  }, [n])
  const yFit = useMemo((): [number, number] => {
    const all = paths.flat()
    return [Math.min(...all), Math.max(...all)]
  }, [paths])
  const yRange = useHeldRange(yFit)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'walks',
              x: paths.flatMap(() => [...WALK_STEPS, Number.NaN]),
              y: paths.flatMap((p) => [...p, Number.NaN]),
              colour: slot(t, 0),
              width: 1,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step', limits: [0, STEPS] },
          y: { label: 'position', limits: yRange },
        },
      ),
    [paths, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gaussian random walks"
      purpose="Walk k always draws from foldIn(key('walks'), k), so adding replicates computes only the new walks and never changes the old ones."
      controls={
        <NumberField label="replicates" value={n} onChange={(r) => set({ n: r })} min={1} max={60} step={1} integer />
      }
      readouts={[
        { label: 'walks computed on this change', value: String(computed) },
        { label: 'walk k uses', value: "foldIn(key('walks'), k)" },
      ]}
      caption="Raise the replicates: the drawn walks stay where they were and 'walks computed' counts only the new ones. Lower it and raise it again: the cache returns the same walks without computing any."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
