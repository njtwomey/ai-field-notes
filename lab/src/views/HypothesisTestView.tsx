import { useCallback, useMemo, useState, type ReactNode } from 'react'
import type { TestResult } from 'omai-engine/base'
import type { Distribution } from 'omai-engine/dists'
import { item, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { NumberField, Readouts, ResponsiveChart, useTokens } from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { isDiscrete } from './distribution-range'
import { formatValue } from './format'
import { registerView } from './registry'

/** Which outcomes count as at least as extreme as the one observed. */
export type Tail = 'upper' | 'lower' | 'both' | 'likelihood'

/**
 * A test result with what drawing it needs and a TestResult does not carry: the statistic's null law, its symbol, the
 * estimand and its null value, and the sample size. The object the `test/null` view draws.
 */
export type HypothesisTest = {
  readonly kind: 'hypothesis-test'
  readonly result: TestResult
  /** The statistic's distribution under H₀ (omai-engine/dists), e.g. `studentT(n - 1)` for a one-sample t-test. */
  readonly law: Distribution
  /** Default from `result.alternative`: greater → upper, less → lower, two-sided → both. */
  readonly tail?: Tail
  /** The statistic's symbol (default "statistic"). */
  readonly symbol?: string
  /** What the interval of `result.estimate` is for (default "estimate"). */
  readonly estimand?: string
  /** The estimand's value under H₀, marked on the interval row. */
  readonly nullValue?: number
  readonly n?: number
}

/** A test result with its null law and labels, for the view. */
export function hypothesisTest(
  result: TestResult,
  law: Distribution,
  extra: Omit<HypothesisTest, 'kind' | 'result' | 'law'> = {},
): HypothesisTest {
  return { kind: 'hypothesis-test', result, law, ...extra }
}

export type HypothesisTestPanelProps = Omit<HypothesisTest, 'kind'> & {
  /** The significance level whose rejection region is shaded (default 0.05). */
  alpha?: number
  /** Show the α field above the chart (default true); false draws `alpha` as given. */
  alphaControl?: boolean
  /** The statistic axis; default from the null law's 0.05% and 99.95% quantiles, widened to hold the statistic. */
  range?: [number, number]
  /** Hold the axis while the inputs change; a new key refits it (e.g. the test's name). */
  axisKey?: string | number
  /** Drawn above the null law, e.g. a chart of the data the test was computed from. */
  top?: ReactNode
}

const f3 = (v: number) => (Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : v > 0 ? '∞' : '−∞')
const fp = (p: number) => (p < 1e-4 ? p.toExponential(2) : formatValue(Number(p.toPrecision(3))))

/** The default tail of an alternative. */
const tailOf = (r: TestResult): Tail =>
  r.alternative === 'greater' ? 'upper' : r.alternative === 'less' ? 'lower' : 'both'

/** The statistic axis: the null law's central 99.9% (its support where bounded), widened to hold the statistic. */
function rangeOf(law: Distribution, t: number): [number, number] {
  const q = (p: number) => item(law.ppf(p))
  const s = (p: number) => item(law.isf(p))
  let lo = q(5e-4)
  let hi = s(5e-4)
  if (!Number.isFinite(lo)) lo = q(0.01)
  if (!Number.isFinite(hi)) hi = s(0.01)
  if (Number.isFinite(t)) {
    const pad = 0.08 * (hi - lo || 1)
    lo = Math.min(lo, t - pad)
    hi = Math.max(hi, t + pad)
  }
  return isDiscrete(law) ? [Math.floor(lo) - 0.5, Math.ceil(hi) + 0.5] : [lo, hi]
}

type Piece = { x: number[]; y: number[] }

/**
 * The null law of a test as drawable pieces: the density on a grid (continuous) with the rejection region at α and the
 * p-value area as filled pieces, or the mass at each integer (discrete) with the outcomes in each region. The regions
 * come from the law's ppf/isf (continuous) and cdf/sf (discrete): upper P(X ≥ x) ≤ α, lower P(X ≤ x) ≤ α, both α/2
 * each side, likelihood the least probable outcomes holding at most α. The p-value outcomes are those at least as
 * extreme as t: beyond t on its side, and for `both` the opposite tail of equal probability.
 */
function nullPicture(law: Distribution, t: number, tail: Tail, alpha: number, [lo, hi]: [number, number]) {
  const cdf = (x: number) => item(law.cdf(x))
  const sf = (x: number) => item(law.sf(x))
  if (isDiscrete(law)) {
    const ks: number[] = []
    for (let k = Math.ceil(lo); k <= Math.floor(hi) && ks.length < 2001; k++) ks.push(k)
    const pmf = toFlat(law.prob(ks))
    const tk = Math.round(t)
    const atLeast = (k: number) => sf(k - 1) // P(X ≥ k)
    const atMost = (k: number) => cdf(k) // P(X ≤ k)
    // The likelihood ordering: least probable first, kept while the total stays within α.
    const byMass = new Set<number>()
    if (tail === 'likelihood') {
      let mass = 0
      for (const i of ks.map((_, i) => i).sort((i, j) => (pmf[i] ?? 0) - (pmf[j] ?? 0))) {
        mass += pmf[i] ?? 0
        if (mass > alpha * (1 + 1e-9)) break
        byMass.add(i)
      }
    }
    const reject = (k: number, i: number) =>
      tail === 'upper'
        ? atLeast(k) <= alpha
        : tail === 'lower'
          ? atMost(k) <= alpha
          : tail === 'both'
            ? atLeast(k) <= alpha / 2 || atMost(k) <= alpha / 2
            : byMass.has(i)
    const pObs = item(law.prob(tk)) * (1 + 1e-7)
    const below = atMost(tk)
    const above = atLeast(tk)
    const extreme = (k: number, i: number) =>
      tail === 'upper'
        ? k >= tk
        : tail === 'lower'
          ? k <= tk
          : tail === 'both'
            ? below <= above
              ? k <= tk || atLeast(k) <= below
              : k >= tk || atMost(k) <= above
            : (pmf[i] ?? 0) <= pObs
    return {
      kind: 'mass' as const,
      ks,
      pmf,
      region: ks.map((k, i) => (reject(k, i) ? (pmf[i] ?? 0) : 0)),
      pValue: ks.map((k, i) => (extreme(k, i) ? (pmf[i] ?? 0) : 0)),
    }
  }
  const side: Tail = tail === 'likelihood' ? 'both' : tail
  const q = (p: number) => item(law.ppf(p))
  const s = (p: number) => item(law.isf(p))
  const clip = (r: [number, number][]) =>
    r.map(([a, b]) => [Math.max(a, lo), Math.min(b, hi)] as [number, number]).filter(([a, b]) => b > a)
  const region: [number, number][] =
    side === 'upper'
      ? [[s(alpha), hi]]
      : side === 'lower'
        ? [[lo, q(alpha)]]
        : [
            [lo, q(alpha / 2)],
            [s(alpha / 2), hi],
          ]
  let extreme: [number, number][] = []
  if (Number.isFinite(t)) {
    if (side === 'upper') extreme = [[t, hi]]
    else if (side === 'lower') extreme = [[lo, t]]
    else {
      const below = cdf(t)
      const above = sf(t)
      extreme =
        below <= above
          ? [
              [lo, t],
              [s(below), hi],
            ]
          : [
              [lo, q(above)],
              [t, hi],
            ]
    }
  }
  // A shaded piece of the density over [a, b], on its own grid so the edges are exact.
  const piece = ([a, b]: [number, number]): Piece => {
    const x = Array.from({ length: 81 }, (_, i) => a + ((b - a) * i) / 80)
    return { x, y: toFlat(law.prob(x)).map((v) => (Number.isFinite(v) ? v : 0)) }
  }
  const xs = Array.from({ length: 401 }, (_, i) => lo + ((hi - lo) * i) / 400)
  return {
    kind: 'density' as const,
    xs,
    pdf: toFlat(law.prob(xs)).map((v) => (Number.isFinite(v) ? v : Number.NaN)),
    region: clip(region).map(piece),
    pValue: clip(extreme).map(piece),
  }
}

/**
 * A hypothesis test as one figure: the statistic's null law (density, or mass for a discrete law), the rejection region
 * at α shaded, the p-value's area (the outcomes at least as extreme as the one observed), the observed statistic, and
 * below it the confidence interval of the result's estimate against its null value. Readouts give the statistic,
 * degrees of freedom, p-value, the decision at α, the interval and the effect size.
 */
export function HypothesisTestPanel({
  result: r,
  law,
  tail: tailGiven,
  symbol = 'statistic',
  estimand = 'estimate',
  nullValue,
  n,
  alpha: alphaGiven = 0.05,
  alphaControl = true,
  range,
  axisKey,
  top,
}: HypothesisTestPanelProps) {
  const tk = useTokens()
  const [alphaOwn, setAlpha] = useState(alphaGiven)
  const alpha = alphaControl ? alphaOwn : alphaGiven
  const t = r.statistic
  const tail = tailGiven ?? tailOf(r)
  const fitted = useMemo(() => range ?? rangeOf(law, t), [range, law, t])
  const [lo, hi] = useHeldRange(fitted, String(axisKey ?? ''))
  const picture = useMemo(() => nullPicture(law, t, tail, alpha, [lo, hi]), [law, t, tail, alpha, lo, hi])
  const lawName = `null law (${law.name})`

  const buildNull = useCallback(
    (fig: Figure) => {
      const observed = Number.isFinite(t)
        ? [referenceLines({ x: [{ value: t, label: `${symbol} = ${f3(t)}` }] }, { colour: tk.fg })]
        : []
      if (picture.kind === 'mass') {
        const bins = picture.ks.flatMap((k) => [k - 0.4, k + 0.4])
        return cartesian(
          [
            histogram(picture.ks, { bins, weights: picture.pmf, colour: tk.muted, name: lawName, opacity: 0.6 }),
            histogram(picture.ks, {
              bins,
              weights: picture.region,
              colour: tk.tab7,
              name: `rejection region (α = ${alpha})`,
              opacity: 0.55,
            }),
            histogram(picture.ks, {
              bins,
              weights: picture.pValue,
              colour: tk.tab0,
              name: 'p-value outcomes',
              opacity: 0.7,
            }),
            ...observed,
          ],
          { figure: fig, x: { label: `statistic ${symbol}`, limits: [lo, hi] }, y: { label: 'null probability' } },
        )
      }
      return cartesian(
        [
          ...picture.region.map((p) =>
            lines([{ name: `rejection region (α = ${alpha})`, x: p.x, y: p.y, colour: tk.tab7, area: 0.3, width: 0 }]),
          ),
          ...picture.pValue.map((p) =>
            lines([{ name: 'p-value area', x: p.x, y: p.y, colour: tk.tab0, area: 0.45, width: 0 }]),
          ),
          lines([{ name: lawName, x: picture.xs, y: picture.pdf, colour: tk.fg, width: 2 }]),
          ...observed,
        ],
        { figure: fig, x: { label: `statistic ${symbol}`, limits: [lo, hi] }, y: { label: 'null density' } },
      )
    },
    [picture, t, symbol, alpha, lawName, lo, hi, tk],
  )

  const est = r.estimate
  const interval = est?.interval
  const ciRange = useMemo<[number, number] | null>(() => {
    if (!interval) return null
    const ends = [interval[0], interval[1], est?.value ?? Number.NaN, nullValue ?? Number.NaN].filter(Number.isFinite)
    if (!ends.length) return null
    const a = Math.min(...ends)
    const b = Math.max(...ends)
    const pad = 0.25 * (b - a || Math.abs(a) || 1)
    return [a - pad, b + pad]
  }, [interval, est, nullValue])
  const level = est?.level ?? 0.95
  const buildCi = useCallback(
    (fig: Figure) => {
      if (!interval || !ciRange) return cartesian([], { figure: fig })
      return cartesian(
        [
          lines([
            {
              name: `${Math.round(level * 100)}% CI`,
              x: [Math.max(interval[0], ciRange[0]), Math.min(interval[1], ciRange[1])],
              y: [0, 0],
              colour: tk.tab0,
              width: 3,
            },
          ]),
          ...(est && Number.isFinite(est.value)
            ? [points([{ name: 'estimate', x: [est.value], y: [0], colour: tk.fg, size: 10 }])]
            : []),
          ...(nullValue === undefined
            ? []
            : [
                referenceLines(
                  { x: [{ value: nullValue, label: 'null' }] },
                  { colour: tk.muted, dash: 'dashed' as const },
                ),
              ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: estimand, limits: ciRange },
          y: { show: false, limits: [-1, 1] },
        },
      )
    },
    [interval, ciRange, est, nullValue, level, estimand, tk],
  )

  const reject = r.pValue <= alpha
  const df = r.df === undefined ? null : typeof r.df === 'number' ? f3(r.df) : r.df.map(f3).join(', ')
  return (
    <div className="flex min-w-0 flex-col gap-3">
      {alphaControl && <NumberField label="α" value={alpha} onChange={setAlpha} min={0.001} max={0.2} step={0.001} />}
      {top}
      <ResponsiveChart aspect={720 / 280} build={buildNull} />
      {interval && ciRange && <ResponsiveChart aspect={720 / 90} build={buildCi} />}
      <Readouts
        items={[
          { label: 'test', value: r.method ?? r.test },
          { label: `statistic ${symbol}`, value: f3(t) },
          ...(df ? [{ label: 'df', value: df }] : []),
          { label: 'p-value', value: fp(r.pValue) },
          {
            label: `at α = ${alpha}`,
            value: r.status === 'undefined' ? 'no test' : reject ? 'reject H₀' : 'do not reject H₀',
          },
          ...(interval
            ? [
                {
                  label: `${Math.round(level * 100)}% CI (${estimand})`,
                  value: `[${f3(interval[0])}, ${f3(interval[1])}]`,
                },
              ]
            : []),
          ...(r.effectSize ? [{ label: r.effectSize.name, value: f3(r.effectSize.value) }] : []),
          ...(n === undefined ? [] : [{ label: 'n', value: n }]),
        ]}
      />
    </div>
  )
}

registerView<HypothesisTest>({
  key: 'test/null',
  kind: 'hypothesis-test',
  description:
    'The null law of the statistic with the rejection region at α, the p-value area and the observed statistic; the confidence interval against the null value; the effect size.',
  title: (h) => h.result.method ?? h.result.test,
  render: (h) => (
    <HypothesisTestPanel
      result={h.result}
      law={h.law}
      {...(h.tail === undefined ? {} : { tail: h.tail })}
      {...(h.symbol === undefined ? {} : { symbol: h.symbol })}
      {...(h.estimand === undefined ? {} : { estimand: h.estimand })}
      {...(h.nullValue === undefined ? {} : { nullValue: h.nullValue })}
      {...(h.n === undefined ? {} : { n: h.n })}
    />
  ),
})
