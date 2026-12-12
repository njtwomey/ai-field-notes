/**
 * Hypothesis tests from omai-engine/stats: each test reduces the data to a statistic and a p-value; the figure draws the
 * statistic against its null law, built here from omai-engine/dists (Student t, normal, F, χ², binomial,
 * hypergeometric, Kolmogorov), since a TestResult carries no null law.
 */
import * as D from 'omai-engine/dists'
import { keyFromPath, multinomial, normal, studentT, type Key } from 'omai-engine/random'
import type { TestResult } from 'omai-engine/base'
import { tests } from 'omai-engine/stats'
import { item, toFlat } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  type ReadoutItem,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useCallback, useMemo, useState, type ReactNode } from 'react'

const {
  binomTest,
  chi2Contingency,
  chisquare,
  fisherExact,
  fOneway,
  gTest,
  kstest,
  ks2samp,
  mannWhitneyU,
  shapiro,
  ttest1samp,
  ttestInd,
  wilcoxon,
  ztest,
} = tests

type Alternative = 'two-sided' | 'less' | 'greater'

// ── Data generators ─────────────────────────────────────────────────────────────────────────────────────────────────

type Shape = 'normal' | 'skewed' | 'heavy'

/** n draws with mean `mean` and standard deviation `sd`, from a normal, a skewed (log-normal) or a heavy-tailed (t₃) law. */
function draws(k: Key, n: number, mean: number, sd: number, shape: Shape): number[] {
  if (shape === 'normal') return toFlat(normal(k, [n])).map((z) => mean + sd * z)
  if (shape === 'skewed') {
    // Log-normal with σ = 0.8, standardised to mean 0 and variance 1.
    const m = Math.exp(0.32)
    const v = (Math.exp(0.64) - 1) * Math.exp(0.64)
    return toFlat(normal(k, [n])).map((z) => mean + (sd * (Math.exp(0.8 * z) - m)) / Math.sqrt(v))
  }
  // Student t with 3 degrees of freedom has variance 3.
  return toFlat(studentT(k, [n], 3)).map((x) => mean + (sd * x) / Math.sqrt(3))
}

const round = (v: number) => Math.round(v * 1000) / 1000
const fmt = (v: number) =>
  Number.isFinite(v)
    ? formatNumber(Number(v.toPrecision(4)))
    : v === Infinity
      ? '∞'
      : v === -Infinity
        ? '−∞'
        : String(v)

// ── The tests and their data parameters ─────────────────────────────────────────────────────────────────────────────

type TestKey =
  | 'oneSampleT'
  | 'z'
  | 'wilcoxon'
  | 'ks1'
  | 'shapiro'
  | 'welch'
  | 'pooled'
  | 'mannWhitney'
  | 'ks2'
  | 'anova'
  | 'binomial'
  | 'chi2gof'
  | 'fisher'
  | 'chi2'
  | 'g'

const TESTS: { value: TestKey; label: string }[] = [
  { value: 'oneSampleT', label: 'one-sample t-test' },
  { value: 'z', label: 'z-test (σ known)' },
  { value: 'wilcoxon', label: 'Wilcoxon signed-rank' },
  { value: 'ks1', label: 'Kolmogorov–Smirnov against N(μ₀, σ²)' },
  { value: 'shapiro', label: 'Shapiro–Wilk (normality)' },
  { value: 'welch', label: "Welch's t-test" },
  { value: 'pooled', label: 'pooled two-sample t-test' },
  { value: 'mannWhitney', label: 'Mann–Whitney U' },
  { value: 'ks2', label: 'two-sample Kolmogorov–Smirnov' },
  { value: 'anova', label: 'one-way ANOVA' },
  { value: 'binomial', label: 'exact binomial test' },
  { value: 'chi2gof', label: 'χ² goodness of fit (uniform)' },
  { value: 'fisher', label: "Fisher's exact test (2 × 2)" },
  { value: 'chi2', label: 'χ² test of independence (2 × 2)' },
  { value: 'g', label: 'G-test of independence (2 × 2)' },
]

const ONE: TestKey[] = ['oneSampleT', 'z', 'wilcoxon', 'ks1', 'shapiro']
const TWO: TestKey[] = ['welch', 'pooled', 'mannWhitney', 'ks2']

const DEFAULTS = {
  test: 'oneSampleT' as TestKey,
  alternative: 'two-sided' as Alternative,
  alpha: 0.05,
  seed: 1,
  shape: 'normal' as Shape,
  n: 15,
  mean: 0.5,
  sd: 1,
  mu0: 0,
  n1: 15,
  n2: 15,
  shift: 0.6,
  ratio: 1,
  groups: 3,
  perGroup: 10,
  spread: 0.5,
  trials: 40,
  successes: 14,
  p0: 0.5,
  k: 4,
  gofN: 120,
  tilt: 0.3,
  a: 12,
  b: 5,
  c: 7,
  d: 9,
}
type P = typeof DEFAULTS

/** The samples a test reads, generated from its parameters (one, two or k groups); counts tests have none. */
function generate(p: P): number[][] {
  const at = (...path: (string | number)[]) => keyFromPath(p.seed, 'hypothesis', ...path)
  if (ONE.includes(p.test)) return [draws(at('one'), p.n, p.mean, p.sd, p.shape).map(round)]
  if (TWO.includes(p.test))
    return [
      draws(at('control'), p.n1, 0, 1, p.shape).map(round),
      draws(at('treatment'), p.n2, p.shift, p.ratio, p.shape).map(round),
    ]
  if (p.test === 'anova') {
    const k = p.groups
    return Array.from({ length: k }, (_, g) =>
      draws(at('group', g), p.perGroup, p.spread * (g - (k - 1) / 2), 1, p.shape).map(round),
    )
  }
  return []
}

/** Category counts of n draws from k categories whose probabilities tilt linearly away from uniform. */
function gofCounts(p: P): number[] {
  const k = p.k
  const weights = Array.from({ length: k }, (_, i) => 1 + p.tilt * ((2 * i) / Math.max(1, k - 1) - 1))
  const total = weights.reduce((s, w) => s + w, 0)
  return toFlat(
    multinomial(
      keyFromPath(p.seed, 'gof'),
      p.gofN,
      weights.map((w) => w / total),
      1,
    ),
  )
}

const tableOf = (p: P) => [
  [p.a, p.b],
  [p.c, p.d],
]

function runTest(p: P, data: number[][], alternative: Alternative): TestResult {
  const o = { alternative, level: 1 - p.alpha }
  const x = data[0] ?? []
  const y = data[1] ?? []
  switch (p.test) {
    case 'oneSampleT':
      return ttest1samp(x, p.mu0, o)
    case 'z':
      return ztest(x, undefined, { ...o, value: p.mu0, sigma: p.sd })
    case 'wilcoxon':
      return wilcoxon(
        x.map((v) => v - p.mu0),
        undefined,
        { alternative },
      )
    case 'ks1':
      return kstest(x, D.normal(p.mu0, p.sd), { alternative })
    case 'shapiro':
      return shapiro(x)
    case 'welch':
      return ttestInd(y, x, { ...o, equalVar: false })
    case 'pooled':
      return ttestInd(y, x, { ...o, equalVar: true })
    case 'mannWhitney':
      return mannWhitneyU(y, x, { alternative })
    case 'ks2':
      return ks2samp(y, x, { alternative })
    case 'anova':
      return fOneway(data)
    case 'binomial':
      return binomTest(Math.min(p.successes, p.trials), p.trials, p.p0, o)
    case 'chi2gof':
      return chisquare(gofCounts(p))
    case 'fisher':
      return fisherExact(tableOf(p), o)
    case 'chi2':
      return chi2Contingency(tableOf(p))
    case 'g':
      return gTest(tableOf(p))
  }
}

/** Whether a test reads the alternative (the χ² family, Shapiro–Wilk and ANOVA test any departure). */
const TAKES_ALTERNATIVE = new Set<TestKey>([...ONE.filter((k) => k !== 'shapiro'), ...TWO, 'binomial', 'fisher'])

// ── Null laws ───────────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * The statistic's law under the null hypothesis, from omai-engine/dists: continuous with its tails (`upper` for the
 * χ², F and Kolmogorov statistics, else by the alternative), or discrete on a range of integers with the observed
 * value. Rank statistics use their normal approximation. Shapiro–Wilk's W has no closed-form null law.
 */
type NullLaw =
  | { kind: 'continuous'; law: D.Distribution; tails: 'upper' | 'alternative'; label: string; observed: number }
  | { kind: 'discrete'; law: D.Distribution; lo: number; hi: number; label: string; observed: number }
  | null

const dfOf = (r: TestResult, i = 0) =>
  Array.isArray(r.df) ? (r.df[i] ?? Number.NaN) : ((r.df as number | undefined) ?? Number.NaN)

function nullLaw(p: P, r: TestResult, data: number[][]): NullLaw {
  const s = r.statistic
  const x = data[0] ?? []
  const y = data[1] ?? []
  switch (p.test) {
    case 'oneSampleT':
    case 'welch':
    case 'pooled':
      return {
        kind: 'continuous',
        law: D.studentT(dfOf(r)),
        tails: 'alternative',
        label: `t (Student t, ${fmt(dfOf(r))} df)`,
        observed: s,
      }
    case 'z':
      return {
        kind: 'continuous',
        law: D.normal(0, 1),
        tails: 'alternative',
        label: 'z (standard normal)',
        observed: s,
      }
    case 'wilcoxon': {
      const n = x.filter((v) => v !== p.mu0).length
      const law = D.normal((n * (n + 1)) / 4, Math.sqrt((n * (n + 1) * (2 * n + 1)) / 24))
      return {
        kind: 'continuous',
        law,
        tails: 'alternative',
        label: 'signed-rank sum (normal approximation)',
        observed: s,
      }
    }
    case 'mannWhitney': {
      const [n1, n2] = [y.length, x.length]
      const law = D.normal((n1 * n2) / 2, Math.sqrt((n1 * n2 * (n1 + n2 + 1)) / 12))
      return { kind: 'continuous', law, tails: 'alternative', label: 'U (normal approximation)', observed: s }
    }
    case 'ks1':
      return {
        kind: 'continuous',
        law: D.kstwo(x.length),
        tails: 'upper',
        label: `D (Kolmogorov, n = ${x.length})`,
        observed: s,
      }
    case 'ks2': {
      // The two-sample statistic's law is close to the one-sample one at the effective size n₁n₂/(n₁ + n₂).
      const m = Math.max(1, Math.round((x.length * y.length) / (x.length + y.length)))
      return {
        kind: 'continuous',
        law: D.kstwo(m),
        tails: 'upper',
        label: `D (Kolmogorov, effective n = ${m})`,
        observed: s,
      }
    }
    case 'anova':
      return {
        kind: 'continuous',
        law: D.fDistribution(dfOf(r, 0), dfOf(r, 1)),
        tails: 'upper',
        label: `F(${dfOf(r, 0)}, ${dfOf(r, 1)})`,
        observed: s,
      }
    case 'chi2gof':
    case 'chi2':
    case 'g':
      return { kind: 'continuous', law: D.chi2(dfOf(r)), tails: 'upper', label: `χ²(${dfOf(r)})`, observed: s }
    case 'binomial': {
      const n = p.trials
      return {
        kind: 'discrete',
        law: D.binomial(n, p.p0),
        lo: 0,
        hi: n,
        label: `successes k (Binomial(${n}, ${p.p0}))`,
        observed: Math.min(p.successes, n),
      }
    }
    case 'fisher': {
      // Given the margins, the top-left count a is hypergeometric: N = a + b + c + d items, a + c of them in column 1,
      // a + b drawn into row 1.
      const total = p.a + p.b + p.c + p.d
      const col = p.a + p.c
      const row = p.a + p.b
      return {
        kind: 'discrete',
        law: D.hypergeometric(total, col, row),
        lo: Math.max(0, row - (total - col)),
        hi: Math.min(row, col),
        label: 'a, given the margins (hypergeometric)',
        observed: p.a,
      }
    }
    case 'shapiro':
      return null
  }
}

/** The null law with its rejection region (holding at most α) and the p-value region, ready to draw. */
function nullPicture(law: NonNullable<NullLaw>, alternative: Alternative, alpha: number) {
  const ppf = (q: number) => item(law.law.ppf(q))
  if (law.kind === 'discrete') {
    const ks = Array.from({ length: law.hi - law.lo + 1 }, (_, i) => law.lo + i)
    const pmf = toFlat(law.law.prob(ks))
    const pObs = pmf[law.observed - law.lo] ?? 0
    const extreme = (k: number, i: number) =>
      alternative === 'less'
        ? k <= law.observed
        : alternative === 'greater'
          ? k >= law.observed
          : (pmf[i] ?? 0) <= pObs * (1 + 1e-7)
    // The rejection region: the most extreme values (by the alternative's order) whose total stays within α.
    const order =
      alternative === 'less'
        ? ks.map((_, i) => i)
        : alternative === 'greater'
          ? ks.map((_, i) => ks.length - 1 - i)
          : ks.map((_, i) => i).sort((i, j) => (pmf[i] ?? 0) - (pmf[j] ?? 0))
    const reject = new Set<number>()
    let mass = 0
    for (const i of order) {
      mass += pmf[i] ?? 0
      if (mass > alpha * (1 + 1e-9)) break
      reject.add(i)
    }
    return {
      kind: 'discrete' as const,
      ks,
      pmf,
      reject: ks.map((_, i) => (reject.has(i) ? (pmf[i] ?? 0) : 0)),
      pArea: ks.map((k, i) => (extreme(k, i) ? (pmf[i] ?? 0) : 0)),
      observed: law.observed,
    }
  }
  // Continuous: the density on a window that holds the bulk of the law and the statistic.
  const lo = Math.min(ppf(0.0005), law.observed)
  const hi = Math.max(ppf(0.9995), law.observed)
  const pad = 0.05 * (hi - lo)
  const xs = Array.from({ length: 400 }, (_, i) => lo - pad + ((hi - lo + 2 * pad) * i) / 399)
  const pdf = toFlat(law.law.prob(xs)).map((v) => (Number.isFinite(v) ? v : Number.NaN))
  const centre = ppf(0.5)
  const side = law.tails === 'upper' ? 'greater' : alternative
  const cut =
    side === 'less' ? [ppf(alpha)] : side === 'greater' ? [ppf(1 - alpha)] : [ppf(alpha / 2), ppf(1 - alpha / 2)]
  const inReject = (v: number) =>
    side === 'less'
      ? v <= (cut[0] ?? 0)
      : side === 'greater'
        ? v >= (cut[0] ?? 0)
        : v <= (cut[0] ?? 0) || v >= (cut[1] ?? 0)
  const d = Math.abs(law.observed - centre)
  const inP = (v: number) =>
    side === 'less' ? v <= law.observed : side === 'greater' ? v >= law.observed : Math.abs(v - centre) >= d
  // Each region as separate pieces (left and right tails), each a curve filled down to zero.
  const pieces = (inside: (v: number) => boolean) => {
    const left = xs.filter((v) => inside(v) && v <= centre)
    const right = xs.filter((v) => inside(v) && v > centre)
    return [left, right]
      .filter((piece) => piece.length > 1)
      .map((piece) => ({ x: piece, y: toFlat(law.law.prob(piece)) }))
  }
  return { kind: 'continuous' as const, xs, pdf, reject: pieces(inReject), pArea: pieces(inP), observed: law.observed }
}

// ── The figure ──────────────────────────────────────────────────────────────────────────────────────────────────────

export function HypothesisTestSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams(DEFAULTS)
  const p: P = v
  const alternative = TAKES_ALTERNATIVE.has(p.test) ? p.alternative : 'two-sided'

  // The data: generated from the parameters, then edited by dragging points (edits last until a parameter changes).
  const dataKey = JSON.stringify({ ...p, alpha: 0, alternative: 0, mu0: ONE.includes(p.test) ? 0 : p.mu0 })
  const generated = useMemo(() => generate(p), [dataKey])
  const [edits, setEdits] = useState<{ key: string; data: number[][] } | null>(null)
  const data = edits?.key === dataKey ? edits.data : generated

  const result = useMemo(() => {
    try {
      const r = runTest(p, data, alternative)
      return { ok: r, law: nullLaw(p, r, data) }
    } catch (e) {
      return { error: (e as Error).message }
    }
  }, [p, data, alternative])

  const picture = useMemo(
    () => ('ok' in result && result.law ? nullPicture(result.law, alternative, p.alpha) : null),
    [result, alternative, p.alpha],
  )

  // The data panel: points per group on value axis (draggable along their row), μ₀ for one-sample tests.
  const samples = data.length > 0
  const all = data.flat()
  const fit = useMemo((): [number, number] => {
    const lo = Math.min(...all, ONE.includes(p.test) ? p.mu0 : Infinity)
    const hi = Math.max(...all, ONE.includes(p.test) ? p.mu0 : -Infinity)
    const pad = 0.1 * (hi - lo || 1)
    return [lo - pad, hi + pad]
  }, [all, p.test, p.mu0])
  const valueRange = useHeldRange(samples ? fit : [0, 1], dataKey)
  const groupName = (g: number) =>
    TWO.includes(p.test) ? (['control', 'treatment'][g] ?? '') : p.test === 'anova' ? `g${g + 1}` : ''
  const counts = useMemo(() => (p.test === 'chi2gof' ? gofCounts(p) : null), [p, dataKey])
  const buildData = useCallback(
    (fig: Figure) => {
      if (samples)
        return cartesian(
          data.map((s, g) =>
            points([
              { name: groupName(g) || 'data', x: s, y: s.map(() => g), colour: slot(t, g), size: 8, opacity: 0.8 },
            ]),
          ),
          {
            figure: fig,
            legend: false,
            x: { label: 'value', limits: valueRange },
            y: {
              label: 'group',
              limits: [-0.6, data.length - 0.4],
              format: (g) => groupName(Math.round(g)),
              show: data.length > 1,
            },
          },
        )
      if (counts) {
        const idx = counts.map((_, i) => i)
        return cartesian(
          [
            histogram(idx, {
              bins: idx.flatMap((i) => [i - 0.4, i + 0.4]),
              weights: counts,
              colour: slot(t, 0),
              name: 'observed',
            }),
            points([
              { name: 'expected (uniform)', x: idx, y: idx.map(() => p.gofN / counts.length), colour: t.fg, size: 8 },
            ]),
          ],
          { figure: fig, x: { label: 'category', limits: [-0.5, counts.length - 0.5] }, y: { label: 'count' } },
        )
      }
      const tbl = tableOf(p)
      // A 2 × 2 table as bars: row 1 and row 2 counts in each column.
      return cartesian(
        [
          histogram([0, 1], {
            bins: [-0.4, -0.02, 0.62, 1],
            weights: [tbl[0]?.[0] ?? 0, tbl[0]?.[1] ?? 0],
            colour: slot(t, 0),
            name: 'row 1',
          }),
          histogram([0, 1], {
            bins: [0.02, 0.4, 0.98, 1.4],
            weights: [tbl[1]?.[0] ?? 0, tbl[1]?.[1] ?? 0],
            colour: slot(t, 1),
            name: 'row 2',
          }),
        ],
        {
          figure: fig,
          x: {
            label: 'column',
            limits: [-0.6, 1.6],
            format: (c) => (c === 0 ? 'column 1' : c === 1 ? 'column 2' : ''),
          },
          y: { label: 'count' },
        },
      )
    },
    [samples, data, counts, valueRange, p, t],
  )
  const flatPoints = data.flatMap((s, g) => (s.length <= 60 ? s.map((x): [number, number] => [x, g]) : []))
  const moveAll = (next: [number, number][]) => {
    let k = 0
    setEdits({
      key: dataKey,
      data: data.map((s) =>
        s.length <= 60
          ? s.map(() => {
              const q = next[k++]
              return q ? round(q[0]) : 0
            })
          : s,
      ),
    })
  }

  const buildNull = useCallback(
    (fig: Figure) => {
      if (!picture || !('ok' in result) || !result.law) return cartesian([], { figure: fig })
      const law = result.law
      if (picture.kind === 'discrete') {
        const bins = picture.ks.flatMap((k) => [k - 0.4, k + 0.4])
        return cartesian(
          [
            histogram(picture.ks, { bins, weights: picture.pmf, colour: t.muted, name: 'null law', opacity: 0.6 }),
            histogram(picture.ks, {
              bins,
              weights: picture.reject,
              colour: slot(t, 3),
              name: 'rejection region (≤ α)',
              opacity: 0.6,
            }),
            histogram(picture.ks, { bins, weights: picture.pArea, colour: slot(t, 0), name: 'p-value', opacity: 0.6 }),
            points([{ name: 'observed', x: [picture.observed], y: [0], colour: t.fg, size: 11, symbol: 'triangle' }]),
          ],
          { figure: fig, x: { label: law.label }, y: { label: 'probability' } },
        )
      }
      return cartesian(
        [
          ...picture.reject.map((piece) =>
            lines([{ name: 'rejection region (α)', x: piece.x, y: piece.y, colour: slot(t, 3), area: 0.35, width: 0 }]),
          ),
          ...picture.pArea.map((piece) =>
            lines([{ name: 'p-value', x: piece.x, y: piece.y, colour: slot(t, 0), area: 0.45, width: 0 }]),
          ),
          lines([{ name: 'null law', x: picture.xs, y: picture.pdf, colour: t.fg, width: 2 }]),
          points([
            { name: 'observed statistic', x: [picture.observed], y: [0], colour: t.fg, size: 11, symbol: 'triangle' },
          ]),
        ],
        { figure: fig, x: { label: law.label }, y: { label: 'density' } },
      )
    },
    [picture, result, t],
  )

  const r = 'ok' in result ? result.ok : null
  const interval = r?.estimate?.interval
  const readouts: ReadoutItem[] = r
    ? [
        { label: 'test', value: r.test },
        { label: 'statistic', value: fmt(r.statistic) },
        ...(r.df !== undefined
          ? [{ label: 'df', value: Array.isArray(r.df) ? r.df.map(fmt).join(', ') : fmt(r.df as number) }]
          : []),
        { label: 'p-value', value: r.pValue < 1e-4 ? r.pValue.toExponential(2) : fmt(r.pValue) },
        { label: `decision at α = ${p.alpha}`, value: r.pValue < p.alpha ? 'reject H₀' : 'do not reject H₀' },
        ...(interval
          ? [{ label: `${fmt(100 * (1 - p.alpha))}% interval`, value: `[${fmt(interval[0])}, ${fmt(interval[1])}]` }]
          : []),
        ...(r.effectSize ? [{ label: r.effectSize.name, value: fmt(r.effectSize.value) }] : []),
        {
          label: 'n',
          value: String(
            samples ? all.length : counts ? p.gofN : p.test === 'binomial' ? p.trials : p.a + p.b + p.c + p.d,
          ),
        },
      ]
    : []

  const field = (label: string, k: keyof P, min: number, max: number, step?: number, integer?: boolean) => (
    <NumberField
      key={k}
      label={label}
      value={p[k] as number}
      onChange={(value) => set({ [k]: value } as Partial<P>)}
      min={min}
      max={max}
      {...(step === undefined ? {} : { step })}
      {...(integer ? { integer: true } : {})}
    />
  )
  const shapeField = (
    <Select
      key="shape"
      label="population shape"
      value={p.shape}
      options={[
        { value: 'normal', label: 'normal' },
        { value: 'skewed', label: 'skewed (log-normal)' },
        { value: 'heavy', label: 'heavy-tailed (t₃)' },
      ]}
      onChange={(shape) => set({ shape })}
    />
  )
  const seedField = field('seed', 'seed', 1, 50, 1, true)
  const fields: ReactNode = ONE.includes(p.test)
    ? [
        field('n', 'n', 3, 60, 1, true),
        field('true mean μ', 'mean', -2, 2, 0.05),
        field('sd σ', 'sd', 0.2, 3, 0.05),
        field('null mean μ₀', 'mu0', -2, 2, 0.05),
        shapeField,
        seedField,
      ]
    : TWO.includes(p.test)
      ? [
          field('control n₁', 'n1', 3, 60, 1, true),
          field('treatment n₂', 'n2', 3, 60, 1, true),
          field('true shift δ', 'shift', -2, 2, 0.05),
          field('sd ratio σ₂/σ₁', 'ratio', 0.25, 4, 0.05),
          shapeField,
          seedField,
        ]
      : p.test === 'anova'
        ? [
            field('groups k', 'groups', 2, 5, 1, true),
            field('n per group', 'perGroup', 2, 40, 1, true),
            field('spread of true means', 'spread', 0, 2, 0.05),
            shapeField,
            seedField,
          ]
        : p.test === 'binomial'
          ? [
              field('trials n', 'trials', 1, 200, 1, true),
              field('successes k', 'successes', 0, 200, 1, true),
              field('null p₀', 'p0', 0.01, 0.99, 0.01),
            ]
          : p.test === 'chi2gof'
            ? [
                field('categories k', 'k', 2, 8, 1, true),
                field('n', 'gofN', 10, 500, 10, true),
                field('true tilt from uniform', 'tilt', 0, 1, 0.05),
                seedField,
              ]
            : [
                field('a (row 1, col 1)', 'a', 0, 40, 1, true),
                field('b (row 1, col 2)', 'b', 0, 40, 1, true),
                field('c (row 2, col 1)', 'c', 0, 40, 1, true),
                field('d (row 2, col 2)', 'd', 0, 40, 1, true),
              ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A test's statistic, its null law and the p-value"
      purpose="A test reduces the data to one statistic and compares it with the statistic's law when the null hypothesis holds: the p-value is the null probability of a value at least as extreme, and the test rejects at level α when that falls in the shaded region."
      controls={
        <>
          <Select label="test" value={p.test} options={TESTS} onChange={(test) => set({ test })} />
          {fields}
          {TAKES_ALTERNATIVE.has(p.test) && (
            <Select
              label="alternative"
              value={p.alternative}
              options={[
                { value: 'two-sided', label: 'two-sided' },
                { value: 'less', label: 'less' },
                { value: 'greater', label: 'greater' },
              ]}
              onChange={(alt) => set({ alternative: alt })}
            />
          )}
          {field('level α', 'alpha', 0.001, 0.2, 0.001)}
        </>
      }
      readouts={readouts}
      caption={
        <>
          Pick a test and move its data parameters, or drag a data point (and, for one-sample tests, the null mean μ₀).
          The red region holds α of the null law; the blue area is the p-value. Exact tests (binomial, Fisher) have
          discrete null laws, so their regions hold at most α. The rank tests are drawn against their normal
          approximation and the two-sample Kolmogorov–Smirnov statistic against the one-sample law at the effective
          size, while their p-values are the engine's (exact where it can). Shapiro–Wilk's W has no closed-form null
          law, so only its statistic and p-value are shown. The interval is at level 1 − α, so it excludes the null
          value exactly when a two-sided test rejects. Try a skewed population with small n: the t-test's nominal α no
          longer holds, while the rank tests keep it.
          {'error' in result && ` (${result.error})`}
        </>
      }
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={1.8}
          build={buildData}
          overlay={
            samples ? (
              <>
                <DraggablePoints
                  points={flatPoints}
                  onChange={(next) => moveAll(next.map(([x, y]): [number, number] => [x, y]))}
                  constrainEach={(i) => alongAxis('y', flatPoints[i]?.[1] ?? 0)}
                  colour={(i) => slot(t, flatPoints[i]?.[1] ?? 0)}
                  radius={5}
                />
                {ONE.includes(p.test) && (
                  <DraggableLine
                    axis="x"
                    value={p.mu0}
                    onChange={(mu0) => set({ mu0: Math.round(mu0 * 20) / 20 })}
                    min={-2}
                    max={2}
                    step={0.05}
                    label="μ₀"
                  />
                )}
              </>
            ) : undefined
          }
        />
        {'ok' in result && result.law ? (
          <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={buildNull} />
        ) : (
          <div className="text-sm text-muted-foreground">
            {'error' in result
              ? result.error
              : "The null law of the Shapiro–Wilk W has no closed form; the p-value comes from Royston's approximation."}
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
