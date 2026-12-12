import { type ReactNode, useCallback, useMemo, useState } from 'react'
import { band, cartesian, density, histogram, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { beta } from 'omai-engine/dists'
import {
  conformalizedQuantileRegressor,
  intervalCoverage,
  splitConformalClassifier,
  splitConformalRegressor,
  type ClassificationScore,
  type Fitted,
} from 'omai-engine/learn'
import { ndtri } from 'omai-engine/numerics/special'
import { categorical, foldIn, keyFromPath, normal, uniform, type Key } from 'omai-engine/random'
import { histogram as binCounts } from 'omai-engine/stats'
import { asTensor, item, softmax, take, tensor, toArray, toFlat } from 'omai-engine/tensor'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

/**
 * A regression model's outputs on heteroscedastic data: y = sin(2πx) + σ(x) ε on x ~ U(0, 1), with
 * σ(x) = σ₀(1 + h x); the model predicts the true mean and the 1 − α Gaussian interval with standard deviation
 * c((1 − w) σ(x) + w σ₀(1 + h/2)), too narrow for c < 1 and blind to the heteroscedasticity as w tends to 1.
 */
function quantileModelOutputs(
  k: Key,
  options: { n: number; alpha: number; heteroscedastic?: number; scale?: number; homoscedastic?: number },
) {
  const { n, alpha, heteroscedastic = 3, scale = 0.6, homoscedastic = 0 } = options
  const noise = 0.2
  const z = item(ndtri(1 - alpha / 2))
  const average = noise * (1 + heteroscedastic / 2)
  const x = toFlat(uniform(foldIn(k, 0), [n]))
  const e = toFlat(normal(foldIn(k, 1), [n]))
  const f = x.map((v) => Math.sin(2 * Math.PI * v))
  const sd = x.map((v) => noise * (1 + heteroscedastic * v))
  const y = f.map((v, i) => v + sd[i] * e[i])
  const width = sd.map((s) => scale * z * ((1 - homoscedastic) * s + homoscedastic * average))
  return { x, y, prediction: f, lower: f.map((v, i) => v - width[i]), upper: f.map((v, i) => v + width[i]) }
}

/**
 * A classifier's reported logits with a known truth: true logits z ~ N(0, s² I), labels drawn from softmax(z), and
 * reported logits T z.
 */
function classifierOutputs(k: Key, n: number, K: number, temperature: number, separation: number) {
  const z = toArray(normal(foldIn(k, 0), [n, K], { scale: separation })) as number[][]
  const truth = toArray(softmax(z, 1)) as number[][]
  const y = truth.map((p, i) => item(categorical(foldIn(foldIn(k, 1), i), p, [])))
  return { x: z.map((row) => row.map((v) => temperature * v)), y }
}

/**
 * A fitted regressor whose input rows already hold the model's predictions: it returns column `column`. The conformal
 * procedures take a fitted model; here the model's outputs are given, so the "model" reads them back.
 */
const givenPrediction = (column: number): Fitted => ({
  estimator: 'given predictions',
  kind: 'regressor',
  params: {},
  predict: (x) => tensor(toFlat(take(x, [column], 1))),
})

/** A fitted classifier whose input rows are its own class probabilities. */
const givenProbabilities = (classes: number): Fitted => ({
  estimator: 'given probabilities',
  kind: 'classifier',
  params: {},
  classes: Array.from({ length: classes }, (_, k) => k),
  predictProba: (x) => tensor(toArray(asTensor(x))),
})

/** Which targets fall inside their intervals (an end counts as inside). */
const coveredBy = (lower: number[], upper: number[], y: number[]) => y.map((v, i) => v >= lower[i] && v <= upper[i])

/** A range that only grows while `key` stays the same, and starts again from the data when it changes. */
function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Titled groups of readouts, drawn under the chart. */
function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-col gap-3">
      {groups.map((g, i) => (
        <div key={i} className="flex flex-col gap-1">
          <p className="text-xs font-medium text-muted-foreground">{g.title}</p>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

// ── 1 · Conformal regression explorer ─────────────────────────────────────────────────────────────────────────────

const BANDS = [
  { value: 'model', label: 'model raw interval' },
  { value: 'split', label: 'split conformal (ŷ ± q̂)' },
  { value: 'cqr', label: 'conformalised quantile regression (CQR)' },
] as const
type BandType = (typeof BANDS)[number]['value']

export function ConformalRegressionExplorer() {
  const [bandType, setBand] = useState<BandType>('cqr')
  const [alpha, setAlpha] = useState(0.1)
  const [nCal, setNCal] = useState(200)
  const [heteroscedastic, setHeteroscedastic] = useState(3)

  const nTest = 600
  const scale = 0.6
  const homoscedastic = 0
  const seed = 0

  const r = useMemo(() => {
    const d = quantileModelOutputs(keyFromPath(0, 'conformal/regression', seed), {
      n: nCal + nTest,
      heteroscedastic,
      scale,
      homoscedastic,
      alpha,
    })
    const { x, y, prediction: f, lower: lo, upper: hi } = d
    const cal = {
      targets: y.slice(0, nCal),
      predictions: f.slice(0, nCal),
      lower: lo.slice(0, nCal),
      upper: hi.slice(0, nCal),
    }
    const order = Array.from({ length: nTest }, (_, i) => nCal + i).sort((i, j) => x[i] - x[j])
    const tx = order.map((i) => x[i])
    const ty = order.map((i) => y[i])
    const tf = order.map((i) => f[i])
    const tlo = order.map((i) => lo[i])
    const thi = order.map((i) => hi[i])
    // Split conformal on |y − ŷ|, and CQR with one correction for both bounds (Romano et al.'s symmetric form).
    const split = splitConformalRegressor(
      givenPrediction(0),
      { x: cal.predictions.map((v) => [v]), y: cal.targets },
      { alpha },
    )
    const cqr = conformalizedQuantileRegressor(
      { lower: givenPrediction(0), upper: givenPrediction(1) },
      { x: cal.lower.map((v, i) => [v, cal.upper[i]]), y: cal.targets },
      { alpha, symmetric: true },
    )
    const splitBand = split.predictInterval(tf.map((v) => [v]))
    const cqrBand = cqr.predictInterval(tlo.map((v, i) => [v, thi[i]]))
    const bands = {
      model: { lower: tlo, upper: thi },
      split: { lower: toFlat(splitBand.lower), upper: toFlat(splitBand.upper) },
      cqr: { lower: toFlat(cqrBand.lower), upper: toFlat(cqrBand.upper) },
    }
    const coverage = Object.fromEntries(
      (Object.keys(bands) as (keyof typeof bands)[]).map((k) => {
        const { lower, upper } = bands[k]
        const { coverage: share, width } = intervalCoverage(
          { prediction: tensor(tf), lower: tensor(lower), upper: tensor(upper) },
          ty,
        )
        return [k, { coverage: share, meanSize: width, covered: coveredBy(lower, upper, ty) }]
      }),
    ) as Record<keyof typeof bands, { coverage: number; meanSize: number; covered: boolean[] }>
    return { tx, ty, tf, bands, coverage, qSplit: split.quantile, qCqr: cqr.quantile }
  }, [heteroscedastic, scale, homoscedastic, nCal, seed, alpha])

  const shown = r.bands[bandType]
  const covered = r.coverage[bandType].covered
  const inX = r.tx.filter((_, i) => covered[i])
  const inY = r.ty.filter((_, i) => covered[i])
  const outX = r.tx.filter((_, i) => !covered[i])
  const outY = r.ty.filter((_, i) => !covered[i])

  const fit = padRange(extentOf([...r.ty, ...shown.lower, ...shown.upper]) ?? [-1, 1], 0.05)
  const yRange = useHeldRange(fit, `${heteroscedastic}/${seed}`)

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ name: 'interval', x: r.tx, lower: shown.lower, upper: shown.upper, colour: t.tab0, opacity: 0.2 }]),
          lines([{ name: 'prediction ŷ', x: r.tx, y: r.tf, colour: t.fg, width: 2 }]),
          points([
            { name: 'covered', x: inX, y: inY, colour: t.muted, opacity: 0.7, size: 4 },
            { name: 'not covered', x: outX, y: outY, colour: t.tab7, size: 5 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'y', limits: yRange } },
      ),
    [r, shown, inX, inY, outX, outY, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Conformal intervals reach the target coverage"
      purpose="Calibrated on held-out cases, split conformal widens ŷ ± q̂ until 1 − α of new cases are covered, with one width everywhere; conformalised quantile regression adjusts the model's own interval and keeps its shape."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Method & guarantee" columns={2}>
            <Select label="Interval method" value={bandType} onChange={setBand} options={BANDS} />
            <NumberField
              label="Miscoverage rate α"
              value={alpha}
              onChange={setAlpha}
              min={0.05}
              max={0.3}
              step={0.05}
              ladder={[0.05, 0.1, 0.2]}
              slider={false}
            />
          </ControlPanel>
          <ControlPanel title="Data & calibration" columns={2}>
            <NumberField
              label="Calibration size n"
              value={nCal}
              onChange={setNCal}
              min={20}
              max={1000}
              step={50}
              integer
              ladder={[50, 100, 200, 500]}
              slider={false}
            />
            <NumberField
              label="Noise heteroscedasticity"
              value={heteroscedastic}
              onChange={setHeteroscedastic}
              min={0}
              max={5}
              step={0.5}
              ladder={[0, 1.5, 3, 5]}
              slider={false}
            />
          </ControlPanel>
        </div>
      }
      caption="The noise grows to the right, and the model's uncalibrated interval is too narrow, so it under-covers. Split conformal on |y − ŷ| restores coverage with a constant width (too wide on the left, too narrow on the right, right on average). CQR shifts both quantiles by q̂ and preserves adaptivity, miss-distributing errors evenly along x. Red points fall outside the band."
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
        <ReadoutGroups
          groups={[
            {
              title: `coverage on ${nTest} test cases (target ${fmt(1 - alpha)})`,
              items: BANDS.map((b) => ({
                label: b.label,
                value: `${fmt(r.coverage[b.value].coverage)} · width ${fmt(r.coverage[b.value].meanSize)}`,
              })),
            },
            {
              title: 'quantiles',
              items: [
                { label: 'Split q̂', value: fmt(r.qSplit) },
                { label: 'CQR q̂', value: fmt(r.qCqr) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}

// ── 2 · Coverage law explorer ─────────────────────────────────────────────────────────────────────────────────────

export function CoverageLawExplorer() {
  const [n, setN] = useState(50)
  const [alpha, setAlpha] = useState(0.1)
  const repeats = 250
  const nTest = 1500

  const sim = useMemo(() => {
    const cov: number[] = []
    for (let r = 0; r < repeats; r++) {
      const d = quantileModelOutputs(keyFromPath(0, 'conformal/law', 'draw', r), {
        n: n + nTest,
        alpha,
        homoscedastic: 1,
      })
      const y = d.y
      const f = d.prediction
      const out = splitConformalRegressor(
        givenPrediction(0),
        { x: f.slice(0, n).map((v) => [v]), y: y.slice(0, n) },
        { alpha },
      )
      cov.push(intervalCoverage(out.predictInterval(f.slice(n).map((v) => [v])), y.slice(n)).coverage)
    }
    return cov
  }, [n, alpha, repeats, nTest])

  const l = Math.floor((n + 1) * alpha)
  const law = useMemo(() => (l >= 1 ? beta(n + 1 - l, l) : null), [n, l])
  const meanCoverage = sim.reduce((a, b) => a + b, 0) / sim.length

  const lo = Math.max(0, 1 - 4 * alpha - 0.15)
  const peak = useMemo(() => {
    const hist = Math.max(...toFlat(binCounts(sim, { bins: 30, density: true }).counts))
    const grid = Array.from({ length: 201 }, (_, i) => lo + ((1 - lo) * i) / 200)
    const pdf = law ? Math.max(...toFlat(law.prob(grid)).filter(Number.isFinite)) : 0
    return Math.max(hist, pdf)
  }, [sim, law, lo])
  const densRange = useHeldRange([0, peak * 1.05], `${n}/${alpha}`)

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(sim, {
            bins: 30,
            density: true,
            name: 'coverage per calibration draw',
            colour: t.tab0,
            opacity: 0.45,
          }),
          ...(law ? [density(law, { range: [lo, 1], n: 300, name: `Beta(${n + 1 - l}, ${l})`, colour: t.fg })] : []),
          referenceLines({ x: [{ value: 1 - alpha, label: '1 − α' }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: 'coverage on new cases', limits: [lo, 1] },
          y: { label: 'density', limits: densRange },
        },
      ),
    [sim, law, lo, n, l, alpha, densRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The coverage of one calibration is a Beta random variable"
      purpose="Conditional on the calibration set, the coverage of split conformal is random: with distinct scores it follows Beta(n + 1 − l, l), l = ⌊(n + 1)α⌋, whose mean is at least 1 − α and whose spread shrinks as n grows."
      controls={
        <ControlPanel title="Calibration parameters" columns={2}>
          <NumberField
            label="Calibration size n"
            value={n}
            onChange={setN}
            min={10}
            max={500}
            step={25}
            integer
            ladder={[20, 50, 100, 200]}
            slider={false}
          />
          <NumberField
            label="Miscoverage α"
            value={alpha}
            onChange={setAlpha}
            min={0.05}
            max={0.25}
            step={0.05}
            ladder={[0.05, 0.1, 0.2]}
            slider={false}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'Mean empirical coverage', value: fmt(meanCoverage) },
        { label: 'Target 1 − α', value: fmt(1 - alpha) },
        { label: 'Beta theoretical mean', value: law ? fmt((n + 1 - l) / (n + 1)) : 'every answer included' },
        { label: 'Draws below 1 − α', value: fmt(sim.filter((c) => c < 1 - alpha).length / sim.length) },
      ]}
      caption="Each draw calibrates split conformal on n fresh cases and measures empirical coverage on fresh test cases. The histogram follows the theoretical Beta law (solid line). With small n, a single calibration draw can under-cover or over-cover noticeably; the coverage guarantee holds on average across calibration sets."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

// ── 3 · Classification sets explorer ─────────────────────────────────────────────────────────────────────────────

const SCORES: { value: ClassificationScore; label: string }[] = [
  { value: 'lac', label: 'LAC (1 − p_y)' },
  { value: 'aps', label: 'APS (adaptive)' },
  { value: 'raps', label: 'RAPS (regularized)' },
]

export function ConformalSetsExplorer() {
  const [K, setK] = useState(6)
  const [alpha, setAlpha] = useState(0.1)
  const [lambda, setLambda] = useState(0.05)

  const temperature = 2.5
  const separation = 1.5
  const seed = 0
  const n = 3000

  const r = useMemo(() => {
    const d = classifierOutputs(keyFromPath(0, 'conformal/sets', seed), n, K, temperature, separation)
    const half = n / 2
    const y = d.y
    const rows = toArray(softmax(d.x, 1)) as number[][]
    const cal = { x: rows.slice(0, half), y: y.slice(0, half) }
    const test = rows.slice(half)
    const ty = y.slice(half)
    return SCORES.map(({ value }) => {
      // APS and RAPS randomise the calibration scores and the label that crosses the threshold; LAC is exact.
      const randomised = value !== 'lac'
      const out = splitConformalClassifier(givenProbabilities(K), cal, {
        alpha,
        score: value,
        lambda,
        kReg: 1,
        randomized: randomised,
        include: randomised ? 'randomized' : 'last',
        key: keyFromPath(0, 'conformal/sets/u', seed, value),
      })
      const sets = toArray(out.predictSet(test)) as number[][]
      const sizes = sets.map((s) => s.reduce((a, b) => a + b, 0))
      const coverage = sets.filter((s, i) => s[ty[i]] > 0).length / sets.length
      const meanSize = sizes.reduce((a, b) => a + b, 0) / sizes.length
      const hist = Array.from({ length: K + 1 }, (_, k) => sizes.filter((s) => s === k).length / sizes.length)
      return { score: value, coverage, meanSize, hist, quantile: Number(out.quantile) }
    })
  }, [K, temperature, separation, seed, alpha, lambda, n])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2]
      // Grouped bars: each score's bars sit beside the set size, 0.25 wide, offset by 0.27.
      return cartesian(
        r.map((s, k) => {
          const centres = s.hist.map((_, i) => i + (k - 1) * 0.27)
          return histogram(centres, {
            bins: centres.flatMap((c) => [c - 0.125, c + 0.125]),
            weights: s.hist,
            name: SCORES[k].label,
            colour: slots[k],
            opacity: 0.85,
          })
        }),
        {
          figure: fig,
          x: {
            label: 'set size',
            limits: [-0.6, K + 0.6],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: 'share of test cases', limits: [0, 1] },
        },
      )
    },
    [r, K, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Conformal classification sets: LAC, APS and RAPS"
      purpose="All three nonconformity scores produce prediction sets containing the true class for at least 1 − α of new cases; they differ in how set size adapts to input ambiguity."
      controls={
        <ControlPanel title="Conformal configuration" columns={3}>
          <NumberField
            label="Classes K"
            value={K}
            onChange={setK}
            min={3}
            max={10}
            step={1}
            integer
            ladder={[3, 6, 10]}
            slider={false}
          />
          <NumberField
            label="Miscoverage α"
            value={alpha}
            onChange={setAlpha}
            min={0.05}
            max={0.25}
            step={0.05}
            ladder={[0.05, 0.1, 0.2]}
            slider={false}
          />
          <NumberField
            label="RAPS penalty λ"
            value={lambda}
            onChange={setLambda}
            min={0}
            max={0.2}
            step={0.01}
            ladder={[0, 0.02, 0.05, 0.1]}
            slider={false}
          />
        </ControlPanel>
      }
      caption="Sets are calibrated on 1500 cases and judged on 1500 test cases. LAC keeps every class with estimated probability at least 1 − q̂. APS sorts classes by probability and accumulates until reaching q̂, adapting size to hard cases. RAPS adds penalty λ per extra class, preventing long tails of unlikely labels."
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
        <ReadoutGroups
          groups={r.map((s, k) => ({
            title: SCORES[k].label,
            items: [
              { label: 'Coverage', value: fmt(s.coverage) },
              { label: 'Mean size', value: fmt(s.meanSize) },
              { label: 'Cutoff q̂', value: fmt(s.quantile) },
            ],
          }))}
        />
      </div>
    </FigureFrame>
  )
}
