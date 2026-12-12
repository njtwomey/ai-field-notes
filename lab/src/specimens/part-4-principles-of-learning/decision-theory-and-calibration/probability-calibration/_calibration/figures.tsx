/**
 * Calibration and conformal prediction on model outputs with a known truth (the generators below, composed from
 * omai-engine draws): reliability diagrams before and after each calibration map (omai-engine/learn's
 * `temperatureScaling`, `histogramBinning`, `isotonicCalibration`, `betaCalibration`, `plattScaling`, and Dirichlet
 * calibration as a multinomial regression on log-probabilities), and the coverage and size of split-conformal, CQR and
 * classification sets (`splitConformalRegressor`, `conformalizedQuantileRegressor`, `splitConformalClassifier`), with
 * the Beta law of coverage over calibration draws. Each data set is split into a calibration half (where maps and
 * quantiles are fitted) and a test half (where they are judged).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { beta } from 'omai-engine/dists'
import {
  betaCalibration,
  type ClassificationScore,
  conformalizedQuantileRegressor,
  type Fitted,
  histogramBinning,
  intervalCoverage,
  isotonicCalibration,
  plattScaling,
  splitConformalClassifier,
  splitConformalRegressor,
  temperatureScaling,
} from 'omai-engine/learn'
import { multinomial } from 'omai-engine/linear'
import { calibrationCurve, expectedCalibrationError, maximumCalibrationError } from 'omai-engine/metrics'
import { ndtri } from 'omai-engine/numerics/special'
import { categorical, foldIn, type Key, keyFromPath, normal, uniform } from 'omai-engine/random'
import { histogram as binCounts } from 'omai-engine/stats'
import {
  argmax,
  asTensor,
  item,
  max,
  softmax,
  take,
  tensor,
  type TensorLike,
  toArray,
  toFlat,
} from 'omai-engine/tensor'
import {
  band,
  cartesian,
  density,
  histogram,
  lines,
  points,
  polygons,
  type Polygon,
  referenceLines,
} from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')
const flat = (t: TensorLike) => Array.from(toFlat(asTensor(t)))

/** The value, once it has stopped changing for `ms`: a study runs when a control settles, not on every drag frame. */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Readouts in titled groups, drawn under the chart. */
function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-2">
      {groups.map((g) => (
        <div key={g.title} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

// ── Model outputs with a known truth ─────────────────────────────────────────────────────────────────────────────────

/**
 * A classifier's reported logits with a known truth: true logits z ~ N(0, s² I), labels drawn from softmax(z), and
 * reported logits T z + β (k − (K − 1)/2), so T > 1 is overconfident and β biases the classes.
 */
function classifierOutputs(k: Key, n: number, K: number, temperature: number, bias: number, separation = 1.5) {
  const z = toArray(normal(foldIn(k, 0), [n, K], { scale: separation })) as number[][]
  const truth = toArray(softmax(z, 1)) as number[][]
  const y = truth.map((p, i) => item(categorical(foldIn(foldIn(k, 1), i), p, [])))
  const x = z.map((row) => row.map((v, c) => temperature * v + bias * (c - (K - 1) / 2)))
  return { x, y }
}

/**
 * A regression model's outputs on heteroscedastic data: y = sin(2πx) + σ(x) ε on x ~ U(0, 1), with σ(x) = σ₀(1 + h x);
 * the model predicts the true mean and the 1 − α Gaussian interval with standard deviation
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
  const x = flat(uniform(foldIn(k, 0), [n]))
  const e = flat(normal(foldIn(k, 1), [n]))
  const f = x.map((v) => Math.sin(2 * Math.PI * v))
  const sd = x.map((v) => noise * (1 + heteroscedastic * v))
  const y = f.map((v, i) => v + sd[i] * e[i])
  const width = sd.map((s) => scale * z * ((1 - homoscedastic) * s + homoscedastic * average))
  return { x, y, prediction: f, lower: f.map((v, i) => v - width[i]), upper: f.map((v, i) => v + width[i]) }
}

/** A fitted regressor whose input rows already hold the model's outputs: it returns column `column`. */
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

// ── 1 · Reliability before and after each map ────────────────────────────────────────────────────────────────────────

const MAPS = [
  { value: 'temperature', label: 'temperature scaling' },
  { value: 'dirichlet', label: 'Dirichlet calibration' },
  { value: 'histogram', label: 'histogram binning (top label)' },
  { value: 'isotonic', label: 'isotonic (top label)' },
  { value: 'beta', label: 'beta calibration (top label)' },
  { value: 'platt', label: 'Platt scaling (top label)' },
] as const
type MapName = (typeof MAPS)[number]['value']

/**
 * Dirichlet calibration (Kull et al., 2019) as what it is: a multinomial logistic regression on the log-probabilities,
 * q ↦ softmax(W ln q + b). Fitted without the ODIR penalty; probabilities are clipped before the log.
 */
function dirichletCalibration(probabilities: number[][], labels: number[]) {
  const logs = (rows: number[][]) => rows.map((r) => r.map((v) => Math.log(Math.max(v, 1e-12))))
  const model = multinomial().fit({ x: logs(probabilities), y: labels })
  return { apply: (rows: number[][]) => toArray(model.predictProba(logs(rows))) as number[][] }
}

/** The top-label view of rows of class probabilities: each case's largest probability and whether its class is right. */
function topLabelConfidence(p: TensorLike, labels: number[]) {
  const predicted = flat(argmax(p, 1))
  return { confidence: flat(max(p, 1)), correct: predicted.map((c, i) => (c === labels[i] ? 1 : 0)) }
}

export function ReliabilityMapsSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({
    classes: 4,
    temperature: 2.5,
    bias: 0,
    n: 2000,
    seed: 0,
    map: 'temperature' as MapName,
    bins: 12,
  })
  const inputs = useMemo(() => ({ ...s }), [s])
  const at = useSettled(inputs)
  const r = useMemo(() => {
    const { classes: K, temperature, bias, n, seed, map: m, bins } = at
    const d = classifierOutputs(keyFromPath(0, 'calibration/outputs', seed), n, K, temperature, bias)
    const half = Math.floor(n / 2)
    const calZ = d.x.slice(0, half)
    const testZ = d.x.slice(half, n)
    const calY = d.y.slice(0, half)
    const testY = d.y.slice(half)
    const calP = softmax(calZ, 1)
    const testP = softmax(testZ, 1)
    const before = topLabelConfidence(testP, testY)
    const cal = topLabelConfidence(calP, calY)
    let after: number[]
    if (m === 'temperature' || m === 'dirichlet') {
      const P =
        m === 'temperature'
          ? temperatureScaling(calZ, calY).predict(testZ)
          : dirichletCalibration(toArray(calP) as number[][], calY).apply(toArray(testP) as number[][])
      after = topLabelConfidence(P, testY).confidence
    } else {
      const c = cal.confidence
      const ok = cal.correct
      const tc = before.confidence
      if (m === 'histogram') after = flat(histogramBinning(c, ok, { nBins: bins }).predict(tc))
      else if (m === 'isotonic') after = flat(isotonicCalibration(c, ok).predict(tc))
      else if (m === 'beta') after = flat(betaCalibration(c, ok).predict(tc))
      else after = flat(plattScaling(c, ok).predict(tc))
    }
    const correct = before.correct
    const conf = before.confidence
    return {
      conf,
      after,
      bins,
      n,
      dBefore: calibrationCurve(correct, conf, { nBins: bins }),
      dAfter: calibrationCurve(correct, after, { nBins: bins }),
      eceBefore: expectedCalibrationError(correct, conf, { nBins: bins }).estimate.value,
      eceAfter: expectedCalibrationError(correct, after, { nBins: bins }).estimate.value,
      mceBefore: maximumCalibrationError(correct, conf, { nBins: bins }).estimate.value,
      mceAfter: maximumCalibrationError(correct, after, { nBins: bins }).estimate.value,
      accuracy: correct.reduce<number>((a, b) => a + b, 0) / correct.length,
    }
  }, [at])
  const stale = at !== inputs
  // The curve holds the non-empty bins only: mean confidence (x) and accuracy (y) of each.
  const valid = (d: typeof r.dBefore) => {
    const x = flat(d.probPred)
    const yv = flat(d.probTrue)
    const keep = x.map((_, i) => Number.isFinite(x[i]) && Number.isFinite(yv[i]))
    return { x: x.filter((_, i) => keep[i]), y: yv.filter((_, i) => keep[i]) }
  }
  const b = valid(r.dBefore)
  const a = valid(r.dAfter)
  const edges = useMemo(() => Array.from({ length: r.bins + 1 }, (_, k) => k / r.bins), [r.bins])
  const peak = useMemo(
    () =>
      Math.max(
        ...flat(binCounts(r.conf, { bins: edges, range: [0, 1] }).counts),
        ...flat(binCounts(r.after, { bins: edges, range: [0, 1] }).counts),
      ),
    [r, edges],
  )
  const countRange = useHeldRange([0, peak * 1.05], `${r.n}/${r.bins}`)
  const buildReliability = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'perfect calibration', x: [0, 1], y: [0, 1], colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'before', x: b.x, y: b.y, colour: t.muted, width: 1.5, markers: true },
            { name: 'after', x: a.x, y: a.y, colour: t.tab0, width: 2.5, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'top-label confidence', limits: [0, 1] },
          y: { label: 'accuracy in the bin', limits: [0, 1] },
        },
      ),
    [a, b, t],
  )
  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(r.conf, { bins: edges, range: [0, 1], name: 'confidence before', colour: t.muted, opacity: 0.45 }),
          histogram(r.after, { bins: edges, range: [0, 1], name: 'confidence after', colour: t.tab0, opacity: 0.45 }),
        ],
        {
          figure: fig,
          x: { label: 'top-label confidence', limits: [0, 1] },
          y: { label: 'cases', limits: countRange },
        },
      ),
    [r, edges, countRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reliability before and after a calibration map"
      purpose="A calibrated classifier is right a fraction p of the time when it says p, so its reliability diagram follows the diagonal; a map fitted on held-out cases moves an overconfident model's points back onto it."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · model" columns={5}>
            <NumberField
              label="classes K"
              value={s.classes}
              onChange={(v) => set({ classes: v })}
              min={2}
              max={20}
              integer
              ladder={[2, 4, 10]}
            />
            <NumberField
              label="overconfidence (logits ×)"
              value={s.temperature}
              onChange={(v) => set({ temperature: v })}
              min={0.05}
              max={20}
              log
              ladder={[0.5, 1, 2.5, 5]}
            />
            <NumberField
              label="per-class offset"
              value={s.bias}
              onChange={(v) => set({ bias: v })}
              min={-1.5}
              max={1.5}
              step={0.05}
            />
            <NumberField
              label="cases (half to calibrate)"
              value={s.n}
              onChange={(v) => set({ n: v })}
              min={100}
              max={50_000}
              integer
              ladder={[500, 2000, 10_000]}
            />
            <NumberField
              label="seed"
              value={s.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · map" columns={2}>
            <Select label="calibration map" value={s.map} options={MAPS} onChange={(v) => set({ map: v })} />
            <NumberField
              label="bins M"
              value={s.bins}
              onChange={(v) => set({ bins: v })}
              min={2}
              max={50}
              integer
              ladder={[5, 10, 15, 20]}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'accuracy (test half)', value: fmt(r.accuracy) },
        { label: 'ECE before → after', value: `${fmt(r.eceBefore)} → ${fmt(r.eceAfter)}` },
        { label: 'MCE before → after', value: `${fmt(r.mceBefore)} → ${fmt(r.mceAfter)}` },
      ]}
      caption="The model's logits are the true logits times the overconfidence factor (plus per-class offsets), so its confidence runs ahead of its accuracy and the grey points fall below the diagonal. Every map is fitted on the calibration half and judged on the test half. Temperature scaling undoes a pure scale error exactly and never changes the predicted class; with per-class offsets a Dirichlet map (a multinomial regression on the log-probabilities) does better. The top-label maps act on the confidence only: histogram binning and isotonic are free-form steps, beta and Platt smooth curves. Recomputed once the controls settle."
    >
      <div className="flex flex-col gap-1" style={{ opacity: stale ? 0.6 : 1 }}>
        <ResponsiveChart aspect={720 / 290} narrowAspect={1.3} build={buildReliability} />
        <ResponsiveChart aspect={720 / 115} narrowAspect={3} build={buildCounts} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · Conformal intervals for regression ───────────────────────────────────────────────────────────────────────────

const BANDS = [
  { value: 'model', label: 'the model’s own interval' },
  { value: 'split', label: 'split conformal: ŷ ± q̂' },
  { value: 'cqr', label: 'conformalised quantile regression' },
] as const
type BandName = (typeof BANDS)[number]['value']

export function ConformalRegressionSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({
    heteroscedastic: 3,
    scale: 0.6,
    homoscedastic: 0,
    calibration: 200,
    seed: 0,
    alpha: 0.1,
    band: 'cqr' as BandName,
  })
  const { heteroscedastic, scale, homoscedastic, calibration: nCal, seed, alpha } = s
  const nTest = 600
  const r = useMemo(() => {
    const d = quantileModelOutputs(keyFromPath(0, 'conformal/regression', seed), {
      n: nCal + nTest,
      heteroscedastic,
      scale,
      homoscedastic,
      alpha,
    })
    const { x, y, prediction: f, lower: lo, upper: hi } = d
    const order = Array.from({ length: nTest }, (_, i) => nCal + i).sort((i, j) => x[i] - x[j])
    const tx = order.map((i) => x[i])
    const ty = order.map((i) => y[i])
    const tf = order.map((i) => f[i])
    const tlo = order.map((i) => lo[i])
    const thi = order.map((i) => hi[i])
    // Split conformal on |y − ŷ|, and CQR with one correction for both bounds (Romano et al.'s symmetric form).
    const split = splitConformalRegressor(
      givenPrediction(0),
      { x: f.slice(0, nCal).map((v) => [v]), y: y.slice(0, nCal) },
      { alpha },
    )
    const cqr = conformalizedQuantileRegressor(
      { lower: givenPrediction(0), upper: givenPrediction(1) },
      { x: lo.slice(0, nCal).map((v, i) => [v, hi[i]]), y: y.slice(0, nCal) },
      { alpha, symmetric: true },
    )
    const splitBand = split.predictInterval(tf.map((v) => [v]))
    const cqrBand = cqr.predictInterval(tlo.map((v, i) => [v, thi[i]]))
    const bands = {
      model: { lower: tlo, upper: thi },
      split: { lower: flat(splitBand.lower), upper: flat(splitBand.upper) },
      cqr: { lower: flat(cqrBand.lower), upper: flat(cqrBand.upper) },
    }
    const coverage = Object.fromEntries(
      (Object.keys(bands) as BandName[]).map((k) => {
        const { lower, upper } = bands[k]
        const { coverage: share, width } = intervalCoverage(
          { prediction: tensor(tf), lower: tensor(lower), upper: tensor(upper) },
          ty,
        )
        return [k, { coverage: share, meanSize: width, covered: coveredBy(lower, upper, ty) }]
      }),
    ) as Record<BandName, { coverage: number; meanSize: number; covered: boolean[] }>
    return { tx, ty, tf, bands, coverage, qSplit: Number(split.quantile), qCqr: Number(cqr.quantile) }
  }, [heteroscedastic, scale, homoscedastic, nCal, seed, alpha])
  const shown = r.bands[s.band]
  const covered = r.coverage[s.band].covered
  const yRange = useHeldRange(
    padRange(extentOf([...r.ty, ...shown.lower, ...shown.upper]) ?? [-1, 1], 0.05),
    `${heteroscedastic}/${seed}`,
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ name: 'interval', x: r.tx, lower: shown.lower, upper: shown.upper, colour: t.tab0, opacity: 0.2 }]),
          lines([{ name: 'prediction ŷ', x: r.tx, y: r.tf, colour: t.fg, width: 2 }]),
          points([
            {
              name: 'covered',
              x: r.tx.filter((_, i) => covered[i]),
              y: r.ty.filter((_, i) => covered[i]),
              colour: t.muted,
              size: 4,
            },
            {
              name: 'not covered',
              x: r.tx.filter((_, i) => !covered[i]),
              y: r.ty.filter((_, i) => !covered[i]),
              colour: t.tab7,
              size: 5,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'y', limits: yRange } },
      ),
    [r, shown, covered, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Conformal intervals reach the target coverage"
      purpose="Calibrated on held-out cases, split conformal widens ŷ ± q̂ until 1 − α of new cases are covered, with one width everywhere; conformalised quantile regression adjusts the model's own interval and keeps its shape."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · data and model" columns={5}>
            <NumberField
              label="noise growth to the right"
              value={heteroscedastic}
              onChange={(v) => set({ heteroscedastic: v })}
              min={0}
              max={6}
              step={0.1}
            />
            <NumberField
              label="model interval width (× right)"
              value={scale}
              onChange={(v) => set({ scale: v })}
              min={0.2}
              max={2}
              step={0.05}
            />
            <NumberField
              label="model ignores the growth"
              value={homoscedastic}
              onChange={(v) => set({ homoscedastic: v })}
              min={0}
              max={1}
              step={0.05}
            />
            <NumberField
              label="calibration cases n"
              value={nCal}
              onChange={(v) => set({ calibration: v })}
              min={5}
              max={20_000}
              integer
              ladder={[20, 100, 200, 1000]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · conformal" columns={2}>
            <NumberField
              label="miscoverage α"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.001}
              max={0.999}
              ladder={[0.05, 0.1, 0.2]}
            />
            <Select label="show" value={s.band} options={BANDS} onChange={(v) => set({ band: v })} />
          </ControlPanel>
        </div>
      }
      caption="The noise grows to the right, and the model's interval is too narrow by the width factor (and, as 'ignores the growth' rises, blind to the growth), so it under-covers. Split conformal on |y − ŷ| (omai-engine splitConformalRegressor) restores the coverage with a constant width: too wide on the left, too narrow on the right, right on average. CQR (conformalizedQuantileRegressor, symmetric) shifts both quantiles by q̂ (negative when the model's interval is too wide) and keeps their adaptive shape, so its misses spread evenly along x instead of piling up on the right. Red points fall outside the band shown."
    >
      <div className="flex flex-col gap-2">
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
                { label: 'split q̂', value: fmt(r.qSplit) },
                { label: 'CQR q̂', value: fmt(r.qCqr) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}

// ── 3 · Coverage over calibration draws ──────────────────────────────────────────────────────────────────────────────

export function CoverageLawSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({ calibration: 50, alpha: 0.1, repeats: 300 })
  const { calibration: n, alpha, repeats } = s
  const nTest = 2000
  const inputs = useMemo(() => ({ n, alpha, repeats }), [n, alpha, repeats])
  const at = useSettled(inputs)
  const coverage = useMemo(() => {
    const out: number[] = []
    for (let r = 0; r < at.repeats; r++) {
      const d = quantileModelOutputs(keyFromPath(0, 'conformal/law', 'draw', r), {
        n: at.n + nTest,
        alpha: at.alpha,
        homoscedastic: 1,
      })
      const fit = splitConformalRegressor(
        givenPrediction(0),
        { x: d.prediction.slice(0, at.n).map((v) => [v]), y: d.y.slice(0, at.n) },
        { alpha: at.alpha },
      )
      out.push(
        intervalCoverage(fit.predictInterval(d.prediction.slice(at.n).map((v) => [v])), d.y.slice(at.n)).coverage,
      )
    }
    return out
  }, [at])
  const stale = at !== inputs
  const l = Math.floor((n + 1) * alpha)
  const law = useMemo(() => (l >= 1 ? beta(n + 1 - l, l) : null), [n, l])
  const meanCoverage = coverage.reduce((a, b) => a + b, 0) / coverage.length
  const lo = Math.max(0, 1 - 4 * alpha - 0.15)
  const peak = useMemo(() => {
    const hist = Math.max(...flat(binCounts(coverage, { bins: 30, density: true }).counts))
    const grid = Array.from({ length: 201 }, (_, i) => lo + ((1 - lo) * i) / 200)
    const pdf = law ? Math.max(...flat(law.prob(grid)).filter(Number.isFinite)) : 0
    return Math.max(hist, pdf)
  }, [coverage, law, lo])
  const densRange = useHeldRange([0, peak * 1.05], `${n}/${alpha}`)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(coverage, {
            bins: 30,
            density: true,
            name: 'coverage per calibration draw',
            colour: t.tab0,
            opacity: stale ? 0.3 : 0.6,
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
    [coverage, law, lo, n, l, alpha, densRange, stale, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The coverage of one calibration is a Beta random variable"
      purpose="Conditional on the calibration set, the coverage of split conformal is random: with distinct scores it follows Beta(n + 1 − l, l), l = ⌊(n + 1)α⌋, whose mean is at least 1 − α and whose spread shrinks as n grows."
      controls={
        <ControlPanel title="1 · calibration" columns={3}>
          <NumberField
            label="calibration cases n"
            value={n}
            onChange={(v) => set({ calibration: v })}
            min={5}
            max={2000}
            integer
            ladder={[10, 50, 200, 1000]}
          />
          <NumberField
            label="miscoverage α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.001}
            max={0.999}
            ladder={[0.05, 0.1, 0.2]}
          />
          <NumberField
            label="calibration draws"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={20}
            max={2000}
            integer
            ladder={[100, 300, 1000]}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'mean coverage', value: fmt(meanCoverage) },
        { label: 'target 1 − α', value: fmt(1 - alpha) },
        { label: 'Beta mean', value: law ? fmt((n + 1 - l) / (n + 1)) : 'every answer included' },
        { label: 'draws below 1 − α', value: fmt(coverage.filter((c) => c < 1 - alpha).length / coverage.length) },
      ]}
      caption={`Each draw calibrates split conformal on n fresh cases and measures its coverage on ${nTest} more. The histogram of those coverages follows the Beta law (ink curve), slightly widened by the finite test set. With small n a single calibration can under-cover noticeably; the guarantee is on average over calibration sets. When (n + 1)α < 1 the conformal quantile is infinite and every interval is the whole line. Recomputed once the controls settle.`}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

// ── 4 · Classification sets ──────────────────────────────────────────────────────────────────────────────────────────

const SCORES: { value: ClassificationScore; label: string }[] = [
  { value: 'lac', label: 'LAC (1 − p_y)' },
  { value: 'aps', label: 'APS' },
  { value: 'raps', label: 'RAPS' },
]

/** One bar from 0 to the value at x, w wide. */
const bar = (x: number, value: number, w: number, colour: string, name: string): Polygon => ({
  name,
  colour,
  opacity: 0.85,
  edges: false,
  points: [
    [x - w / 2, 0],
    [x + w / 2, 0],
    [x + w / 2, value],
    [x - w / 2, value],
  ],
})

export function ConformalSetsSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({
    classes: 6,
    temperature: 2.5,
    separation: 1.5,
    seed: 0,
    alpha: 0.1,
    lambda: 0.05,
  })
  const inputs = useMemo(() => ({ ...s }), [s])
  const at = useSettled(inputs)
  const n = 4000
  const r = useMemo(() => {
    const { classes: K, temperature, separation, seed, alpha, lambda } = at
    const d = classifierOutputs(keyFromPath(0, 'conformal/sets', seed), n, K, temperature, 0, separation)
    const half = n / 2
    const rows = toArray(softmax(d.x, 1)) as number[][]
    const cal = { x: rows.slice(0, half), y: d.y.slice(0, half) }
    const test = rows.slice(half)
    const ty = d.y.slice(half)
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
      const sizes = sets.map((row) => row.reduce((a, b) => a + b, 0))
      const coverage = sets.filter((row, i) => row[ty[i]] > 0).length / sets.length
      const meanSize = sizes.reduce((a, b) => a + b, 0) / sizes.length
      const hist = Array.from({ length: K + 1 }, (_, k) => sizes.filter((v) => v === k).length / sizes.length)
      return { score: value, coverage, meanSize, hist, quantile: Number(out.quantile) }
    })
  }, [at])
  const K = at.classes
  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2]
      return cartesian(
        [
          polygons(
            r.flatMap((sc, k) => sc.hist.map((h, i) => bar(i + (k - 1) * 0.27, h, 0.25, slots[k], SCORES[k].label))),
          ),
        ],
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
      title="Conformal sets: LAC, APS and RAPS"
      purpose="All three scores give sets that contain the true class for at least 1 − α of new cases; they differ in how the set size adapts to how hard a case is."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · model" columns={4}>
            <NumberField
              label="classes K"
              value={s.classes}
              onChange={(v) => set({ classes: v })}
              min={2}
              max={20}
              integer
              ladder={[3, 6, 10]}
            />
            <NumberField
              label="overconfidence (logits ×)"
              value={s.temperature}
              onChange={(v) => set({ temperature: v })}
              min={0.05}
              max={20}
              log
              ladder={[0.5, 1, 2.5, 5]}
            />
            <NumberField
              label="class separation"
              value={s.separation}
              onChange={(v) => set({ separation: v })}
              min={0.2}
              max={4}
              step={0.1}
            />
            <NumberField
              label="seed"
              value={s.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · conformal" columns={2}>
            <NumberField
              label="miscoverage α"
              value={s.alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.001}
              max={0.999}
              ladder={[0.05, 0.1, 0.2]}
            />
            <NumberField
              label="RAPS penalty λ"
              value={s.lambda}
              onChange={(v) => set({ lambda: v })}
              min={0}
              ladder={[0, 0.01, 0.05, 0.2]}
            />
          </ControlPanel>
        </div>
      }
      caption="Sets are calibrated on 2000 cases and judged on 2000 more (omai-engine splitConformalClassifier). LAC keeps every class with probability at least 1 − q̂, which gives the smallest sets on average. APS adds classes in order of probability until their mass reaches q̂, randomised at the boundary, so a hard case gets a larger set. RAPS adds a penalty λ per class beyond the first, which trims APS's long tail of unlikely classes. Raise the overconfidence to see APS sets grow. Bars: LAC blue, APS orange, RAPS green."
    >
      <div className="flex flex-col gap-2" style={{ opacity: at !== inputs ? 0.6 : 1 }}>
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
        <ReadoutGroups
          groups={r.map((sc, k) => ({
            title: SCORES[k].label,
            items: [
              { label: 'coverage', value: fmt(sc.coverage) },
              { label: 'mean size', value: fmt(sc.meanSize) },
              { label: 'q̂', value: fmt(sc.quantile) },
            ],
          }))}
        />
      </div>
    </FigureFrame>
  )
}
