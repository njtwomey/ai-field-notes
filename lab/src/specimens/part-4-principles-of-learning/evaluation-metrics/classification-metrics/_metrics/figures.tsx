/**
 * Evaluation metrics on omai-engine/metrics: the threshold curves of two scoring classifiers, a reliability diagram
 * with the Brier decomposition, ranking metrics of a noisy ranking, clustering scores of a degrading clustering and
 * the text metrics of one sentence pair.
 */
import { type ChangeEvent, useCallback, useMemo, useState } from 'react'
import {
  adjustedMutualInfoScore,
  adjustedRandScore,
  averagePrecisionScore,
  brierDecomposition,
  calibrationCurve,
  characterErrorRate,
  chrfScore,
  confusionMatrixAtThresholds,
  costCurve,
  dcgScore,
  detCurve,
  expectedCalibrationError,
  expectedReciprocalRank,
  fowlkesMallowsScore,
  logLoss,
  maximumCalibrationError,
  meanAveragePrecision,
  meanReciprocalRank,
  ndcgScore,
  normalizedMutualInfoScore,
  precisionAtK,
  precisionRecallCurve,
  prGainCurve,
  randScore,
  rocAucScore,
  rocCurve,
  rougeL,
  rougeN,
  sentenceBleu,
  silhouetteScore,
  translationEditRate,
  vMeasureScore,
  withInterval,
  wordErrorRate,
} from 'omai-engine/metrics'
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { Generator, keyFromPath, normal } from 'omai-engine/random'
import { asTensor, item, type TensorLike, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, polygons, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'

const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const flat = (t: TensorLike) => toFlat(asTensor(t))

/** n standard normal draws from a keyed path, as numbers. */
const gaussians = (path: string, n: number) => flat(normal(keyFromPath(0, path), [n]))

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

/**
 * A binormal sample: n cases, a fraction `prevalence` positive; negative scores ~ N(0, 1), positive ~ N(d, 1). The
 * same seed gives the same cases whatever the separation, so moving d moves the scores smoothly.
 */
function binormalSample(n: number, prevalence: number, separation: number) {
  const z = gaussians('metrics/binormal/z', n)
  const u = flat(new Generator(keyFromPath(0, 'metrics/binormal/u')).uniform([n], 0, 1))
  const y = u.map((v) => (v < prevalence ? 1 : 0))
  return { y, scores: z.map((v, i) => v + separation * y[i]) }
}

// ── 1 · Curve gallery ────────────────────────────────────────────────────────────────────────────────────────────────

const CURVE_KINDS = [
  { value: 'roc', label: 'ROC' },
  { value: 'pr', label: 'precision–recall' },
  { value: 'det', label: 'DET (probit axes)' },
  { value: 'gain', label: 'cumulative gain' },
  { value: 'cost', label: 'cost curve' },
  { value: 'prg', label: 'precision–recall–gain' },
] as const
type CurveKind = (typeof CURVE_KINDS)[number]['value']

/** Axis labels per kind; every kind but DET lives on the unit square. */
const AXES: Record<CurveKind, { x: string; y: string }> = {
  roc: { x: 'false-positive rate', y: 'true-positive rate' },
  pr: { x: 'recall', y: 'precision' },
  det: { x: 'false-positive rate (probit)', y: 'false-negative rate (probit)' },
  gain: { x: 'fraction targeted', y: 'fraction of positives captured' },
  cost: { x: 'probability cost PC(+)', y: 'normalised expected cost' },
  prg: { x: 'recall gain', y: 'precision gain' },
}

/** A probit axis value, clipped away from 0 and 1 so that the ends stay on the chart. */
const probit = (p: number) => item(ndtri(Math.min(0.999, Math.max(0.001, p))))
/** A probit tick (one per standard deviate) labelled with its probability. */
const probitLabel = (z: number) => formatValue(Number(item(ndtr(z)).toPrecision(2)))

/** The (x, y) points of one kind of curve of scores s against labels y, in the chart's coordinates. */
function curveOf(kind: CurveKind, y: number[], s: number[]): { x: number[]; y: number[] } {
  switch (kind) {
    case 'roc': {
      const c = rocCurve(y, s)
      return { x: flat(c.fpr), y: flat(c.tpr) }
    }
    case 'pr': {
      const c = precisionRecallCurve(y, s)
      return { x: flat(c.recall), y: flat(c.precision) }
    }
    case 'det': {
      const c = detCurve(y, s)
      return { x: flat(c.fpr).map(probit), y: flat(c.fnr).map(probit) }
    }
    case 'gain': {
      // Cases are targeted from the highest score down: (TP + FP) / N against TP / P at each threshold.
      const c = confusionMatrixAtThresholds(y, s)
      const tp = flat(c.tps)
      const fp = flat(c.fps)
      const n = y.length
      const pos = tp[tp.length - 1]
      return { x: [0, ...tp.map((t, i) => (t + fp[i]) / n)], y: [0, ...tp.map((t) => t / pos)] }
    }
    case 'cost': {
      const c = costCurve(y, s)
      return { x: flat(c.probabilityCost), y: flat(c.normalizedExpectedCost) }
    }
    case 'prg': {
      // The part of the curve with both gains in [0, 1] (the region the curve's area is measured over).
      const c = prGainCurve(y, s)
      const rg = flat(c.recallGain)
      const pg = flat(c.precisionGain)
      const keep = rg.map((r, i) => Number.isFinite(r) && Number.isFinite(pg[i]) && r >= 0 && pg[i] >= 0)
      return { x: rg.filter((_, i) => keep[i]), y: pg.filter((_, i) => keep[i]) }
    }
  }
}

/** The chance, trivial or baseline line of a kind, if it has one. */
function referenceOf(kind: CurveKind, prevalence: number): { name: string; x: number[]; y: number[] } | null {
  if (kind === 'roc' || kind === 'gain') return { name: 'chance', x: [0, 1], y: [0, 1] }
  if (kind === 'pr') return { name: 'chance (π)', x: [0, 1], y: [prevalence, prevalence] }
  // The trivial classifiers: always negative costs PC(+), always positive 1 − PC(+).
  if (kind === 'cost') return { name: 'trivial', x: [0, 0.5, 1], y: [0, 0.5, 0] }
  return null
}

export function CurveGallerySpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ separation: 1.2, prevalence: 0.3, kind: 'roc' as CurveKind })
  const { separation, prevalence, kind } = v
  const { y, scores } = useMemo(() => binormalSample(400, prevalence, separation), [prevalence, separation])
  // A weaker second model on the same cases, for comparison.
  const weaker = useMemo(() => {
    const z = gaussians('metrics/gallery/noise', scores.length)
    return scores.map((s, i) => s + 1.2 * z[i])
  }, [scores])
  const observed = y.reduce<number>((a, b) => a + b, 0) / y.length
  const curves = useMemo(
    () => [
      { name: 'model A', ...curveOf(kind, y, scores), colour: t.tab0 },
      { name: 'model B (noisier)', ...curveOf(kind, y, weaker), colour: t.tab1 },
    ],
    [kind, y, scores, weaker, t],
  )
  const uncertainty = useMemo(() => {
    const d = withInterval(rocAucScore, { method: 'delong' })(y, scores).estimate
    const b = withInterval(rocAucScore, {
      method: 'bootstrap',
      nResamples: 400,
      key: keyFromPath(0, 'metrics/gallery/bootstrap'),
    })(y, scores).estimate
    return { d, b, ap: averagePrecisionScore(y, scores).estimate.value }
  }, [y, scores])
  const build = useCallback(
    (fig: Figure) => {
      const ref = referenceOf(kind, observed)
      const det = kind === 'det'
      const probitAxis = {
        limits: [probit(0.001), probit(0.999)] as [number, number],
        ticks: { interval: 1 },
        format: probitLabel,
      }
      return cartesian(
        [
          lines([
            ...(ref
              ? [{ name: ref.name, x: ref.x, y: ref.y, colour: t.muted, dash: 'dashed' as const, width: 1.5 }]
              : []),
            ...curves.map((c) => ({ name: c.name, x: c.x, y: c.y, colour: c.colour, width: 2 })),
          ]),
        ],
        {
          figure: fig,
          aspect: det ? 'auto' : 'equal',
          x: det ? { label: AXES[kind].x, ...probitAxis } : { label: AXES[kind].x, limits: [0, 1] },
          y: det ? { label: AXES[kind].y, ...probitAxis } : { label: AXES[kind].y, limits: [0, 1] },
        },
      )
    },
    [kind, curves, observed, t],
  )
  const di = uncertainty.d.interval
  const bi = uncertainty.b.interval
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Curves of two scoring classifiers"
      purpose="One sweep over the sorted scores gives every curve; the same two classifiers look different on each, and a noisier model is dominated on all of them."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · scores" columns={2}>
            <NumberField
              label="separation d"
              value={separation}
              onChange={(c) => set({ separation: c })}
              min={0}
              max={4}
              step={0.1}
            />
            <NumberField
              label="prevalence π"
              value={prevalence}
              onChange={(c) => set({ prevalence: c })}
              min={0.02}
              max={0.9}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · curve" columns={1}>
            <Select label="curve" value={kind} options={CURVE_KINDS} onChange={(c) => set({ kind: c })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        {
          label: 'AUROC A, DeLong 95%',
          value: `${fmt(uncertainty.d.value)} [${fmt(di ? Math.max(0, di[0]) : Number.NaN)}, ${fmt(di ? Math.min(1, di[1]) : Number.NaN)}]`,
        },
        { label: 'bootstrap 95%', value: `[${fmt(bi?.[0])}, ${fmt(bi?.[1])}]` },
        { label: 'AP A', value: fmt(uncertainty.ap) },
      ]}
      caption="Every curve comes from one sweep over the sorted scores (omai-engine rocCurve, precisionRecallCurve, detCurve, costCurve, prGainCurve; the cumulative gain from confusionMatrixAtThresholds). Model B adds noise to model A's scores, so it lies below A on the ROC, PR and gain curves and above it on the DET and cost curves. Lower the prevalence: the ROC curves do not move, the PR curves fall. The DeLong interval is clipped to [0, 1]."
    >
      <ResponsiveChart aspect={720 / 420} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

// ── 2 · Reliability ──────────────────────────────────────────────────────────────────────────────────────────────────

const STRATEGIES = [
  { value: 'uniform', label: 'equal width' },
  { value: 'quantile', label: 'equal mass' },
] as const

export function ReliabilitySpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ temperature: 0.6, bins: 10, strategy: 'uniform' as 'uniform' | 'quantile' })
  const { temperature, bins, strategy } = v
  const n = 2000
  // True probabilities q from a logistic of a Gaussian score; labels ~ Bernoulli(q); the model reports
  // σ(logit(q)/T): T < 1 is overconfident, T > 1 underconfident.
  const { y, p } = useMemo(() => {
    const z = gaussians('metrics/reliability/z', n)
    const u = flat(new Generator(keyFromPath(0, 'metrics/reliability/u')).uniform([n], 0, 1))
    const q = z.map((s) => 1 / (1 + Math.exp(-1.5 * s)))
    return {
      y: q.map((s, i) => (u[i] < s ? 1 : 0)),
      p: q.map((s) => 1 / (1 + Math.exp(-Math.log(s / (1 - s)) / temperature))),
    }
  }, [temperature])
  const r = useMemo(() => {
    const curve = calibrationCurve(y, p, { nBins: bins, strategy })
    const brier = brierDecomposition(y, p, { nBins: bins })
    return {
      x: flat(curve.probPred),
      y: flat(curve.probTrue),
      mce: maximumCalibrationError(y, p, { nBins: bins, strategy }).estimate.value,
      rms: expectedCalibrationError(y, p, { nBins: bins, strategy, norm: 'l2' }).estimate.value,
      ece: expectedCalibrationError(y, p, { nBins: bins, strategy }).estimate.value,
      logLoss: logLoss(y, p).estimate.value,
      brier: brier.estimate.value,
      reliability: brier.breakdown?.reliability ?? Number.NaN,
      resolution: brier.breakdown?.resolution ?? Number.NaN,
      uncertainty: brier.breakdown?.uncertainty ?? Number.NaN,
    }
  }, [y, p, bins, strategy])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'calibrated', x: [0, 1], y: [0, 1], colour: t.muted, dash: 'dashed', width: 1.5 },
            { name: 'reliability', x: r.x, y: r.y, colour: t.tab0, width: 2, markers: true },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'mean predicted probability', limits: [0, 1] },
          y: { label: 'observed frequency', limits: [0, 1] },
        },
      ),
    [r, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reliability diagram of a mis-scaled model"
      purpose="A calibrated model's predicted probabilities match the observed frequencies, so its binned points lie on the diagonal; a temperature below 1 makes it overconfident and the curve flattens."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · model" columns={1}>
            <NumberField
              label="temperature T"
              value={temperature}
              onChange={(c) => set({ temperature: c })}
              min={0.2}
              max={3}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="2 · binning" columns={2}>
            <NumberField
              label="bins M"
              value={bins}
              onChange={(c) => set({ bins: c })}
              min={2}
              max={30}
              step={1}
              integer
            />
            <Select label="binning" value={strategy} options={STRATEGIES} onChange={(c) => set({ strategy: c })} />
          </ControlPanel>
        </div>
      }
      caption="At T = 1 the model is calibrated and the points follow the diagonal up to sampling noise. T < 1 pushes probabilities towards 0 and 1 (overconfident, a curve flatter than the diagonal); T > 1 does the reverse. Only the reliability term of the Brier score changes with T; resolution depends on the ranking. The Brier decomposition always uses equal-width bins."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 420} narrowAspect={1} build={build} />
        <ReadoutGroups
          groups={[
            {
              title: 'calibration',
              items: [
                { label: 'MCE', value: fmt(r.mce) },
                { label: 'RMS CE', value: fmt(r.rms) },
                { label: 'ECE', value: fmt(r.ece) },
              ],
            },
            {
              title: 'Brier decomposition',
              items: [
                { label: 'log loss', value: fmt(r.logLoss) },
                { label: 'Brier', value: fmt(r.brier) },
                { label: 'reliability', value: fmt(r.reliability) },
                { label: 'resolution', value: fmt(r.resolution) },
                { label: 'uncertainty', value: fmt(r.uncertainty) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}

// ── 3 · Ranking ──────────────────────────────────────────────────────────────────────────────────────────────────────

/** Ten items with graded relevance 0–3, in their ideal order. */
const GRADES = [3, 3, 2, 2, 2, 1, 1, 0, 0, 0]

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

export function RankingSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ noise: 2, exponential: true as boolean, k: 5 })
  const { noise, exponential } = v
  const k = Math.max(1, Math.min(10, Math.round(v.k)))
  const gain = exponential ? 'exponential' : 'linear'
  // Scores are the grade plus noise; ranking by score gives the list the metrics read.
  const ranked = useMemo(() => {
    const z = gaussians('metrics/ranking/noise', GRADES.length)
    const scores = GRADES.map((g, i) => g + noise * z[i])
    const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a])
    return order.map((i) => GRADES[i])
  }, [noise])
  const m = useMemo(() => {
    // One query: the ranked grades with strictly decreasing scores, so the metrics read the ranking as listed.
    const rel = [ranked]
    const score = [ranked.map((_, i) => ranked.length - i)]
    return {
      ndcg: ndcgScore(rel, score, { k, gain }).estimate.value,
      dcg: dcgScore(rel, score, { k, gain }).estimate.value,
      p: precisionAtK(rel, score, { k }).estimate.value,
      ap: meanAveragePrecision(rel, score).estimate.value,
      rr: meanReciprocalRank(rel, score).estimate.value,
      err: expectedReciprocalRank(rel, score, { k, maxGrade: 3 }).estimate.value,
    }
  }, [ranked, k, gain])
  const bars = useMemo(() => {
    const g = (x: number) => (exponential ? 2 ** x - 1 : x)
    return {
      ranks: ranked.map((_, i) => i + 1),
      ideal: GRADES.map((x, i) => g(x) / Math.log2(i + 2)),
      actual: ranked.map((x, i) => g(x) / Math.log2(i + 2)),
    }
  }, [ranked, exponential])
  const top = exponential ? 7.5 : 3.2
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(bars.ranks.map((r, i) => bar(r, bars.actual[i], 0.7, t.tab0, 'gain / log₂(i + 1)'))),
          lines([
            {
              name: 'ideal gain / log₂(i + 1)',
              x: bars.ranks,
              y: bars.ideal,
              colour: t.muted,
              dash: 'dashed',
              markers: true,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'rank i', limits: [0.5, 10.5], ticks: { interval: 1 } },
          y: { label: 'discounted gain', limits: [0, top] },
        },
      ),
    [bars, top, t],
  )
  const cut = (
    <DraggableLine
      axis="x"
      value={k + 0.5}
      onChange={(c) => set({ k: Math.max(1, Math.min(10, Math.round(c - 0.5))) })}
      min={1.5}
      max={10.5}
      label="cut-off k"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="nDCG of a noisy ranking"
      purpose="nDCG@k is the discounted gain of the top k ranks divided by the ideal ordering's: a swap near the top costs more than one near the bottom, because the discount falls with rank."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · ranking" columns={2}>
            <NumberField
              label="noise sd"
              value={noise}
              onChange={(c) => set({ noise: c })}
              min={0}
              max={4}
              step={0.1}
            />
            <NumberField
              label="cut-off k"
              value={k}
              onChange={(c) => set({ k: c })}
              min={1}
              max={10}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · metric" columns={1}>
            <Toggle label="exponential gain 2^g − 1" value={exponential} onChange={(c) => set({ exponential: c })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'ranked grades', value: ranked.join(' ') },
        { label: `nDCG@${k}`, value: fmt(m.ndcg) },
        { label: `DCG@${k}`, value: fmt(m.dcg) },
        { label: `P@${k}`, value: fmt(m.p) },
        { label: 'AP', value: fmt(m.ap) },
        { label: 'RR', value: fmt(m.rr) },
        { label: `ERR@${k}`, value: fmt(m.err) },
      ]}
      caption="Ten items with grades 0–3 ranked by grade plus Gaussian noise. Bars are each rank's discounted gain; the dashed line is the ideal ordering's. With no noise the ranking is ideal and nDCG is 1. The exponential gain weights the grade-3 items more. Drag the cut-off line to set k."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} overlay={cut} />
    </FigureFrame>
  )
}

// ── 4 · Clustering ───────────────────────────────────────────────────────────────────────────────────────────────────

/** Three Gaussian blobs of 60 points each. */
function blobs() {
  const z = gaussians('metrics/clusters/xy', 360)
  const centres = [
    [0, 0],
    [4, 0.5],
    [2, 3.5],
  ]
  const x: number[][] = []
  const labels: number[] = []
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < 60; i++) {
      const k = c * 60 + i
      x.push([centres[c][0] + 0.8 * z[2 * k], centres[c][1] + 0.8 * z[2 * k + 1]])
      labels.push(c)
    }
  return { x, labels }
}

/** The order cases are reassigned in, and the cluster each goes to (the same as the fraction grows). */
function corruption(n: number, clusters: number) {
  const g = new Generator(keyFromPath(0, 'metrics/clusters/corrupt'))
  const key = flat(g.uniform([n], 0, 1))
  const to = flat(g.integers(0, clusters, [n]))
  return key.map((u, i) => ({ i, u, to: to[i] })).sort((a, b) => a.u - b.u)
}

/** Reassign a fraction of labels at random. */
function corrupt(labels: number[], fraction: number, order: { i: number; to: number }[]): number[] {
  const out = [...labels]
  for (let r = 0; r < Math.round(fraction * labels.length); r++) out[order[r].i] = order[r].to
  return out
}

const SCORE_LINES = ['ARI', 'AMI', 'NMI', 'Rand', 'Fowlkes–Mallows', 'silhouette'] as const

/** The six scores of SCORE_LINES for predicted labels p against the true labels of points x. */
const clusterScores = (labels: number[], x: number[][], p: number[]) => [
  adjustedRandScore(labels, p).estimate.value,
  adjustedMutualInfoScore(labels, p).estimate.value,
  normalizedMutualInfoScore(labels, p).estimate.value,
  randScore(labels, p).estimate.value,
  fowlkesMallowsScore(labels, p).estimate.value,
  silhouetteScore(x, p).estimate.value,
]

export function ClusteringSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ fraction: 0.3 })
  const fraction = v.fraction
  const data = useMemo(() => {
    const d = blobs()
    return { ...d, order: corruption(d.labels.length, 3) }
  }, [])
  const predicted = useMemo(() => corrupt(data.labels, fraction, data.order), [data, fraction])
  const sweep = useMemo(() => {
    const fs = Array.from({ length: 21 }, (_, i) => i / 20)
    const rows = fs.map((f) => clusterScores(data.labels, data.x, corrupt(data.labels, f, data.order)))
    return SCORE_LINES.map((name, j) => ({ name, x: fs, y: rows.map((r) => r[j]) }))
  }, [data])
  const now = useMemo(() => {
    const s = clusterScores(data.labels, data.x, predicted)
    return {
      ari: s[0],
      ami: s[1],
      rand: s[3],
      silhouette: s[5],
      v: vMeasureScore(data.labels, predicted).estimate.value,
    }
  }, [data, predicted])
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5], [t])
  const buildPoints = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            [0, 1, 2].map((c) => ({
              name: `cluster ${c}`,
              x: data.x.filter((_, i) => predicted[i] === c).map((p) => p[0]),
              y: data.x.filter((_, i) => predicted[i] === c).map((p) => p[1]),
              colour: colours[c],
              size: 5,
            })),
          ),
        ],
        { figure: fig, aspect: 'equal', legend: false, x: { label: 'x₁' }, y: { label: 'x₂' } },
      ),
    [data, predicted, colours],
  )
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian([lines(sweep.map((l, j) => ({ name: l.name, x: l.x, y: l.y, colour: colours[j], width: 2 })))], {
        figure: fig,
        x: { label: 'fraction reassigned', limits: [0, 1] },
        y: { label: 'score' },
      }),
    [sweep, colours],
  )
  const marker = (
    <DraggableLine
      axis="x"
      value={fraction}
      onChange={(c) => set({ fraction: Math.round(c * 20) / 20 })}
      min={0}
      max={1}
      step={0.05}
      label="now"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Clustering scores for a degrading clustering"
      purpose="Chance-corrected scores (ARI, AMI) fall to 0 as a clustering's labels become random, while the plain Rand index stays high: most pairs are apart in any three-cluster split."
      controls={
        <ControlPanel title="corruption" columns={1}>
          <NumberField
            label="fraction reassigned"
            value={fraction}
            onChange={(c) => set({ fraction: c })}
            min={0}
            max={1}
            step={0.05}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'ARI', value: fmt(now.ari) },
        { label: 'AMI', value: fmt(now.ami) },
        { label: 'V-measure', value: fmt(now.v) },
        { label: 'Rand', value: fmt(now.rand) },
        { label: 'silhouette', value: fmt(now.silhouette) },
      ]}
      caption="Three blobs, with a growing fraction of points reassigned to a random cluster (left, coloured by the corrupted labels). Drag the marker line on the right. The chance-corrected scores (ARI, AMI) fall to about 0 once the labels are random; the Rand index stays well above 0 because most pairs are apart in any clustering with three clusters."
    >
      <div className="grid gap-2 md:grid-cols-2">
        <div className="min-w-0">
          <ResponsiveChart aspect={1.1} narrowAspect={1.2} build={buildPoints} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={1.1} narrowAspect={1.2} build={buildSweep} overlay={marker} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── 5 · Text ─────────────────────────────────────────────────────────────────────────────────────────────────────────

const ORDERS = [1, 2, 3, 4]

function TextInput({ label, value, onChange }: { label: string; value: string; onChange: (v: string) => void }) {
  return (
    <label className="flex flex-col gap-1.5 text-xs">
      <span className="text-muted-foreground">{label}</span>
      <input
        className="h-8 rounded-md border border-input bg-background px-2 text-sm"
        value={value}
        onChange={(e: ChangeEvent<HTMLInputElement>) => onChange(e.target.value)}
      />
    </label>
  )
}

export function TextSpecimen() {
  const t = useTokens()
  const [reference, setReference] = useState('the cat is on the mat')
  const [candidate, setCandidate] = useState('the cat sat on the mat')
  const scores = useMemo(() => {
    // Whitespace tokens, no smoothing, all four orders: one missing 4-gram makes sentence BLEU 0. Scores on omai's
    // 0–100 scales (BLEU, chrF, TER) are divided by 100.
    const plain = { tokenize: 'none', effectiveOrder: false } as const
    const b = sentenceBleu(reference, candidate, { ...plain, smooth: 'none' })
    return {
      bleu: b.estimate.value / 100,
      smoothed: sentenceBleu(reference, candidate, { ...plain, smooth: 'add-k', smoothValue: 1 }).estimate.value / 100,
      precisions: ORDERS.map((n) => (b.breakdown?.[`precision${n}`] ?? 0) / 100),
      chrf: chrfScore([reference], [candidate]).estimate.value / 100,
      rouge1: rougeN([reference], [candidate], { n: 1 }).estimate.value,
      rouge2: rougeN([reference], [candidate], { n: 2 }).estimate.value,
      rougeL: rougeL([reference], [candidate]).estimate.value,
      wer: wordErrorRate([reference], [candidate]).estimate.value,
      cer: characterErrorRate([reference], [candidate]).estimate.value,
      ter: translationEditRate([reference], [candidate]).estimate.value / 100,
    }
  }, [reference, candidate])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([polygons(scores.precisions.map((p, i) => bar(i + 1, p, 0.6, t.tab0, 'clipped n-gram precision')))], {
        figure: fig,
        x: { label: 'n-gram order n', limits: [0.4, 4.6], ticks: { interval: 1 } },
        y: { label: 'pₙ', limits: [0, 1] },
      }),
    [scores, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Text metrics of one sentence pair"
      purpose="BLEU multiplies clipped n-gram precisions up to n = 4, so one missing 4-gram zeroes a sentence's BLEU while character and recall-based scores give partial credit."
      controls={
        <div className="grid w-full gap-2 md:grid-cols-2">
          <TextInput label="reference" value={reference} onChange={setReference} />
          <TextInput label="candidate" value={candidate} onChange={setCandidate} />
        </div>
      }
      caption="Tokens are whitespace-separated words; chrF uses characters with spaces removed. One missing 4-gram makes sentence BLEU 0 while chrF and ROUGE give partial credit. Try reordering the candidate: TER charges one shift for a moved block, WER charges every word. BLEU, chrF and TER are shown on [0, 1] (omai-engine reports them on 0–100)."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={build} />
        <ReadoutGroups
          groups={[
            {
              title: 'overlap',
              items: [
                { label: 'BLEU', value: fmt(scores.bleu) },
                { label: 'BLEU (add-one)', value: fmt(scores.smoothed) },
                { label: 'chrF₂', value: fmt(scores.chrf) },
                { label: 'ROUGE-1', value: fmt(scores.rouge1) },
                { label: 'ROUGE-2', value: fmt(scores.rouge2) },
                { label: 'ROUGE-L', value: fmt(scores.rougeL) },
              ],
            },
            {
              title: 'edit rates',
              items: [
                { label: 'WER', value: fmt(scores.wer) },
                { label: 'CER', value: fmt(scores.cer) },
                { label: 'TER', value: fmt(scores.ter) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
