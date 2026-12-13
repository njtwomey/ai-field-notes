/**
 * Showcase: anomaly detection compared. Two-dimensional data with planted anomalies (`plantedAnomalies`); one detector
 * (`anomalyScores`, composed from omai-engine's anomaly, svm, covariance and decomposition estimators) scores the points
 * and a grid in a worker, and `compareDetectors` ranks every detector by AUROC and average precision there too. The
 * threshold is the share of points flagged, set in its field or by dragging it on the score histogram (`quantileThreshold`);
 * precision and recall at it and the precision–recall curve come from omai-engine's metrics.
 */
import { useCallback, useMemo, useState } from 'react'
import { quantileThreshold } from 'omai-engine/anomaly'
import { f1Score, precisionRecallCurve, precisionScore, recallScore } from 'omai-engine/metrics'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, histogram, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'
import type { AnomalyTask } from './compare.worker'
import {
  ANOMALY_SHAPES,
  type AnomalyScores,
  type AnomalyShape,
  type DetectorComparison,
  type DetectorKind,
  DETECTORS,
  plantedAnomalies,
} from './detectors'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const BOX: [number, number] = [-2.6, 2.6]
const G = 48
const AXIS = Array.from({ length: G }, (_, i) => BOX[0] + ((BOX[1] - BOX[0]) * i) / (G - 1))
const GRID = AXIS.flatMap((y) => AXIS.map((x) => [x, y]))
const SHORT = ['IF', 'LOF', 'k-NN', 'OCSVM', 'SVDD', 'Mahal.', 'MCD', 'PCA', 'ensemble']
const SHAPE_OPTIONS = ANOMALY_SHAPES.map((value) => ({ value, label: value }))
const DETECTOR_OPTIONS = DETECTORS.map((d) => ({ value: d.kind, label: d.name }))
const createWorker = () => new Worker(new URL('./compare.worker.ts', import.meta.url), { type: 'module' })

/** The last finished result of a job, kept while a new one runs (React's derived-state pattern). */
function useLast<R>(result: R | undefined): R | undefined {
  const [last, setLast] = useState<R | undefined>(result)
  if (result !== undefined && result !== last) setLast(result)
  return result ?? last
}

export function AnomalyComparison() {
  const t = useTokens()
  const { values, set } = useParams({
    shape: 'clusters' as AnomalyShape,
    n: 300,
    contamination: 0.05,
    seed: 1,
    kind: 'isolation-forest' as DetectorKind,
    k: 10,
    nu: 0.1,
    gamma: 1,
    components: 1,
    risk: 0.05,
  })
  const { shape, n, contamination, seed, kind, risk } = values
  const data = useMemo(() => plantedAnomalies(seed, { shape, n, contamination }), [shape, n, contamination, seed])
  const { x: X, y } = data
  const options = useMemo(
    () => ({ k: values.k, nu: values.nu, gamma: values.gamma, components: values.components, seed: 1 }),
    [values.k, values.nu, values.gamma, values.components],
  )
  const fitJob = useJob<AnomalyScores>({
    inputs: [data, kind, options],
    stages: [
      workerStage<unknown, AnomalyScores>({
        name: 'scoring',
        createWorker,
        input: (): AnomalyTask => ({ task: 'scores', kind, x: X, grid: GRID, options }),
      }),
    ],
  })
  const allJob = useJob<DetectorComparison[]>({
    inputs: [data, options],
    stages: [
      workerStage<unknown, DetectorComparison[]>({
        name: 'comparing',
        createWorker,
        input: (): AnomalyTask => ({ task: 'compare', x: X, y, options }),
      }),
    ],
  })
  // The scores shown belong to the current data and detector; the comparison may lag (faded) while it reruns.
  const scores = fitJob.phase === 'done' ? (fitJob.result ?? null) : null
  const all = useLast(allJob.result)
  const allStale = allJob.phase !== 'done'
  const threshold = useMemo(() => (scores ? quantileThreshold(scores.train, 1 - risk) : Number.NaN), [scores, risk])
  const field = useMemo(
    () => (scores?.queries ? AXIS.map((_, r) => scores.queries!.slice(r * G, (r + 1) * G)) : null),
    [scores],
  )
  const flagged = useMemo(() => (scores ? scores.train.map((s) => (s > threshold ? 1 : 0)) : null), [scores, threshold])
  const pr = useMemo(() => {
    if (!scores) return null
    const c = precisionRecallCurve(y, scores.train)
    return { recall: Array.from(toFlat(c.recall)), precision: Array.from(toFlat(c.precision)) }
  }, [scores, y])
  const at = flagged
    ? {
        p: precisionScore(y, flagged).estimate.value,
        r: recallScore(y, flagged).estimate.value,
        f: f1Score(y, flagged).estimate.value,
        count: flagged.reduce<number>((a, b) => a + b, 0),
      }
    : null
  // The training scores of inliers and anomalies as two histograms on shared bins.
  const hist = useMemo(() => {
    if (!scores) return null
    const s = scores.train
    const lo = Math.min(...s)
    const hi = Math.max(...s)
    const B = 30
    const w = (hi - lo) / B || 1
    const edges = Array.from({ length: B + 1 }, (_, b) => lo + b * w)
    return {
      edges,
      inliers: s.filter((_, i) => y[i] === 0),
      anomalies: s.filter((_, i) => y[i] === 1),
      lo,
      hi: lo + B * w,
    }
  }, [scores, y])
  // Dragging the threshold on the histogram sets the share of training scores above it.
  const setThreshold = (v: number) => {
    if (!scores) return
    const above = scores.train.filter((s) => s > v).length / scores.train.length
    set({ risk: Math.min(0.99, Math.max(0.001, above)) })
  }
  const name = DETECTORS.find((d) => d.kind === kind)?.name ?? kind
  const pending = !scores ? 'fitting…' : undefined
  const mine = all?.find((c) => c.kind === kind)
  const planted = y.reduce((a, b) => a + b, 0)

  const buildField = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = []
      for (const c of [0, 1])
        for (const f of [0, 1]) {
          const idx = X.flatMap((_, i) => (y[i] === c && (flagged?.[i] ?? 0) === f ? [i] : []))
          if (!idx.length) continue
          sets.push({
            name: `${c ? 'planted anomaly' : 'inlier'}, ${f ? 'flagged' : 'below the threshold'}`,
            x: idx.map((i) => X[i][0]),
            y: idx.map((i) => X[i][1]),
            colour: c ? t.tab1 : t.tab0,
            symbol: f ? 'rect' : 'circle',
            size: 7,
          })
        }
      return cartesian(
        [
          ...(field
            ? [
                heatmap(field, { x: AXIS, y: AXIS, ramp: 'blues', label: 'anomaly score', opacity: 0.7 }),
                ...(Number.isFinite(threshold)
                  ? [
                      contours(field, {
                        x: AXIS,
                        y: AXIS,
                        levels: [threshold],
                        colour: t.fg,
                        width: 1.5,
                        labels: false,
                      }),
                    ]
                  : []),
              ]
            : []),
          points(sets),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: BOX }, y: { label: 'x₂', limits: BOX } },
      )
    },
    [X, y, flagged, field, threshold, t],
  )
  const buildHist = useCallback(
    (fig: Figure) =>
      cartesian(
        hist
          ? [
              histogram(hist.inliers, { bins: hist.edges, name: 'inliers', colour: t.tab0, opacity: 0.75 }),
              ...(hist.anomalies.length
                ? [
                    histogram(hist.anomalies, {
                      bins: hist.edges,
                      name: 'planted anomalies',
                      colour: t.tab1,
                      opacity: 0.75,
                    }),
                  ]
                : []),
            ]
          : [lines([{ x: [0, 1], y: [0, 0], colour: t.muted }])],
        {
          figure: fig,
          x: { label: 'anomaly score', limits: hist ? [hist.lo, hist.hi] : [0, 1] },
          y: { label: 'points', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [hist, t],
  )
  const buildPr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            pr
              ? [{ name: 'precision–recall', x: pr.recall, y: pr.precision, colour: t.tab2 }]
              : [{ x: [0, 1], y: [0, 0], colour: t.muted }],
          ),
          ...(at
            ? [points([{ name: 'at the threshold', x: [at.r], y: [at.p], colour: t.fg, symbol: 'diamond', size: 12 }])]
            : []),
        ],
        { figure: fig, x: { label: 'recall', limits: [0, 1.02] }, y: { label: 'precision', limits: [0, 1.02] } },
      ),
    [pr, at, t],
  )
  const buildBars = useCallback(
    (fig: Figure) => {
      const idx = DETECTORS.map((_, i) => i)
      const fade = allStale ? 0.4 : 0.85
      return cartesian(
        all
          ? [
              histogram(
                idx.map((i) => i - 0.2),
                {
                  bins: idx.flatMap((i) => [i - 0.39, i - 0.01]),
                  weights: all.map((c) => c.auroc),
                  name: 'AUROC',
                  colour: t.tab3,
                  opacity: fade,
                },
              ),
              histogram(
                idx.map((i) => i + 0.2),
                {
                  bins: idx.flatMap((i) => [i + 0.01, i + 0.39]),
                  weights: all.map((c) => c.averagePrecision),
                  name: 'average precision',
                  colour: t.tab4,
                  opacity: fade,
                },
              ),
              points([
                {
                  name: 'chosen',
                  x: [DETECTORS.findIndex((d) => d.kind === kind)],
                  y: [1.0],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 10,
                },
              ]),
            ]
          : [lines([{ x: [-0.5, 8.5], y: [0, 0], colour: t.muted }])],
        {
          figure: fig,
          x: {
            label: 'detector',
            limits: [-0.5, DETECTORS.length - 0.5],
            format: (v: number) => SHORT[v] ?? '',
            ticks: { interval: 1 },
          },
          y: { label: 'AUROC / average precision', limits: [0, 1.02] },
        },
      )
    },
    [all, allStale, kind, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Anomaly detection compared"
      purpose="Each detector turns 'unlike the rest' into a score: distance to neighbours, local density, isolation depth, a kernel boundary, a robust Gaussian or a subspace. Which one finds the planted anomalies depends on the shape of the inliers."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <Select label="inliers" value={shape} options={SHAPE_OPTIONS} onChange={(v) => set({ shape: v })} />
            <NumberField
              label="points"
              value={n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={2000}
              step={1}
              integer
              ladder={[150, 300, 600]}
            />
            <NumberField
              label="share of anomalies"
              value={contamination}
              onChange={(v) => set({ contamination: v })}
              min={0}
              max={0.4}
              step={0.01}
              ladder={[0.02, 0.05, 0.1]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · detector" columns={3}>
            <Select label="detector" value={kind} options={DETECTOR_OPTIONS} onChange={(v) => set({ kind: v })} />
            <NumberField
              label="neighbours (k-NN, LOF)"
              value={values.k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={100}
              step={1}
              integer
              ladder={[5, 10, 20]}
            />
            <NumberField
              label="ν (one-class SVM, SVDD)"
              value={values.nu}
              onChange={(v) => set({ nu: v })}
              min={0.01}
              max={1}
              step={0.01}
              ladder={[0.05, 0.1, 0.2]}
            />
            <NumberField
              label="kernel γ"
              value={values.gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.01}
              max={100}
              step={0.01}
              ladder={[0.3, 1, 3]}
            />
            <NumberField
              label="components (PCA)"
              value={values.components}
              onChange={(v) => set({ components: v })}
              min={1}
              max={2}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="3 · threshold" columns={2}>
            <NumberField
              label="share of points flagged"
              value={risk}
              onChange={(v) => set({ risk: v })}
              min={0.001}
              max={0.99}
              step={0.001}
              ladder={[0.02, 0.05, 0.1]}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'threshold', value: f3(threshold) },
        { label: 'flagged', value: at ? `${at.count} of ${n}` : '—' },
        { label: 'precision', value: f3(at?.p) },
        { label: 'recall', value: f3(at?.r) },
        { label: 'F1', value: f3(at?.f) },
        { label: 'AUROC', value: f3(mine?.auroc) },
        { label: 'average precision', value: f3(mine?.averagePrecision) },
        { label: 'planted anomalies', value: String(planted) },
        ...(!scores || allStale ? [{ label: 'computing', value: <span aria-busy="true">in a worker…</span> }] : []),
      ]}
      caption={
        <>
          Inliers ({shape}) with planted anomalies scored by {name}. Top left: the score field over the plane (blue
          ramp; higher is more anomalous) with the boundary at the threshold, the inliers (blue) and the planted
          anomalies (orange), squares where the threshold flags them. Top right: the training scores of inliers and
          anomalies; drag the threshold line, or set the share flagged in its field. Bottom left: the precision–recall
          curve of the scores with the operating point at the threshold. Bottom right: every detector&apos;s AUROC and
          average precision on the same data, the chosen one marked.
        </>
      }
    >
      <div className="flex flex-col gap-2">
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <div>
            <p className="text-center text-xs text-muted-foreground">{pending ?? `${name}: the score field`}</p>
            <ResponsiveChart aspect={360 / 330} build={buildField} />
          </div>
          <div>
            <p className="text-center text-xs text-muted-foreground">{pending ?? 'training scores'}</p>
            <ResponsiveChart
              aspect={360 / 330}
              build={buildHist}
              overlay={
                hist && Number.isFinite(threshold) ? (
                  <DraggableLine
                    axis="x"
                    value={threshold}
                    min={hist.lo}
                    max={hist.hi}
                    label={`threshold ${f3(threshold)}`}
                    onChange={setThreshold}
                  />
                ) : undefined
              }
            />
          </div>
        </div>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <div>
            <p className="text-center text-xs text-muted-foreground">{pending ?? 'precision against recall'}</p>
            <ResponsiveChart aspect={360 / 220} build={buildPr} />
          </div>
          <div>
            <p className="text-center text-xs text-muted-foreground">
              {all ? 'every detector on this data' : 'comparing…'}
            </p>
            <ResponsiveChart aspect={360 / 220} build={buildBars} />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
