import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gaussianClasses } from 'omai-engine/datasets'
import { linearModel } from 'omai-engine/linear'
import {
  adasyn,
  borderlineSmote,
  randomOverSampler,
  randomUnderSampler,
  type Resampled,
  smote,
  tomekLinks,
} from 'omai-engine/learn/preprocessing'
import {
  averagePrecisionScore,
  balancedAccuracyScore,
  precisionScore,
  recallScore,
  rocAucScore,
} from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, toFlat } from 'omai-engine/tensor'

type Method = 'none' | 'smote' | 'borderline' | 'adasyn' | 'over' | 'under' | 'tomek'

const METHODS: { value: Method; label: string }[] = [
  { value: 'none', label: 'None (original uncorrected data)' },
  { value: 'smote', label: 'SMOTE' },
  { value: 'borderline', label: 'Borderline-SMOTE' },
  { value: 'adasyn', label: 'ADASYN' },
  { value: 'over', label: 'Random over-sampling' },
  { value: 'under', label: 'Random under-sampling' },
  { value: 'tomek', label: 'Tomek-link cleaning' },
]

const BOX = 4.5
const G = 50
const GRID_X = Array.from({ length: G }, (_, i) => -BOX + (2 * BOX * i) / (G - 1))
const GRID = fromStorage(
  Float64Array.from({ length: G * G * 2 }, (_, k) => {
    const cell = k >> 1
    return k % 2 === 0 ? GRID_X[cell % G] : GRID_X[Math.floor(cell / G)]
  }),
  [G * G, 2],
  'float64',
)
const MAJORITY = 400

/** Two-feature rows, row-major, with their 0/1 labels. */
type Rows = { x: Float64Array; y: number[] }

/** The resampled training rows: for each row its source row (-1 if synthetic), and each synthetic row's two parents. */
type Resampling = Rows & { origin: ArrayLike<number>; base: readonly number[]; neighbour: readonly number[] }

const asTensor = (x: Float64Array) => fromStorage(x, [x.length / 2, 2], 'float64')

/** Two Gaussian classes with identity covariance, means d′ apart along x₁, class 0 rows first. */
function twoClasses(path: string, counts: [number, number], separation: number): Rows {
  const d = gaussianClasses(keyFromPath(0, 'does-smote-help', path), {
    means: [
      [-1, 0],
      [1, 0],
    ],
    separation,
    n: counts,
    shuffle: false,
  }).data
  return { x: Float64Array.from(toFlat(d.x)), y: Array.from(toFlat(d.y)) }
}

function resample(method: Method, data: Rows, k: number): Resampling | null {
  const resampled = (r: Resampled): Resampling => ({
    x: Float64Array.from(toFlat(r.x)),
    y: Array.from(toFlat(r.y)),
    origin: r.indices,
    // The SMOTE family records each synthetic row's parents, which the segments draw.
    base: r.synthetic ? Array.from(r.synthetic.base) : [],
    neighbour: r.synthetic ? Array.from(r.synthetic.neighbour) : [],
  })
  const learn = { x: asTensor(data.x), y: data.y }
  const fit = { key: keyFromPath(0, 'resample-stream') }
  switch (method) {
    case 'none':
      return null
    case 'over':
      return resampled(randomOverSampler().fitResample(learn, fit))
    case 'under':
      return resampled(randomUnderSampler().fitResample(learn, fit))
    case 'smote':
      return resampled(smote({ kNeighbors: k }).fitResample(learn, fit))
    case 'borderline':
      return resampled(borderlineSmote({ kNeighbors: k }).fitResample(learn, fit))
    case 'adasyn':
      return resampled(adasyn({ kNeighbors: k }).fitResample(learn, fit))
    case 'tomek':
      return resampled(tomekLinks().fitResample(learn))
  }
}

const pick = (x: Float64Array, rows: readonly number[]) => ({
  x: rows.map((i) => x[2 * i]),
  y: rows.map((i) => x[2 * i + 1]),
})

export function DoesSmoteHelpExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ method: 'smote' as Method, minorityCount: 25, separation: 2.0 })
  const { method, minorityCount, separation } = values

  const data = useMemo(
    () => ({
      train: twoClasses('train', [MAJORITY, minorityCount], separation),
      test: twoClasses('test', [20 * MAJORITY, 20 * minorityCount], separation),
    }),
    [minorityCount, separation],
  )

  const { r, before, after, field, baseField } = useMemo(() => {
    const res = resample(method, data.train, 5)

    // An L2 penalty of 1 on the summed log loss is alpha = 1 / n on the mean.
    const fitOn = (rows: Rows) =>
      linearModel({ family: 'binomial', alpha: 1 / rows.y.length }).fit({ x: asTensor(rows.x), y: rows.y })
    const base = fitOn(data.train)
    const model = res ? fitOn(res) : base

    const yTest = data.test.y
    const testX = asTensor(data.test.x)

    const score = (m: typeof base) => {
      const p = toFlat(m.predict(testX))
      const decided = Array.from(p, (v) => (v > 0.5 ? 1 : 0))
      return {
        recall: recallScore(yTest, decided, { posLabel: 1, zeroDivision: 0 }).estimate.value,
        precision: precisionScore(yTest, decided, { posLabel: 1, zeroDivision: 0 }).estimate.value,
        balanced: balancedAccuracyScore(yTest, decided).estimate.value,
        auroc: rocAucScore(yTest, p).estimate.value,
        ap: averagePrecisionScore(yTest, p).estimate.value,
      }
    }

    const computeField = (m: typeof base) => {
      const p = toFlat(m.predict(GRID))
      return Array.from({ length: G }, (_, i): number[] => Array.from(p.slice(i * G, (i + 1) * G)))
    }

    return {
      r: res,
      before: score(base),
      after: score(model),
      field: computeField(model),
      baseField: computeField(base),
    }
  }, [data, method])

  const X = data.train.x
  const Y = data.train.y
  const shown = useMemo(() => {
    const kept = r ? new Set(Array.from(r.origin).filter((i) => i >= 0)) : null
    const rowsOf = (c: number) => Y.flatMap((v, i) => (v === c && (kept === null || kept.has(i)) ? [i] : []))
    return { majority: pick(X, rowsOf(0)), minority: pick(X, rowsOf(1)) }
  }, [r, X, Y])

  const synthetic = useMemo(() => {
    if (!r) return null
    const RX = r.x
    const n0 = r.origin.length - r.base.length
    const pts = { x: [] as number[], y: [] as number[] }
    const segs = { x: [] as number[], y: [] as number[] }
    for (let s = 0; s < r.base.length; s++) {
      pts.x.push(RX[2 * (n0 + s)])
      pts.y.push(RX[2 * (n0 + s) + 1])
      if (s < 120) {
        const b = r.base[s]
        const nb = r.neighbour[s]
        segs.x.push(X[2 * b], X[2 * nb], Number.NaN)
        segs.y.push(X[2 * b + 1], X[2 * nb + 1], Number.NaN)
      }
    }
    return { pts, segs }
  }, [r, X])

  const surface = useMemo(
    () =>
      heatmap(field, {
        x: GRID_X,
        y: GRID_X,
        ramp: palette.sequential,
        range: [0, 1],
        label: 'P(minority)',
        opacity: 0.7,
      }),
    [field],
  )

  const axes = (fig: Figure, title: string) => ({
    figure: fig,
    title,
    aspect: 'equal' as const,
    x: { label: 'feature $x_1$', limits: [-BOX, BOX] as [number, number] },
    y: { label: 'feature $x_2$', limits: [-BOX, BOX] as [number, number] },
  })

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'Majority class (0)', x: shown.majority.x, y: shown.majority.y, colour: t.tab0 },
            { name: 'Minority class (1)', x: shown.minority.x, y: shown.minority.y, colour: t.tab1, size: 6 },
          ]),
          ...(synthetic && synthetic.segs.x.length > 0
            ? [lines([{ ...synthetic.segs, colour: t.muted, width: 0.5, opacity: 0.7 }])]
            : []),
          ...(synthetic && synthetic.pts.x.length > 0
            ? [points([{ name: 'Synthetic samples', x: synthetic.pts.x, y: synthetic.pts.y, colour: t.tab2, size: 5 }])]
            : []),
        ],
        axes(fig, 'Resampled training data'),
      ),
    [shown, synthetic, t],
  )

  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          contours(baseField, {
            x: GRID_X,
            y: GRID_X,
            levels: [0.5],
            labels: false,
            colour: t.tab1,
            name: 'uncorrected boundary',
          }),
          contours(field, {
            x: GRID_X,
            y: GRID_X,
            levels: [0.5],
            labels: false,
            colour: t.tab3,
            dash: 'dashed',
            name: 'resampled boundary',
          }),
          points([
            { name: 'Minority observations', x: shown.minority.x, y: shown.minority.y, colour: t.tab1, size: 4 },
          ]),
        ],
        axes(fig, 'Predicted $P(\\text{minority} \\mid x)$ and decision boundaries'),
      ),
    [surface, baseField, field, shown, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What resampling changes in a logistic fit"
      purpose="Evaluate whether synthetic resampling or class rebalancing improves classification discrimination or merely shifts the operating decision threshold."
      caption="Left: the training data after resampling: majority class blue, minority class orange, synthetic points green, each on a grey segment between the two minority points it was drawn from. Right: the resampled logistic fit's $P(\text{minority} \mid x)$ (shading) and its 0.5 boundary (amber, dashed), with the boundary of the fit to the original data (orange, solid) and the minority points. The readouts compare the two fits on a test sample: resampling raises minority recall and lowers precision, while the ranking metrics (AUROC and average precision) barely change, because rebalancing mostly shifts the threshold of an uncalibrated model."
      controls={
        <>
          <Select label="Resampling technique" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="Minority sample size (400 majority)"
            value={minorityCount}
            onChange={(v) => set({ minorityCount: v })}
            min={10}
            max={80}
            step={5}
            integer
          />
          <NumberField
            label="Class separation $d'$"
            value={separation}
            onChange={(v) => set({ separation: v })}
            min={1.0}
            max={3.5}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'Minority Recall', value: `${formatNumber(before.recall)} → ${formatNumber(after.recall)}` },
        { label: 'Precision', value: `${formatNumber(before.precision)} → ${formatNumber(after.precision)}` },
        { label: 'AUROC (Ranking)', value: `${formatNumber(before.auroc)} → ${formatNumber(after.auroc)}` },
        { label: 'Avg Precision (PR)', value: `${formatNumber(before.ap)} → ${formatNumber(after.ap)}` },
        { label: 'Balanced Acc', value: `${formatNumber(before.balanced)} → ${formatNumber(after.balanced)}` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildData} />
        <ResponsiveChart className="min-w-0" square build={buildField} />
      </div>
    </FigureFrame>
  )
}
