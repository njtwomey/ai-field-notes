/**
 * Resampling for imbalanced classes: two overlapping Gaussian classes with a rare positive class (omai `makeBlobs`),
 * resampled by random over- or under-sampling, SMOTE, borderline-SMOTE, ADASYN or Tomek-link cleaning
 * (`omai-engine/learn/preprocessing`), then a logistic regression (`linearModel`, binomial) fitted to the original
 * and to the resampled data, scored on a large held-out sample with the same imbalance (`omai-engine/metrics`).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { makeBlobs } from 'omai-engine/datasets'
import {
  adasyn,
  borderlineSamples,
  borderlineSmote,
  randomOverSampler,
  randomUnderSampler,
  smote,
  tomekLinks,
  type Resampled,
} from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import {
  averagePrecisionScore,
  balancedAccuracyScore,
  precisionScore,
  recallScore,
  rocAucScore,
} from 'omai-engine/metrics'
import { kNearest } from 'omai-engine/numerics/spatial'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { formatNumber } from 'omai-render/theme'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const METHODS = [
  { value: 'none', label: 'none (original data)' },
  { value: 'over', label: 'random over-sampling' },
  { value: 'under', label: 'random under-sampling' },
  { value: 'smote', label: 'SMOTE' },
  { value: 'borderline', label: 'borderline-SMOTE' },
  { value: 'adasyn', label: 'ADASYN' },
  { value: 'tomek', label: 'Tomek-link cleaning' },
] as const
type Method = (typeof METHODS)[number]['value']

const BOX = 4.5
const G = 60
const GRID_X = Array.from({ length: G }, (_, i) => -BOX + (2 * BOX * i) / (G - 1))
/** Grid rows: cell i·G + j is (GRID_X[j], GRID_X[i]). */
const GRID = Array.from({ length: G * G }, (_, cell) => [GRID_X[cell % G], GRID_X[Math.floor(cell / G)]])

type Rows = number[][]
interface Data {
  readonly x: Rows
  readonly y: number[]
}

/** Two unit-variance Gaussian classes d′ apart along x₁ (aifn's gaussians: means (∓d′/2, 0)). */
function classes(path: string, counts: [number, number], separation: number): Data {
  const d = makeBlobs(keyFromPath(0, path), {
    centers: [
      [-separation / 2, 0],
      [separation / 2, 0],
    ],
    counts,
    sd: 1,
  }).data
  return { x: toArray(d.x) as Rows, y: toFlat(d.y) }
}

function resample(method: Method, data: Data, k: number, seed: number): Resampled | null {
  const key = keyFromPath(0, `lab/imbalance/resample/${seed}`)
  switch (method) {
    case 'none':
      return null
    case 'over':
      return randomOverSampler().fitResample(data, { key })
    case 'under':
      return randomUnderSampler().fitResample(data, { key })
    case 'smote':
      return smote({ kNeighbors: k }).fitResample(data, { key })
    case 'borderline':
      return borderlineSmote({ kNeighbors: k }).fitResample(data, { key })
    case 'adasyn':
      return adasyn({ kNeighbors: k }).fitResample(data, { key })
    case 'tomek':
      return tomekLinks().fitResample(data, { key })
  }
}

/** The value after it has stopped changing for `ms` (aifn useComputed mode 'release'). */
function useSettled<T>(value: T, ms = 150): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

const pick = (x: Rows, rows: readonly number[]) => ({ x: rows.map((i) => x[i][0]), y: rows.map((i) => x[i][1]) })

export function ResamplingSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    majority: 400,
    minority: 25,
    separation: 2,
    seed: 1,
    method: 'smote' as Method,
    k: 5,
    l2: 1,
    parents: true as boolean,
    border: false as boolean,
  })
  const { majority, minority, separation, seed, method, k, l2 } = values
  const data = useMemo(
    () => ({
      train: classes(`lab/imbalance/${seed}`, [majority, minority], separation),
      test: classes(`lab/imbalance/${seed}/test`, [20 * majority, 20 * minority], separation),
    }),
    [majority, minority, separation, seed],
  )
  const inputs = useMemo(() => ({ data, method, k, l2, seed }), [data, method, k, l2, seed])
  const settled = useSettled(inputs)
  const result = useMemo(() => {
    const { data: d, method: m, k: kk, l2: penalty, seed: s } = settled
    const r = resample(m, d.train, kk, s)
    const fitOn = (x: Rows, y: number[]) => linearModel({ family: 'binomial', alpha: penalty }).fit({ x, y })
    const base = fitOn(d.train.x, d.train.y)
    const model = r ? fitOn(toArray(r.x) as Rows, toFlat(r.y)) : base
    const yTest = d.test.y
    const proba = (fitted: typeof base, x: Rows) => {
      const predict = fitted.predictProba
      if (predict === undefined) throw new Error('the binomial linear model has no predictProba')
      return (toArray(predict(x)) as Rows).map((row) => row[1])
    }
    const score = (fitted: typeof base) => {
      const p = proba(fitted, d.test.x)
      const decided = p.map((v) => (v > 0.5 ? 1 : 0))
      return {
        recall: recallScore(yTest, decided, { zeroDivision: 0 }).estimate.value,
        precision: precisionScore(yTest, decided, { zeroDivision: 0 }).estimate.value,
        balanced: balancedAccuracyScore(yTest, decided).estimate.value,
        auroc: rocAucScore(yTest, p).estimate.value,
        ap: averagePrecisionScore(yTest, p).estimate.value,
      }
    }
    const field = (fitted: typeof base) => {
      const p = proba(fitted, GRID)
      return Array.from({ length: G }, (_, i) => p.slice(i * G, (i + 1) * G))
    }
    return { r, before: score(base), after: score(model), field: field(model), baseField: field(base), train: d.train }
  }, [settled])
  const { r, before, after, field, baseField, train } = result
  const stale = settled !== inputs
  const X = train.x
  const Y = train.y
  const kept = useMemo(() => (r ? new Set(Array.from(r.indices).filter((i) => i >= 0)) : null), [r])
  const rowsOf = (c: number) => Y.flatMap((v, i) => (v === c ? [i] : []))
  const majorityRows = rowsOf(0)
  const minorityRows = rowsOf(1)
  const removed = kept ? Y.flatMap((_, i) => (kept.has(i) ? [] : [i])) : []
  const synthetic = useMemo(() => {
    if (!r?.synthetic) return null
    const RX = toArray(r.x) as Rows
    const { base, neighbour } = r.synthetic
    const n0 = RX.length - base.length
    const pts = { x: [] as number[], y: [] as number[] }
    const seg = { x: [] as number[], y: [] as number[] }
    for (let s = 0; s < base.length; s++) {
      pts.x.push(RX[n0 + s][0])
      pts.y.push(RX[n0 + s][1])
      if (s < 150) {
        const b = X[base[s]]
        const nb = X[neighbour[s]]
        seg.x.push(b[0], nb[0], Number.NaN)
        seg.y.push(b[1], nb[1], Number.NaN)
      }
    }
    return { pts, seg }
  }, [r, X])
  const border = useMemo(() => {
    if (!values.border) return null
    const m = 10
    const danger = borderlineSamples(X, Y, 1, m)
    // Noise: minority points all of whose m nearest neighbours are in the other class.
    const nb = toArray(kNearest(X, undefined, m, { excludeSelf: true }).indices) as Rows
    const noise = minorityRows.filter((i) => nb[i].every((j) => Y[j] !== 1))
    return { danger, noise }
  }, [X, Y, minorityRows, values.border])
  const counts = r
    ? [0, 1].map((c) => toFlat(r.y).filter((v) => v === c).length)
    : [train.y.length - minorityRows.length, minorityRows.length]
  const minorityShown = pick(X, kept ? minorityRows.filter((i) => kept.has(i)) : minorityRows)
  const majorityShown = pick(X, kept ? majorityRows.filter((i) => kept.has(i)) : majorityRows)
  const axes = { x: { label: 'x₁', limits: [-BOX, BOX] as const }, y: { label: 'x₂', limits: [-BOX, BOX] as const } }
  const buildData = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = [
        { name: 'majority', ...majorityShown, colour: slot(t, 0), size: 4, opacity: 0.7 },
        { name: 'minority', ...minorityShown, colour: slot(t, 1), size: 6 },
      ]
      if (removed.length)
        sets.push({ name: 'removed', ...pick(X, removed), colour: t.muted, symbol: 'diamond', size: 7 })
      if (synthetic && synthetic.pts.x.length)
        sets.push({ name: 'synthetic', ...synthetic.pts, colour: slot(t, 1), symbol: 'triangle', size: 5 })
      if (border?.danger.length)
        sets.push({ name: 'danger', ...pick(X, border.danger), colour: t.fg, symbol: 'rect', size: 9 })
      if (border?.noise.length)
        sets.push({ name: 'noise', ...pick(X, border.noise), colour: t.fg, symbol: 'triangle', size: 9 })
      return cartesian(
        [
          ...(synthetic && values.parents && synthetic.seg.x.length
            ? [lines([{ name: 'parents', ...synthetic.seg, colour: t.muted, width: 0.6 }])]
            : []),
          points(sets),
        ],
        { figure: fig, aspect: 'equal', title: 'training data after resampling', ...axes },
      )
    },
    [majorityShown, minorityShown, removed, synthetic, border, values.parents, X, t],
  )
  const surface = useMemo(
    () => heatmap(field, { x: GRID_X, y: GRID_X, ramp: 'blues', range: [0, 1], label: 'P(minority)', opacity: 0.75 }),
    [field],
  )
  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          contours(field, { x: GRID_X, y: GRID_X, levels: [0.5], colour: t.fg, labels: false }),
          contours(baseField, { x: GRID_X, y: GRID_X, levels: [0.5], colour: slot(t, 2), labels: false }),
          points([{ name: 'minority', ...minorityShown, colour: slot(t, 1), size: 4 }]),
        ],
        { figure: fig, aspect: 'equal', title: 'P(minority | x): resampled fit and the original boundary', ...axes },
      ),
    [surface, field, baseField, minorityShown, t],
  )
  const metric = (label: string, key: keyof typeof before) => ({
    label,
    value: `${fmt(before[key])} → ${fmt(after[key])}`,
  })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Resampling a rare class"
      purpose="Over-sampling and SMOTE add minority points and under-sampling removes majority ones, which moves a classifier's boundary towards the majority class: recall of the rare class rises and precision falls, while the ranking measures (AUROC, average precision) barely move, because resampling mostly shifts the threshold."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <NumberField
              label="majority points"
              value={majority}
              onChange={(v) => set({ majority: v })}
              min={10}
              max={5000}
              integer
              ladder={[200, 400, 1000]}
            />
            <NumberField
              label="minority points"
              value={minority}
              onChange={(v) => set({ minority: v })}
              min={2}
              max={2000}
              integer
              ladder={[10, 25, 50, 100]}
            />
            <NumberField
              label="class separation d′"
              value={separation}
              onChange={(v) => set({ separation: v })}
              min={0.5}
              max={5}
              step={0.1}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={9999} integer />
          </ControlPanel>
          <ControlPanel title="2 · resampling" columns={3}>
            <Select label="method" value={method} options={METHODS} onChange={(m) => set({ method: m })} />
            <NumberField
              label="neighbours k (SMOTE family)"
              value={k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={30}
              integer
              ladder={[1, 3, 5, 10]}
            />
            <NumberField
              label="logistic L2 penalty"
              value={l2}
              onChange={(v) => set({ l2: v })}
              min={0}
              ladder={[0, 0.1, 1, 10]}
            />
          </ControlPanel>
          <ControlPanel title="3 · show" columns={2}>
            <Toggle label="segments to the parents" value={values.parents} onChange={(v) => set({ parents: v })} />
            <Toggle label="borderline status" value={values.border} onChange={(v) => set({ border: v })} />
          </ControlPanel>
        </div>
      }
      caption="Two unit-variance Gaussian classes d′ apart (omai makeBlobs); the resampler of the method row is applied to the training set and a binomial linearModel is fitted to it. Left: the training data after resampling, majority (slot 0) and minority (slot 1) points, synthetic points (their own marker) with segments to their two parents (the first 150), removed points in grey, and optionally the borderline status of minority points (danger and noise, ink markers). Right: P(minority | x) of the resampled fit with its ½ contour (ink) and the original fit's ½ contour (coloured line). Scores are on a held-out sample twenty times larger with the same imbalance, at threshold ½."
    >
      <div className="flex flex-col gap-3" style={{ opacity: stale ? 0.6 : 1, transition: 'opacity 150ms' }}>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart square build={buildData} />
          <ResponsiveChart square build={buildField} />
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <div>
            <div className="mb-1 text-xs font-medium text-muted-foreground">training counts (majority / minority)</div>
            <Readouts
              items={[
                { label: 'before', value: `${train.y.length - minorityRows.length} / ${minorityRows.length}` },
                { label: 'after', value: `${counts[0]} / ${counts[1]}` },
                { label: 'synthetic', value: String(r?.synthetic?.base.length ?? 0) },
                { label: 'removed', value: String(removed.length) },
              ]}
            />
          </div>
          <div>
            <div className="mb-1 text-xs font-medium text-muted-foreground">held-out, original → resampled fit</div>
            <Readouts
              items={[
                metric('minority recall', 'recall'),
                metric('precision', 'precision'),
                metric('balanced accuracy', 'balanced'),
                metric('AUROC', 'auroc'),
                metric('average precision', 'ap'),
              ]}
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
