import { useCallback, useMemo } from 'react'
import type { Verbs } from 'omai-engine/learn'
import { linspace, tensor, toFlat, type Tensor } from 'omai-engine/tensor'
import { cartesian, decisionRegions, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, Readouts, ResponsiveChart, useTokens, type ReadoutItem } from 'omai-render/react'
import type { Vec2 } from '@lab/kit/plot/data'
import { classColour } from './ClassLegend'
import { formatValue } from './format'

/**
 * A fitted classifier on two features: an omai-engine estimator's fitted value (`predict`, and `predictProba` with
 * its columns in the order of `classes` when it has one), or any object with the same verbs.
 */
export type DecisionModel = Required<Pick<Verbs, 'predict'>> &
  Pick<Verbs, 'predictProba'> & {
    readonly classes?: readonly number[]
  }

export type DecisionRegionPanelProps = {
  model: DecisionModel
  /** Training data: inputs [n, 2] and labels [n] (classes 0…K−1). */
  data: { x: Tensor; y: Tensor }
  /** Class names for the legend and readouts. */
  classNames?: readonly string[]
  /** The plotted ranges (default: the data's, padded by 10%). */
  xRange?: [number, number]
  yRange?: [number, number]
  /** Grid cells per axis (default 90). */
  resolution?: number
  /** A query point, drawn as a draggable point; dragging it calls `onQuery`. */
  query?: Vec2
  onQuery?: (p: Vec2) => void
  /** Extra layers over the regions, e.g. the query's neighbours or the support vectors. */
  layers?: readonly Layer[]
  /** Readouts about the query supplied by the specimen (shown before the generic ones). */
  queryReadouts?: readonly ReadoutItem[]
  xLabel?: string
  yLabel?: string
  /** Ink lines where the decided class changes (the argmax boundaries); default true. */
  boundary?: boolean
}

function padded(v: number[], pad = 0.1): [number, number] {
  let lo = Number.POSITIVE_INFINITY
  let hi = Number.NEGATIVE_INFINITY
  for (const u of v) {
    lo = Math.min(lo, u)
    hi = Math.max(hi, u)
  }
  const p = pad * (hi - lo || 1)
  return [lo - p, hi + p]
}

/**
 * A 2-D classifier's decision regions: the model's decisions on a grid (one colour per class, the class colours of
 * the data views), the training points by class, and an optional draggable query point with its prediction (and class
 * probabilities when the model has `predictProba`).
 */
export function DecisionRegionPanel({
  model,
  data,
  classNames,
  xRange,
  yRange,
  resolution = 90,
  query,
  onQuery,
  layers,
  queryReadouts,
  xLabel = 'x₀',
  yLabel = 'x₁',
  boundary = true,
}: DecisionRegionPanelProps) {
  const t = useTokens()
  const cols = useMemo(() => {
    const flat = toFlat(data.x)
    return { x0: flat.filter((_, i) => i % 2 === 0), x1: flat.filter((_, i) => i % 2 === 1) }
  }, [data.x])
  const xr = useMemo(() => xRange ?? padded(cols.x0), [xRange, cols])
  const yr = useMemo(() => yRange ?? padded(cols.x1), [yRange, cols])
  const labels = useMemo(() => toFlat(data.y), [data.y])
  const K = useMemo(() => Math.max(2, model.classes?.length ?? 0, ...labels.map((l) => l + 1)), [labels, model.classes])
  const names = classNames ?? Array.from({ length: K }, (_, k) => `class ${k}`)
  const colours = useMemo(() => Array.from({ length: K }, (_, k) => classColour(t, k)), [K, t])
  // The decision on a grid: row i at y[i] (row 0 at the bottom), one indicator grid per class.
  const regions = useMemo(() => {
    const gx = toFlat(linspace(xr[0], xr[1], resolution))
    const gy = toFlat(linspace(yr[0], yr[1], resolution))
    const pts: number[][] = []
    for (const y of gy) for (const x of gx) pts.push([x, y])
    const decided = toFlat(model.predict(tensor(pts)))
    const onehot = Array.from({ length: K }, (_, k) =>
      Array.from({ length: gy.length }, (_, i) =>
        Array.from({ length: gx.length }, (_, j) => (decided[i * gx.length + j] === k ? 1 : 0)),
      ),
    )
    return { gx, gy, onehot }
  }, [model, xr, yr, resolution, K])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          decisionRegions(regions.onehot, {
            x: regions.gx,
            y: regions.gy,
            colours,
            confidence: false,
            boundaries: boundary,
            opacity: 0.35,
          }),
          points(
            names
              .map((name, k) => ({
                name,
                x: cols.x0.filter((_, i) => labels[i] === k),
                y: cols.x1.filter((_, i) => labels[i] === k),
                colour: colours[k] ?? t.fg,
                size: 6,
              }))
              .filter((s) => s.x.length > 0),
          ),
          ...(layers ?? []),
        ],
        { figure: fig, x: { label: xLabel, limits: xr }, y: { label: yLabel, limits: yr }, aspect: 'equal' },
      ),
    [regions, colours, boundary, names, cols, labels, layers, xLabel, yLabel, xr, yr, t],
  )
  const prediction = useMemo(() => {
    if (!query) return null
    const q = tensor([[query[0], query[1]]])
    const label = toFlat(model.predict(q))[0] ?? 0
    const probs = model.predictProba ? toFlat(model.predictProba(q)) : null
    return { label, probs }
  }, [model, query])
  const items: ReadoutItem[] = [
    ...(queryReadouts ?? []),
    ...(prediction ? [{ label: 'predict(query)', value: names[prediction.label] ?? String(prediction.label) }] : []),
    ...(prediction?.probs ?? []).map((p, k) => {
      const c = model.classes?.[k] ?? k
      return { label: `P(${names[c] ?? c} | query)`, value: formatValue(p) }
    }),
  ]
  const overlay =
    query && onQuery ? (
      <DraggablePoints
        points={[query]}
        colour={t.fg}
        labels={['query']}
        onChange={(pts) => {
          const p = pts[0]
          if (p) onQuery([p[0], p[1]])
        }}
      />
    ) : undefined
  return (
    <div className="flex w-full flex-col gap-2">
      <ResponsiveChart aspect={1.25} narrowAspect={1} build={build} overlay={overlay} />
      {items.length > 0 && <Readouts items={items} />}
    </div>
  )
}
