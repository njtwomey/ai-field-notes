import { useCallback, useMemo } from 'react'
import type { Distribution } from 'omai-engine/dists'
import type { Verbs } from 'omai-engine/learn'
import { linspace, reshape, tensor, toFlat, type Tensor, type TensorLike } from 'omai-engine/tensor'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Readouts, ResponsiveChart, useTokens } from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { isDiscrete } from './distribution-range'
import { StateTree } from './StateTree'

/** A fitted omai-engine estimator (`Fitted` of omai-engine/learn), or any object with some of its verbs. */
export type FitModel = Verbs & object

export type FitPanelProps = {
  /** A fitted model from omai-engine's estimators (`estimator.fit(data)`), or any object with the same verbs. */
  model: FitModel
  /** The training data: inputs [n, d] and targets [n]. */
  data: { x: Tensor; y: Tensor }
  /** One-feature inputs only: the x range of the prediction curves (default: the data's range, padded by 5%). */
  xRange?: [number, number]
  /** Central probability of the predictive band (default 0.9). */
  interval?: number
  /** Build the model's input from a column of grid values [m, 1] (default: the column itself). */
  input?: (grid: Tensor) => TensorLike
  xLabel?: string
  yLabel?: string
}

/** The verbs of the estimator protocol a fitted value may offer. */
const VERBS = [
  'predict',
  'predictProba',
  'decisionFunction',
  'predictDistribution',
  'transform',
  'inverseTransform',
  'score',
] as const

/** The verbs a model offers. */
const capabilities = (model: FitModel): string[] =>
  VERBS.filter((v) => typeof (model as Record<string, unknown>)[v] === 'function')

/** The fitted state of a model: its fields that are not functions (estimator, kind, params, classes, …). */
function fittedState(model: object): Record<string, unknown> {
  return Object.fromEntries(Object.entries(model).filter(([, v]) => typeof v !== 'function'))
}

/** P(y = 1 | x) of a binary classifier: the last column of predictProba. */
function positiveProbability(model: FitModel, x: TensorLike): number[] | null {
  if (!model.predictProba) return null
  const p = model.predictProba(x)
  const k = p.shape[1] ?? 1
  const flat = toFlat(p)
  return Array.from({ length: p.shape[0] ?? 0 }, (_, i) => flat[i * k + k - 1] ?? Number.NaN)
}

/**
 * A fitted model's predictions and fitted state. For one-feature inputs: the data with the model's `predict`, its
 * expectation (`predictProba`'s P(y = 1) for a classifier, the mean of `predictDistribution` for a regressor that has
 * one) and a central band of the predictive distribution; otherwise predicted against observed targets. Under the
 * chart, the verbs the model offers and its fitted state as a tree (every field that is not a verb).
 */
export function FitPanel({ model, data, xRange, interval = 0.9, input, xLabel = 'x', yLabel = 'y' }: FitPanelProps) {
  const t = useTokens()
  const x = useMemo(() => toFlat(data.x), [data.x])
  const y = useMemo(() => toFlat(data.y), [data.y])
  const oneFeature = data.x.shape.length === 1 || data.x.shape[1] === 1
  const range = useMemo((): [number, number] => {
    if (xRange) return xRange
    const lo = Math.min(...x)
    const hi = Math.max(...x)
    const pad = 0.05 * (hi - lo || 1)
    return [lo - pad, hi + pad]
  }, [x, xRange])
  const layers = useMemo(() => {
    if (!oneFeature) {
      const p = positiveProbability(model, data.x) ?? (model.predict ? toFlat(model.predict(data.x)) : null)
      if (!p) return null
      const lo = Math.min(...y, ...p)
      const hi = Math.max(...y, ...p)
      return [
        lines([{ name: 'y = ŷ', x: [lo, hi], y: [lo, hi], colour: t.muted, dash: 'dashed' }]),
        points([{ name: 'training rows', x: y, y: p, colour: slot(t, 0), size: 6 }]),
      ]
    }
    const g = toFlat(linspace(range[0], range[1], 200))
    const gridColumn = reshape(tensor(g), [g.length, 1]) as Tensor
    const at = input ? input(gridColumn) : gridColumn
    const d: Distribution | null = model.predictDistribution ? model.predictDistribution(at) : null
    const curves: Curve[] = []
    if (d && d.eventShape.length === 0 && !isDiscrete(d)) {
      const label = `${Math.round(interval * 100)}% predictive interval`
      const lower = toFlat(d.ppf((1 - interval) / 2) as Tensor)
      const upper = toFlat(d.ppf((1 + interval) / 2) as Tensor)
      curves.push(
        { name: label, x: g, y: lower, colour: slot(t, 2), dash: 'dashed' },
        { name: label, x: g, y: upper, colour: slot(t, 2), dash: 'dashed' },
      )
    }
    if (model.predict)
      curves.push({ name: 'predict(x)', x: g, y: toFlat(model.predict(at)), colour: slot(t, 0), width: 2 })
    const proba = positiveProbability(model, at)
    if (proba) curves.push({ name: 'P(y = 1 | x)', x: g, y: proba, colour: slot(t, 1), width: 2 })
    else if (d && d.eventShape.length === 0)
      curves.push({ name: 'E[y | x]', x: g, y: toFlat(d.mean() as Tensor), colour: slot(t, 1), width: 2 })
    return [
      points([{ name: 'training rows', x, y, colour: t.muted, size: 6 }]),
      ...(curves.length ? [lines(curves)] : []),
    ]
  }, [model, data.x, oneFeature, range, input, interval, x, y, t])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(layers ?? [], {
        figure: fig,
        x: oneFeature ? { label: xLabel, limits: range } : { label: `observed ${yLabel}` },
        y: { label: oneFeature ? yLabel : `predicted ${yLabel}` },
      }),
    [layers, oneFeature, xLabel, yLabel, range],
  )
  const state = useMemo(() => fittedState(model), [model])
  return (
    <div className="flex w-full flex-col gap-3">
      {/* Three quarters of the usual chart height; the fitted state sits under it. */}
      <ResponsiveChart aspect={720 / 210} narrowAspect={1.4} build={build} />
      <Readouts items={[{ label: 'capabilities', value: capabilities(model).join(', ') || 'none' }]} />
      <div className="max-h-72 overflow-auto rounded-md border p-2">
        <StateTree value={state} name="fitted state" />
      </div>
    </div>
  )
}
