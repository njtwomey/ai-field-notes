import { useMemo } from 'react'
import type { ClassificationData, RegressionData } from 'omai-engine/data'
import { toFlat } from 'omai-engine/tensor'
import type { PointSet } from 'omai-render/charts'

/** The datasets the scatter view draws. */
export type ScatterData = ClassificationData | RegressionData

/** What omai-engine datasets do not carry: a continuous coordinate per row (the roll angle) and the true f(x). */
export type DatasetExtras = {
  /** A coordinate per row, coloured along a sequential ramp. */
  t?: readonly number[]
  /** The noise-free target per row, drawn as the curve f(x) for one feature. */
  f?: readonly number[]
}

/**
 * The scatter of a dataset as an omai-render `points` set: by class (groups, the classes as group names), by the
 * coordinate t (a sequential ramp), or plain; and, for one feature with a known f, the curve f(x).
 */
export function useDatasetSeries(
  data: ScatterData,
  dims: [number, number] | undefined,
  colorBy: 'label' | 't' | 'none' | undefined,
  extras: DatasetExtras = {},
) {
  const { t, f } = extras
  return useMemo(() => {
    const n = data.x.shape[0] ?? 0
    const d = data.x.shape[1] ?? 1
    const x = toFlat(data.x)
    const oneD = d === 1
    const [i, j] = dims ?? [0, 1]
    const xs = Array.from({ length: n }, (_, r) => x[r * d + i] ?? 0)
    const target = oneD ? toFlat(data.y) : []
    const ys = oneD
      ? Array.from({ length: n }, (_, r) => target[r] ?? 0)
      : Array.from({ length: n }, (_, r) => x[r * d + j] ?? 0)
    const labelled = data.kind === 'classification'
    const mode = colorBy ?? (labelled ? 'label' : t ? 't' : 'none')
    const name = data.meta.name
    let points: PointSet
    if (mode === 'label' && data.kind === 'classification' && !oneD)
      points = {
        name,
        x: xs,
        y: ys,
        groups: toFlat(data.y),
        groupNames: Object.fromEntries(data.classes.map((c, k) => [String(k), c])),
      }
    else if (mode === 't' && t) points = { name, x: xs, y: ys, values: [...t] }
    else points = { name, x: xs, y: ys }
    const curve = f && oneD ? { x: xs, y: [...f] } : null
    return {
      points,
      f: curve,
      xLabel: data.featureNames[i] ?? `x${i}`,
      yLabel: oneD
        ? data.kind === 'regression'
          ? (data.targetNames[0] ?? 'y')
          : 'y'
        : (data.featureNames[j] ?? `x${j}`),
      oneD,
    }
  }, [data, dims, colorBy, t, f])
}
