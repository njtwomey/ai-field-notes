import { useMemo } from 'react'
import {
  stratifiedSplit,
  trainTestSplit,
  xy,
  xyClasses,
  type ClassificationData,
  type RegressionData,
} from 'omai-engine/data'
import { keyFromPath } from 'omai-engine/random'
import { isTensor, toFlat, type Tensor } from 'omai-engine/tensor'

/** The tabular datasets the multi-feature data views read: class labels colour the rows; regression rows are one class. */
export type TabularData = ClassificationData | RegressionData

/** Whether an object is an omai-engine classification or regression dataset (the views' kind `dataset`). */
export const isTabularData = (o: unknown): o is TabularData =>
  typeof o === 'object' &&
  o !== null &&
  'kind' in o &&
  (o.kind === 'classification' || o.kind === 'regression') &&
  'x' in o &&
  isTensor(o.x) &&
  'meta' in o

/**
 * The input of the multi-feature data views: an omai-engine dataset (`xyClasses`, a generator of `omai-engine/data`),
 * or a plain matrix with optional labels. Integer labels colour the rows by class; without them every row is one class.
 */
export type ClassTableInput = {
  /** A dataset: features `x` [n, d]; a classification dataset's labels `y` and `classes` colour the rows. */
  data?: TabularData
  /** In place of `data`: a matrix [n, d] (a tensor or rows). */
  x?: Tensor | readonly (readonly number[])[]
  /** Class labels 0…K−1, one per row. */
  y?: Tensor | ArrayLike<number>
  featureNames?: readonly string[]
  labelNames?: readonly string[]
}

/** Rows as columns, with labels and names, after any subsampling for drawing. */
export type ClassTable = {
  /** Rows drawn. */
  n: number
  /** Rows in the input. */
  total: number
  d: number
  /** One array per feature, length n. */
  columns: Float64Array[]
  /** Class per drawn row (all 0 without labels). */
  labels: Int32Array
  /** Classes (1 without labels). */
  k: number
  featureNames: string[]
  labelNames: string[]
  /** Whether rows were labelled by class. */
  labelled: boolean
}

function toDataset({ data, x, y, featureNames, labelNames }: ClassTableInput): TabularData {
  if (data) return data
  if (!x) throw new Error('a data view needs `data` or `x`')
  const rows = isTensor(x) ? x : x.map((r) => [...r])
  const n = isTensor(x) ? (x.shape[0] ?? 0) : x.length
  const d = isTensor(x) ? (x.shape[1] ?? 1) : (x[0]?.length ?? 0)
  const meta = {
    name: 'data',
    featureNames: featureNames ? [...featureNames] : Array.from({ length: d }, (_, j) => `x${j + 1}`),
  }
  if (y === undefined) return xy(rows, new Float64Array(n), meta)
  const labels = isTensor(y) ? Int32Array.from(toFlat(y)) : Int32Array.from(Array.from(y))
  return xyClasses(rows, labels, { ...meta, ...(labelNames ? { classes: [...labelNames] } : {}) })
}

/**
 * The input as columns and labels. Above `maxRows` rows, a sample of `maxRows` is drawn instead (omai-engine
 * `stratifiedSplit` by class when labelled, else `trainTestSplit`, with a fixed key), so every class keeps its share
 * and a rare class is not lost in the sample.
 */
export function useClassTable(input: ClassTableInput, maxRows: number): ClassTable {
  const { data, x, y, featureNames, labelNames } = input
  return useMemo(() => {
    const full = toDataset({ data, x, y, featureNames, labelNames })
    const total = full.x.shape[0] ?? 0
    const key = keyFromPath(0, 'lab/data-view')
    const drawn: TabularData =
      total > maxRows
        ? full.kind === 'classification'
          ? stratifiedSplit(full, { testSize: maxRows, key }).test
          : trainTestSplit(full, { testSize: maxRows, key }).test
        : full
    const n = drawn.x.shape[0] ?? 0
    const d = drawn.x.shape[1] ?? 1
    const flat = toFlat(drawn.x)
    const columns = Array.from({ length: d }, (_, j) =>
      Float64Array.from({ length: n }, (_, i) => flat[i * d + j] ?? 0),
    )
    const labelled = drawn.kind === 'classification'
    const labels = labelled ? Int32Array.from(toFlat(drawn.y)) : new Int32Array(n)
    let top = -1
    for (const c of labels) top = Math.max(top, c)
    const classes = drawn.kind === 'classification' ? drawn.classes : []
    const K = labelled ? Math.max(classes.length, top + 1, 1) : 1
    const names = labelled ? Array.from({ length: K }, (_, c) => classes[c] ?? `class ${c}`) : [drawn.meta.name]
    return {
      n,
      total,
      d,
      columns,
      labels,
      k: names.length,
      featureNames: drawn.featureNames.slice(0, d),
      labelNames: names,
      labelled,
    }
  }, [data, x, y, featureNames, labelNames, maxRows])
}

/** Toggle membership of `c` in a set, as a new set. */
export const toggled = (set: ReadonlySet<number>, c: number): Set<number> => {
  const next = new Set(set)
  if (!next.delete(c)) next.add(c)
  return next
}
