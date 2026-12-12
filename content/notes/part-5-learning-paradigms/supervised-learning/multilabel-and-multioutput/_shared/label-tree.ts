/**
 * Helpers of the extreme-multilabel figure: unit-length means of label vectors and the exhaustive (one-versus-rest)
 * top labels a beam search over omai's `labelTree` is compared with.
 */

const dot = (a: readonly number[], b: readonly number[]) => {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i] * b[i]
  return s
}

/** The mean of some rows, scaled to unit length. */
export function unitMean(rows: readonly (readonly number[])[]): number[] {
  const d = rows[0]?.length ?? 0
  const m = new Array<number>(d).fill(0)
  for (const r of rows) for (let i = 0; i < d; i++) m[i] += r[i]
  const norm = Math.sqrt(dot(m, m)) || 1
  return m.map((v) => v / norm)
}

/** The `k` labels with the largest inner product with the query, scoring every label (one-versus-rest). */
export function exhaustiveTop(
  labelVectors: readonly (readonly number[])[],
  query: readonly number[],
  k: number,
): number[] {
  return labelVectors
    .map((v, l) => ({ l, s: dot(query, v) }))
    .sort((a, b) => b.s - a.s)
    .slice(0, k)
    .map((c) => c.l)
}
