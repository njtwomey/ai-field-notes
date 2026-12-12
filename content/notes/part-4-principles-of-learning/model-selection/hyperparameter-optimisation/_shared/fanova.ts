import { add, asTensor, item, mean, reshape, square, sub, toFlat } from 'omai-engine/tensor'

/** The exact functional ANOVA of a two-way table under the uniform measure on its grid. */
export interface TableAnova {
  /** The mean of the table, f∅. */
  readonly mean: number
  /** The variance of the table over its cells. */
  readonly variance: number
  /** Each axis's main effect: its marginal (the mean over the other axis) and its share of the variance. */
  readonly main: readonly [
    { readonly marginal: number[]; readonly fraction: number },
    { readonly marginal: number[]; readonly fraction: number },
  ]
  /** The interaction's share of the variance. */
  readonly interaction: number
}

/**
 * The functional ANOVA of a table f[i][j] on a full grid (Hutter, Hoos and Leyton-Brown, 2014), computed exactly: the
 * table is f∅ + f₁(i) + f₂(j) + f₁₂(i, j) with f∅ the mean, f₁ and f₂ the row and column means less f∅, and f₁₂ the
 * rest. The terms are uncorrelated, so the variance splits into var f₁ + var f₂ + var f₁₂, and each term's importance
 * is its fraction of the total. Composed from tensor means; the marginals are the curves the paper plots.
 */
export function tableAnova(table: readonly (readonly number[])[]): TableAnova {
  const f = asTensor(table.map((row) => [...row]))
  const f0 = item(mean(f))
  const rows = mean(f, 1)
  const cols = mean(f, 0)
  const variance = item(mean(square(sub(f, f0))))
  const v1 = item(mean(square(sub(rows, f0))))
  const v2 = item(mean(square(sub(cols, f0))))
  const rest = sub(sub(add(f, f0), reshape(rows, [-1, 1])), reshape(cols, [1, -1]))
  const v12 = item(mean(square(rest)))
  const share = (v: number) => (variance > 0 ? v / variance : 0)
  return {
    mean: f0,
    variance,
    main: [
      { marginal: toFlat(rows), fraction: share(v1) },
      { marginal: toFlat(cols), fraction: share(v2) },
    ],
    interaction: share(v12),
  }
}
