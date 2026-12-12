/**
 * A regression problem with three categorical features, one-hot encoded against a reference level, and three continuous
 * ones, for the group-lasso figure. Categorical A (4 levels) and C (5 levels) and the continuous x₁ carry signal;
 * categorical B (3 levels) and x₂, x₃ do not. The group-lasso and lasso paths over a shared penalty grid come from
 * omai's `groupLassoPath` and `lassoPath`.
 */
import { groupLassoAlphaMax, groupLassoPath, lassoPath } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The six features: name, levels (0 for continuous) and the true effect of each level or the slope. */
export const GROUPED_FEATURES = [
  { name: 'A', levels: 4, effect: [0, 1.5, -1, 0.5] },
  { name: 'B', levels: 3, effect: [0, 0, 0] },
  { name: 'C', levels: 5, effect: [0, 0.8, 0.8, 0, -0.6] },
  { name: 'x₁', levels: 0, effect: [1] },
  { name: 'x₂', levels: 0, effect: [0] },
  { name: 'x₃', levels: 0, effect: [0] },
] as const

/** The group of each design column: 3 dummies of A, 2 of B, 4 of C, then x₁, x₂, x₃. */
export const GROUP_OF_COLUMN: number[] = GROUPED_FEATURES.flatMap((f, g) =>
  Array.from({ length: Math.max(f.levels - 1, 1) }, () => g),
)

/** Column labels: A2, A3, A4, B2, …, x₁, x₂, x₃ (level 1 is the reference). */
export const COLUMN_NAMES: string[] = GROUPED_FEATURES.flatMap((f) =>
  f.levels === 0 ? [f.name] : Array.from({ length: f.levels - 1 }, (_, l) => `${f.name}${l + 2}`),
)

/** n rows with noise standard deviation σ. */
export function groupedSample(n: number, noise: number, seed: number): { x: number[][]; y: number[] } {
  const g = new Generator(keyFromPath(seed, 3))
  const categorical = GROUPED_FEATURES.filter((f) => f.levels > 0).map((f) => toFlat(g.integers(0, f.levels, [n])))
  const continuous = toArray(g.normal([n, 3])) as number[][]
  const eps = toFlat(g.normal([n]))
  const x = Array.from({ length: n }, (_, i) => [
    ...categorical.flatMap((levels, c) =>
      Array.from({ length: GROUPED_FEATURES[c].levels - 1 }, (_, l) => (levels[i] === l + 1 ? 1 : 0)),
    ),
    ...continuous[i],
  ])
  const y = Array.from(
    { length: n },
    (_, i) =>
      categorical.reduce((s, levels, c) => s + GROUPED_FEATURES[c].effect[levels[i]], 0) +
      continuous[i][0] +
      noise * eps[i],
  )
  return { x, y }
}

export interface GroupedPaths {
  /** Shared penalty grid, decreasing from the group lasso's α_max. */
  alphas: number[]
  /** Coefficients indexed [column][penalty]. */
  group: number[][]
  lasso: number[][]
}

/** Group-lasso (√p_g group weights) and lasso paths on 60 penalties over three decades below α_max. */
export function groupedPaths(n: number, noise: number, seed: number): GroupedPaths {
  const data = groupedSample(n, noise, seed)
  const top = groupLassoAlphaMax(data, { groups: GROUP_OF_COLUMN })
  const alphas = Array.from({ length: 60 }, (_, k) => top * 10 ** ((-3 * k) / 59))
  const group = groupLassoPath(data, { groups: GROUP_OF_COLUMN, alphas, tol: 1e-7 })
  const lasso = lassoPath(data, { alphas, tol: 1e-7 })
  const byColumn = (coefs: readonly (readonly number[])[]) => COLUMN_NAMES.map((_, j) => coefs.map((row) => row[j]))
  return { alphas, group: byColumn(group.coefs), lasso: byColumn(lasso.coefs) }
}
