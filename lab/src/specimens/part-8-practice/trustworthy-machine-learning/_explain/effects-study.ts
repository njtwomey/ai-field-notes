/**
 * The global-effects specimens' computations (omai-engine/explain), run in `effects.worker.ts`: partial dependence
 * against accumulated local effects for gradient-boosted trees fitted to two correlated features, and, for omai's
 * `additiveInteraction` data, the functional ANOVA variance shares, Friedman's H² and each feature's main effect for a
 * GAM (with or without a tensor-product interaction `ti`, which leaves the main effects to the smooths) or boosted trees.
 */
import { generate } from 'omai-engine/data'
import { additiveInteraction } from 'omai-engine/datasets'
import { gradientBoostingRegressor } from 'omai-engine/ensembles'
import { accumulatedLocalEffects, functionalAnova, hStatistic, partialDependence } from 'omai-engine/explain'
import { gam, s, ti } from 'omai-engine/gam'
import type { Fitted } from 'omai-engine/learn'
import { foldIn, keyFromPath, normal, uniform } from 'omai-engine/random'
import { tensor, toArray, toFlat } from 'omai-engine/tensor'

const mean = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)
/** The values minus their mean. */
export const centred = (v: readonly number[]) => {
  const m = mean(v)
  return v.map((u) => u - m)
}
const linspace = (a: number, b: number, m: number) => Array.from({ length: m }, (_, i) => a + ((b - a) * i) / (m - 1))

// ── Partial dependence against ALE ───────────────────────────────────────────────────────────────────────────────────

export type PdSetup = { n: number; correlation: number; noise: number; seed: number; stages: number; depth: number }

/**
 * Two correlated features and an additive response: x₁ ~ U(−1, 1), x₂ = ρx₁ + √(1 − ρ²) z with z ~ U(−1, 1), and
 * y = x₁ + x₂² + noise · N(0, 1), so the true effect of x₁ is x₁ and of x₂ is x₂².
 */
export function correlatedData(s: Pick<PdSetup, 'n' | 'correlation' | 'noise' | 'seed'>) {
  const key = keyFromPath(s.seed, 'lab/explain/correlated-effects')
  const u = toFlat(uniform(foldIn(key, 0), [s.n, 2]))
  const e = toFlat(normal(foldIn(key, 1), [s.n]))
  const rho = s.correlation
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < s.n; i++) {
    const x1 = 2 * (u[2 * i] ?? 0) - 1
    const z = 2 * (u[2 * i + 1] ?? 0) - 1
    const x2 = rho * x1 + Math.sqrt(1 - rho * rho) * z
    x.push([x1, x2])
    y.push(x1 + x2 * x2 + s.noise * (e[i] ?? 0))
  }
  return { x, y }
}

/** The true effect of feature j (0: x₁, 1: x₂) at v. */
export const correlatedTruth = (j: number, v: number) => (j === 0 ? v : v * v)

export type PdInput = PdSetup & { kind: 'pd'; bins: number }
export type PdEffect = { grid: number[]; pd: number[]; ale: { x: number[]; y: number[] } }

/** Fit the boosted trees, then each feature's partial dependence (41 points over its range) and ALE, centred. */
export function pdStudy(input: PdInput, progress?: (f: number) => void): PdEffect[] {
  const data = correlatedData(input)
  const fitted = gradientBoostingRegressor({
    nEstimators: input.stages,
    maxDepth: input.depth,
    learningRate: 0.1,
  }).fit(data)
  progress?.(0.6)
  return [0, 1].map((j) => {
    const col = data.x.map((r) => r[j] ?? 0)
    const grid = linspace(Math.min(...col), Math.max(...col), 41)
    const pd = partialDependence(fitted, data.x, [j], { values: [grid] })
    const ale = accumulatedLocalEffects(fitted, data.x, j, { bins: input.bins })
    progress?.(0.6 + 0.2 * (j + 1))
    return {
      grid,
      pd: centred(pd.average[0] ?? []),
      ale: { x: [...ale.edges], y: centred(ale.effects[0] ?? []) },
    }
  })
}

// ── Interactions and the functional ANOVA ────────────────────────────────────────────────────────────────────────────

export type AnovaModel = 'gam-ti' | 'gam' | 'boosting'
export type AnovaSetup = { strength: number; n: number; seed: number; model: AnovaModel }
export type AnovaInput = AnovaSetup & { kind: 'anova' }
export type AnovaResult = {
  rows: number
  /** The grid of every main-effect curve, on [0, 1]. */
  grid: number[]
  /** Per feature: the model's main effect, the truth's and (a GAM) its own smooth term, each centred. */
  main: number[][]
  truth: number[][]
  term: number[][] | null
  /** Variance shares: x₁, x₂, x₃, x₁x₂, x₁x₃, x₂x₃, higher order. */
  shares: number[]
  /** Friedman's H² overall for x₁, x₂, x₃, then for x₁x₂, x₁x₃, x₂x₃. */
  h: number[]
}

/** The product grid of midpoints the ANOVA averages over: 6 per feature, 216 rows. */
const MID = Array.from({ length: 6 }, (_, k) => (k + 0.5) / 6)
const BACKGROUND = MID.flatMap((a) => MID.flatMap((b) => MID.map((c) => [a, b, c])))
const GRID = linspace(0, 1, 25)
const PAIRS: [number, number][] = [
  [0, 1],
  [0, 2],
  [1, 2],
]

/** The data of a setup: omai's additiveInteraction (main effects 2 sin 2πx₁, e^{2x₂} − c, 4(x₃ − ½)² − ⅓). */
export const interactionData = (s: Pick<AnovaSetup, 'n' | 'strength' | 'seed'>) =>
  generate(additiveInteraction, {
    knobs: { n: s.n, strength: s.strength, noise: 0.2 },
    key: keyFromPath(s.seed, 'lab/explain/anova'),
  })

/** Feature j's partial dependence over the product background at each grid value (its main effect there, centred). */
function mainEffect(f: (rows: number[][]) => number[], j: number): number[] {
  return centred(GRID.map((g) => mean(f(BACKGROUND.map((r) => r.map((v, k) => (k === j ? g : v)))))))
}

export function anovaStudy(input: AnovaInput, progress?: (f: number) => void): AnovaResult {
  const { data, truth } = interactionData(input)
  let fitted: Fitted
  let terms: ((rows: number[][]) => number[][]) | null = null
  if (input.model === 'boosting') {
    fitted = gradientBoostingRegressor({ nEstimators: 300, maxDepth: 3 }).fit(data)
  } else {
    const g = gam.with({ terms: [s(0), s(1), s(2), ...(input.model === 'gam-ti' ? [ti([0, 1])] : [])] }).fit(data)
    fitted = g
    terms = (rows) => toArray(g.predictTerms(rows)) as number[][]
  }
  progress?.(0.35)
  const predictRows = fitted.predict
  if (!predictRows) throw new Error('the fitted model has no predict')
  const predict = (rows: number[][]) => Array.from(toFlat(predictRows(rows)))
  const regression = truth.regressionFunction
  const truthAt = (rows: number[][]) => (regression ? Array.from(toFlat(regression(tensor(rows)))) : rows.map(() => 0))
  const main = [0, 1, 2].map((j) => mainEffect(predict, j))
  const truthMain = [0, 1, 2].map((j) => mainEffect(truthAt, j))
  const term = terms
    ? [0, 1, 2].map((j) => {
        const t = terms(GRID.map((g) => [0.5, 0.5, 0.5].map((v, k) => (k === j ? g : v))))
        return centred(t.map((r) => r[j] ?? 0))
      })
    : null
  progress?.(0.45)
  const anova = functionalAnova(fitted, BACKGROUND)
  const shareOf = (features: number[]) =>
    anova.components.find((c) => c.features.length === features.length && c.features.every((f, i) => f === features[i]))
      ?.share ?? 0
  const shares = [
    ...[0, 1, 2].map((j) => shareOf([j])),
    ...PAIRS.map((p) => shareOf(p)),
    Math.max(0, anova.residualShare),
  ]
  progress?.(0.85)
  const rows = (toArray(data.x) as number[][]).slice(0, 60)
  const h = [
    ...[0, 1, 2].map((j) => hStatistic(fitted, rows, j)),
    ...PAIRS.map(([a, b]) => hStatistic(fitted, rows, a, b)),
  ]
  return { rows: data.x.shape[0] ?? input.n, grid: GRID, main, truth: truthMain, term, shares, h }
}
