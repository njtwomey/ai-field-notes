/**
 * The study of SelectionStudyScatter.tsx, run in the stage worker and composed from engine calls: the procedure of
 * SelectAndAssess.tsx repeated over many data sets. Each data set has 100 points of y = sin(πx) + 0.3ε (the first 75
 * for development, the last 25 for test). A penalty is chosen from 25 values by shuffled 10-fold cross-validation
 * (omai's `kFold` and `splitIndices`), the one-standard-error choice is `oneStandardErrorRule`, nested 10 × 10-fold
 * cross-validation scores the whole procedure, and every true error is measured on one fresh sample. The learner is a
 * penalised smoother on a fixed basis (the P-spline of `ps` on [−1, 1], or ridge on x, …, x¹⁰ with an unpenalised
 * intercept): each fit solves (BᵀB + λP)β = Bᵀy (`solve`), with BᵀB and Bᵀy formed once per set of training rows.
 */
import { kFold, oneStandardErrorRule, splitIndices } from 'omai-engine/learn/model-selection'
import { solve } from 'omai-engine/numerics/linalg'
import { polyvander } from 'omai-engine/numerics/polynomial'
import { keyFromPath } from 'omai-engine/random'
import { ps } from 'omai-engine/stats/smoothing'
import { mean, std } from 'omai-engine/stats'
import { add, eye, matmul, mean as columnMean, mul, sub, take, toFlat, transpose, type Value } from 'omai-engine/tensor'
import { sineSample } from '../../cross-validation/_shared/problems'

export interface SelectionInput {
  readonly learner: 'pspline' | 'ridge-polynomial'
  readonly repeats: number
  readonly fresh: number
}

/** One estimate's agreement with the true error over the data sets. */
export interface EstimateSummary {
  readonly mean: number
  /** The mean of the estimate minus the true error: negative is optimistic. */
  readonly bias: number
  /** The standard deviation of the estimate minus the true error. */
  readonly sd: number
}

type Estimate =
  'bestScore' | 'trueError' | 'oneSeTrueError' | 'oracleTrueError' | 'trainingError' | 'nestedScore' | 'testScore'

/** The per-data-set values and their summaries. */
export interface SelectionStudy {
  readonly grid: number[]
  readonly perRepeat: Record<Estimate | 'nestedSe' | 'testSe', number[]>
  readonly summary: Record<Estimate, EstimateSummary>
}

const ROWS = 100
const TEST = 25
const DEV = ROWS - TEST
const NOISE = 0.3
const FOLDS = 10
/** 25 penalties, log-spaced from 10⁻⁴ to 10⁴. */
const GRID = Array.from({ length: 25 }, (_, i) => Number((10 ** (-4 + (i * 8) / 24)).toPrecision(3)))
const ROOT = ['selecting-and-assessing', 'study'] as const

/** A fixed basis: its design at given inputs, its penalty and whether the fit centres (an unpenalised intercept). */
function basisOf(learner: SelectionInput['learner']) {
  if (learner === 'pspline') {
    const basis = ps([-1, 1], { k: 18, degree: 3, order: 2, range: [-1, 1] })
    const penalty = basis.penalties[0]
    if (!penalty) throw new Error('selection study: the P-spline basis has no penalty')
    return { at: (x: ArrayLike<number>) => basis.evaluate(Array.from(x)), penalty, centre: false }
  }
  // x, x², …, x¹⁰: the monomials without the constant, which the centred fit's intercept takes.
  const columns = Array.from({ length: 10 }, (_, j) => j + 1)
  return {
    at: (x: ArrayLike<number>) => take(polyvander(Array.from(x), 10), columns, 1),
    penalty: eye(10),
    centre: true,
  }
}

/** Fits of the penalised smoother on subsets of the development rows, with the cross-products formed once per subset. */
function smootherOn(B: Value, y: number[], penalty: Value, centre: boolean) {
  const cache = new Map<string, { G: Value; b: Value; xm: Value | null; ym: number }>()
  const crossProducts = (rows: readonly number[]) => {
    const id = rows.join(',')
    const hit = cache.get(id)
    if (hit) return hit
    const Br = take(B, [...rows], 0)
    const yr = rows.map((r) => y[r])
    const xm = centre ? columnMean(Br, 0) : null
    const ym = centre ? mean(yr) : 0
    const Bc = xm ? sub(Br, xm) : Br
    const out = {
      G: matmul(transpose(Bc), Bc),
      b: matmul(
        transpose(Bc),
        yr.map((v) => v - ym),
      ),
      xm,
      ym,
    }
    cache.set(id, out)
    return out
  }
  /** The fit at λ on the rows, as a predictor of design rows. */
  return (rows: readonly number[], lambda: number) => {
    const { G, b, xm, ym } = crossProducts(rows)
    const beta = solve(add(G, mul(penalty, lambda)), b)
    const intercept = xm ? ym - toFlat(matmul(xm, beta))[0] : 0
    return (Bx: Value) => toFlat(matmul(Bx, beta)).map((v) => v + intercept)
  }
}

const mse = (y: readonly number[], yHat: readonly number[]) => mean(y.map((v, i) => (v - yHat[i]) ** 2))

/** The mean cross-validated error of each penalty over folds of `rows` (indices into the development rows). */
function cvErrors(
  fit: ReturnType<typeof smootherOn>,
  B: Value,
  y: number[],
  rows: readonly number[],
  path: (string | number)[],
) {
  const folds = splitIndices(kFold(FOLDS, { shuffle: true }), { n: rows.length }, keyFromPath(0, ...path))
  const errors = GRID.map(() => [] as number[])
  for (const f of folds) {
    const train = Array.from(f.train, (i) => rows[i])
    const test = Array.from(f.test, (i) => rows[i])
    const Bt = take(B, test, 0)
    const yt = test.map((r) => y[r])
    GRID.forEach((lambda, j) => errors[j].push(mse(yt, fit(train, lambda)(Bt))))
  }
  return errors
}

const argmin = (a: readonly number[]) => a.reduce((b, v, i) => (v < a[b] ? i : b), 0)

/** Run the study, reporting each data set done. */
export function study(input: SelectionInput, progress: (fraction: number) => void): SelectionStudy {
  const { learner, repeats } = input
  const basis = basisOf(learner)
  const fresh = sineSample([...ROOT, 'fresh'], input.fresh, NOISE)
  const freshB = basis.at(fresh.x)
  const freshY = Array.from(fresh.y)
  const keys: (Estimate | 'nestedSe' | 'testSe')[] = [
    'bestScore',
    'trueError',
    'oneSeTrueError',
    'oracleTrueError',
    'trainingError',
    'nestedScore',
    'nestedSe',
    'testScore',
    'testSe',
  ]
  const out = Object.fromEntries(keys.map((k) => [k, [] as number[]])) as SelectionStudy['perRepeat']
  const devRows = Array.from({ length: DEV }, (_, i) => i)
  for (let r = 0; r < repeats; r++) {
    const all = sineSample([...ROOT, r, 'data'], ROWS, NOISE)
    const B = basis.at(all.x.slice(0, DEV))
    const yDev = Array.from(all.y.slice(0, DEV))
    const yTest = Array.from(all.y.slice(DEV))
    const Btest = basis.at(all.x.slice(DEV))
    const fit = smootherOn(B, yDev, basis.penalty, basis.centre)
    // The 10-fold curve on all development rows, its standard errors and the two choices.
    const errors = cvErrors(fit, B, yDev, devRows, [...ROOT, r, 'cv'])
    const cv = errors.map((e) => mean(e))
    const se = errors.map((e) => std(e, { ddof: 1 }) / Math.sqrt(FOLDS))
    const best = argmin(cv)
    const chosen = oneStandardErrorRule(
      cv.map((v) => -v),
      se,
      { complexity: GRID.map((l) => -l) },
    )
    // Nested: each outer training set chooses its penalty by an inner 10-fold search, then scores its outer fold.
    const outer = splitIndices(kFold(FOLDS, { shuffle: true }), { n: DEV }, keyFromPath(0, ...ROOT, r, 'outer'))
    const scores = outer.map((f, k) => {
      const train = Array.from(f.train)
      const test = Array.from(f.test)
      const inner = cvErrors(fit, B, yDev, train, [...ROOT, r, 'inner', k]).map((e) => mean(e))
      const lambda = GRID[argmin(inner)]
      return mse(
        test.map((i) => yDev[i]),
        fit(train, lambda)(take(B, test, 0)),
      )
    })
    // Every penalty fitted to all development rows, and its true error.
    const fits = GRID.map((lambda) => fit(devRows, lambda))
    const truth = fits.map((predict) => mse(freshY, predict(freshB)))
    const testPred = fits[best](Btest)
    const squared = yTest.map((v, i) => (v - testPred[i]) ** 2)
    out.bestScore.push(cv[best])
    out.trueError.push(truth[best])
    out.oneSeTrueError.push(truth[chosen])
    out.oracleTrueError.push(Math.min(...truth))
    out.trainingError.push(mse(yDev, fits[best](B)))
    out.nestedScore.push(mean(scores))
    out.nestedSe.push(std(scores, { ddof: 1 }) / Math.sqrt(FOLDS))
    out.testScore.push(mean(squared))
    out.testSe.push(std(squared, { ddof: 1 }) / Math.sqrt(TEST))
    progress((r + 1) / repeats)
  }
  const summarise = (v: number[]): EstimateSummary => {
    const diff = v.map((x, i) => x - out.trueError[i])
    return { mean: mean(v), bias: mean(diff), sd: diff.length > 1 ? std(diff, { ddof: 1 }) : NaN }
  }
  const estimates: Estimate[] = [
    'bestScore',
    'trueError',
    'oneSeTrueError',
    'oracleTrueError',
    'trainingError',
    'nestedScore',
    'testScore',
  ]
  return {
    grid: [...GRID],
    perRepeat: out,
    summary: Object.fromEntries(estimates.map((e) => [e, summarise(out[e])])) as SelectionStudy['summary'],
  }
}
