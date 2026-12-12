/**
 * Seeded families of learning curves (validation loss against budget) whose final values are known, and the multi-
 * fidelity schedules of this chapter run over them, composed from engine calls. Each curve is a power law
 * y(t) = a + b t^(−c) or an exponential y(t) = a + b e^(−ct) (the simplest families of Domhan, Springenberg and Hutter,
 * 2015), seen with Gaussian noise. Curve i has an asymptote aᵢ = 0.05 + 0.25 Φ(zᵢ) and a loss sᵢ = 0.6 + 0.4 Φ(ρzᵢ +
 * √(1 − ρ²) z′ᵢ) at the first budget (a Gaussian copula with ρ = 1 − 2κ for the crossing κ): at κ = 0 the curves that
 * start well end well, at κ = 1 the best curves start worst. Draws come from `random.normal` and `random.uniform`, Φ
 * is `ndtr`; the schedules are `tune.successiveHalvingSchedule`, `hyperbandSchedule` and `ashaSchedule`, run by
 * `tune.simulateSchedule` (training time equal to the budget).
 */
import { polyfit } from 'omai-engine/numerics/polynomial'
import { ndtr } from 'omai-engine/numerics/special'
import { fminbound } from 'omai-engine/optim'
import { foldIn, normal, uniform, type Key } from 'omai-engine/random'
import { tensor, toArray, toFlat, transpose } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'
import {
  simulateSchedule,
  type FidelitySchedule,
  type SimulatedEvaluation,
  type SimulationState,
  type SynchronousSchedule,
} from 'omai-engine/tune'

/** The parametric form of one learning curve. */
export interface LearningCurveForm {
  readonly shape: 'power' | 'exponential'
  readonly a: number
  readonly b: number
  readonly c: number
}

/** A family of learning curves from {@link learningCurves}. */
export interface CurveFamily {
  readonly budgets: number[]
  /** The observed losses, one row per curve, one value per budget: the clean curves plus noise. */
  readonly values: number[][]
  /** The noise-free losses. */
  readonly clean: number[][]
  /** Each curve's noise-free loss at the largest budget. */
  readonly final: number[]
  readonly forms: LearningCurveForm[]
  /** The curve with the lowest final loss. */
  readonly best: number
}

/** The loss of a learning curve at a budget: a + b t^(−c) or a + b e^(−ct). */
export const learningCurveAt = (form: LearningCurveForm, t: number): number =>
  form.shape === 'power' ? form.a + form.b * t ** -form.c : form.a + form.b * Math.exp(-form.c * t)

/**
 * A seeded family of n learning curves at the given budgets. Power-law rates are uniform on [0.5, 1.2]; an exponential's
 * rate is r / (t_B − t₁) with r uniform on [2, 6]. The copula draws, the shapes, the rates and the noise come from four
 * keys folded from `key`, so changing the noise leaves the clean curves as they were.
 */
export function learningCurves(
  key: Key,
  options: {
    readonly n: number
    readonly budgets: readonly number[]
    readonly crossing?: number
    readonly noise?: number
    readonly shape?: 'power' | 'exponential' | 'mixed'
  },
): CurveFamily {
  const { n, crossing = 0.5, noise = 0.01, shape = 'power' } = options
  const budgets = [...options.budgets]
  const B = budgets.length
  const rho = 1 - 2 * crossing
  const z = toFlat(normal(foldIn(key, 0), [2 * n]))
  const kinds = toFlat(uniform(foldIn(key, 1), [n]))
  const rates = toFlat(uniform(foldIn(key, 2), [n]))
  const lowCdf = toFlat(ndtr(Array.from({ length: n }, (_, i) => z[2 * i])))
  const startCdf = toFlat(
    ndtr(Array.from({ length: n }, (_, i) => rho * z[2 * i] + Math.sqrt(1 - rho * rho) * z[2 * i + 1])),
  )
  const [t1, tB] = [budgets[0], budgets[B - 1]]
  const forms = Array.from({ length: n }, (_, i): LearningCurveForm => {
    const a = 0.05 + 0.25 * lowCdf[i]
    const start = 0.6 + 0.4 * startCdf[i]
    const kind = shape === 'mixed' ? (kinds[i] < 0.5 ? 'power' : 'exponential') : shape
    if (kind === 'power') {
      const c = 0.5 + 0.7 * rates[i]
      return { shape: 'power', a, b: (start - a) * t1 ** c, c }
    }
    const c = (2 + 4 * rates[i]) / (tB > t1 ? tB - t1 : 1)
    return { shape: 'exponential', a, b: (start - a) * Math.exp(c * t1), c }
  })
  const clean = forms.map((f) => budgets.map((t) => learningCurveAt(f, t)))
  const eps = noise > 0 ? toFlat(normal(foldIn(key, 3), [n * B])) : new Float64Array(n * B)
  const values = clean.map((row, i) => row.map((v, k) => v + noise * eps[i * B + k]))
  const final = clean.map((row) => row[B - 1])
  const best = final.reduce((b, v, i) => (v < final[b] ? i : b), 0)
  return { budgets, values, clean, final, forms, best }
}

/** Run a schedule over a table of curves to its end (`simulateSchedule`, one evaluation finishing per step). */
export function simulate(
  curves: { readonly budgets: readonly number[]; readonly values: readonly (readonly number[])[] },
  schedule: FidelitySchedule,
  workers = 1,
): SimulationState {
  const maxSteps = 4 * curves.values.length * curves.budgets.length + 16
  return runAlgorithm(simulateSchedule(curves, schedule, { workers }), { maxSteps }).state
}

/** The total budget a synchronous schedule spends when every evaluation trains from scratch: Σ nᵢ rᵢ over its rungs. */
export const scheduleBudget = (schedule: SynchronousSchedule) =>
  schedule.brackets.reduce((a, b) => a + b.rungs.reduce((s, g) => s + g.nConfigs * g.resource, 0), 0)

/** The same total when a promoted configuration resumes from its last rung: Σ nᵢ (rᵢ − rᵢ₋₁). */
export const resumedBudget = (schedule: SynchronousSchedule) =>
  schedule.brackets.reduce(
    (a, b) => a + b.rungs.reduce((s, g, i) => s + g.nConfigs * (g.resource - (i > 0 ? b.rungs[i - 1].resource : 0)), 0),
    0,
  )

/** The budget a run spent: the time of all its evaluations (each takes as long as its budget). */
export const spentOf = (evaluations: readonly SimulatedEvaluation[]) =>
  evaluations.reduce((a, e) => a + (e.end - e.start), 0)

/** A power law a + b t^(−c) fitted by least squares, from {@link fitPowerLaws}. */
export interface PowerLawFit {
  readonly a: number
  readonly b: number
  readonly c: number
  readonly rss: number
  readonly at: (t: number) => number
}

/**
 * Least-squares power laws y = a + b t^(−c), one per row of `ys`, all observed at the budgets `t`. For a fixed c the
 * model is linear in (a, b), so the fit profiles c: `polyfit` of y on t^(−c) (every row at once) on a grid of 61 values
 * of log c in [log 10⁻³, log 10], then `fminbound` on the profiled residual sum of squares between the grid's
 * neighbours of each row's best point.
 */
export function fitPowerLaws(t: readonly number[], ys: readonly (readonly number[])[]): PowerLawFit[] {
  const k = ys.length
  const columns = transpose(tensor(ys.map((y) => [...y])))
  const profile = (c: number, rows: readonly number[]) => {
    const x = t.map((s) => s ** -c)
    const coef = toArray(
      polyfit(x, rows.length === k ? columns : transpose(tensor(rows.map((i) => [...ys[i]]))), 1),
    ) as number[][]
    return rows.map((row, j) => {
      const [a, b] = [coef[0][j], coef[1][j]]
      const rss = ys[row].reduce((s, v, i) => s + (v - a - b * x[i]) ** 2, 0)
      return { a, b, rss }
    })
  }
  const all = Array.from({ length: k }, (_, i) => i)
  const [lo, hi] = [Math.log(1e-3), Math.log(10)]
  const grid = 60
  const step = (hi - lo) / grid
  const best = all.map(() => ({ u: lo, rss: Infinity }))
  for (let g = 0; g <= grid; g++) {
    const u = lo + step * g
    profile(Math.exp(u), all).forEach((p, j) => {
      if (p.rss < best[j].rss) best[j] = { u, rss: p.rss }
    })
  }
  return all.map((j) => {
    const cost = (u: number) => profile(Math.exp(u), [j])[0].rss
    const r = fminbound(cost, { bounds: [Math.max(lo, best[j].u - step), Math.min(hi, best[j].u + step)], tol: 1e-12 })
    const u = r.fun < best[j].rss ? r.x : best[j].u
    const c = Math.exp(u)
    const { a, b, rss } = profile(c, [j])[0]
    return { a, b, c, rss, at: (s: number) => a + b * s ** -c }
  })
}
