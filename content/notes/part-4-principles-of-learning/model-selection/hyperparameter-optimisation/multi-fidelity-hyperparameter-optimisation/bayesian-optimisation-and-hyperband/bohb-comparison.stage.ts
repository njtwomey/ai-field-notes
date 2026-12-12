/**
 * The stage behind `BohbAgainstHyperband`: random search, Hyperband and BOHB on the same seeded learning-curve
 * surfaces, averaged over seeds on a grid of budgets (composed in `../_shared/bohb.ts` from engine calls). It runs in
 * the site's stage worker; input and result are plain data.
 */
import { keyFromPath } from 'omai-engine/random'
import { bohbRun, hyperbandPasses, learningCurveSurface, randomSearchRun, stepAt } from '../_shared/bohb'

/** The settings of one comparison. */
export interface ComparisonInput {
  readonly d: number
  readonly crossing: number
  readonly noise: number
  readonly passes: number
  readonly seeds: number
  readonly rho: number
  readonly maxBudget: number
  readonly eta: number
  /** Points on the budget axis at which the runs are compared. */
  readonly grid: number
}

/** The mean final loss of each method's returned configuration at each budget, in full trainings of R. */
export interface Comparison {
  readonly input: ComparisonInput
  readonly budgets: number[]
  readonly passBudget: number
  readonly random: number[]
  readonly hyperband: number[]
  readonly bohb: number[]
  /** The budget BOHB's model is fitted to before each bracket draws, for the first seed. */
  readonly modelBudgets: { spent: number; budget: number }[]
  readonly randomShare: number
}

export function compare(input: ComparisonInput, progress: (fraction: number) => void): Comparison {
  const { d, crossing, noise, passes, seeds, rho, maxBudget: R, eta, grid } = input
  const brackets = hyperbandPasses(R, eta, passes)
  const total = brackets.reduce((a, b) => a + b.rungs.reduce((s, g) => s + g.nConfigs * g.resource, 0), 0)
  const budgets = Array.from({ length: grid }, (_, k) => ((k + 1) / grid) * total)
  const sums = { random: budgets.map(() => 0), hyperband: budgets.map(() => 0), bohb: budgets.map(() => 0) }
  let modelBudgets: { spent: number; budget: number }[] = []
  let drawnRandom = 0
  let drawn = 0
  for (let s = 0; s < seeds; s++) {
    const surface = learningCurveSurface(keyFromPath(0, 'bohb-figure/surface', s), { d, crossing, noise, maxBudget: R })
    for (const [name, fraction] of [
      ['hyperband', 1],
      ['bohb', rho],
    ] as const) {
      const run = bohbRun(surface, brackets, {
        rho: fraction,
        key: keyFromPath(0, 'bohb-figure/run', s),
        eta,
        maxBudget: R,
      })
      budgets.forEach((b, k) => (sums[name][k] += stepAt(run.progress, b)))
      if (name === 'bohb') {
        drawnRandom += run.drawnRandom
        drawn += run.drawn
        if (s === 0)
          modelBudgets = run.modelBudgets.flatMap((m) =>
            m.budget === null ? [] : [{ spent: m.spent / R, budget: m.budget }],
          )
      }
    }
    const curve = randomSearchRun(surface, total, R, keyFromPath(0, 'bohb-figure/random', s))
    budgets.forEach((b, k) => (sums.random[k] += stepAt(curve, b)))
    progress((s + 1) / seeds)
  }
  const mean = (v: number[]) => v.map((x) => x / seeds)
  return {
    input,
    budgets: budgets.map((b) => b / R),
    passBudget: total / passes / R,
    random: mean(sums.random),
    hyperband: mean(sums.hyperband),
    bohb: mean(sums.bohb),
    modelBudgets,
    randomShare: drawn ? drawnRandom / drawn : NaN,
  }
}
