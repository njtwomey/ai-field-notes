/**
 * Weight recovery for the smokers Markov logic network, in the stage worker. Worlds over three people are drawn
 * exactly from a network with known weights (omai-engine's `mlnSampleWorlds`, which enumerates the 2^15 worlds), and
 * the weights are fitted back from the first m worlds by maximum pseudo-likelihood (`learnMlnWeights`) and by exact
 * maximum likelihood (`learnMlnWeightsExact`, which enumerates the partition function), for growing m and several
 * independent draws. Returns, per method, formula and m, the mean estimate and the smallest and largest over the draws.
 */
import { groundMln, learnMlnWeights, learnMlnWeightsExact, mlnSampleWorlds } from 'omai-engine/logic'
import { keyFromPath } from 'omai-engine/random'
import { PEOPLE, SMOKERS_FORMULAS } from '../_shared/smokers'

export interface RecoveryInput {
  /** True weights of smokes → cancer, friends → same smoking, and the unit formula friends(X, Y). */
  readonly weights: readonly [number, number, number]
  readonly draws: number
  /** Ridge penalty l2/2 |w|² on the mean negative log likelihood. */
  readonly ridge: number
  readonly seed: number
}

/** Mean, smallest and largest estimate of one weight at each training size. */
export interface Spread {
  readonly mean: number[]
  readonly lo: number[]
  readonly hi: number[]
}

export interface RecoveryResult {
  readonly input: RecoveryInput
  /** Training sizes: numbers of worlds. */
  readonly sizes: number[]
  readonly formulas: string[]
  /** Per formula. */
  readonly pseudo: Spread[]
  readonly exact: Spread[]
  /** Fraction of the friends atoms that are true in the sampled worlds, and of people who smoke. */
  readonly friendRate: number
  readonly smokeRate: number
}

export const SIZES = [3, 10, 30, 100, 300, 1000]
const DOMAIN = 3
const SEED_PATH = 7101

/** Mean, smallest and largest over the draws of one formula's weight, at each training size; runs[draw][size][formula]. */
function spread(runs: readonly (readonly (readonly number[])[])[], f: number): Spread {
  const mean: number[] = []
  const lo: number[] = []
  const hi: number[] = []
  SIZES.forEach((_, j) => {
    const v: number[] = runs.map((r) => r[j]?.[f] ?? Number.NaN)
    mean.push(v.reduce((a, b) => a + b, 0) / v.length)
    lo.push(Math.min(...v))
    hi.push(Math.max(...v))
  })
  return { mean, lo, hi }
}

export function weightRecovery(input: RecoveryInput, progress: (fraction: number) => void = () => {}): RecoveryResult {
  const formulas = [...SMOKERS_FORMULAS, 'friends(X,Y)']
  const ground = groundMln({
    domain: PEOPLE.slice(0, DOMAIN),
    formulas: formulas.map((formula, i) => ({ weight: input.weights[i] ?? 0, formula })),
  })
  const largest = SIZES[SIZES.length - 1] ?? 1
  // estimates[draw][size][formula]
  const pseudoRuns: number[][][] = []
  const exactRuns: number[][][] = []
  let friends = 0
  let friendAtoms = 0
  let smokers = 0
  let people = 0
  for (let d = 0; d < input.draws; d++) {
    const worlds = mlnSampleWorlds(ground, largest, keyFromPath(input.seed, SEED_PATH, d))
    for (const w of worlds)
      for (const [atom, v] of Object.entries(w)) {
        if (atom.startsWith('friends(')) {
          friendAtoms += 1
          friends += v ? 1 : 0
        } else if (atom.startsWith('smokes(')) {
          people += 1
          smokers += v ? 1 : 0
        }
      }
    const p: number[][] = []
    const e: number[][] = []
    SIZES.forEach((m, k) => {
      const train = worlds.slice(0, m)
      p.push([...learnMlnWeights(ground, train, { l2: input.ridge }).weights])
      e.push([...learnMlnWeightsExact(ground, train, { l2: input.ridge }).weights])
      progress((d * SIZES.length + k + 1) / (input.draws * SIZES.length))
    })
    pseudoRuns.push(p)
    exactRuns.push(e)
  }
  return {
    input,
    sizes: [...SIZES],
    formulas,
    pseudo: formulas.map((_, f) => spread(pseudoRuns, f)),
    exact: formulas.map((_, f) => spread(exactRuns, f)),
    friendRate: friendAtoms ? friends / friendAtoms : 0,
    smokeRate: people ? smokers / people : 0,
  }
}
