/**
 * Compounding model error on a small Markov chain, exactly. A robot moves round a circular track of n cells: each
 * step it advances one cell with probability 0.8 and stays with probability 0.2. The learned model is wrong in one way:
 * with probability ε it predicts a step backwards instead, so every row of the model is exactly ε from the truth in
 * total variation. Both chains start in cell 0, and their state distributions k steps ahead are propagated exactly.
 */

export const CELLS = 20
const ADVANCE = 0.8

/** One step of the true chain and of the model, applied to a distribution over the cells. */
function stepTrue(p: readonly number[]): number[] {
  const out = new Array<number>(CELLS).fill(0)
  p.forEach((m, s) => {
    out[(s + 1) % CELLS]! += ADVANCE * m
    out[s]! += (1 - ADVANCE) * m
  })
  return out
}

function stepModel(p: readonly number[], eps: number): number[] {
  const out = new Array<number>(CELLS).fill(0)
  p.forEach((m, s) => {
    out[(s + 1) % CELLS]! += (1 - eps) * ADVANCE * m
    out[s]! += (1 - eps) * (1 - ADVANCE) * m
    out[(s + CELLS - 1) % CELLS]! += eps * m
  })
  return out
}

const tv = (p: readonly number[], q: readonly number[]) =>
  0.5 * p.reduce((acc, x, i) => acc + Math.abs(x - (q[i] ?? 0)), 0)

/** The reward of each cell, cos(2π s / n), between −1 and 1 (R_max = 1). */
export const REWARD = Array.from({ length: CELLS }, (_, s) => Math.cos((2 * Math.PI * s) / CELLS))

export interface Compounding {
  /** Total-variation distance d_k between the true and modelled distributions, k = 0 … steps. */
  readonly d: number[]
  /** The distributions themselves at each k. */
  readonly truth: number[][]
  readonly model: number[][]
}

export function compounding(eps: number, steps: number): Compounding {
  let p = new Array<number>(CELLS).fill(0)
  p[0] = 1
  let q = [...p]
  const truth = [p]
  const model = [q]
  const d = [0]
  for (let k = 1; k <= steps; k++) {
    p = stepTrue(p)
    q = stepModel(q, eps)
    truth.push(p)
    model.push(q)
    d.push(tv(p, q))
  }
  return { d, truth, model }
}

/**
 * The error in the discounted return Σ_k γ^k r(S_k) from cell 0 when the model replaces the true chain, and the bound
 * 2γεR_max/(1 − γ)² with R_max = 1.
 */
export function returnError(eps: number, gamma: number): { error: number; bound: number } {
  let p = new Array<number>(CELLS).fill(0)
  p[0] = 1
  let q = [...p]
  let error = 0
  let w = 1
  for (let k = 1; w > 1e-10 && k < 100000; k++) {
    p = stepTrue(p)
    q = stepModel(q, eps)
    w *= gamma
    error += w * REWARD.reduce((acc, r, s) => acc + r * ((p[s] ?? 0) - (q[s] ?? 0)), 0)
  }
  return { error: Math.abs(error), bound: (2 * gamma * eps) / (1 - gamma) ** 2 }
}
