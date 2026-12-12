/**
 * The Lotka-Volterra system of the universal differential equation figure, with the truths its caption quotes, and the
 * sparse-regression step that turns a learned missing term into an equation (figure-specific code composed from engine
 * calls: `lotkaVolterraField`, `polynomialLibrary`, `stlsq`, `odeSolver`).
 *
 * dx/dt = αx − βxy, dy/dt = γxy − δy with α = 1.3, β = 0.9, γ = 0.8, δ = 1.8, from (0.44249296, 4.6280594), the
 * example of Rackauckas et al. (2020). The UDE knows the growth αx and the decay −δy and learns the interaction.
 */
import { lotkaVolterraField, polynomialLibrary, stlsq } from 'omai-engine/dynamics'
import { odeSolver } from 'omai-engine/dynamics/ode'
import { add, matmul, mul, tensor, toFlat, transpose, type Value } from 'omai-engine/tensor'

export const LV = { alpha: 1.3, beta: 0.9, gamma: 0.8, delta: 1.8 }
export const LV_START: [number, number] = [0.44249296, 4.6280594]
/** The training window [0, 3], observed every 0.1. */
export const TRAIN_TIMES = Array.from({ length: 31 }, (_, i) => Number((i * 0.1).toFixed(10)))
/** The rollout grid: [0, 10] in steps of 0.02. */
export const ROLL_DT = 0.02
export const ROLL_TIMES = Array.from({ length: 501 }, (_, i) => i * ROLL_DT)

/**
 * The true field on one state `[2]`: the engine's `lotkaVolterraField`, which writes the predator equation as
 * δxy − γy, so this note's γ (conversion) is its δ and this note's δ (death rate) its γ.
 */
export const lotkaField = lotkaVolterraField({ alpha: LV.alpha, beta: LV.beta, delta: LV.gamma, gamma: LV.delta })

/** The known part of the field, (αx, −δy). */
export const lotkaKnown = (y: Value): Value => mul(y, tensor([LV.alpha, -LV.delta]))

/** The candidate terms for the missing part: x, y, x², xy, y² (no constant). */
export const LV_LIBRARY = polynomialLibrary(2, 2, { bias: false })
/** Library names with the states called x and y. */
export const LV_TERMS = LV_LIBRARY.names.map((n) => n.replace(/x0/g, 'x').replace(/x1/g, 'y').replace(/ /g, ''))

/** STLSQ on the learned missing terms `[m][2]` at the states `[m][2]`: coefficients `[2][6]`. */
export function recoverMissing(states: number[][], missing: number[][], threshold: number): number[][] {
  const theta = states.map((s) => Array.from(toFlat(LV_LIBRARY.features(tensor(s)))))
  const c = toFlat(stlsq(theta, missing, { threshold }))
  const k = LV_TERMS.length
  return [0, 1].map((e) => Array.from(c.slice(k * e, k * e + k)))
}

/** The known terms plus a recovered polynomial, rolled out with RK4; rows past |1000| become NaN. */
export function rolloutRecovered(coefficients: number[][], start: readonly number[] = LV_START) {
  const xi = transpose(tensor(coefficients))
  const field = (_t: number, y: Value) => add(lotkaKnown(y), matmul(LV_LIBRARY.features(y), xi))
  return boundedRows(() => odeSolver('RK4', { dt: ROLL_DT })(field, tensor([...start]), ROLL_TIMES))
}

/** Rows of a solve, NaN from the first state past |1000| (or every row if the solve throws). */
export function boundedRows(solve: () => Value[]): number[][] {
  try {
    let gone = false
    return solve().map((s) => {
      const row = Array.from(toFlat(s))
      if (!gone && !row.every((v) => Math.abs(v) < 1000)) gone = true
      return gone ? row.map(() => Number.NaN) : row
    })
  } catch {
    return ROLL_TIMES.map(() => [Number.NaN, Number.NaN])
  }
}
