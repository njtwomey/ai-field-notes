/**
 * Kepler's equation M = E − e sin E and the three anomalies of an elliptical orbit. The residual and its derivative
 * are written here; Newton's method itself is `newton` from `omai-engine/numerics/roots`.
 */
import { newtonAlgorithm, type NewtonOptions } from 'omai-engine/numerics/roots'
import { iterate, runAlgorithm } from 'omai-engine/trace'

/** f(E) = E − e sin E − M, for eccentricity e in [0, 1) and mean anomaly M (radians). */
export const keplerResidual = (e: number, M: number) => (E: number) => E - e * Math.sin(E) - M

/** f′(E) = 1 − e cos E, the derivative of the residual. */
export const keplerDerivative = (e: number) => (E: number) => 1 - e * Math.cos(E)

/**
 * Newton's options: the derivative, and a stop once a step is below 2·10⁻¹² + 4ε|E|. A run also stops on an iterate
 * where the residual is exactly 0; the engine finds that at the start of the next step and repeats the iterate (rule
 * `root`), so that repeat is dropped and not counted.
 */
const newtonOptions = (e: number, maxIterations: number): NewtonOptions => ({
  fprime: keplerDerivative(e),
  tol: 2e-12,
  rtol: 4 * Number.EPSILON,
  maxIterations,
})

/** g(E) = E − e sin E, the mean anomaly as a function of the eccentric anomaly. */
export const meanFromEccentric = (e: number, E: number) => E - e * Math.sin(E)

/** The most Newton steps any run takes. */
export const MAX_NEWTON = 50

/** Newton's iterates E₀, E₁, … on Kepler's equation from E₀, until the step falls below 10⁻¹² or MAX_NEWTON steps. */
export function newtonIterates(e: number, M: number, E0: number, steps = MAX_NEWTON): number[] {
  const out: number[] = []
  let repeat = false
  for (const { state } of iterate(newtonAlgorithm(keplerResidual(e, M), E0, newtonOptions(e, steps + 1)), {
    maxSteps: steps + 1,
  })) {
    out.push(state.x)
    repeat = state.rule === 'root'
    if (!Number.isFinite(state.x)) break
  }
  if (repeat) out.pop()
  return out.slice(0, steps + 1)
}

/** Newton's method from E₀ for at most `cap` counted steps: the last iterate, the steps taken and whether it converged. */
function solve(e: number, M: number, E0: number, cap: number): { E: number; steps: number; converged: boolean } {
  const { state } = runAlgorithm(newtonAlgorithm(keplerResidual(e, M), E0, newtonOptions(e, cap + 1)), {
    maxSteps: cap + 1,
  })
  const steps = state.rule === 'root' ? state.iteration - 1 : state.iteration
  return { E: state.x, steps: Math.min(steps, cap), converged: state.flag === 'converged' && steps <= cap }
}

/** The number of Newton steps to converge from E₀, or `cap` if the run has not converged by then. */
export function stepsToConverge(e: number, M: number, E0: number, cap = 100): number {
  const r = solve(e, M, E0, cap)
  return r.converged ? r.steps : cap
}

/** The eccentric anomaly E for mean anomaly M, by Newton's method from E₀ = π (which converges for every e < 1). */
export function eccentricAnomaly(e: number, M: number): { E: number; steps: number } {
  const { E, steps } = solve(e, M, Math.PI, 100)
  return { E, steps }
}

/** The true anomaly ν from the eccentric anomaly: tan(ν/2) = √((1 + e)/(1 − e)) tan(E/2), on the branch of E. */
export function trueFromEccentric(e: number, E: number): number {
  const nu = 2 * Math.atan2(Math.sqrt(1 + e) * Math.sin(E / 2), Math.sqrt(1 - e) * Math.cos(E / 2))
  // atan2 lands in (−2π, 2π]; shift it onto E's turn so ν and E advance together.
  return nu + 2 * Math.PI * Math.round((E - nu) / (2 * Math.PI))
}
