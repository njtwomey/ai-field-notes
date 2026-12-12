import { matchingPursuitAlgorithm, orthogonalMatchingPursuitAlgorithm } from 'omai-engine/optim'
import { div, matmul, maximum, norm, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** One state of a pursuit, as the figures read it. */
export interface PursuitStep {
  /** Steps taken: atoms picked. */
  readonly t: number
  /** The coefficients x, one per atom. */
  readonly x: number[]
  /** The residual r = y − Dx. */
  readonly residual: number[]
  readonly residualNorm: number
  /** The atoms picked so far in the order picked; matching pursuit lists an atom again each time it is picked. */
  readonly support: number[]
  /** The normalised correlations dⱼᵀr / ‖dⱼ‖ of the residual with every atom. */
  readonly correlations: number[]
}

/**
 * Every state of matching pursuit or orthogonal matching pursuit on y ≈ Dx (D is m × k, atoms as columns), from step 0
 * up to `maxSteps` atoms, stopping once ‖r‖ ≤ 10⁻¹⁰ ‖y‖. Orthogonal matching pursuit runs on the atoms scaled to unit
 * norm, so both pick the atom of largest normalised correlation.
 */
export function pursuitSteps(method: 'mp' | 'omp', D: number[][], y: number[], maxSteps: number): PursuitStep[] {
  const scale = maximum(norm(D, 2, 0), 1e-300)
  const tol = (1e-10 * Math.hypot(...y)) ** 2
  const algorithm =
    method === 'mp'
      ? matchingPursuitAlgorithm(D, y, { tol })
      : orthogonalMatchingPursuitAlgorithm(div(D, scale), y, { tol })
  const steps: PursuitStep[] = []
  for (const { t, state } of iterate(algorithm, { maxSteps })) {
    const x = method === 'mp' ? Array.from(state.x) : toFlat(div(state.x, scale))
    const residual = Array.from(state.residual)
    // omai's matching pursuit lists each atom once; the atom picked at a step is the one whose coefficient moved.
    const prev = steps.at(-1)
    // A signal already within the tolerance (y = 0) takes no step, as omai's orthogonal pursuit does from its start.
    if (prev !== undefined && prev.residualNorm ** 2 <= tol) break
    const support =
      method === 'omp' || prev === undefined
        ? [...state.support]
        : [
            ...prev.support,
            x.reduce((best, v, j) => (Math.abs(v - prev.x[j]) > Math.abs(x[best] - prev.x[best]) ? j : best), 0),
          ]
    const correlations = toFlat(div(matmul(residual, D), scale))
    steps.push({ t, x, residual, residualNorm: state.residualNorm, support, correlations })
  }
  return steps
}
