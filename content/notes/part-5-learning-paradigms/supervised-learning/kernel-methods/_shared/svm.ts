import { smoAlgorithm, smoRho } from 'omai-engine/optim'
import { runAlgorithm } from 'omai-engine/trace'

export type Point = [number, number]
export type Kernel2 = (a: Point, b: Point) => number

export const linearKernel: Kernel2 = (a, b) => a[0] * b[0] + a[1] * b[1]

export type SvmFit = {
  /** Dual variables, one per training point, in [0, C]. */
  alpha: number[]
  b: number
  iterations: number
  /** Largest KKT violation m(α) − M(α) at termination. */
  gap: number
}

/**
 * Solves min ½ αᵀQα − 1ᵀα subject to 0 ≤ α ≤ C and yᵀα = 0, with Q_ij = y_i y_j k(x_i, x_j), by omai's SMO (LIBSVM's
 * second-order working-set selection). Labels are read as ±1 (y > 0 is +1).
 */
export function trainSvm(x: Point[], y: number[], C: number, kernel: Kernel2, tol = 1e-4, maxIter = 20000): SvmFit {
  const n = x.length
  const labels = y.map((v) => (v > 0 ? 1 : -1))
  const Q = x.map((a, i) => x.map((b, j) => labels[i] * labels[j] * kernel(a, b)))
  // Without shrinking the gradient stays complete, so the bias can be read off the final state.
  const alg = smoAlgorithm({ Q, p: Array<number>(n).fill(-1), y: labels, C }, { tol, shrinking: false })
  const { state } = runAlgorithm(alg, { maxSteps: maxIter })
  const rho = smoRho(state.alpha, state.grad, Float64Array.from(labels), new Float64Array(n).fill(C))
  return { alpha: Array.from(state.alpha), b: -rho, iterations: state.iterations, gap: state.violation }
}
