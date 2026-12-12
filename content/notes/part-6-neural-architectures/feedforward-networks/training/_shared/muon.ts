/**
 * Stand-in for the engine's missing `muon` and `newtonSchulzOrthogonalise` (sketched in OMAI_ENGINE_GAPS.md): the
 * Newton–Schulz iteration that maps a matrix to the nearest semi-orthogonal matrix, and the Muon optimiser built on it
 * as an engine `GradientTransformation`. Remove once the engine has them.
 */
import type { GradientTransformation, LearningRate } from 'omai-engine/optim'
import { add, item, matmul, mul, norm, transpose, type Value } from 'omai-engine/tensor'

/** Coefficients (a, b, c) of the odd polynomial p(σ) = aσ + bσ³ + cσ⁵ applied to the singular values each iteration. */
export type Coefficients = readonly [number, number, number]

/** Jordan's tuned quintic: it pushes small singular values up fast and leaves them in about [0.7, 1.2]. */
export const QUINTIC: Coefficients = [3.4445, -4.775, 2.0315]
/** The classical cubic Newton–Schulz iteration p(σ) = (3σ − σ³)/2, which converges to exactly 1 but slowly from 0. */
export const CUBIC: Coefficients = [1.5, -0.5, 0]

/** The scalar polynomial the iteration applies to every singular value. */
export const nsPolynomial = (sigma: number, [a, b, c]: Coefficients): number =>
  a * sigma + b * sigma ** 3 + c * sigma ** 5

/**
 * Newton–Schulz orthogonalisation of a matrix M (m × n): normalise by the Frobenius norm, so every singular value is
 * at most 1, then apply X ← aX + b(XXᵀ)X + c(XXᵀ)²X `steps` times. The singular vectors are unchanged; each singular
 * value σ goes to p(σ), so the result approaches UVᵀ from the singular value decomposition M = UΣVᵀ.
 */
export function newtonSchulzOrthogonalise(m: Value, steps = 5, coefficients: Coefficients = QUINTIC): Value {
  const [a, b, c] = coefficients
  let x = mul(m, 1 / (item(norm(m)) + 1e-7))
  for (let k = 0; k < steps; k++) {
    const gram = matmul(x, transpose(x))
    const poly = add(mul(gram, b), mul(matmul(gram, gram), c))
    x = add(mul(x, a), matmul(poly, x))
  }
  return x
}

export type MuonOptions = {
  learningRate: LearningRate
  /** Momentum on the raw gradient (default 0.95). */
  momentum?: number
  /** Orthogonalise the Nesterov look-ahead g + βm instead of m (default true). */
  nesterov?: boolean
  nsSteps?: number
  coefficients?: Coefficients
}

/** Muon (Jordan et al. 2024) for one matrix parameter: orthogonalised momentum, scaled by max(1, rows/cols)^½. */
export function muon(options: MuonOptions): GradientTransformation<{ count: number; mu: Value | undefined }> {
  const beta = options.momentum ?? 0.95
  const nesterov = options.nesterov ?? true
  const steps = options.nsSteps ?? 5
  const coefficients = options.coefficients ?? QUINTIC
  return {
    name: 'muon',
    init: () => ({ count: 0, mu: undefined }),
    update: (grads, state) => {
      const g = grads as Value
      const lr = typeof options.learningRate === 'number' ? options.learningRate : options.learningRate(state.count)
      const mu = state.mu ? add(mul(state.mu, beta), g) : g
      const direction = nesterov ? add(g, mul(mu, beta)) : mu
      const o = newtonSchulzOrthogonalise(direction, steps, coefficients)
      const [rows = 1, cols = 1] = g.shape
      const updates = mul(o, -lr * Math.sqrt(Math.max(1, rows / cols)))
      return { updates, state: { count: state.count + 1, mu } }
    },
  }
}
