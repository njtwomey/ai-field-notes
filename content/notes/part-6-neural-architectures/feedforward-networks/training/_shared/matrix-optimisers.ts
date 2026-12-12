/**
 * A matrix least-squares problem for comparing optimisers that treat a weight matrix as a matrix (Shampoo, Muon)
 * against ones that treat it as a list of numbers (SGD with momentum, Adam). The loss is
 * L(W) = ½‖A(W − W*)B‖²_F for an n × n parameter W, with A and B fixed matrices whose singular values fall
 * geometrically from 1 to κ^(−1/4), so the Hessian B Bᵀ ⊗ AᵀA has condition number κ and is exactly a Kronecker
 * product: the structure Shampoo assumes. Every optimiser is an engine `GradientTransformation`, with a cosine decay of
 * its step size over the run.
 */
import {
  adam,
  applyUpdates,
  cosineDecay,
  muon,
  newtonSchulzCubic,
  newtonSchulzQuintic,
  sgd,
  shampoo,
  type GradientTransformation,
} from 'omai-engine/optim'
import { svd } from 'omai-engine/numerics/linalg'
import { keyFromPath, normal } from 'omai-engine/random'
import { item, matmul, mul, sub, sum, square, tensor, transpose, zeros, type Value } from 'omai-engine/tensor'

export type MatrixOptimiserId = 'momentum' | 'adam' | 'shampoo' | 'muon'

export const MATRIX_OPTIMISERS: { id: MatrixOptimiserId; label: string }[] = [
  { id: 'momentum', label: 'SGD + momentum' },
  { id: 'adam', label: 'Adam' },
  { id: 'shampoo', label: 'Shampoo' },
  { id: 'muon', label: 'Muon' },
]

export type MatrixProblem = {
  n: number
  a: Value
  b: Value
  target: Value
  loss: (w: Value) => number
  grad: (w: Value) => Value
}

/**
 * An m × n matrix with random singular vectors and the given singular values (min(m, n) of them, largest first).
 * `which` separates the draws of one seed.
 */
export function withSpectrum(m: number, n: number, singular: number[], seed: number, which: number): Value {
  const g = normal(keyFromPath(seed, 7300, which), [m, n])
  const { u, vh } = svd(g) // thin: u is m × r and vh is r × n, r = min(m, n)
  return matmul(mul(u, tensor(singular)), vh)
}

export function matrixProblem(n: number, kappa: number, seed: number): MatrixProblem {
  const low = kappa ** -0.25
  const singular = Array.from({ length: n }, (_, i) => low ** (i / Math.max(1, n - 1)))
  const a = withSpectrum(n, n, singular, seed, 0)
  const b = withSpectrum(n, n, singular, seed, 1)
  const target = normal(keyFromPath(seed, 7300, 2), [n, n])
  const ata = matmul(transpose(a), a)
  const bbt = matmul(b, transpose(b))
  const residual = (w: Value) => matmul(matmul(a, sub(w, target)), b)
  return {
    n,
    a,
    b,
    target,
    loss: (w) => 0.5 * item(sum(square(residual(w)))),
    grad: (w) => matmul(matmul(ata, sub(w, target)), bbt),
  }
}

export type MatrixRates = Record<MatrixOptimiserId, number>

function optimiser(
  id: MatrixOptimiserId,
  lr: number,
  steps: number,
  nsSteps: number,
  cubic: boolean,
): GradientTransformation {
  const rate = cosineDecay(lr, steps)
  switch (id) {
    case 'momentum':
      return sgd({ learningRate: rate, momentum: 0.9 })
    case 'adam':
      return adam({ learningRate: rate })
    case 'shampoo':
      return shampoo({ learningRate: rate, momentum: 0.9, eps: 1e-6 })
    case 'muon':
      return muon({
        learningRate: rate,
        nsSteps,
        coefficients: cubic ? newtonSchulzCubic : newtonSchulzQuintic,
      }) as GradientTransformation
  }
}

/** Loss per step for one optimiser from W = 0; stops early when the loss becomes non-finite. */
export function runMatrix(
  problem: MatrixProblem,
  id: MatrixOptimiserId,
  lr: number,
  steps: number,
  nsSteps = 5,
  cubic = false,
): { losses: number[]; diverged: boolean } {
  const opt = optimiser(id, lr, steps, nsSteps, cubic)
  let w: Value = zeros([problem.n, problem.n])
  let state = opt.init(w)
  const losses = [problem.loss(w)]
  for (let t = 0; t < steps; t++) {
    const out = opt.update(problem.grad(w), state, w)
    state = out.state
    w = applyUpdates(w, out.updates) as Value
    const l = problem.loss(w)
    if (!Number.isFinite(l) || l > 1e12) return { losses, diverged: true }
    losses.push(l)
  }
  return { losses, diverged: false }
}
