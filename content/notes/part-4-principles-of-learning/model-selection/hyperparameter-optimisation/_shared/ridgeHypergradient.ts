import { solve } from 'omai-engine/numerics/linalg'
import { foldIn, normal, type Key } from 'omai-engine/random'
import {
  add,
  asTensor,
  eye,
  item,
  matmul,
  mean,
  mul,
  neg,
  reshape,
  square,
  sub,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'
import type { Algorithm } from 'omai-engine/trace'

/** Rows of a linear-regression sample: X standard normal [n, d] and y = X w + noise · ε. */
export type RegressionSample = { readonly x: Value; readonly y: Value }

/** n rows of y = X w + noise ε with standard-normal inputs and errors, from one key. */
export function linearRegressionSample(
  key: Key,
  n: number,
  weights: readonly number[],
  noise: number,
): RegressionSample {
  const x = normal(foldIn(key, 0), [n, weights.length])
  const y = asTensor(
    toFlat(add(reshape(matmul(x, reshape([...weights], [-1, 1])), [-1]), mul(normal(foldIn(key, 1), [n]), noise))),
  )
  return { x, y }
}

/** The validation loss of ridge regression at a penalty, and its derivatives in λ and in ln λ. */
export type Hypergradient = { readonly loss: number; readonly gradient: number; readonly logGradient: number }

/**
 * Ridge regression with an intercept, fitted on centred training rows, w(λ) = (XᵀX + λI)⁻¹ Xᵀy, scored by the mean
 * squared error on validation rows (centred with the training means), and the hypergradient of that loss by the
 * implicit function theorem: dw/dλ = −(XᵀX + λI)⁻¹ w, so dL/dλ = ∇_w L · dw/dλ, one extra solve (Bengio, 2000).
 * Composed from tensor algebra and a dense solve.
 */
export function ridgeHypergradient(train: RegressionSample, val: RegressionSample): (lambda: number) => Hypergradient {
  const xMean = mean(train.x, 0)
  const yMean = item(mean(train.y))
  const xc = sub(train.x, xMean)
  const yc = sub(train.y, yMean)
  const gram = matmul(transpose(xc), xc)
  const q = reshape(matmul(transpose(xc), reshape(yc, [-1, 1])), [-1])
  const d = toFlat(q).length
  const v = sub(val.x, xMean)
  const yv = sub(val.y, yMean)
  const m = toFlat(yv).length
  return (lambda) => {
    const a = add(gram, mul(eye(d), lambda))
    const w = solve(a, q)
    const r = sub(yv, reshape(matmul(v, reshape(w, [-1, 1])), [-1]))
    const loss = item(mean(square(r)))
    // ∇_w L = −(2/m) Vᵀ r, and dw/dλ = −A⁻¹ w.
    const g = mul(reshape(matmul(transpose(v), reshape(r, [-1, 1])), [-1]), -2 / m)
    const dw = neg(solve(a, w))
    const gradient = item(matmul(reshape(g, [1, -1]), reshape(dw, [-1, 1])))
    return { loss, gradient, logGradient: lambda * gradient }
  }
}

export type HyperDescentState = {
  readonly t: number
  readonly lambda: number
  readonly loss: number
  readonly gradient: number
}

/** Gradient descent on ln λ with step η, from λ₀, against the hypergradient: ln λ ← ln λ − η dL/d ln λ. */
export function ridgeHyperDescentAlgorithm(
  evaluate: (lambda: number) => Hypergradient,
  options: { readonly lambda0: number; readonly eta: number },
): Algorithm<HyperDescentState> {
  const stateOf = (t: number, lambda: number): HyperDescentState => {
    if (!(lambda > 0) || !Number.isFinite(lambda)) return { t, lambda, loss: NaN, gradient: NaN }
    const h = evaluate(lambda)
    return { t, lambda, loss: h.loss, gradient: h.logGradient }
  }
  return {
    name: 'ridge-hyper-descent',
    config: { eta: options.eta },
    init: () => stateOf(0, options.lambda0),
    step: (s) => stateOf(s.t + 1, Math.exp(Math.log(s.lambda) - options.eta * s.gradient)),
  }
}
