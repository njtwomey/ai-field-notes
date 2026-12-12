/**
 * Noise-contrastive estimation of an unnormalised one-dimensional density with the engine's
 * `noiseContrastiveEstimation`: the model is a quartic exponential family log p̃(x) = θ₁u + θ₂u² + θ₃u³ + θ₄u⁴ + c in
 * the standardised u = (x − m)/s, and the noise is a normal distribution. Maximum likelihood with the normaliser by
 * quadrature (the engine's `newtonMle`) is the baseline.
 */
import { normal } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { mean, newtonMle, noiseContrastiveEstimation, std } from 'omai-engine/stats'
import { add, logsumexp, matmul, mul, sub, sum, toFlat, type Value } from 'omai-engine/tensor'

/** The model's features of x: u, u², u³, u⁴ and, when `constant` is set, a 1 for c. */
function features(xs: readonly number[], m: number, s: number, constant: boolean): number[][] {
  return xs.map((x) => {
    const u = (x - m) / s
    const row = [u, u * u, u * u * u, u * u * u * u]
    return constant ? [...row, 1] : row
  })
}

/** A wide grid for the normaliser by quadrature. */
const QUADRATURE = Array.from({ length: 1201 }, (_, i) => -12 + (30 * i) / 1200)
const DX = QUADRATURE[1] - QUADRATURE[0]

/** log ∫ exp(Φη) dx on the quadrature grid. */
function logIntegral(phi: number[][], eta: Value | readonly number[]): Value {
  return add(logsumexp(matmul(phi, eta as Value)), Math.log(DX))
}

export interface NceFit {
  /** θ₁ … θ₄ and c. */
  readonly eta: number[]
  /** The fitted c, the model's estimate of −log Z. */
  readonly c: number
  /** log ∫ p̃ of the fitted model by quadrature: 0 when the fit normalises itself. */
  readonly logMass: number
  readonly converged: boolean
}

export interface NceProblem {
  readonly data: readonly number[]
  /** Noise points per data point, ν. */
  readonly nu: number
  /** The noise standard deviation as a multiple of the data's. */
  readonly noiseScale: number
  readonly seed: number
}

/** The standardisation and the noise distribution of a problem. */
export function setup(problem: NceProblem) {
  const { data } = problem
  const m = mean([...data])
  const s = std([...data], { ddof: 1 })
  return { m, s, noise: normal(m, problem.noiseScale * s) }
}

/** Fit the model by noise-contrastive estimation: logistic regression of data against νn noise draws. */
export function fitNce(problem: NceProblem): NceFit {
  const { data, nu, seed } = problem
  const { m, s, noise } = setup(problem)
  const fit = noiseContrastiveEstimation({
    data: [...data],
    logModel: (theta, x) => matmul(features(Array.from(toFlat(x as Value)), m, s, false), theta),
    theta0: [0, -0.5, 0, 0],
    c0: -Math.log(s * Math.sqrt(2 * Math.PI)),
    noise,
    nu,
    key: keyFromPath(0, seed),
    maxIterations: 100,
  })
  const eta = [...Array.from(toFlat(fit.theta)), fit.c]
  const logMass = toFlat(logIntegral(features(QUADRATURE, m, s, true), eta))[0]
  return { eta, c: fit.c, logMass, converged: fit.converged }
}

/** Fit the same family by maximum likelihood, with the normaliser computed by quadrature at every step. */
export function fitMle(problem: NceProblem): NceFit {
  const { data } = problem
  const { m, s } = setup(problem)
  const phiData = features(data, m, s, false)
  const phiGrid = features(QUADRATURE, m, s, false)
  const n = data.length
  const objective = (theta: Value): Value => sub(sum(matmul(phiData, theta)), mul(logIntegral(phiGrid, theta), n))
  const fit = newtonMle(objective, [0, -0.5, 0, 0], { maxIterations: 100 })
  const theta = Array.from(toFlat(fit.eta))
  const c = -toFlat(logIntegral(phiGrid, theta))[0]
  return { eta: [...theta, c], c, logMass: 0, converged: fit.converged }
}

/** The fitted density exp(log p̃) at each point. */
export function densityOf(problem: NceProblem, fit: NceFit, xs: readonly number[]): number[] {
  const { m, s } = setup(problem)
  return features(xs, m, s, true).map((row) => Math.exp(row.reduce((a, v, k) => a + v * fit.eta[k], 0)))
}
