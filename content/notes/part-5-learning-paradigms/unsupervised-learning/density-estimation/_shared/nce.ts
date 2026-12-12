/**
 * Noise-contrastive estimation of an unnormalised one-dimensional density, composed from engine pieces: the model is a
 * quartic exponential family log p̃(x) = θ₁u + θ₂u² + θ₃u³ + θ₄u⁴ + c in the standardised u = (x − m)/s, the noise is
 * a normal distribution, and the classification log-likelihood is maximised by the engine's Newton method
 * (`newtonMle`). Stands in for a missing engine function (OMAI_ENGINE_GAPS.md, density-estimation-1:
 * `noiseContrastiveEstimation`). Maximum likelihood with the normaliser by quadrature is the baseline.
 */
import { normal } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { mean, newtonMle, std } from 'omai-engine/stats'
import { add, logsumexp, matmul, mul, neg, softplus, sub, sum, toFlat, type Value } from 'omai-engine/tensor'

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
  const count = Math.max(1, Math.round(nu * data.length))
  const draws = Array.from(toFlat(noise.sample(keyFromPath(0, seed), [count])))
  const phiData = features(data, m, s, true)
  const phiNoise = features(draws, m, s, true)
  // The classifier's logit G(x) = log p̃(x) − log(ν q(x)); the offset is fixed.
  const offset = (xs: readonly number[]) => add(toFlat(noise.logProb([...xs])), Math.log(nu))
  const offData = offset(data)
  const offNoise = offset(draws)
  const objective = (eta: Value): Value => {
    const gData = sub(matmul(phiData, eta), offData)
    const gNoise = sub(matmul(phiNoise, eta), offNoise)
    return neg(add(sum(softplus(neg(gData))), sum(softplus(gNoise))))
  }
  const start = [0, -0.5, 0, 0, -Math.log(s * Math.sqrt(2 * Math.PI))]
  const fit = newtonMle(objective, start, { maxIterations: 100 })
  const eta = Array.from(toFlat(fit.eta))
  const logMass = toFlat(logIntegral(features(QUADRATURE, m, s, true), eta))[0]
  return { eta, c: eta[4], logMass, converged: fit.converged }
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
