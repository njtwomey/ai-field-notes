/**
 * EM for the scalar linear-Gaussian model z_t = a z_{t−1} + w_t, x_t = z_t + v_t (w ~ N(0, q), v ~ N(0, r)), run in
 * the stage worker: the data are simulated from the true parameters, and the engine's EM (Kalman smoother E-step,
 * closed-form M-step) learns a, q and r from a fixed start with the observation weight and the prior held fixed.
 */
import { emAlgorithm, kalmanFilter, rtsSmoother, type LinearGaussianModel } from 'omai-engine/dynamics/filtering'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export const T = 200
export const ITERATIONS = 150
/** The steps whose smoothed state the figure draws. */
export const SHOWN = 100
export const TRUTH = { a: 0.9, q: 0.5, r: 1 }
export const START = { a: 0.2, q: 2, r: 0.2 }
/** Prior on the initial state z_0, held fixed. */
export const MU0 = 0
export const P0 = 1

export type Params = { a: number; q: number; r: number }

/** The scalar model as the engine's linear-Gaussian model. */
export const modelOf = ({ a, q, r }: Params): LinearGaussianModel => ({
  F: [[a]],
  H: [[1]],
  Q: [[q]],
  R: [[r]],
  x0: [MU0],
  P0: [[P0]],
})

export type EmFitInput = { seed: number }
export type EmFitResult = {
  seed: number
  truth: number[]
  x: number[]
  /** The parameters after k iterations (k = 0 is the start) and their log-likelihood. */
  history: (Params & { logLik: number })[]
  /** The smoothed state (E-step) under the parameters of each iteration, first SHOWN steps. */
  smoothed: number[][]
}

function simulate(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  let z = 0
  const truth: number[] = []
  const x: number[] = []
  for (let t = 0; t < T; t++) {
    z = TRUTH.a * z + Math.sqrt(TRUTH.q) * item(g.normal([]))
    truth.push(z)
    x.push(z + Math.sqrt(TRUTH.r) * item(g.normal([])))
  }
  return { truth, x }
}

/**
 * Simulate the data and run EM for ITERATIONS iterations. The engine's state after step k holds the parameters of
 * iteration k and the log-likelihood of iteration k − 1, so one extra step gives the last log-likelihood.
 */
export function emFit(input: EmFitInput, progress: (fraction: number) => void): EmFitResult {
  const data = simulate(input.seed)
  const algorithm = emAlgorithm(
    modelOf(START),
    data.x.map((v) => [v]),
    { learn: { H: false, x0: false, P0: false }, tol: 0 },
  )
  const states: { params: Params; logLik: number }[] = []
  for (const s of iterate(algorithm, { maxSteps: ITERATIONS + 1 })) {
    const m = s.state.model
    states.push({ params: { a: toFlat(m.F)[0], q: toFlat(m.Q)[0], r: toFlat(m.R)[0] }, logLik: s.state.logLikelihood })
    progress((0.7 * states.length) / (ITERATIONS + 2))
  }
  // EM stops early only when the log-likelihood stops changing exactly: hold the last iterate from then on.
  const history = Array.from({ length: ITERATIONS + 1 }, (_, k) => {
    const now = states[Math.min(k, states.length - 1)]
    const next = states[Math.min(k + 1, states.length - 1)]
    return { ...now.params, logLik: next.logLik }
  })
  const observations = data.x.map((v) => [v])
  const smoothed = history.map((h, k) => {
    const model = modelOf(h)
    progress(0.7 + (0.3 * k) / history.length)
    return Array.from(toFlat(rtsSmoother(model, kalmanFilter(model, observations)).means)).slice(0, SHOWN)
  })
  return { seed: input.seed, truth: data.truth, x: data.x, history, smoothed }
}
