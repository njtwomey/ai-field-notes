/**
 * EM for a linear-Gaussian state-space model, the compute behind the EM specimen (run in `em.worker.ts`): 200
 * observations of an AR(1) state seen through noise, and omai-engine's EM (Kalman smoother E-step, closed-form M-step)
 * learning A, Q and R from a start, with C, the prior mean and the prior variance held fixed.
 */
import { emAlgorithm, type LinearGaussianModel, simulateStateSpace } from 'omai-engine/dynamics/filtering'
import { keyFromPath } from 'omai-engine/random'
import { matmul, reshape, type TensorLike, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export const EM_TRUTH = { A: 0.95, C: 1, Q: 0.2, R: 1, m0: 0, P0: 1 }
export const EM_N = 200
export const EM_ITERATIONS = 150

/** x ↦ A x on a single state, the form omai's simulator takes for the dynamics and the observation. */
const linear = (A: TensorLike) => (x: Value) => reshape(matmul(A, reshape(x, [-1, 1])), [-1])

/** The 200 observations, simulated once from the true model. */
export function emObservations(): number[] {
  const { A, C, Q, R, m0, P0 } = EM_TRUTH
  const sim = simulateStateSpace(
    { f: linear([[A]]), h: linear([[C]]), Q: [[Q]], R: [[R]], x0: [m0], P0: [[P0]] },
    EM_N,
    keyFromPath(0, 'em'),
  )
  return Array.from(toFlat(sim.observations))
}

/** The scalar model with C = 1 and the true prior. */
export const emModel = (A: number, Q: number, R: number): LinearGaussianModel => ({
  F: [[A]],
  H: [[EM_TRUTH.C]],
  Q: [[Q]],
  R: [[R]],
  x0: [EM_TRUTH.m0],
  P0: [[EM_TRUTH.P0]],
})

export type EmFitInput = { a0: number }
export type EmStep = { A: number; Q: number; R: number; logLik: number }
export type EmFitResult = { input: EmFitInput; y: number[]; history: EmStep[] }

/**
 * EM_ITERATIONS iterations of EM from A = a0, Q = 1, R = 3. The engine's state after step k holds the parameters of
 * iteration k and the log-likelihood of iteration k − 1, so one extra step gives the last log-likelihood; an early stop
 * (the log-likelihood exactly unchanged) holds the last iterate.
 */
export function emFit(input: EmFitInput, progress: (fraction: number) => void): EmFitResult {
  const y = emObservations()
  const algorithm = emAlgorithm(
    emModel(input.a0, 1, 3),
    y.map((v) => [v]),
    { learn: { H: false, x0: false, P0: false }, tol: 0 },
  )
  const states: { A: number; Q: number; R: number; logLik: number }[] = []
  for (const { state } of iterate(algorithm, { seed: 0, maxSteps: EM_ITERATIONS + 1 })) {
    const m = state.model
    states.push({
      A: toFlat(m.F)[0] ?? Number.NaN,
      Q: toFlat(m.Q)[0] ?? Number.NaN,
      R: toFlat(m.R)[0] ?? Number.NaN,
      logLik: state.logLikelihood,
    })
    progress(states.length / (EM_ITERATIONS + 2))
  }
  const history = Array.from({ length: EM_ITERATIONS + 1 }, (_, k) => {
    const now = states[Math.min(k, states.length - 1)] ?? { A: Number.NaN, Q: Number.NaN, R: Number.NaN, logLik: 0 }
    const next = states[Math.min(k + 1, states.length - 1)] ?? now
    return { A: now.A, Q: now.Q, R: now.R, logLik: next.logLik }
  })
  return { input, y, history }
}
