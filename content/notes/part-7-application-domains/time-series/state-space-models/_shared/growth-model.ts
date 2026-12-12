/**
 * The univariate nonstationary growth model of the particle-filter note, z_t = z_{t-1}/2 + 25 z_{t-1}/(1 + z_{t-1}²)
 * + 8 cos(1.2 t) + w_t and x_t = z_t²/20 + v_t, with its simulator, the engine's bootstrap particle filter on it (with
 * the ancestry of every step, for lineages) and the engine's extended Kalman filter on the same model.
 */
import {
  bootstrapParticleAlgorithm,
  extendedKalmanFilter,
  type ParticleModel,
  type Resampling,
} from 'omai-engine/dynamics/filtering'
import { Generator, keyFromPath, normal } from 'omai-engine/random'
import { add, concat, cos, div, item, mul, sliceAxis, square, sub, sum, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export const STEPS = 50
/** Process and measurement noise variances and the prior variance of z_0. */
export const Q = 10
export const R = 1
export const P0 = 5

/** The transition mean at step t (1-based). */
export const f = (z: number, t: number) => z / 2 + (25 * z) / (1 + z * z) + 8 * Math.cos(1.2 * t)
/** The observation mean: the square loses the sign of z. */
export const h = (z: number) => (z * z) / 20

/** The same transition on a tensor of states. */
const fTensor = (z: Value, t: Value | number): Value =>
  add(add(div(z, 2), div(mul(z, 25), add(square(z), 1))), mul(cos(mul(t, 1.2)), 8))
const hTensor = (z: Value): Value => div(square(z), 20)

/** A true track and its observations. */
export function simulate(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  let z = Math.sqrt(P0) * item(g.normal([]))
  const truth: number[] = []
  const obs: number[] = []
  for (let t = 1; t <= STEPS; t++) {
    z = f(z, t) + Math.sqrt(Q) * item(g.normal([]))
    truth.push(z)
    obs.push(h(z) + Math.sqrt(R) * item(g.normal([])))
  }
  return { truth, obs }
}

/** The model as the engine's particle filters take it: states [N, 1], step index t from 0. */
const growthModel: ParticleModel = {
  initial: (key, n) => mul(normal(key, [n, 1]), Math.sqrt(P0)),
  transition: (key, x, t) => add(fTensor(x, t + 1), mul(normal(key, x.shape), Math.sqrt(Q))),
  logLikelihood: (z, x) => mul(sum(square(sub(hTensor(x), z)), -1), -1 / (2 * R)),
}

export type When = 'always' | 'adaptive' | 'never'
/** Resample before each propagation when ESS / N of the previous weights falls below this. */
const THRESHOLD: Record<When, number> = { always: Number.POSITIVE_INFINITY, adaptive: 0.5, never: 0 }

export type ParticleRun = {
  /** Weighted mean at each step. */
  mean: number[]
  /** Effective sample size / N of the weights at each step. */
  ess: number[]
  /** Particles after propagation at each step (history[t][i]). */
  history: number[][]
  /** parent[t][i]: the index at step t − 1 of the particle that particle i at step t descends from. */
  parent: number[][]
  /** Normalised weights at each step. */
  weights: Float64Array[]
}

/**
 * The engine's bootstrap particle filter (resample when ESS / N falls below the threshold of `when`, then propagate
 * and weight), stepped so that the ancestry of every step is kept.
 */
export function particleFilter(obs: number[], n: number, scheme: Resampling, when: When, seed: number): ParticleRun {
  const algorithm = bootstrapParticleAlgorithm(
    growthModel,
    obs.map((v) => [v]),
    { particles: n, resampling: scheme, essThreshold: THRESHOLD[when], key: keyFromPath(0, 'particle-filter', seed) },
  )
  const states = Array.from(iterate(algorithm, { maxSteps: obs.length }), (s) => s.state).slice(1)
  const last = states[states.length - 1]
  const weights = last.weights.map((w) => Float64Array.from(w))
  return {
    mean: last.means.map((m) => m[0]),
    ess: weights.map((w) => 1 / w.reduce((a, v) => a + v * v, 0) / n),
    history: last.history.map((p) => Array.from(toFlat(p))),
    parent: states.map((s) => [...s.ancestors]),
    weights,
  }
}

/**
 * The engine's extended Kalman filter on the same model. The transition depends on the step, so the state carries the
 * step as a second, noiseless coordinate: [z, t] ↦ [f(z, t + 1), t + 1].
 */
export function extendedKalman(obs: number[]): number[] {
  const run = extendedKalmanFilter(
    {
      f: (x) => {
        const z = sliceAxis(x, 0, 0, 1)
        const t = add(sliceAxis(x, 0, 1, 2), 1)
        return concat([fTensor(z, t), t])
      },
      h: (x) => hTensor(sliceAxis(x, 0, 0, 1)),
      Q: [
        [Q, 0],
        [0, 0],
      ],
      R: [[R]],
      x0: [0, 0],
      P0: [
        [P0, 0],
        [0, 0],
      ],
    },
    obs.map((v) => [v]),
  )
  const m = toFlat(run.means)
  return obs.map((_, t) => m[2 * t])
}
