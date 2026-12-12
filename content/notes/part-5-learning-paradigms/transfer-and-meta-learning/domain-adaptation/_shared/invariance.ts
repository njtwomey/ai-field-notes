/**
 * Linear regression on Arjovsky et al.'s structural model with two training environments, composed from engine calls.
 * It serves the figure of `domain-generalisation` (through `invariance-runs.stage.ts`).
 *
 * In each environment X1 ~ N(0, a), Y = X1 + N(0, b) and X2 = Y + N(0, c). The predictor is beta1 X1 + beta2 X2 with no
 * intercept. Two variants set the variances from the environment parameter s:
 *
 * - `label` (Arjovsky et al.): a = b = s and c = 1, so the noise on Y grows with s;
 * - `spurious`: a = b = 1 and c = s, so only the link from Y to X2 varies.
 *
 * Four objectives are minimised by full-batch Adam (engine `adam`, `valueAndGrad`) on the samples of the
 * training environments, each risk the engine `mse`:
 *
 * - `erm`: the mean of the environments' risks (engine `irmObjective` with weight 0);
 * - `irm`: IRMv1 (engine `irmObjective`), the weight ramped in after a quarter of the steps;
 * - `vrex`: the mean risk plus the weighted variance of the risks (engine `vrexObjective`);
 * - `group-dro`: the q-weighted sum of risks, with q updated by exponentiated gradient on the risks
 *   (Sagawa et al.'s online algorithm), a stand-in for an engine group DRO objective.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { irmObjective, mse, vrexObjective } from 'omai-engine/losses'
import { adam, applyUpdates } from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import { add, item, matmul, mul, tensor, toFlat, type Value } from 'omai-engine/tensor'

export type Variant = 'label' | 'spurious'
export type Objective = 'erm' | 'irm' | 'vrex' | 'group-dro'
export const OBJECTIVES: readonly Objective[] = ['erm', 'irm', 'vrex', 'group-dro']

/** The variances (a, b, c) of X1, the noise on Y and the noise on X2 in an environment with parameter s. */
export function variances(s: number, variant: Variant): [number, number, number] {
  return variant === 'label' ? [s, s, 1] : [1, 1, s]
}

/**
 * The population risk E[(beta1 X1 + beta2 X2 - Y)^2] in an environment with parameter s. The residual is
 * (beta1 + beta2 - 1) X1 + (beta2 - 1) N_Y + beta2 N_2, whose three terms are independent.
 */
export function populationRisk(beta: readonly number[], s: number, variant: Variant): number {
  const [a, b, c] = variances(s, variant)
  const b1 = beta[0] ?? 0
  const b2 = beta[1] ?? 0
  return (b1 + b2 - 1) ** 2 * a + (b2 - 1) ** 2 * b + b2 ** 2 * c
}

/** The least-squares coefficients of Y on (X1, X2) in an environment with parameter s. */
export function leastSquares(s: number, variant: Variant): [number, number] {
  const [, b, c] = variances(s, variant)
  // Normal equations: a b1 + a b2 = a and a b1 + (a + b + c) b2 = a + b, so b1 + b2 = 1 and b2 = b / (b + c).
  const b2 = b / (b + c)
  return [1 - b2, b2]
}

/** One environment's samples: inputs [n, 2] as (X1, X2) and targets [n]. */
export interface Environment {
  x: number[][]
  y: number[]
}

export function environment(o: { s: number; variant: Variant; n: number; seed: number; index: number }): Environment {
  const [a, b, c] = variances(o.s, o.variant)
  const z = (part: number) => toFlat(normal(keyFromPath(o.seed, o.index, part), [o.n])) as number[]
  const [z1, z2, z3] = [z(0), z(1), z(2)]
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < o.n; i++) {
    const x1 = Math.sqrt(a) * (z1[i] ?? 0)
    const yi = x1 + Math.sqrt(b) * (z2[i] ?? 0)
    x.push([x1, yi + Math.sqrt(c) * (z3[i] ?? 0)])
    y.push(yi)
  }
  return { x, y }
}

export interface FitOptions {
  objective: Objective
  /** Penalty weight (IRM, V-REx) or step size of the group weights (group DRO). */
  weight: number
  steps: number
  rate: number
  /** Record beta every this many steps. */
  every?: number
}

export interface Fit {
  /** beta after each recorded step, starting from (0, 0). */
  path: [number, number][]
  beta: [number, number]
  /** Final group weights q (group DRO) or uniform weights. */
  q: number[]
}

/** Fit beta from (0, 0) on the training environments with one objective. */
export function fitInvariant(envs: readonly Environment[], o: FitOptions): Fit {
  const xs = envs.map((e) => tensor(e.x))
  const ys = envs.map((e) => tensor(e.y))
  const every = o.every ?? 10
  const ramp = Math.floor(o.steps / 4)
  let q = envs.map(() => 1 / envs.length)
  const batches = (beta: Value) => xs.map((x, k) => ({ scores: matmul(x, beta), target: ys[k] as Value }))
  const loss =
    (stepIndex: number) =>
    (p: { beta: Value }): Value => {
      const env = batches(p.beta)
      switch (o.objective) {
        case 'erm':
          return irmObjective(env, { risk: mse, penaltyWeight: 0 }).total
        case 'irm': {
          // Arjovsky et al. train with a small weight first and divide the loss by the weight once it is large.
          const w = stepIndex < ramp ? 1 : o.weight
          return mul(1 / Math.max(1, w), irmObjective(env, { risk: mse, penaltyWeight: w }).total)
        }
        case 'vrex': {
          const w = stepIndex < ramp ? 1 : o.weight
          return mul(1 / Math.max(1, w), vrexObjective(env, { risk: mse, penaltyWeight: w }).total)
        }
        case 'group-dro':
          return env.map((e, k) => mul(q[k] ?? 0, mse(e.scores, e.target))).reduce((s, r) => add(s, r))
      }
    }
  const opt = adam({ learningRate: o.rate })
  type P = { beta: Value }
  let params: P = { beta: tensor([0, 0]) }
  let state = opt.init(params)
  const path: [number, number][] = [[0, 0]]
  for (let t = 0; t < o.steps; t++) {
    if (o.objective === 'group-dro') {
      // Exponentiated gradient on the group weights: raise the weight of the environments with the larger risk.
      const risks = batches(params.beta).map((e) => item(mse(e.scores, e.target)))
      const raised = q.map((v, k) => v * Math.exp(o.weight * (risks[k] ?? 0)))
      const total = raised.reduce((s, v) => s + v, 0)
      q = raised.map((v) => v / total)
    }
    const { grad } = valueAndGrad(loss(t))(params)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as P
    if ((t + 1) % every === 0) {
      const b = toFlat(params.beta) as number[]
      path.push([b[0] ?? 0, b[1] ?? 0])
    }
  }
  const b = toFlat(params.beta) as number[]
  return { path, beta: [b[0] ?? 0, b[1] ?? 0], q }
}
