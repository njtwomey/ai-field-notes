/**
 * A 2-D point robot that must pass a round obstacle on its way from the start to the goal, with demonstrations that go
 * round either side. The action is the heading (a 2-D vector of length about one; the robot moves 0.1 of it per step).
 * The demonstrations' conditional action distribution at a state is a Gaussian mixture over the demonstrated actions
 * at nearby states (kernel weights): the regression (MSE) policy acts with its mean, and the diffusion policy samples
 * it by DDPM denoising with the mixture's exact noise prediction (omai `gaussianMixtureTruth`, `ddpmSampler`). A
 * trained diffusion policy learns that noise prediction with a network; the exact one isolates what sampling buys.
 */
import { keyFromPath, uniform } from 'omai-engine/random'
import { ddpmSampler, gaussianMixtureTruth, linearSchedule } from 'omai-engine/stochastic'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export const START: [number, number] = [0, 0]
export const GOAL: [number, number] = [0, 3]
export const OBSTACLE = { x: 0, y: 1.5, r: 0.5 }
export const STEP = 0.1
export const GOAL_RADIUS = 0.25
/** Spread of each mixture component around its demonstrated action. */
export const ACTION_STD = 0.12
/** Mixture components per state: the demonstrated actions with the largest kernel weights. */
const NEIGHBOURS = 40
const SCHEDULE = linearSchedule()

export type Pair = { readonly s: readonly [number, number]; readonly a: readonly [number, number] }
export type Demo = { readonly x: number[]; readonly y: number[]; readonly side: number }

/** Points every STEP along the polyline through `points`. */
function resample(points: readonly (readonly [number, number])[]): [number, number][] {
  const out: [number, number][] = [[points[0][0], points[0][1]]]
  let carry = 0
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1]
    const [x1, y1] = points[i]
    const len = Math.hypot(x1 - x0, y1 - y0)
    let u = STEP - carry
    while (u <= len) {
      out.push([x0 + ((x1 - x0) * u) / len, y0 + ((y1 - y0) * u) / len])
      u += STEP
    }
    carry = len - (u - STEP)
  }
  return out
}

/**
 * Demonstrations in mirrored pairs, one left and one right of the obstacle, with jittered starts and waypoints, as
 * (state, action) pairs. The mirroring makes the data symmetric about x = 0, as when an operator picks either side
 * equally often.
 */
export function demonstrations(count: number, seed: number): { demos: Demo[]; pairs: Pair[] } {
  const demos: Demo[] = []
  const pairs: Pair[] = []
  for (let i = 0; i < count; i++) {
    const u = toFlat(uniform(keyFromPath(seed, Math.floor(i / 2)), [4]))
    const side = i % 2 === 0 ? -1 : 1
    const path = resample([
      [START[0] + side * 0.3 * (u[0] - 0.5), START[1]],
      [side * (OBSTACLE.r + 0.3 + 0.3 * u[1]), OBSTACLE.y - 0.4 + 0.3 * u[2]],
      [side * (OBSTACLE.r + 0.3 + 0.3 * u[1]), OBSTACLE.y + 0.4 + 0.3 * u[3]],
      GOAL,
    ])
    for (let j = 0; j + 1 < path.length; j++) {
      const [x, y] = path[j]
      pairs.push({ s: [x, y], a: [(path[j + 1][0] - x) / STEP, (path[j + 1][1] - y) / STEP] })
    }
    demos.push({ x: path.map((p) => p[0]), y: path.map((p) => p[1]), side })
  }
  return { demos, pairs }
}

/**
 * The demonstrations' action distribution at state s: the nearest demonstrated actions with Gaussian kernel weights.
 * Stands in for a missing engine kernel conditional mixture (OMAI_ENGINE_GAPS.md, imitation-and-reward-learning-1).
 */
export function conditional(pairs: readonly Pair[], s: readonly [number, number], bandwidth: number) {
  const scored = pairs.map((p) => ({
    a: p.a,
    w: Math.exp(-((p.s[0] - s[0]) ** 2 + (p.s[1] - s[1]) ** 2) / (2 * bandwidth ** 2)),
  }))
  scored.sort((p, q) => q.w - p.w)
  const top = scored.slice(0, NEIGHBOURS).filter((p) => p.w > 1e-12)
  const near = top.length > 0 ? top : scored.slice(0, 1).map((p) => ({ ...p, w: 1 }))
  const total = near.reduce((acc, p) => acc + p.w, 0)
  return { means: near.map((p) => [p.a[0], p.a[1]]), weights: near.map((p) => p.w / total) }
}

/** The regression policy: the conditional mean action (what a network trained with squared error converges to). */
export function meanAction(pairs: readonly Pair[], s: readonly [number, number], bandwidth: number): [number, number] {
  const c = conditional(pairs, s, bandwidth)
  return c.means.reduce<[number, number]>(
    (acc, m, i) => [acc[0] + c.weights[i] * m[0], acc[1] + c.weights[i] * m[1]],
    [0, 0],
  )
}

/** The DDPM cloud of `samples` actions at state s after each of `steps` denoising steps (step 0 is pure noise). */
export function denoise(
  pairs: readonly Pair[],
  s: readonly [number, number],
  bandwidth: number,
  samples: number,
  steps: number,
  seed: number,
): { x: number[]; y: number[] }[] {
  const c = conditional(pairs, s, bandwidth)
  const truth = gaussianMixtureTruth({ means: c.means, stds: ACTION_STD, weights: c.weights })
  const sampler = ddpmSampler({
    schedule: SCHEDULE,
    model: truth.model(SCHEDULE, 'epsilon'),
    shape: [samples, 2],
    steps,
  })
  return Array.from(iterate(sampler, { seed, maxSteps: steps + 1 }), ({ state }) => {
    const flat = toFlat(state.x)
    return { x: flat.filter((_, i) => i % 2 === 0), y: flat.filter((_, i) => i % 2 === 1) }
  })
}

export type Rollout = { readonly x: number[]; readonly y: number[]; readonly outcome: 'goal' | 'crash' | 'timeout' }

const inObstacle = (x: number, y: number) => Math.hypot(x - OBSTACLE.x, y - OBSTACLE.y) < OBSTACLE.r

function rollout(act: (s: [number, number], t: number) => [number, number], maxSteps = 60): Rollout {
  const x = [START[0]]
  const y = [START[1]]
  for (let t = 0; t < maxSteps; t++) {
    const s: [number, number] = [x[x.length - 1], y[y.length - 1]]
    const a = act(s, t)
    const nx = s[0] + STEP * a[0]
    const ny = s[1] + STEP * a[1]
    x.push(nx)
    y.push(ny)
    if (inObstacle(nx, ny)) return { x, y, outcome: 'crash' }
    if (Math.hypot(nx - GOAL[0], ny - GOAL[1]) < GOAL_RADIUS) return { x, y, outcome: 'goal' }
  }
  return { x, y, outcome: 'timeout' }
}

export type DiffusionPolicyInput = {
  readonly demos: number
  readonly bandwidth: number
  readonly rollouts: number
  readonly denoisingSteps: number
  readonly seed: number
}

/** Rollouts from the start: one of the regression policy (deterministic) and `rollouts` of the diffusion policy. */
export function policyRollouts(input: DiffusionPolicyInput, progress: (fraction: number) => void = () => {}) {
  const { pairs } = demonstrations(input.demos, input.seed)
  const regression = rollout((s) => meanAction(pairs, s, input.bandwidth))
  const diffusion: Rollout[] = []
  for (let r = 0; r < input.rollouts; r++) {
    diffusion.push(
      rollout((s, t) => {
        const c = conditional(pairs, s, input.bandwidth)
        const truth = gaussianMixtureTruth({ means: c.means, stds: ACTION_STD, weights: c.weights })
        const sampler = ddpmSampler({
          schedule: SCHEDULE,
          model: truth.model(SCHEDULE, 'epsilon'),
          shape: [1, 2],
          steps: input.denoisingSteps,
        })
        let last: number[] = [0, 0]
        for (const { state } of iterate(sampler, {
          seed: input.seed * 100_000 + r * 1000 + t,
          maxSteps: input.denoisingSteps + 1,
        }))
          last = toFlat(state.x)
        return [last[0], last[1]]
      }),
    )
    progress((r + 1) / input.rollouts)
  }
  return { regression, diffusion }
}
