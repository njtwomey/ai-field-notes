/**
 * A two-parameter loss with a cliff, for the gradient-clipping note. The loss is a wide Gaussian well, 1 − exp(−q/2)
 * with q = ((x − 3)/3)² + (y/1.2)², plus a smooth step of height 2 that falls across the line x + 0.6y = 0:
 * 2σ(−20(x + 0.6y)), with σ the logistic function. Left of the line the loss sits on a plateau about 2 higher; on the
 * line its gradient reaches 2 · 20/4 = 10 times the well's largest slope of about 0.2, pointing across the cliff. Far
 * from the well the loss flattens at 1 and its gradient vanishes, so a step that lands there stalls. Gradient descent runs
 * with no clipping, with the gradient's norm clipped (`clipByGlobalNorm`) or with each entry clipped (`clipByValue`).
 */
import { clipByGlobalNorm, clipByValue } from 'omai-engine/optim'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'

export type Vec = [number, number]
export type ClipMode = 'norm' | 'value'

/** Height, steepness and tilt of the cliff; centre and widths of the well. */
export const CLIFF = { height: 2, steepness: 20, tilt: 0.6, centre: [3, 0] as Vec, sx: 3, sy: 1.2 }

const logistic = (a: number) => 1 / (1 + Math.exp(-a))

/** The loss and its gradient at a point. */
export function cliffLoss([x, y]: Vec): { loss: number; grad: Vec } {
  const { height, steepness, tilt, centre, sx, sy } = CLIFF
  const s = logistic(-steepness * (x + tilt * y))
  const dx = (x - centre[0]) / sx
  const dy = (y - centre[1]) / sy
  const well = Math.exp(-(dx * dx + dy * dy) / 2)
  // d/du of height·σ(−k u) is −height·k·s(1 − s), with u = x + tilt·y.
  const slope = -height * steepness * s * (1 - s)
  return {
    loss: 1 - well + height * s,
    grad: [(well * dx) / sx + slope, (well * dy) / sy + slope * tilt],
  }
}

export type Descent = {
  /** The parameters before every step and after the last, steps + 1 points. */
  path: Vec[]
  /** The loss at each point of the path. */
  losses: number[]
  /** The norm of the raw gradient at each step. */
  gradNorms: number[]
  /** The length of each step taken. */
  stepLengths: number[]
  /** How many steps were clipped. */
  clipped: number
}

/**
 * Gradient descent with step size `lr` from `start`, clipping each gradient by `mode` at `threshold` (no clipping for
 * an infinite threshold).
 */
export function descend(start: Vec, lr: number, steps: number, mode: ClipMode, threshold: number): Descent {
  const clip = Number.isFinite(threshold)
    ? mode === 'norm'
      ? clipByGlobalNorm(threshold)
      : clipByValue(threshold)
    : undefined
  let p: Vec = [start[0], start[1]]
  const path: Vec[] = [p]
  const losses = [cliffLoss(p).loss]
  const gradNorms: number[] = []
  const stepLengths: number[] = []
  let clipped = 0
  for (let t = 0; t < steps; t++) {
    const { grad } = cliffLoss(p)
    gradNorms.push(Math.hypot(grad[0], grad[1]))
    let g: Vec = grad
    if (clip) {
      const out = toFlat(clip.update(tensor(grad), undefined).updates as Value)
      g = [Number(out[0]), Number(out[1])]
      if (g[0] !== grad[0] || g[1] !== grad[1]) clipped += 1
    }
    p = [p[0] - lr * g[0], p[1] - lr * g[1]]
    stepLengths.push(lr * Math.hypot(g[0], g[1]))
    path.push(p)
    losses.push(cliffLoss(p).loss)
  }
  return { path, losses, gradNorms, stepLengths, clipped }
}
