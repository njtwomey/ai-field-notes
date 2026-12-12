/**
 * Adam's moment estimates on a stream of noisy gradients, for the bias-correction figure of the Adam note. The
 * gradient of one coordinate is g_t = μ + σ ε_t with ε_t standard normal (seeded); its moving averages m_t (decay β₁) and
 * v_t of g_t² (decay β₂) are the engine's `ema` transformation, with and without the division by 1 − β^t. The ratio
 * m/√v is the step of that coordinate in units of the step size α.
 */
import { ema } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, tensor, toFlat, type Value } from 'omai-engine/tensor'

export interface MomentOptions {
  readonly mean: number
  readonly noise: number
  readonly beta1: number
  readonly beta2: number
  readonly steps: number
  readonly seed: number
}

export interface MomentTrace {
  readonly gradients: number[]
  /** m̂_t/√v̂_t with both corrections, for t = 1 … steps. */
  readonly corrected: number[]
  /** m_t/√v_t without either correction. */
  readonly uncorrected: number[]
}

/** Run four engine EMAs (m and v, each with and without bias correction) over one seeded gradient stream. */
export function momentTrace(o: MomentOptions): MomentTrace {
  const eps = toFlat(new Generator(keyFromPath(0, 7600, o.seed)).normal([o.steps]))
  const gradients = Array.from({ length: o.steps }, (_, i) => o.mean + o.noise * Number(eps[i]))
  const filters = {
    m: ema(o.beta1, true),
    v: ema(o.beta2, true),
    mRaw: ema(o.beta1, false),
    vRaw: ema(o.beta2, false),
  }
  const zero = tensor([0])
  const state = {
    m: filters.m.init(zero),
    v: filters.v.init(zero),
    mRaw: filters.mRaw.init(zero),
    vRaw: filters.vRaw.init(zero),
  }
  const step = (key: keyof typeof filters, g: number): number => {
    const out = filters[key].update(tensor([g]), state[key])
    ;(state as Record<string, unknown>)[key] = out.state
    return item(out.updates as Value)
  }
  const corrected: number[] = []
  const uncorrected: number[] = []
  for (const g of gradients) {
    const m = step('m', g)
    const v = step('v', g * g)
    const mRaw = step('mRaw', g)
    const vRaw = step('vRaw', g * g)
    corrected.push(m / Math.sqrt(v))
    uncorrected.push(mRaw / Math.sqrt(vRaw))
  }
  return { gradients, corrected, uncorrected }
}
