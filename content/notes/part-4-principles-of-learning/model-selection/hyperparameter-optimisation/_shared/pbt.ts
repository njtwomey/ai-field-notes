import { foldIn, normal, uniform, type Key } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import type { Algorithm } from 'omai-engine/trace'

/**
 * Population-based training (Jaderberg et al., 2017) on the toy of their Figure 2, composed for the figure: each member
 * has weights θ = (θ₀, θ₁) and hyperparameters h = (h₀, h₁); a training step climbs the surrogate
 * 1.2 − h₀θ₀² − h₁θ₁² by gradient ascent with step 0.05, while the score that matters is Q(θ) = 1.2 − θ₀² − θ₁²,
 * largest at the origin. Every `readyInterval` steps the bottom members copy the weights of a random top member (exploit,
 * truncation selection of the worst 20%) and then perturb their own h by Gaussian noise of sd 0.1, clipped at 0, or
 * resample it from U(0, 1)² (explore). With two members they start at h = (1, 0) and (0, 1); with more, h is drawn from
 * U(0, 1)².
 */
export const PBT_START = [0.9, 0.9] as const
const STEP_SIZE = 0.05
const NOISE = 0.1

/** The score Q(θ) = 1.2 − θ₀² − θ₁². */
export const pbtScore = (theta: readonly number[]): number => 1.2 - (theta[0] ?? 0) ** 2 - (theta[1] ?? 0) ** 2

export type PbtEvent = { member: number; kind: 'exploit' | 'explore'; source?: number }
export type PbtState = {
  readonly t: number
  readonly theta: readonly (readonly number[])[]
  readonly h: readonly (readonly number[])[]
  readonly scores: readonly number[]
  readonly best: number
  readonly events: readonly PbtEvent[]
}

export type PbtOptions = {
  readonly population: number
  readonly exploit: 'truncation' | 'none'
  readonly explore: 'perturb' | 'resample' | 'none'
  readonly readyInterval: number
}

const unit2 = (key: Key) => toFlat(uniform(key, [2]))

/** The run as an omai `Algorithm`: the initial key draws h, step t's key the exploit and explore draws. */
export function populationBasedTrainingAlgorithm(options: PbtOptions): Algorithm<PbtState> {
  const { population: P, exploit, explore, readyInterval } = options
  const m = Math.min(Math.floor(P / 2), Math.ceil(0.2 * P - 1e-12))
  const stateOf = (t: number, theta: number[][], h: number[][], events: PbtEvent[]): PbtState => {
    const scores = theta.map(pbtScore)
    return { t, theta, h, scores, best: Math.max(...scores), events }
  }
  const train = (theta: readonly number[], h: readonly number[]) =>
    theta.map((v, j) => v - 2 * STEP_SIZE * (h[j] ?? 0) * v)
  return {
    name: 'population-based-training',
    config: { population: P, exploit, explore, readyInterval },
    init: (key) => {
      const h = Array.from({ length: P }, (_, i) => (P === 2 ? (i === 0 ? [1, 0] : [0, 1]) : unit2(foldIn(key, i))))
      return stateOf(
        0,
        h.map(() => [...PBT_START]),
        h,
        [],
      )
    },
    step: (s, ctx) => {
      const h = s.h.map((row) => [...row])
      let theta = s.theta.map((th, i) => train(th, h[i]))
      const t = s.t + 1
      const ready = t % readyInterval === 0
      const events: PbtEvent[] = []
      const exploreMember = (i: number) => {
        if (explore === 'none') return
        const k = foldIn(foldIn(ctx.key, 1), i)
        h[i] =
          explore === 'perturb'
            ? h[i].map((v, j) => Math.max(0, v + NOISE * (toFlat(normal(k, [2]))[j] ?? 0)))
            : unit2(k)
        events.push({ member: i, kind: 'explore' })
      }
      if (ready && exploit === 'truncation') {
        const scores = theta.map(pbtScore)
        const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b)
        const top = order.slice(0, m)
        const bottom = order.slice(P - m)
        const copied = theta.map((th) => [...th])
        for (const i of bottom) {
          const u = toFlat(uniform(foldIn(foldIn(ctx.key, 0), i), [1]))[0] ?? 0
          const source = top[Math.min(m - 1, Math.floor(u * m))]
          copied[i] = [...theta[source]]
          events.push({ member: i, kind: 'exploit', source })
          exploreMember(i)
        }
        theta = copied
      } else if (ready && exploit === 'none') for (let i = 0; i < P; i++) exploreMember(i)
      return stateOf(t, theta, h, events)
    },
  }
}
