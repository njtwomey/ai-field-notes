/**
 * The heat equation u_t = D u_xx on an irregular 1-D mesh written as message passing, the computation a graph or mesh
 * neural operator learns: each interior node i receives wᵢⱼ(uⱼ − uᵢ) from its two neighbours. Geometric weights
 * wᵢ,ᵢ±₁ = 2/(h±(h₋ + h₊)) give the second difference on a non-uniform grid; uniform weights 1/h̄² (h̄ the mean edge
 * length) ignore the edge lengths, as a message function without relative positions would. The ends are held at 0.
 * The rollout is explicit Euler (engine `odeint` with the `euler` stepper) at a step inside the stability limit.
 */
import { euler, odeint } from 'omai-engine/dynamics/ode'
import { fromStorage, matmul, mul, toFlat, type Value } from 'omai-engine/tensor'

/** How messages are weighted: by the edge lengths (`geometric`), or the same for every edge (`uniform`). */
export type MessageWeights = 'geometric' | 'uniform'

/** The two message weights of each interior node, to the left and right neighbour (0 at the ends). */
export function messageWeights(x: readonly number[], weights: MessageWeights): { left: number[]; right: number[] } {
  const n = x.length
  const mean = (x[n - 1] - x[0]) / (n - 1)
  const left = new Array<number>(n).fill(0)
  const right = new Array<number>(n).fill(0)
  for (let i = 1; i < n - 1; i++) {
    const hl = x[i] - x[i - 1]
    const hr = x[i + 1] - x[i]
    left[i] = weights === 'geometric' ? 2 / (hl * (hl + hr)) : 1 / mean ** 2
    right[i] = weights === 'geometric' ? 2 / (hr * (hl + hr)) : 1 / mean ** 2
  }
  return { left, right }
}

/**
 * The heat equation on the sorted mesh `x` (ends included, held at 0) from the values `u0`, by explicit message
 * passing. The time step is at most 0.4/(D maxᵢ(wᵢ,ᵢ₋₁ + wᵢ,ᵢ₊₁)) and divides the time between frames evenly.
 */
export function meshHeatRollout(
  x: readonly number[],
  u0: readonly number[],
  options: { diffusivity: number; time: number; frames: number; weights: MessageWeights },
): { times: number[]; states: number[][]; steps: number } {
  const { diffusivity, time, frames, weights } = options
  const n = x.length
  const { left, right } = messageWeights(x, weights)
  // The message-passing operator as a matrix: row i aggregates wᵢⱼ(uⱼ − uᵢ); the end rows are zero.
  const L = new Float64Array(n * n)
  let largest = 0
  for (let i = 1; i < n - 1; i++) {
    L[i * n + i - 1] = left[i]
    L[i * n + i + 1] = right[i]
    L[i * n + i] = -(left[i] + right[i])
    largest = Math.max(largest, left[i] + right[i])
  }
  const operator = mul(diffusivity, fromStorage(L, [n, n], 'float64'))
  const perFrame = Math.max(1, Math.ceil(time / (frames - 1) / (0.4 / (diffusivity * largest))))
  const dt = time / (frames - 1) / perFrame
  const start = u0.map((v, i) => (i === 0 || i === n - 1 ? 0 : v))
  const times = Array.from({ length: frames }, (_, f) => (f * time) / (frames - 1))
  const states = toFlat(odeint((_t: number, u: Value) => matmul(operator, u), start, times, { method: euler({ dt }) }))
  return {
    times,
    states: times.map((_, f) => states.slice(f * n, (f + 1) * n)),
    steps: perFrame * (frames - 1),
  }
}
