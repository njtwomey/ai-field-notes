/**
 * Langevin samples from a composed energy, in the site's stage worker: chains started uniformly on the plotted square
 * and moved by omai-engine's unadjusted Langevin kernel, x ← x − h∇E(x) + √(2h)ξ, which needs only the gradient of
 * the composed energy and never its normalising constant.
 */
import { Generator, foldIn, keyFromPath } from 'omai-engine/random'
import { numericTarget, ulaKernel } from 'omai-engine/sampling'
import { toFlat } from 'omai-engine/tensor'
import { BOX, composedEnergy, type Experts, type Operation } from './energy-composition'

/** What one run needs. */
export interface CompositionInput {
  readonly op: Operation
  readonly w: number
  readonly experts: Experts
  readonly steps: number
  readonly stepSize: number
  readonly chains: number
  readonly seed: number
}

/** The final position of every chain. */
export interface CompositionSamples {
  readonly x: number[]
  readonly y: number[]
}

/** Runs the chains and returns where they end. */
export function composeSamples(input: CompositionInput, progress: (fraction: number) => void): CompositionSamples {
  const { op, w, experts, steps, stepSize, chains, seed } = input
  const energy = (v: Float64Array) => composedEnergy(op, w, experts, v[0], v[1])
  const target = numericTarget((v) => -energy(v).e, 2, {
    grad: (v) => {
      const r = energy(v)
      return [-r.gx, -r.gy]
    },
  })
  const kernel = ulaKernel(target, { stepSize })
  const starts = toFlat(new Generator(keyFromPath(seed, 0)).uniform([chains, 2], -BOX, BOX))
  const xs: number[] = []
  const ys: number[] = []
  for (let c = 0; c < chains; c++) {
    const chainKey = keyFromPath(seed, 1, c)
    let state = kernel.init([starts[2 * c], starts[2 * c + 1]])
    for (let t = 0; t < steps; t++) state = kernel.step(foldIn(chainKey, t), state).state
    xs.push(state.position[0])
    ys.push(state.position[1])
    if (c % 50 === 49) progress((c + 1) / chains)
  }
  return { x: xs, y: ys }
}
