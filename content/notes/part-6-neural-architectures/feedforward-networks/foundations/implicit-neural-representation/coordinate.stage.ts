/**
 * The training run of the spectral-bias figure, in the stage worker: three neural fields from omai-engine's
 * `neuralField` (a plain ReLU perceptron on the raw coordinate, the same perceptron on Gaussian random Fourier
 * features of scale sigma, and a SIREN with frequency factor omega0), each with two hidden layers of 32 units, fitted
 * with `fit` by full-batch Adam to evenly spaced samples of a signal with three frequencies. The fits on a dense grid
 * and the amplitude each fit gives to each of the three frequencies are read at about 40 steps.
 */

import { xy } from 'omai-engine/data'
import { neuralField } from 'omai-engine/fields'
import { mse } from 'omai-engine/losses'
import { fit } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { item, tensor, toFlat, type Value } from 'omai-engine/tensor'

/** The signal's components: frequency in cycles per unit length and amplitude. */
export const COMPONENTS = [
  { cycles: 0.5, amplitude: 1 },
  { cycles: 3, amplitude: 0.5 },
  { cycles: 10, amplitude: 0.25 },
]

/** The signal s(x) = sin(πx) + 0.5 sin(6πx) + 0.25 sin(20πx) on [−1, 1]. */
export const signal = (x: number): number =>
  COMPONENTS.reduce((a, c) => a + c.amplitude * Math.sin(2 * Math.PI * c.cycles * x), 0)

export type FieldKind = 'relu' | 'fourier' | 'siren'
export const KINDS: FieldKind[] = ['relu', 'fourier', 'siren']

/** The run's input. */
export type CoordinateInput = {
  sigma: number
  omega0: number
  samples: number
  steps: number
  rate: number
  seed: number
}

/** One checkpoint: each field's values on the dense grid, its training loss and its amplitude at each frequency. */
export type CoordinateCheckpoint = {
  step: number
  fits: Record<FieldKind, number[]>
  loss: Record<FieldKind, number>
  amplitudes: Record<FieldKind, number[]>
}

export type CoordinateRun = {
  input: CoordinateInput
  samples: { x: number[]; y: number[] }
  grid: number[]
  truth: number[]
  parameters: Record<FieldKind, number>
  checkpoints: CoordinateCheckpoint[]
}

const DENSE = 400
/** Cell centres of [−1, 1], so each component completes whole periods over the grid and the projections are exact. */
const GRID = Array.from({ length: DENSE }, (_, i) => -1 + (2 * (i + 0.5)) / DENSE)

/** The amplitude of sin(2π c x) in values on the grid: 2 × the mean of value × sin, by orthogonality on [−1, 1]. */
const amplitudes = (values: readonly number[]): number[] =>
  COMPONENTS.map(
    (c) => (2 * values.reduce((a, v, i) => a + v * Math.sin(2 * Math.PI * c.cycles * GRID[i]), 0)) / values.length,
  )

function model(kind: FieldKind, input: CoordinateInput) {
  const common = { inputDim: 1, outputDim: 1, width: 32, depth: 2, key: keyFromPath(input.seed, 51) }
  if (kind === 'fourier')
    return neuralField({
      ...common,
      encoding: { kind: 'fourier', features: 32, sigma: input.sigma },
      backbone: { kind: 'mlp', activation: 'relu' },
    })
  if (kind === 'siren') return neuralField({ ...common, backbone: { kind: 'siren', omega0: input.omega0 } })
  return neuralField({ ...common, backbone: { kind: 'mlp', activation: 'relu' } })
}

export function coordinateRun(input: CoordinateInput, progress: (fraction: number) => void): CoordinateRun {
  const { samples, steps, rate, seed } = input
  const sx = Array.from({ length: samples }, (_, i) => -1 + (2 * (i + 0.5)) / samples)
  const sy = sx.map(signal)
  const data = xy(
    sx.map((v) => [v]),
    sy.map((v) => [v]),
  )
  const grid = tensor(GRID.map((v) => [v]))
  const every = Math.max(1, Math.round(steps / 40))
  const runs = KINDS.map((kind, k) => {
    const net = model(kind, input)
    const result = fit(net, data, {
      loss: (p, t) => mse(p, t),
      optimizer: adam({ learningRate: rate }),
      epochs: steps,
      key: keyFromPath(seed, 52, k),
      readouts: {
        fit: { every, read: (_p, scope) => scope.apply(grid) },
        loss: { every, read: (_p, scope) => item(mse(scope.apply(data.x as Value), data.y as Value)) },
      },
    })
    progress((k + 1) / KINDS.length)
    return { kind, parameters: net.parameterCount(), result }
  })
  const reads = (k: number, name: string) => runs[k].result.readouts[name] ?? []
  const checkpoints = reads(0, 'fit').map((r, c) => {
    const fits = Object.fromEntries(KINDS.map((kind, k) => [kind, toFlat(reads(k, 'fit')[c]?.value as Value)]))
    return {
      step: r.step,
      fits: fits as Record<FieldKind, number[]>,
      loss: Object.fromEntries(KINDS.map((kind, k) => [kind, Number(reads(k, 'loss')[c]?.value ?? NaN)])) as Record<
        FieldKind,
        number
      >,
      amplitudes: Object.fromEntries(KINDS.map((kind) => [kind, amplitudes(fits[kind])])) as Record<
        FieldKind,
        number[]
      >,
    }
  })
  return {
    input,
    samples: { x: sx, y: sy },
    grid: GRID,
    truth: GRID.map(signal),
    parameters: Object.fromEntries(runs.map((r) => [r.kind, r.parameters])) as Record<FieldKind, number>,
    checkpoints,
  }
}
