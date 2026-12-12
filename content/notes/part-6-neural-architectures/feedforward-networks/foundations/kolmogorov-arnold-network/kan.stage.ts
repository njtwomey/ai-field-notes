/**
 * The training run of the Kolmogorov-Arnold network figure, in the stage worker: omai-engine's `KAN` with widths
 * [2, hidden, 1] and cubic B-spline edges on a grid of `grid` intervals, fitted by L-BFGS (`fit` with one L-BFGS
 * phase) to f(x₁, x₂) = exp(sin(πx₁) + x₂²) on points drawn uniformly from [−1, 1]². A tanh multilayer perceptron with
 * about as many parameters is fitted the same way for comparison. The run returns every edge's learned function on a
 * grid (`kanCurves`), the best symbolic match of each edge (`suggestSymbolic`), and both networks' errors.
 */

import { xy } from 'omai-engine/data'
import { mse } from 'omai-engine/losses'
import { fit, KAN, kanCurves, mlp, suggestSymbolic, Tanh } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The run's input. */
export type KanInput = { hidden: number; grid: number; steps: number; points: number; seed: number }

/**
 * One edge: its layer, source and target nodes, its function on a grid and its mean magnitude; for the strongest edge
 * out of each input and the strongest into the output, the best symbolic match `a f(bx + c) + d` and its R².
 */
export type KanEdge = {
  layer: number
  i: number
  j: number
  x: number[]
  y: number[]
  scale: number
  symbol: string
  r2: number
}

/** The run: the input, the edges, the two networks' sizes, errors and loss curves. */
export type KanRun = {
  input: KanInput
  edges: KanEdge[]
  kan: { parameters: number; train: number; test: number; losses: number[] }
  mlp: { parameters: number; width: number; train: number; test: number; losses: number[] }
}

/** The target function of the KAN paper's first example. */
export const target = (x1: number, x2: number): number => Math.exp(Math.sin(Math.PI * x1) + x2 * x2)

const uniformSquare = (seed: number, part: number, n: number): number[][] =>
  toArray(new Generator(keyFromPath(seed, 41, part)).uniform([n, 2], -1, 1)) as number[][]

const rmse = (predicted: number[], rows: number[][]): number =>
  Math.sqrt(predicted.reduce((a, v, k) => a + (v - target(rows[k][0], rows[k][1])) ** 2, 0) / rows.length)

export function kanRun(input: KanInput, progress: (fraction: number) => void): KanRun {
  const { hidden, grid, steps, points, seed } = input
  const train = uniformSquare(seed, 0, points)
  const test = uniformSquare(seed, 1, 500)
  const data = xy(
    train,
    train.map(([a, b]) => [target(a, b)]),
  )
  const phases = [{ lbfgs: {}, steps }]

  const kan = new KAN([2, hidden, 1], { grid, key: keyFromPath(seed, 42), sample: train })
  const kanFit = fit(kan, data, { loss: (p, t) => mse(p, t), phases })
  progress(0.6)
  const curves = kanCurves(kan, kan.state, train, 61)
  // The symbolic match of the strongest edge out of each input and of the strongest edge into the output.
  const strongest = (layer: number, from: (e: (typeof curves.edges)[number]) => number, n: number) =>
    Array.from({ length: n }, (_, k) => {
      const own = curves.edges.filter((e) => e.layer === layer && from(e) === k)
      return own.reduce((a, e) => (e.scale > a.scale ? e : a), own[0])
    })
  const named = new Set([...strongest(0, (e) => e.i, 2), ...strongest(1, () => 0, 1)])
  const edges = curves.edges.map((e) => {
    const best = named.has(e) ? suggestSymbolic(kan, kan.state, train, e.layer, e.i, e.j)[0] : undefined
    return {
      layer: e.layer,
      i: e.i,
      j: e.j,
      x: e.grid,
      y: e.values,
      scale: e.scale,
      symbol: best?.name ?? '',
      r2: best?.r2 ?? NaN,
    }
  })

  // The perceptron [2, w, w, 1] with w² + 5w + 1 parameters closest to the KAN's count.
  const budget = kan.parameterCount()
  const width = Math.max(1, Math.round((-5 + Math.sqrt(25 + 4 * (budget - 1))) / 2))
  const net = mlp([2, width, width, 1], { activation: () => new Tanh(), key: keyFromPath(seed, 43) })
  const netFit = fit(net, data, { loss: (p, t) => mse(p, t), phases })
  progress(1)

  return {
    input,
    edges,
    kan: {
      parameters: budget,
      train: rmse(toFlat(kan.forward(train)), train),
      test: rmse(toFlat(kan.forward(test)), test),
      losses: [...kanFit.losses],
    },
    mlp: {
      parameters: net.parameterCount(),
      width,
      train: rmse(toFlat(net.forward(train)), train),
      test: rmse(toFlat(net.forward(test)), test),
      losses: [...netFit.losses],
    },
  }
}
