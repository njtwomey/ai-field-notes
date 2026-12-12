/**
 * The lottery-ticket study of the lottery-ticket-hypothesis note, composed from engine calls: two spirals
 * (`generate`, `spirals`), a multilayer perceptron with two hidden layers (`mlp`), iterative magnitude pruning with
 * rewinding to the initial weights (`iterativeMagnitudePruning`, global scope, geometric schedule), each round trained
 * by `fit` with full-batch Adam on the masked network (`applyMasks`). Every mask the procedure finds is also trained
 * from a fresh initialisation (`rewind` to other initial weights) and compared with a random mask of the same
 * per-layer sparsity on the original initialisation (`magnitudeMask` of uniform noise, `sparsityOf`).
 */
import { generate, xy } from 'omai-engine/data'
import { spirals } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import {
  applyMasks,
  fit,
  iterativeMagnitudePruning,
  magnitudeMask,
  mlp,
  ReLU,
  rewind,
  sparsityOf,
  type Masks,
  type Params,
} from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, uniform } from 'omai-engine/random'
import { argmax, toFlat, type Value } from 'omai-engine/tensor'

export interface LotteryInput {
  readonly width: number
  /** Training steps per round. */
  readonly steps: number
  readonly rounds: number
  /** The fraction of the surviving weights pruned in each round. */
  readonly pruneFraction: number
  readonly learningRate: number
  readonly seed: number
}

export interface LotteryStudy {
  /** The fraction of weights kept, from 1 (the dense network) down. */
  readonly remaining: number[]
  /** Test accuracy of the winning ticket (the mask with the original initial weights) at each fraction. */
  readonly ticket: number[]
  /** Test accuracy of the same mask from a fresh initialisation (from the first pruned fraction on). */
  readonly reinit: number[]
  /** Test accuracy of a random mask of the same per-layer sparsity, original initialisation. */
  readonly random: number[]
  /** The fraction of weights kept in each layer by the final mask, input side first. */
  readonly layerRemaining: number[]
}

export const N_TRAIN = 200
const N_TEST = 1000

type Tree = Record<string, Record<string, Value>>

export function lotteryStudy(input: LotteryInput, progress: (f: number) => void = () => {}): LotteryStudy {
  const root = keyFromPath(0, 5300, input.seed)
  const knobs = { arms: 2, noise: 0.05 }
  const train = generate(spirals, { knobs: { ...knobs, n: N_TRAIN }, key: foldIn(root, 0) }).data
  const test = generate(spirals, { knobs: { ...knobs, n: N_TEST }, key: foldIn(root, 1) }).data
  const model = mlp([2, input.width, input.width, 2], { activation: () => new ReLU(), key: foldIn(root, 2) })
  const initial = model.params
  const fresh = model.initParams(foldIn(root, 3))
  const labels = Array.from(toFlat(test.y), Number)
  const total = 3 * input.rounds + 1
  let done = 0

  /** Train from parameters under masks and return the masked network's test accuracy. */
  const trainUnder = (params: Params, masks: Masks, round: number): { params: Params; accuracy: number } => {
    // `fit` starts from the module's current parameters, so load the starting point first.
    const state: Record<string, Value> = {}
    for (const [layer, leaves] of Object.entries(params as Tree)) {
      for (const [name, leaf] of Object.entries(leaves)) state[`${layer}.${name}`] = leaf
    }
    model.loadStateDict(state)
    const trained = fit(model, xy(train.x, train.y), {
      objective: (p, batch, scope) =>
        crossEntropy(scope.apply(applyMasks(p, masks), batch.x as Value), batch.y as Value),
      optimizer: adam({ learningRate: input.learningRate }),
      epochs: input.steps,
      key: foldIn(root, 50 + round),
    }).params
    const predicted = toFlat(argmax(model.apply(applyMasks(trained, masks), test.x, { train: false }), -1))
    let hits = 0
    for (let i = 0; i < labels.length; i++) if (Number(predicted[i]) === labels[i]) hits++
    done++
    progress(done / total)
    return { params: trained, accuracy: hits / labels.length }
  }

  const weightLayers = (masks: Masks) =>
    Object.keys(masks)
      .filter((layer) => (masks as Tree)[layer]?.['weight'] !== undefined)
      .sort((a, b) => Number(a) - Number(b))
  const kept = (masks: Masks) => {
    let ones = 0
    let size = 0
    for (const layer of weightLayers(masks)) {
      const m = toFlat((masks as Tree)[layer]?.['weight'] as Value)
      for (let i = 0; i < m.length; i++) ones += Number(m[i])
      size += m.length
    }
    return ones / size
  }
  /** A random mask with each layer's sparsity equal to that of `masks`. */
  const randomMasks = (masks: Masks, round: number): Masks => {
    const out: Record<string, Record<string, Value>> = {}
    for (const [layer, leaves] of Object.entries(masks as Tree)) {
      out[layer] = {}
      for (const [name, m] of Object.entries(leaves)) {
        const noise = uniform(foldIn(root, 1000 + 10 * round + Number(layer)), m.shape)
        ;(out[layer] as Record<string, Value>)[name] = name === 'weight' ? magnitudeMask(noise, sparsityOf(m)) : m
      }
    }
    return out as unknown as Masks
  }

  const remaining: number[] = []
  const ticket: number[] = []
  const reinit: number[] = []
  const random: number[] = []
  /** The two controls for a mask found by pruning. */
  const controls = (masks: Masks, round: number) => {
    reinit.push(trainUnder(rewind(fresh, masks), masks, round).accuracy)
    random.push(trainUnder(initial, randomMasks(masks, round), round).accuracy)
  }

  const result = iterativeMagnitudePruning(
    initial,
    (params, masks, round) => {
      const run = trainUnder(params, masks, round)
      remaining.push(kept(masks))
      ticket.push(run.accuracy)
      if (round > 0) controls(masks, round)
      return run.params
    },
    { rounds: input.rounds, finalSparsity: 1 - (1 - input.pruneFraction) ** input.rounds },
  )
  // The last round's mask has not been trained yet: train the final ticket and its controls.
  remaining.push(kept(result.masks))
  ticket.push(trainUnder(result.ticket, result.masks, input.rounds).accuracy)
  controls(result.masks, input.rounds)

  const layerRemaining = weightLayers(result.masks).map(
    (layer) => 1 - sparsityOf((result.masks as Tree)[layer]?.['weight'] as Value),
  )
  return { remaining, ticket, reinit, random, layerRemaining }
}
