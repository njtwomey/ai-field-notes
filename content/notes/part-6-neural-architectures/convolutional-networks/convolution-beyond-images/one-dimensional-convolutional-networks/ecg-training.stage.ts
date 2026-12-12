/**
 * Training of the one-dimensional CNN filter bank, run in the site's stage worker: full-batch Adam on two 64-tap kernels
 * and their biases, the soft-target binary cross-entropy plus weight decay.
 */
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { adam, minimizer } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, fromStorage, mul, square, sum, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { ecgTrace, K, logits, N_TRAIN, padToWindow, type Params, targets } from './ecg-filter-bank'

export interface TrainingInput {
  readonly noise: number
  readonly steps: number
  readonly rate: number
  readonly decay: number
  /** Keep every `every`-th step (and the last). */
  readonly every: number
}

/** One kept step: its index, the loss at its parameters, the kernels `[2 × K]` row-major and the two biases. */
export interface KeptStep {
  readonly t: number
  readonly loss: number
  readonly w: number[]
  readonly b: number[]
}

export function trainFilterBank(input: TrainingInput, progress: (fraction: number) => void): KeptStep[] {
  const train = ecgTrace('one-dimensional-cnn/train', N_TRAIN, input.noise)
  const x = padToWindow(fromStorage(train.x, [1, 1, N_TRAIN], 'float64'))
  const y = targets(train)
  const loss = (p: Params) => add(binaryCrossEntropyWithLogits(logits(p, x), y), mul(input.decay, sum(square(p.w))))
  const start: Params = {
    w: new Generator(keyFromPath(0, 'one-dimensional-cnn/init')).normal([2, 1, K], 0, 0.05),
    b: fromStorage(Float64Array.of(-3, -3), [2], 'float64'),
  }
  const kept: KeptStep[] = []
  for (const { t, state: s, status } of iterate(
    minimizer((p) => loss(p as Params), start, adam({ learningRate: input.rate })),
    { maxSteps: input.steps },
  )) {
    if (t % input.every === 0 || status !== undefined) {
      const p = s.params as Params
      kept.push({ t, loss: s.value, w: toFlat(p.w), b: toFlat(p.b) })
      progress(t / input.steps)
    }
  }
  return kept
}
