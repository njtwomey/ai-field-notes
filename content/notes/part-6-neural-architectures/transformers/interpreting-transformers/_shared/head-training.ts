/**
 * A one-layer, two-head transformer trained in the browser, for the figure of attention-head-analysis, composed from
 * engine calls: omai-engine's `TransformerLM` trained with `fit` (Adam) on a task that needs two looks back. Inputs are
 * random tokens from six symbols; the target at position i is the pair (token i - 1, token i - 2), coded as one of 36
 * classes. A head that copies the previous token and a head that copies the one before can serve it through the
 * unembedding alone, since the score of a pair is the sum of a score for each part. The readouts are each head's
 * weights and value norms (the engine's `headReadouts`) and the loss with each head knocked out (`knockOut`).
 */
import { xy } from 'omai-engine/data'
import { headReadouts, residualModel, type SiteHook } from 'omai-engine/explain'
import { crossEntropy } from 'omai-engine/losses'
import { blocks, type FitObjective, fit, type Module } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath, randint } from 'omai-engine/random'
import { tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { knockOut } from './circuits'

/** Input symbols, positions per sequence and the width of the model. */
export const SYMBOLS = 6
export const LENGTH = 10
const WIDTH = 16
const ROWS = 256
const HELD_OUT = 64

/** The input of {@link trainHeads}. */
export interface HeadTrainingInput {
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
  /** Which held-out sequence to draw. */
  readonly prompt: number
}

/** The trained heads on one prompt. */
export interface HeadTrainingResult {
  readonly input: HeadTrainingInput
  readonly tokens: number[]
  /** `[head][query][key]` attention weights. */
  readonly weights: number[][][]
  /** `[head][key]` length of what the head writes from each key. */
  readonly valueNorms: number[][]
  /** Mean cross-entropy (nats) on held-out sequences: intact, and with head 0 or head 1 knocked out. */
  readonly loss: number
  readonly ablated: number[]
  /** Training loss every 10 steps. */
  readonly curve: { step: number; loss: number }[]
}

const targetsOf = (rows: number[][]): number[][] =>
  rows.map((r) => r.map((_, i) => (i >= 2 ? SYMBOLS * (r[i - 1] ?? 0) + (r[i - 2] ?? 0) : -1)))

/** Train the model and read its heads (about 0.6 s at 150 steps). */
export function trainHeads(
  input: HeadTrainingInput,
  progress: (fraction: number) => void = () => {},
): HeadTrainingResult {
  const x = toArray(randint(keyFromPath(input.seed, 0), [ROWS, LENGTH], 0, SYMBOLS)) as number[][]
  const test = toArray(randint(keyFromPath(input.seed, 1), [HELD_OUT, LENGTH], 0, SYMBOLS)) as number[][]
  const lm = new blocks.TransformerLM(SYMBOLS * SYMBOLS, WIDTH, 1, 2, {
    gated: false,
    hidden: 4,
    tieEmbeddings: false,
    key: keyFromPath(input.seed, 2),
  })
  const objective: FitObjective = (p, batch, scope) =>
    crossEntropy((scope.apply(p, batch.x) as unknown as blocks.StackOutput).output, batch.y as Value, {
      ignoreIndex: -1,
    })
  const steps = Math.max(1, Math.round(input.steps))
  const batch = 16
  const curve: { step: number; loss: number }[] = []
  // `fit` is typed for modules from tensors to tensors; the language model maps token ids to a `StackOutput`.
  fit(lm as unknown as Module, xy(x, targetsOf(x)), {
    objective,
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: Math.max(1, Math.ceil((steps * batch) / ROWS)),
    batchSize: batch,
    clipNorm: 1,
    key: keyFromPath(input.seed, 3),
    callbacks: [
      {
        name: 'curve',
        onBatchEnd: (ctx) => {
          if (ctx.step % 10 === 0 && ctx.step <= steps) {
            curve.push({ step: ctx.step, loss: ctx.loss })
            progress(ctx.step / steps)
          }
          if (ctx.step >= steps) ctx.stop('enough steps')
        },
      },
    ],
  })
  const model = residualModel(lm)
  const testTargets = tensor(targetsOf(test))
  const lossWith = (hook?: SiteHook): number =>
    toFlat(crossEntropy(model.run(test, hook).logits, testTargets, { ignoreIndex: -1 }))[0] ?? Number.NaN
  const tokens = test[Math.abs(Math.round(input.prompt)) % HELD_OUT] ?? test[0] ?? []
  const readout = headReadouts(model, tokens)
  return {
    input,
    tokens,
    weights: (toArray(readout.weights) as number[][][][])[0] ?? [],
    valueNorms: (toArray(readout.valueNorms) as number[][][])[0] ?? [],
    loss: lossWith(),
    ablated: [0, 1].map((h) => lossWith(knockOut(0, h))),
    curve,
  }
}
