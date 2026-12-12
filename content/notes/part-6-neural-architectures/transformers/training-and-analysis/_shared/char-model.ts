/**
 * The toy language model of the training notes, composed from omai-engine calls: a one-block `TransformerLM` (width 16,
 * two heads, rotary positions, plain feed-forward layer of width 32) trained with `fit` and AdamW to predict the next
 * character of omai-engine's nursery-rhyme corpus (16 rhymes, 2,174 characters, 49 distinct characters). It trains a
 * few hundred steps in about a second, which is what the figures of the schedule and stability notes can afford.
 */
import { xy } from 'omai-engine/data'
import { nurseryRhymes } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import {
  applyRotary,
  blocks,
  type FitObjective,
  fit,
  linear,
  type Module,
  type Params,
  rotaryAngles,
  splitHeads,
} from 'omai-engine/nn'
import { adamw, type LearningRateSchedule } from 'omai-engine/optim'
import { keyFromPath, randint } from 'omai-engine/random'
import { add, logsumexp, matmul, mean, mul, square, swapaxes, tensor, toFlat, type Value } from 'omai-engine/tensor'

/** Characters per training window, the width of the model and the windows sampled for training and evaluation. */
export const CONTEXT = 16
export const WIDTH = 16
const TRAIN_WINDOWS = 512
const EVAL_WINDOWS = 32
const BATCH = 8

/** The corpus as character ids. */
export interface CharCorpus {
  readonly chars: readonly string[]
  readonly ids: readonly number[]
}

let corpus: CharCorpus | undefined

/** The nursery rhymes joined by newlines, with a sorted character vocabulary. */
export function charCorpus(): CharCorpus {
  if (corpus === undefined) {
    const text = (nurseryRhymes().documents ?? []).join('\n')
    const chars = [...new Set(text)].sort()
    const index = new Map(chars.map((c, i) => [c, i]))
    corpus = { chars, ids: [...text].map((c) => index.get(c) ?? 0) }
  }
  return corpus
}

/** `count` windows of the corpus at seeded random offsets: inputs and their next characters. */
export function windows(count: number, seed: number, part: number): { x: number[][]; y: number[][] } {
  const { ids } = charCorpus()
  const starts = toFlat(randint(keyFromPath(seed, part), [count], 0, ids.length - CONTEXT - 1))
  return {
    x: starts.map((s) => ids.slice(s, s + CONTEXT)),
    y: starts.map((s) => ids.slice(s + 1, s + CONTEXT + 1)),
  }
}

/** What a training run of the toy model is given. */
export interface CharRun {
  readonly steps: number
  /** A constant rate or a schedule of the step (0-based). */
  readonly learningRate: number | LearningRateSchedule
  /** Decoupled weight decay per unit of learning rate (AdamW's λ). */
  readonly weightDecay: number
  /** Coefficient of the auxiliary z-loss, the mean of $(\log Z)^2$ over positions (0 for none). */
  readonly zLoss?: number
  /** Soft cap on the attention logits, $c \tanh(s / c)$ (0 for none). */
  readonly softCap?: number
  /** Clip the gradient's global norm to this value (0 or absent for none). */
  readonly clipNorm?: number
  readonly seed: number
  /** Read the model every this many steps and at the last step. */
  readonly every: number
  /** Also read the largest attention logit (default true). */
  readonly attention?: boolean
}

/** The readouts of a run, one entry per reading. */
export interface CharCurves {
  readonly steps: number[]
  /** Cross-entropy on 32 fixed windows, nats per character. */
  readonly loss: number[]
  /** Mean of $\log Z$, the log normaliser of the output softmax, over the same windows. */
  readonly logZ: number[]
  /** Largest attention logit $\abs{\qvec \cdot \kvec} / \sqrt{d_h}$ before any cap, over heads, queries and keys. */
  readonly attentionLogit: number[]
  /** The step whose loss was not finite (training stops there), or undefined. */
  readonly diverged?: number
}

/** The largest raw attention logit of the model's one block on a batch of windows. */
function maxAttentionLogit(lm: blocks.TransformerLM, params: Params, tokens: Value): number {
  const block = lm.part<blocks.TransformerStack>('stack').blockList[0]
  if (block === undefined) return Number.NaN
  const bp = ((params['stack'] as Params)['blocks'] as Params)['0'] as Params
  const ap = bp['attn'] as Params
  const attn = block.part('attn') as unknown as { numHeads: number; headDim: number; rope: number | false }
  const embedded = lm.part('embed').apply(params['embed'] as Params, tokens) as Value
  const normed = block.part('attn_norm').apply(bp['attn_norm'] as Params, embedded) as Value
  let q = splitHeads(linear(normed, (ap['q_proj'] as Params)['weight'] as Value), attn.numHeads)
  let k = splitHeads(linear(normed, (ap['k_proj'] as Params)['weight'] as Value), attn.numHeads)
  if (attn.rope !== false) {
    const angles = rotaryAngles(CONTEXT, attn.headDim, { base: attn.rope })
    q = applyRotary(q, angles)
    k = applyRotary(k, angles)
  }
  const scores = toFlat(matmul(q, swapaxes(k, -1, -2)))
  let top = 0
  for (const s of scores) top = Math.max(top, Math.abs(s))
  return top / Math.sqrt(attn.headDim)
}

/**
 * Train the toy model and read its held-out loss, its mean $\log Z$ and its largest attention logit every `every`
 * steps. A run whose loss stops being finite ends at that step.
 */
export function trainCharModel(run: CharRun, progress: (fraction: number) => void = () => {}): CharCurves {
  const { chars } = charCorpus()
  const train = windows(TRAIN_WINDOWS, run.seed, 0)
  const held = windows(EVAL_WINDOWS, run.seed, 1)
  const heldX = tensor(held.x)
  const heldY = tensor(held.y)
  const cap = run.softCap ?? 0
  const lm = new blocks.TransformerLM(chars.length, WIDTH, 1, 2, {
    gated: false,
    hidden: 2 * WIDTH,
    key: keyFromPath(run.seed, 2),
    ...(cap > 0 ? { softCap: cap } : {}),
  })
  const z = run.zLoss ?? 0
  const objective: FitObjective = (p, batch, scope) => {
    const logits = (scope.apply(p, batch.x) as unknown as blocks.StackOutput).output
    const ce = crossEntropy(logits, batch.y as Value)
    return z > 0 ? add(ce, mul(mean(square(logsumexp(logits, -1))), z)) : ce
  }
  const curves = { steps: [] as number[], loss: [] as number[], logZ: [] as number[], attentionLogit: [] as number[] }
  let diverged: number | undefined
  const read = (params: Params, step: number) => {
    const logits = lm.apply(params, heldX).output
    curves.steps.push(step)
    curves.loss.push(toFlat(crossEntropy(logits, heldY))[0] ?? Number.NaN)
    curves.logZ.push(toFlat(mean(logsumexp(logits, -1)))[0] ?? Number.NaN)
    curves.attentionLogit.push(run.attention === false ? Number.NaN : maxAttentionLogit(lm, params, heldX))
  }
  const steps = Math.max(1, Math.round(run.steps))
  const every = Math.max(1, Math.round(run.every))
  // `fit` is typed for modules from tensors to tensors; the language model maps token ids to a `StackOutput`.
  fit(lm as unknown as Module, xy(train.x, train.y), {
    objective,
    optimizer: adamw({ learningRate: run.learningRate, b1: 0.9, b2: 0.95, weightDecay: run.weightDecay }),
    epochs: Math.ceil((steps * BATCH) / TRAIN_WINDOWS),
    batchSize: BATCH,
    ...((run.clipNorm ?? 0) > 0 ? { clipNorm: run.clipNorm } : {}),
    key: keyFromPath(run.seed, 3),
    callbacks: [
      {
        name: 'readouts',
        onBatchEnd: (ctx) => {
          if (!Number.isFinite(ctx.loss)) {
            diverged = ctx.step
            ctx.stop('the loss is not finite')
            return
          }
          if (ctx.step % every === 0 || ctx.step === steps) {
            read(ctx.params, ctx.step)
            progress(ctx.step / steps)
          }
          if (ctx.step >= steps) ctx.stop('enough steps')
        },
      },
    ],
  })
  return diverged === undefined ? curves : { ...curves, diverged }
}
