/**
 * The learned-position study of the note on learned absolute position embeddings, composed from omai-engine calls. A
 * tiny GPT-shaped model (`Embedding`, `LearnedPositionalEmbedding` with a table of LENGTH rows, `blocks.TransformerBlock`
 * with rotary positions switched off, a `Linear` head) is trained with Adam to predict the next character of
 * omai-engine's nursery-rhyme corpus. Windows start at random offsets, so only relative position carries information.
 * Training windows are cut to their first `trainLength` characters, except a share `longShare` that keeps all LENGTH: the
 * targets after the cut are ignored, so rows of the table beyond it get no gradient from that window (as BERT trained
 * mostly on 128 of its 512 positions). The readouts are the cosine
 * similarities between rows of the position table, at initialisation and after training.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { nurseryRhymes } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import {
  blocks,
  Embedding,
  functional,
  LearnedPositionalEmbedding,
  Linear,
  normalize,
  type Params,
} from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { bernoulli, foldIn, keyFromPath, randint } from 'omai-engine/random'
import { matmul, reshape, tensor, toArray, toFlat, transpose, type Value } from 'omai-engine/tensor'

/** Positions in the table (the context length), the model width and the windows per batch. */
export const LENGTH = 24
const WIDTH = 16
const HEADS = 2
const BATCH = 16
const EVAL_WINDOWS = 64
const EVERY = 10

/** The input of {@link trainLearnedPositions}. */
export interface LearnedPositionInput {
  readonly steps: number
  readonly learningRate: number
  /** Positions whose targets count in most training windows, 1 to LENGTH. */
  readonly trainLength: number
  /** Share of training windows that keep all LENGTH targets, in [0, 1]. */
  readonly longShare: number
  readonly seed: number
}

/** The readouts of one run. */
export interface LearnedPositionResult {
  readonly input: LearnedPositionInput
  /** Cosine similarity between rows i and j of the position table, `[LENGTH][LENGTH]`, after training. */
  readonly trained: number[][]
  /** The same at initialisation. */
  readonly initial: number[][]
  /** Cosine similarity of each row with the next, `[LENGTH - 1]`, after training and at initialisation. */
  readonly neighbour: { readonly trained: number[]; readonly initial: number[] }
  /** Held-out next-character loss (nats) every EVERY steps. */
  readonly curve: { step: number; loss: number }[]
}

interface Model {
  readonly embed: Params
  readonly pos: Params
  readonly block: Params
  readonly head: Params
}

let corpus: number[] | undefined
let vocab = 0

/** The rhymes joined by newlines, as ids over the sorted character set. */
function ids(): number[] {
  if (corpus === undefined) {
    const text = (nurseryRhymes().documents ?? []).join('\n')
    const chars = [...new Set(text)].sort()
    const index = new Map(chars.map((c, i) => [c, i]))
    vocab = chars.length
    corpus = [...text].map((c) => index.get(c) ?? 0)
  }
  return corpus
}

/** `count` windows at seeded random offsets; targets at or after `cut[n]` are -1 (ignored). */
function windows(count: number, seed: number, part: number, cut: number[] = []): { x: number[][]; y: number[][] } {
  const text = ids()
  const starts = toFlat(randint(keyFromPath(seed, part), [count], 0, text.length - LENGTH - 1))
  return {
    x: starts.map((s) => text.slice(s, s + LENGTH)),
    y: starts.map((s, n) => text.slice(s + 1, s + LENGTH + 1).map((t, i) => (i >= (cut[n] ?? LENGTH) ? -1 : t))),
  }
}

/** Cosine similarity between every pair of rows of a table `[T, D]`. */
function rowCosines(table: Value): number[][] {
  const unit = normalize(table, 2, -1)
  return toArray(matmul(unit, transpose(unit))) as number[][]
}

/** Train the model and read its position table (about 1 s at 300 steps). */
export function trainLearnedPositions(
  input: LearnedPositionInput,
  progress: (fraction: number) => void = () => {},
): LearnedPositionResult {
  const { learningRate, seed } = input
  const trainLength = Math.min(LENGTH, Math.max(1, Math.round(input.trainLength)))
  const longShare = Math.min(1, Math.max(0, input.longShare))
  const steps = Math.max(1, Math.round(input.steps))
  const root = keyFromPath(seed, 7)
  ids()
  const embed = functional(new Embedding(vocab, WIDTH))
  const pos = functional(new LearnedPositionalEmbedding(LENGTH, WIDTH))
  const block = functional(new blocks.TransformerBlock(WIDTH, HEADS, { gated: false, hidden: 2 * WIDTH, rope: false }))
  const head = functional(new Linear(WIDTH, vocab))
  const init: Model = {
    embed: embed.init(foldIn(root, 0)),
    pos: pos.init(foldIn(root, 1)),
    block: block.init(foldIn(root, 2)),
    head: head.init(foldIn(root, 3)),
  }
  const logitsOf = (p: Model, x: Value): Value => {
    const h = pos.apply(p.pos, embed.apply(p.embed, x))
    return head.apply(p.head, (block.apply(p.block, h) as unknown as { output: Value }).output)
  }
  const lossOf = (p: Model, batch: { x: number[][]; y: number[][] }): Value =>
    crossEntropy(
      reshape(logitsOf(p, tensor(batch.x, { dtype: 'int32' })), [batch.x.length * LENGTH, vocab]),
      tensor(batch.y.flat(), { dtype: 'int32' }),
      { ignoreIndex: -1 },
    )
  const held = windows(EVAL_WINDOWS, seed, 1)
  const total = steps * BATCH
  const long = toFlat(bernoulli(keyFromPath(seed, 2), longShare, [total])) as unknown as (number | boolean)[]
  const cut = long.map((v) => (v === 1 || v === true ? LENGTH : trainLength))
  const train = windows(total, seed, 3, cut)

  const opt = adam({ learningRate })
  let params = init
  let state = opt.init(params)
  const curve = [{ step: 0, loss: toFlat(lossOf(params, held))[0] ?? Number.NaN }]
  for (let step = 1; step <= steps; step++) {
    const from = (step - 1) * BATCH
    const batch = { x: train.x.slice(from, from + BATCH), y: train.y.slice(from, from + BATCH) }
    const { grad } = valueAndGrad((p: Model) => lossOf(p, batch))(params)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as Model
    if (step % EVERY === 0 || step === steps) curve.push({ step, loss: toFlat(lossOf(params, held))[0] ?? Number.NaN })
    progress(step / steps)
  }
  const before = init.pos['weight'] as Value
  const after = params.pos['weight'] as Value
  const trained = rowCosines(after)
  const initial = rowCosines(before)
  const next = (m: number[][]) => m.slice(0, -1).map((row, i) => row[i + 1] ?? Number.NaN)
  return { input, trained, initial, neighbour: { trained: next(trained), initial: next(initial) }, curve }
}
