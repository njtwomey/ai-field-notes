/**
 * The attention-sink study of the note on attention sinks, composed from omai-engine calls. A small `TransformerLM`
 * (width 16, two heads per layer, rotary positions, plain feed-forward layers of width 32) is trained with `fit` and
 * AdamW on a retrieval task with idle queries. Inputs are letters a to h, each position replaced with probability 0.12
 * by a marker |. The target at each position is the letter that followed the most recent marker so far, or "none" when
 * no marker has yet been followed by a letter. A previous-token head in the first layer and a head in the second layer
 * that finds the latest letter after a marker serve the task; before the first marker that head has nothing to
 * retrieve, and every letter's value carries its identity. Windows either start with a beginning-of-sequence token whose
 * embedding is learned, or with an ordinary letter. The readouts, through activation taps, are each head's mean weight
 * on position 0 for idle queries (no marked letter yet) and for busy ones, beside the 1 / (i + 1) of uniform causal
 * attention, before and after training.
 */
import { xy } from 'omai-engine/data'
import { crossEntropy } from 'omai-engine/losses'
import { blocks, type FitObjective, fit, type Module, type Params } from 'omai-engine/nn'
import { adamw } from 'omai-engine/optim'
import { bernoulli, keyFromPath, randint } from 'omai-engine/random'
import { tensor, toArray, type Value } from 'omai-engine/tensor'
import { tapContext } from 'omai-engine/trace'

/** Letters, positions per window, model width and heads, and the windows drawn for training and reading. */
export const LETTERS = 8
export const LENGTH = 16
export const HEADS = 2
const WIDTH = 16
const MARK_RATE = 0.12
const TRAIN_ROWS = 512
const READ_ROWS = 64
const BATCH = 16
/** Token ids: a to h are 0 to 7, the marker is 8, the beginning token is 9. Targets: 0 to 7, or 8 for none. */
const MARKER = LETTERS
const BOS = LETTERS + 1
const NONE = LETTERS

/** The input of {@link trainSinkModel}. */
export interface SinkInput {
  readonly layers: number
  readonly steps: number
  readonly learningRate: number
  readonly weightDecay: number
  /** Start every window with a beginning-of-sequence token. */
  readonly bos: boolean
  readonly seed: number
}

/** Mean weight on position 0, `[layer][head]`, for idle and busy queries, and `[layer][head][i]` by query position. */
export interface SinkMass {
  readonly idle: number[][]
  readonly busy: number[][]
  readonly idleAt: number[][][]
  readonly busyAt: number[][][]
}

/** The readouts of one trained model. */
export interface SinkResult {
  readonly input: SinkInput
  readonly trained: SinkMass
  readonly initial: SinkMass
  /** Mean of 1 / (i + 1) over the idle and the busy queries: what uniform causal attention puts on position 0. */
  readonly uniform: { readonly idle: number; readonly busy: number }
  /** `[layer][head][query][key]` weights on one reading window, after training. */
  readonly maps: number[][][][]
  /** The tokens of that window, written as letters (the beginning token as ⊢). */
  readonly text: string[]
  /** Held-out accuracy on idle and busy queries after training. */
  readonly accuracy: { readonly idle: number; readonly busy: number }
  /** Training loss every 10 steps. */
  readonly curve: { step: number; loss: number }[]
}

const NAMES = 'abcdefgh|⊢'

/** Seeded rows of tokens and their targets; with `bos`, position 0 holds the beginning token. */
function rows(count: number, bos: boolean, seed: number, part: number): { x: number[][]; y: number[][] } {
  const letters = toArray(randint(keyFromPath(seed, part, 0), [count, LENGTH], 0, LETTERS)) as number[][]
  const marked = toArray(bernoulli(keyFromPath(seed, part, 1), MARK_RATE, [count, LENGTH])) as (number | boolean)[][]
  const x = letters.map((r, n) =>
    r.map((c, i) => (bos && i === 0 ? BOS : marked[n]?.[i] === true || marked[n]?.[i] === 1 ? MARKER : c)),
  )
  const y = x.map((r) => {
    let last = NONE
    return r.map((t, i) => {
      if (i > 0 && r[i - 1] === MARKER && t < LETTERS) last = t
      return last
    })
  })
  return { x, y }
}

/** Every layer's attention weights `[B, H, T, T]`, read through taps. */
function attentionMaps(lm: blocks.TransformerLM, params: Params, x: number[][], layers: number): number[][][][][] {
  const taps = tapContext()
  lm.apply(params, tensor(x), { taps })
  const named = [...taps.entries.entries()]
  return Array.from({ length: layers }, (_, l) => {
    const entry = named.find(([name]) => name.includes(`blocks.${l}.`) && name.endsWith('attn.weights'))
    return entry === undefined ? [] : (toArray(entry[1].value) as number[][][][])
  })
}

/** Mean weight on position 0 over the idle and the busy queries (position 0 itself left out), overall and by position. */
function sinkMass(maps: number[][][][][], y: number[][]): SinkMass {
  const mass = (idle: boolean) =>
    maps.map((layer) =>
      Array.from({ length: HEADS }, (_, h) => {
        const total = new Array<number>(LENGTH).fill(0)
        const count = new Array<number>(LENGTH).fill(0)
        layer.forEach((sample, n) => {
          const w = sample[h] ?? []
          for (let i = 1; i < w.length; i++) {
            if ((y[n]?.[i] === NONE) !== idle) continue
            total[i] = (total[i] ?? 0) + (w[i]?.[0] ?? 0)
            count[i] = (count[i] ?? 0) + 1
          }
        })
        const all =
          total.reduce((a, b) => a + b, 0) /
          Math.max(
            1,
            count.reduce((a, b) => a + b, 0),
          )
        return { all, at: total.map((t, i) => ((count[i] ?? 0) > 0 ? t / (count[i] ?? 1) : Number.NaN)) }
      }),
    )
  const idle = mass(true)
  const busy = mass(false)
  return {
    idle: idle.map((l) => l.map((h) => h.all)),
    busy: busy.map((l) => l.map((h) => h.all)),
    idleAt: idle.map((l) => l.map((h) => h.at)),
    busyAt: busy.map((l) => l.map((h) => h.at)),
  }
}

/** Train the model and read where its heads put their weight (about 3 s at 300 steps with 2 layers). */
export function trainSinkModel(input: SinkInput, progress: (fraction: number) => void = () => {}): SinkResult {
  const layers = Math.max(1, Math.round(input.layers))
  const train = rows(TRAIN_ROWS, input.bos, input.seed, 0)
  const read = rows(READ_ROWS, input.bos, input.seed, 1)
  const lm = new blocks.TransformerLM(BOS + 1, WIDTH, layers, HEADS, {
    gated: false,
    hidden: 2 * WIDTH,
    tieEmbeddings: false,
    key: keyFromPath(input.seed, 2),
  })
  const initial = sinkMass(attentionMaps(lm, lm.params, read.x, layers), read.y)
  // The output head has one logit per input token; targets use the first LETTERS + 1 of them.
  const objective: FitObjective = (p, batch, scope) =>
    crossEntropy((scope.apply(p, batch.x) as unknown as blocks.StackOutput).output, batch.y as Value)
  const steps = Math.max(1, Math.round(input.steps))
  let params: Params = lm.params
  const curve: { step: number; loss: number }[] = []
  // `fit` is typed for modules from tensors to tensors; the language model maps token ids to a `StackOutput`.
  fit(lm as unknown as Module, xy(train.x, train.y), {
    objective,
    optimizer: adamw({ learningRate: input.learningRate, b1: 0.9, b2: 0.95, weightDecay: input.weightDecay }),
    epochs: Math.ceil((steps * BATCH) / TRAIN_ROWS),
    batchSize: BATCH,
    clipNorm: 1,
    key: keyFromPath(input.seed, 3),
    callbacks: [
      {
        name: 'progress',
        onBatchEnd: (ctx) => {
          params = ctx.params
          if (ctx.step % 10 === 0 && ctx.step <= steps) {
            curve.push({ step: ctx.step, loss: ctx.loss })
            progress(ctx.step / steps)
          }
          if (ctx.step >= steps) ctx.stop('enough steps')
        },
      },
    ],
  })
  const maps = attentionMaps(lm, params, read.x, layers)
  const logits = toArray(lm.apply(params, tensor(read.x)).output) as number[][][]
  const hits = { idle: [0, 0], busy: [0, 0] }
  logits.forEach((row, n) =>
    row.forEach((z, i) => {
      if (i === 0 && input.bos) return
      let best = 0
      for (let c = 1; c <= NONE; c++) if ((z[c] ?? -Infinity) > (z[best] ?? -Infinity)) best = c
      const target = read.y[n]?.[i] ?? NONE
      const bucket = target === NONE ? hits.idle : hits.busy
      bucket[0] += best === target ? 1 : 0
      bucket[1] += 1
    }),
  )
  const uniformOf = (idle: boolean) => {
    let total = 0
    let count = 0
    read.y.forEach((r) =>
      r.forEach((t, i) => {
        if (i === 0 || (t === NONE) !== idle) return
        total += 1 / (i + 1)
        count++
      }),
    )
    return count > 0 ? total / count : Number.NaN
  }
  // A window whose first marker comes after position 6, so it shows both idle and busy queries.
  const shown = read.y.findIndex((y) => (y[6] ?? NONE) === NONE && (y[LENGTH - 1] ?? NONE) !== NONE)
  const pick = shown < 0 ? 0 : shown
  return {
    input,
    trained: sinkMass(maps, read.y),
    initial,
    uniform: { idle: uniformOf(true), busy: uniformOf(false) },
    maps: maps.map((layer) => layer[pick] ?? []),
    text: (read.x[pick] ?? []).map((t) => NAMES[t] ?? '?'),
    accuracy: { idle: hits.idle[0] / Math.max(1, hits.idle[1]), busy: hits.busy[0] / Math.max(1, hits.busy[1]) },
    curve,
  }
}
