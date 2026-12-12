/**
 * The transformer showcase's model: a tiny decoder-only GPT composed from omai-engine's functional layers (embedding,
 * learned or sinusoidal positions, pre-norm blocks of causal multi-head attention with RoPE or ALiBi when chosen, a
 * GELU MLP, a final norm and an unembedding tied to the embedding) that hands every intermediate tensor to a tap, so
 * the page can show each module's output. Trained in the worker by Adam with global-norm clipping on the
 * cross-entropy of the answer tokens only. omai-engine's TransformerLM has rotary positions only and taps only the
 * attention weights, so the figure composes its own forward.
 */
import { crossEntropy } from 'omai-engine/losses'
import {
  alibiBias,
  applyRotary,
  attention,
  embedding,
  gelu,
  layerNorm,
  linear,
  mergeHeads,
  rmsNorm,
  rotaryAngles,
  sinusoidalPositions,
  splitHeads,
  type LanguageModel,
} from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { valueAndGrad } from 'omai-engine/autodiff'
import { foldIn, keyFromPath, normal, permutation, type Key } from 'omai-engine/random'
import {
  add,
  div,
  isValue,
  item,
  mul,
  ones,
  ravel,
  reshape,
  sliceAxis,
  sum,
  tensor,
  toArray,
  toFlat,
  zeros,
  type Value,
} from 'omai-engine/tensor'
import { END, taskData, VOCAB, type TaskData, type TaskSpec, type TaskSplit } from './tasks'

export type PositionScheme = 'learned' | 'sinusoidal' | 'rope' | 'alibi' | 'none'
export type NormKind = 'layer' | 'rms'

/** The architecture. */
export interface GptConfig {
  readonly vocab: number
  readonly context: number
  readonly width: number
  readonly layers: number
  readonly heads: number
  readonly position: PositionScheme
  readonly norm: NormKind
}

interface Norm {
  readonly weight: Value
  readonly bias?: Value
}
interface Block {
  readonly norm1: Norm
  readonly wq: Value
  readonly wk: Value
  readonly wv: Value
  readonly wo: Value
  readonly norm2: Norm
  readonly w1: Value
  readonly b1: Value
  readonly w2: Value
  readonly b2: Value
}
export interface GptParams {
  readonly embedding: Value
  readonly positions?: Value
  readonly blocks: readonly Block[]
  readonly final: Norm
}

/** Called with each module's output: `[B, T, k]` activations, or `[B, H, T, T]` attention weights. */
export type Tap = (path: string, value: Value) => void

const normOf = (kind: NormKind, d: number): Norm =>
  kind === 'rms' ? { weight: ones([d]) } : { weight: ones([d]), bias: zeros([d]) }

/** Seeded initial parameters: embeddings N(0, 0.3²), positions N(0, 0.1²), linear maps N(0, 1/fan-in). */
export function gptInit(c: GptConfig, key: Key): GptParams {
  const d = c.width
  const w = (k: Key, out: number, inp: number, gain = 1) => mul(normal(k, [out, inp]), gain / Math.sqrt(inp))
  const residualGain = 1 / Math.sqrt(2 * c.layers)
  return {
    embedding: mul(normal(foldIn(key, 0), [c.vocab, d]), 0.3),
    ...(c.position === 'learned' ? { positions: mul(normal(foldIn(key, 1), [c.context, d]), 0.1) } : {}),
    blocks: Array.from({ length: c.layers }, (_, i) => {
      const k = (j: number) => foldIn(foldIn(key, 2 + i), j)
      return {
        norm1: normOf(c.norm, d),
        wq: w(k(0), d, d),
        wk: w(k(1), d, d),
        wv: w(k(2), d, d),
        wo: w(k(3), d, d, residualGain),
        norm2: normOf(c.norm, d),
        w1: w(k(4), 4 * d, d),
        b1: zeros([4 * d]),
        w2: w(k(5), d, 4 * d, residualGain),
        b2: zeros([d]),
      }
    }),
    final: normOf(c.norm, d),
  }
}

const normalise = (n: Norm, h: Value, d: number): Value =>
  n.bias === undefined ? rmsNorm(h, d, { weight: n.weight }) : layerNorm(h, d, { weight: n.weight, bias: n.bias })

/** The logits `[B, T, V]` of token ids `[B, T]`, tapping every module's output when a tap is given. */
export function gptForward(c: GptConfig, p: GptParams, ids: Value, tap?: Tap): Value {
  const T = ids.shape[1] ?? 0
  const d = c.width
  const hd = d / c.heads
  const tokens = embedding(ids, p.embedding)
  tap?.('embedding.tokens', tokens)
  let h = tokens
  if (p.positions !== undefined) {
    const pos = sliceAxis(p.positions, 0, 0, T)
    tap?.('embedding.positions', reshape(pos, [1, T, d]))
    h = add(h, pos)
  } else if (c.position === 'sinusoidal') {
    const pos = sinusoidalPositions(T, d)
    tap?.('embedding.positions', reshape(pos, [1, T, d]))
    h = add(h, pos)
  }
  tap?.('embedding', h)
  const angles = c.position === 'rope' ? rotaryAngles(T, hd) : null
  const bias = c.position === 'alibi' ? alibiBias(c.heads, T, T, true) : undefined
  p.blocks.forEach((b, i) => {
    const at = `blocks.${i}`
    const n1 = normalise(b.norm1, h, d)
    tap?.(`${at}.attentionNorm`, n1)
    let q = splitHeads(linear(n1, b.wq), c.heads)
    let k = splitHeads(linear(n1, b.wk), c.heads)
    const v = splitHeads(linear(n1, b.wv), c.heads)
    if (angles) {
      q = applyRotary(q, angles)
      k = applyRotary(k, angles)
    }
    const r = attention(q, k, v, { causal: true, ...(bias === undefined ? {} : { bias }) })
    tap?.(`${at}.attention.weights`, r.weights)
    const a = linear(mergeHeads(r.output), b.wo)
    tap?.(`${at}.attention`, a)
    h = add(h, a)
    tap?.(`${at}.residual`, h)
    const n2 = normalise(b.norm2, h, d)
    tap?.(`${at}.feedForwardNorm`, n2)
    const hidden = gelu(linear(n2, b.w1, b.b1))
    tap?.(`${at}.feedForward.hidden`, hidden)
    const f = linear(hidden, b.w2, b.b2)
    tap?.(`${at}.feedForward`, f)
    h = add(h, f)
    tap?.(at, h)
  })
  const final = normalise(p.final, h, d)
  tap?.('final', final)
  const logits = linear(final, p.embedding)
  tap?.('logits', logits)
  return logits
}

/** The weighted mean cross-entropy (nats per answer token) of logits `[B, T, V]` against targets and weights `[B, T]`. */
function taskLoss(logits: Value, targets: Value, weights: Value): Value {
  const [B = 1, T = 1, V = 1] = logits.shape
  const each = crossEntropy(reshape(logits, [B * T, V]), reshape(targets, [B * T]), { reduction: 'none' })
  const w = reshape(weights, [B * T])
  return div(
    sum(mul(each, w)),
    Math.max(
      1,
      toFlat(w).reduce((a, x) => a + x, 0),
    ),
  )
}

/** Teacher-forced accuracy on the first `limit` rows: a row is exact when every answer token is the most probable. */
export function taskAccuracy(c: GptConfig, p: GptParams, split: TaskSplit, limit: number) {
  const m = Math.min(split.tokens.length, limit)
  let right = 0
  let total = 0
  let exact = 0
  let loss = 0
  for (let start = 0; start < m; start += 64) {
    const rows = Array.from({ length: Math.min(64, m - start) }, (_, i) => start + i)
    const logits = toArray(
      gptForward(
        c,
        p,
        tensor(
          rows.map((r) => [...(split.tokens[r] ?? [])]),
          { dtype: 'int32' },
        ),
      ),
    ) as number[][][]
    rows.forEach((r, b) => {
      let all = true
      const w = split.weights[r] ?? []
      const y = split.targets[r] ?? []
      w.forEach((wt, t) => {
        if (wt === 0) return
        const row = logits[b]?.[t] ?? []
        const max = Math.max(...row)
        const best = row.indexOf(max)
        loss += max + Math.log(row.reduce((a, l) => a + Math.exp(l - max), 0)) - (row[y[t] ?? 0] ?? 0)
        total++
        if (best === y[t]) right++
        else all = false
      })
      if (all) exact++
    })
  }
  return { token: total ? right / total : 0, exact: m ? exact / m : 0, loss: total ? loss / total : 0 }
}

/** The run's knobs: the task's data (drawn again in the worker from the spec), the architecture and the training. */
export interface TransformerRunInput {
  readonly spec: TaskSpec
  readonly config: Omit<GptConfig, 'vocab' | 'context'>
  readonly steps: number
  readonly stepSize: number
  readonly seed: number
}

/** A checkpoint: its step, the flat parameters, and teacher-forced scores on 200 training and 200 test rows. */
export interface TransformerCheckpoint {
  readonly step: number
  readonly theta: number[]
  readonly train: { readonly token: number; readonly exact: number; readonly loss: number }
  readonly test: { readonly token: number; readonly exact: number; readonly loss: number }
}

export interface TransformerRun {
  readonly config: GptConfig
  readonly steps: number
  readonly losses: number[]
  readonly checkpoints: TransformerCheckpoint[]
}

const BATCH = 32
const EVALUATE = 200

/** The full configuration of a run on its data: the vocabulary and the row length fill in the rest. */
export const configOf = (data: TaskData, config: TransformerRunInput['config']): GptConfig => ({
  ...config,
  vocab: VOCAB.length,
  context: data.width,
})

/**
 * Train for `steps` minibatches of 32 rows (reshuffled each epoch) by Adam with gradients clipped to norm 1,
 * checkpointing about sixteen times; yields the share done and returns the run.
 */
export function* transformerRun(input: TransformerRunInput): Generator<number, TransformerRun> {
  const data = taskData(input.spec)
  const c = configOf(data, input.config)
  const root = keyFromPath(input.seed, 'lab/task-gpt')
  let params = gptInit(c, foldIn(root, 0))
  const flat = (q: GptParams) => Array.from(ravel(q).flat)
  const opt = chain(clipByGlobalNorm(1), adam({ learningRate: input.stepSize }))
  let state = opt.init(params)
  const train = data.train
  const n = train.tokens.length
  const batch = Math.min(BATCH, n)
  const every = Math.max(5, Math.round(input.steps / 16))
  const checkpoints: TransformerCheckpoint[] = []
  const checkpoint = (step: number) =>
    checkpoints.push({
      step,
      theta: flat(params),
      train: taskAccuracy(c, params, train, EVALUATE),
      test: taskAccuracy(c, params, data.test, EVALUATE),
    })
  checkpoint(0)
  const losses: number[] = []
  const lossOf = (rows: readonly number[]) => (q: GptParams) =>
    taskLoss(
      gptForward(
        c,
        q,
        tensor(
          rows.map((r) => [...(train.tokens[r] ?? [])]),
          { dtype: 'int32' },
        ),
      ),
      tensor(
        rows.map((r) => [...(train.targets[r] ?? [])]),
        { dtype: 'int32' },
      ),
      tensor(rows.map((r) => [...(train.weights[r] ?? [])])),
    )
  let order: number[] = []
  let epoch = 0
  for (let t = 0; t < input.steps; t++) {
    if (order.length < batch) {
      order = Array.from(toFlat(permutation(foldIn(foldIn(root, 1), epoch++), n)))
    }
    const rows = order.splice(0, batch)
    const { value, grad } = valueAndGrad(lossOf(rows))(params)
    const u = opt.update(grad as never, state, params as never)
    state = u.state
    params = applyUpdates(params as never, u.updates) as unknown as GptParams
    losses.push(item(value))
    if ((t + 1) % every === 0 || t + 1 === input.steps) {
      checkpoint(t + 1)
      yield (t + 1) / input.steps
    }
  }
  return { config: c, steps: input.steps, losses, checkpoints }
}

/** The parameters of a checkpoint, from its flat vector. */
export function paramsOf(c: GptConfig, theta: readonly number[]): GptParams {
  return ravel(gptInit(c, keyFromPath(0, 'lab/task-gpt-template'))).unravel(theta) as unknown as GptParams
}

/** A checkpoint as a language model for omai-engine's decoders (the last `context` tokens are kept). */
export function gptLanguageModel(c: GptConfig, p: GptParams): LanguageModel {
  return {
    tokenizer: {
      vocabSize: VOCAB.length,
      encode: (s: string) => [...s].map((ch) => VOCAB.indexOf(ch as (typeof VOCAB)[number])),
      decode: (ids: readonly number[]) => ids.map((i) => VOCAB[i] ?? '').join(''),
      eosId: END,
    },
    vocabSize: VOCAB.length,
    logits: (tokens) => {
      const rows = (isValue(tokens) ? toArray(tokens) : tokens) as readonly (readonly number[])[]
      return gptForward(
        c,
        p,
        tensor(
          rows.map((r) => r.slice(-c.context)),
          { dtype: 'int32' },
        ),
      )
    },
  }
}

export { END }
