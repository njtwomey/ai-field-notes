/**
 * The hyphenation taggers, composed from omai-engine modules and trained with Adam on the Moby sample's training split
 * (./crf-run hyphenationSplit): a NETtalk-style window MLP that sees seven letters around the gap after a letter, and a
 * bidirectional LSTM that reads the whole dotted word. Both predict P(hyphen after this letter) and are trained by
 * binary cross-entropy, one Adam step of each per step; checkpoints carry the held-out probabilities and the weights.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { Embedding, LSTM, Linear, mlp, Tanh, type Params } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { isValue, reshape, sigmoid, take, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { hyphenationSplit } from './crf-run'

/** Letter ids: 0 padding, 1–26 a–z, 27 the boundary dot. */
const PAD = 0
const DOT = 27
const VOCAB = 28
const idOf = (c: string) => (c === '.' ? DOT : Math.max(1, Math.min(26, c.charCodeAt(0) - 96)))

export const RADIUS = 3
const WINDOW_DIM = 8
const WINDOW_HIDDEN = 32
const RNN_DIM = 12
const RNN_HIDDEN = 24
const WINDOW_BATCH = 256
const RNN_BATCH = 32

export interface TaggerSettings {
  readonly steps: number
  readonly seed: number
}

/** Weights as plain arrays (cloneable, posted from the worker). */
export type Plain = { readonly shape: number[]; readonly data: number[] } | { readonly [k: string]: Plain }

export function toPlain(t: unknown): Plain {
  if (isValue(t)) return { shape: [...t.shape], data: Array.from(toFlat(t), Number) }
  const out: Record<string, Plain> = {}
  for (const [k, v] of Object.entries(t as Record<string, unknown>)) out[k] = toPlain(v)
  return out
}

export function fromPlain(p: Plain): Params {
  const leaf = p as { shape?: unknown; data?: unknown }
  if (Array.isArray(leaf.shape) && Array.isArray(leaf.data))
    return reshape(tensor(leaf.data as number[]), leaf.shape as number[]) as unknown as Params
  const out: Record<string, Params> = {}
  for (const [k, v] of Object.entries(p as Record<string, Plain>)) out[k] = fromPlain(v)
  return out as Params
}

// ── The models ───────────────────────────────────────────────────────────────────────────────────────────────────────

type WindowParams = { embedding: Params; net: Params }
type RnnParams = { embedding: Params; lstm: Params; head: Params }

const windowEmbedding = new Embedding(VOCAB, WINDOW_DIM, { paddingIdx: PAD })
const windowNet = mlp([(2 * RADIUS + 1) * WINDOW_DIM, WINDOW_HIDDEN, 1], { activation: () => new Tanh() })
const rnnEmbedding = new Embedding(VOCAB, RNN_DIM, { paddingIdx: PAD })
const rnn = new LSTM(RNN_DIM, RNN_HIDDEN, { bidirectional: true, batchFirst: true })
const rnnHead = new Linear(2 * RNN_HIDDEN, 1)

/** The ids of the seven letters around the gap after letter i (the boundary dot just outside the word, then padding). */
export function windowIds(word: string, i: number): number[] {
  const n = word.length
  return Array.from({ length: 2 * RADIUS + 1 }, (_, s) => {
    const j = i - RADIUS + s
    if (j === -1 || j === n) return DOT
    return j < 0 || j > n ? PAD : idOf(word[j] ?? '.')
  })
}

/** Window logits for rows of window ids. */
export function windowLogits(p: WindowParams, rows: number[][]): Value {
  const e = windowEmbedding.apply(p.embedding, tensor(rows, { dtype: 'int32' }))
  const flat = reshape(e, [rows.length, (2 * RADIUS + 1) * WINDOW_DIM])
  return reshape(windowNet.apply(p.net, flat), [rows.length])
}

/** Ids of the dotted word ".word.". */
export const dottedIds = (word: string) => [DOT, ...[...word].map(idOf), DOT]

/** BiLSTM logits [B, n − 1] for words of one length n, given as rows of dotted ids (possibly occluded). */
export function rnnLogits(p: RnnParams, rows: number[][]): Value {
  const T = rows[0]?.length ?? 0
  const e = rnnEmbedding.apply(p.embedding, tensor(rows, { dtype: 'int32' }))
  const out = rnn.apply(p.lstm, e).output as Value
  const logits = rnnHead.apply(p.head, out)
  // Letter i of the word sits at position i + 1; its gap is the hyphen after it (letters 0 … n − 2).
  const gaps = Array.from({ length: Math.max(0, T - 3) }, (_, i) => i + 1)
  return reshape(take(logits, gaps, 1), [rows.length, gaps.length])
}

const probs = (v: Value) => Array.from(toFlat(sigmoid(v)), Number)

/** P(hyphen) per gap of each word under the window model. */
export function windowProbabilities(p: WindowParams, words: readonly string[]): number[][] {
  const rows = words.flatMap((w) => Array.from({ length: Math.max(0, w.length - 1) }, (_, i) => windowIds(w, i)))
  const all = rows.length > 0 ? probs(windowLogits(p, rows)) : []
  let at = 0
  return words.map((w) => {
    const k = Math.max(0, w.length - 1)
    const out = all.slice(at, at + k)
    at += k
    return out
  })
}

/** P(hyphen) per gap of each word under the BiLSTM (words batched by length). */
export function rnnProbabilities(p: RnnParams, words: readonly string[]): number[][] {
  const out: number[][] = words.map(() => [])
  const byLength = new Map<number, number[]>()
  words.forEach((w, i) => byLength.set(w.length, [...(byLength.get(w.length) ?? []), i]))
  for (const [n, idx] of byLength) {
    if (n < 2) continue
    const P = probs(
      rnnLogits(
        p,
        idx.map((i) => dottedIds(words[i] ?? '')),
      ),
    )
    idx.forEach((i, r) => (out[i] = P.slice(r * (n - 1), (r + 1) * (n - 1))))
  }
  return out
}

/**
 * Occlusion saliency for the gap after letter `gap`: the drop of each model's logit when one letter is replaced by
 * padding (window: the seven slots mapped onto the word's letters, NaN outside; BiLSTM: every letter).
 */
export function saliency(w: WindowParams, r: RnnParams, word: string, gap: number) {
  const base = windowIds(word, gap)
  const rows = [base, ...base.map((_, s) => base.map((id, t) => (t === s ? PAD : id)))]
  const wl = Array.from(toFlat(windowLogits(w, rows)), Number)
  const window = [...word].map((_, j) => {
    const s = j - gap + RADIUS
    return s >= 0 && s < 2 * RADIUS + 1 ? (wl[0] ?? 0) - (wl[s + 1] ?? 0) : Number.NaN
  })
  const dotted = dottedIds(word)
  const rrows = [dotted, ...[...word].map((_, j) => dotted.map((id, t) => (t === j + 1 ? PAD : id)))]
  const n1 = word.length - 1
  const rl = Array.from(toFlat(rnnLogits(r, rrows)), Number)
  const rnnRow = [...word].map((_, j) => (rl[gap] ?? 0) - (rl[(j + 1) * n1 + gap] ?? 0))
  return { window, rnn: rnnRow }
}

// ── Training ─────────────────────────────────────────────────────────────────────────────────────────────────────────

export interface TaggerCheckpoint {
  readonly step: number
  /** P(hyphen) at every gap of the held-out words, in order. */
  readonly windowTest: number[]
  readonly rnnTest: number[]
  readonly window: Plain
  readonly rnn: Plain
}

export interface TaggerRun {
  readonly steps: number
  readonly windowLosses: number[]
  readonly rnnLosses: number[]
  readonly checkpoints: TaggerCheckpoint[]
}

const scalar = (v: Value) => Number(toFlat(v)[0] ?? 0)

export function taggerRun(s: TaggerSettings, progress: (fraction: number) => void): TaggerRun {
  const split = hyphenationSplit()
  const word = (i: number) => split.words[i] ?? ''
  const tags = (i: number) => split.tags[i] ?? []
  const testWords = split.test.map(word)
  const g = new Generator(keyFromPath(s.seed, 'lab/hyphenation/taggers'))
  // Every gap of every training word, as a window and its label.
  const windows: number[][] = []
  const windowY: number[] = []
  for (const i of split.train) {
    const w = word(i)
    for (let k = 0; k + 1 < w.length; k++) {
      windows.push(windowIds(w, k))
      windowY.push(tags(i)[k] ?? 0)
    }
  }
  // Training words grouped by length, for unpadded BiLSTM batches.
  const byLength = new Map<number, number[]>()
  for (const i of split.train) {
    const n = word(i).length
    if (n >= 2) byLength.set(n, [...(byLength.get(n) ?? []), i])
  }
  const lengths = [...byLength.keys()]
  const weights = lengths.map((n) => byLength.get(n)?.length ?? 0)
  const totalWeight = weights.reduce((a, b) => a + b, 0)

  let wp: WindowParams = {
    embedding: windowEmbedding.initParams(g.nextKey()),
    net: windowNet.initParams(g.nextKey()),
  }
  let rp: RnnParams = {
    embedding: rnnEmbedding.initParams(g.nextKey()),
    lstm: rnn.initParams(g.nextKey()),
    head: rnnHead.initParams(g.nextKey()),
  }
  const wOpt = adam({ learningRate: 0.01 })
  const rOpt = adam({ learningRate: 0.01 })
  let wState = wOpt.init(wp)
  let rState = rOpt.init(rp)
  const windowLosses: number[] = []
  const rnnLosses: number[] = []
  const checkpoints: TaggerCheckpoint[] = []
  const every = Math.max(10, Math.round(s.steps / 15))
  const checkpoint = (step: number) =>
    checkpoints.push({
      step,
      windowTest: windowProbabilities(wp, testWords).flat(),
      rnnTest: rnnProbabilities(rp, testWords).flat(),
      window: toPlain(wp),
      rnn: toPlain(rp),
    })
  checkpoint(0)
  for (let step = 1; step <= s.steps; step++) {
    // The window MLP: 256 random windows.
    const picks = Array.from(toFlat(g.integers(0, windows.length, [WINDOW_BATCH])), Number)
    const rows = picks.map((k) => windows[k] ?? [])
    const y = tensor(picks.map((k) => windowY[k] ?? 0))
    const w = valueAndGrad((p: WindowParams) => binaryCrossEntropyWithLogits(windowLogits(p, rows), y))(wp)
    const wNext = wOpt.update(w.grad, wState, wp)
    wState = wNext.state
    wp = applyUpdates(wp, wNext.updates) as WindowParams
    windowLosses.push(scalar(w.value))
    // The BiLSTM: 32 words of one length, the length drawn in proportion to its count.
    const u = scalar(g.uniform([1])) * totalWeight
    let acc = 0
    let n = lengths[0] ?? 2
    for (const [k, len] of lengths.entries()) {
      acc += weights[k] ?? 0
      if (u < acc) {
        n = len
        break
      }
    }
    const pool = byLength.get(n) ?? []
    const chosen = Array.from(toFlat(g.integers(0, pool.length, [RNN_BATCH])), (k) => pool[Number(k)] ?? 0)
    const rrows = chosen.map((i) => dottedIds(word(i)))
    const ry = tensor(chosen.map((i) => tags(i).slice(0, n - 1)))
    const r = valueAndGrad((p: RnnParams) => binaryCrossEntropyWithLogits(rnnLogits(p, rrows), ry))(rp)
    const rNext = rOpt.update(r.grad, rState, rp)
    rState = rNext.state
    rp = applyUpdates(rp, rNext.updates) as RnnParams
    rnnLosses.push(scalar(r.value))
    if (step % every === 0 || step === s.steps) checkpoint(step)
    progress(step / s.steps)
  }
  return { steps: s.steps, windowLosses, rnnLosses, checkpoints }
}

export const reviveWindow = (p: Plain) => fromPlain(p) as unknown as WindowParams
export const reviveRnn = (p: Plain) => fromPlain(p) as unknown as RnnParams
export type { RnnParams, WindowParams }
