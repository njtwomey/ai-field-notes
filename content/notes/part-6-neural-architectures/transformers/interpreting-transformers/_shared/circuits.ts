/**
 * A two-layer transformer language model with a known induction circuit, built by hand from omai-engine's
 * `TransformerLM` (as omai-engine's `plantedCopyCircuit` builds a one-layer copier), and the readouts the notes on
 * interpreting transformers draw from it: attention patterns per head, the loss at each position, and hooks that knock a
 * head out.
 *
 * The stream has 32 dimensions in four labelled subspaces: the identity of the current token (8 ordinary tokens and a
 * beginning-of-sequence token), a constant coordinate, the identity of the previous token, and the identity of the token
 * the model predicts. Layer 0 head 0 is a previous-token head: its query and key read the constant coordinate on the two
 * fastest rotary pairs, so the rotary positions alone make it attend one position back, and it copies that token's
 * identity into the previous-token subspace. Layer 1 head 0 is an induction head: its query reads the current token and
 * its key reads the previous-token subspace on the slow rotary pairs, so it attends to the position just after an
 * earlier copy of the current token and writes that position's token into the output subspace. With no match it attends
 * to the beginning-of-sequence token, whose value is zero. Heads 1 of both layers and both feed-forward layers write
 * nothing. The unembedding reads only the output subspace.
 */
import { residualModel, type ResidualModel, type SiteHook } from 'omai-engine/explain'
import { applyRotary, attention, blocks, linear, type Params, rotaryAngles, splitHeads } from 'omai-engine/nn'
import { key, keyFromPath, permutation } from 'omai-engine/random'
import { fromStorage, logSoftmax, reshape, sliceAxis, toArray, toFlat, type Value, zeros } from 'omai-engine/tensor'

/** Ordinary tokens, written A to H in the figures. */
export const TOKENS = 8
/** The beginning-of-sequence token. */
export const BOS = 8
/** Width of the residual stream. */
export const DIM = 32
/** Heads per layer and their width. */
export const HEADS = 2
export const HEAD_DIM = 16
/** The rotary base: slow pairs barely turn over a short prompt, so they can carry content. */
export const ROPE_BASE = 1e6
/** Names of the tokens for labels. */
export const TOKEN_NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'bos']

/** Where each subspace of the stream starts. */
export const SUBSPACE = { token: 0, constant: 9, previous: 10, output: 18 } as const

/** Score scales of the circuit, before the softmax. */
export const CIRCUIT = {
  /** Previous-token head: weight of the fastest two rotary pairs (their sum peaks one position back). */
  previous: [20, 20],
  /** Induction head: score of a key whose previous token matches the query's token. */
  match: 12,
  /** Induction head: score of the beginning-of-sequence token, where it looks when nothing matches. */
  sink: 5,
  /** Unembedding gain on the output subspace. */
  readout: 3,
} as const

/** What the planted model computes. */
export interface InductionTruth {
  readonly previousTokenHead: { readonly layer: 0; readonly head: 0 }
  readonly inductionHead: { readonly layer: 1; readonly head: 0 }
}

/** The planted model, its residual-stream view and its truth. */
export interface PlantedInduction {
  readonly lm: blocks.TransformerLM
  readonly model: ResidualModel
  readonly truth: InductionTruth
}

const matrix = (rows: number, cols: number, entries: readonly (readonly [number, number, number])[]): Value => {
  const data = new Float64Array(rows * cols)
  for (const [r, c, v] of entries) data[r * cols + c] = v
  return fromStorage(data, [rows, cols], 'float64')
}

/** The slow rotary dimension that carries token t in the induction head (pairs 4 to 7, both halves). */
const contentDim = (t: number): number => (t % 2 === 0 ? 4 + t / 2 : 12 + (t - 1) / 2)

/** Normalised size of a coordinate when the stream holds n unit coordinates (RMS normalisation, unit gains). */
const normalised = (n: number): number => Math.sqrt(DIM / n)

function plantedParams(lm: blocks.TransformerLM): Params {
  const p = lm.params
  const stack = p['stack'] as Params
  const blocksIn = stack['blocks'] as Params
  const tok = SUBSPACE.token
  const cst = SUBSPACE.constant
  const prev = SUBSPACE.previous
  const out = SUBSPACE.output
  // Embedding: one-hot token plus the constant coordinate.
  const embed = matrix(
    TOKENS + 1,
    DIM,
    Array.from({ length: TOKENS + 1 }, (_, t) => [[t, tok + t, 1] as const, [t, cst, 1] as const]).flat(),
  )
  // Layer 0 sees two unit coordinates per token, so each normalised coordinate is sqrt(32 / 2) = 4.
  const n0 = normalised(2)
  const scale0 = Math.sqrt(HEAD_DIM)
  const prevQ: [number, number, number][] = []
  const prevK: [number, number, number][] = []
  CIRCUIT.previous.forEach((c, i) => {
    const theta = ROPE_BASE ** ((-2 * i) / HEAD_DIM)
    // Score c cos((j - i + 1) theta): the query is (a, 0), the key is (a, 0) turned by theta, a^2 n0^2 / sqrt(d) = c.
    const a = Math.sqrt((c * scale0) / (n0 * n0))
    prevQ.push([i, cst, a])
    prevK.push([i, cst, a * Math.cos(theta)], [i + HEAD_DIM / 2, cst, a * Math.sin(theta)])
  })
  const layer0 = {
    q: matrix(DIM, DIM, prevQ),
    k: matrix(DIM, DIM, prevK),
    v: matrix(
      DIM,
      DIM,
      Array.from({ length: TOKENS }, (_, t) => [t, tok + t, 1] as const),
    ),
    o: matrix(
      DIM,
      DIM,
      Array.from({ length: TOKENS }, (_, t) => [prev + t, t, 1 / n0] as const),
    ),
  }
  // Layer 1 sees three unit coordinates per token (token, constant, previous token).
  const n1 = normalised(3)
  const match = Math.sqrt((CIRCUIT.match * scale0) / (n1 * n1))
  // The sink key sits at position 0, where the stream holds two unit coordinates.
  const sink = Math.sqrt((CIRCUIT.sink * scale0) / (n1 * n0))
  const layer1 = {
    q: matrix(DIM, DIM, [
      ...Array.from({ length: TOKENS }, (_, t) => [contentDim(t), tok + t, match] as const),
      [3, cst, sink],
    ]),
    k: matrix(DIM, DIM, [
      ...Array.from({ length: TOKENS }, (_, t) => [contentDim(t), prev + t, match] as const),
      [3, tok + BOS, sink],
    ]),
    v: matrix(
      DIM,
      DIM,
      Array.from({ length: TOKENS }, (_, t) => [t, tok + t, 1] as const),
    ),
    o: matrix(
      DIM,
      DIM,
      Array.from({ length: TOKENS }, (_, t) => [out + t, t, 1 / n1] as const),
    ),
  }
  const blockWith = (i: number, w: { q: Value; k: Value; v: Value; o: Value }): Params => {
    const b = blocksIn[String(i)] as Params
    const ffn = b['ffn'] as Params
    const fc1 = (ffn['fc1'] as Params)['weight'] as Value
    const fc2 = (ffn['fc2'] as Params)['weight'] as Value
    return {
      ...b,
      attn: {
        q_proj: { weight: w.q },
        k_proj: { weight: w.k },
        v_proj: { weight: w.v },
        o_proj: { weight: w.o },
      },
      ffn: { fc1: { weight: zeros(fc1.shape) as Value }, fc2: { weight: zeros(fc2.shape) as Value } },
    }
  }
  // Unembedding: ordinary tokens read the output subspace; the beginning-of-sequence token is never predicted.
  const nFinal = normalised(4)
  const head = matrix(TOKENS + 1, DIM, [
    ...Array.from({ length: TOKENS }, (_, t) => [t, out + t, CIRCUIT.readout] as const),
    [BOS, cst, -CIRCUIT.readout * (nFinal / n0)],
  ])
  return {
    ...p,
    embed: { weight: embed },
    stack: { ...stack, blocks: { '0': blockWith(0, layer0), '1': blockWith(1, layer1) } },
    lm_head: { weight: head },
  }
}

let cached: PlantedInduction | undefined

/**
 * The planted induction model (built once): a two-layer, two-head `TransformerLM` with untied unembedding, whose
 * weights are set by hand as the module comment describes.
 *
 * @returns The model, its residual-stream view and the heads that form the circuit.
 */
export function plantedInduction(): PlantedInduction {
  if (cached !== undefined) return cached
  const lm = new blocks.TransformerLM(TOKENS + 1, DIM, 2, HEADS, {
    gated: false,
    hidden: 4,
    rope: ROPE_BASE,
    tieEmbeddings: false,
    key: key(0),
  })
  lm.setParams(plantedParams(lm))
  cached = {
    lm,
    model: residualModel(lm),
    truth: { previousTokenHead: { layer: 0, head: 0 }, inductionHead: { layer: 1, head: 0 } },
  }
  return cached
}

/**
 * A prompt of the induction task: the beginning-of-sequence token, `half` distinct ordinary tokens in a seeded random
 * order, then the first `repeat` of them again.
 *
 * @param seed - Integer seed.
 * @param half - Distinct tokens in the first copy (at most 8).
 * @param repeat - Tokens of the second copy (default all of them).
 * @returns Token ids, starting with {@link BOS}.
 */
export function repeatedSequence(seed: number, half: number, repeat = half): number[] {
  const n = Math.max(1, Math.min(TOKENS, Math.round(half)))
  const order = Array.from(toFlat(permutation(keyFromPath(seed, 17), TOKENS))).slice(0, n)
  return [BOS, ...order, ...order.slice(0, Math.max(0, Math.min(n, Math.round(repeat))))]
}

/** A hook that replaces one head's contribution to the stream by zeros (zero ablation). */
export function knockOut(layer: number, head: number): SiteHook {
  const site = `layer${layer}.head${head}`
  return (name, v) => (name === site ? (zeros(v.shape) as Value) : undefined)
}

/** What one block's heads do on one prompt. */
export interface HeadReadout {
  /** Attention weights `[head][query][key]`, each row summing to one over earlier positions. */
  readonly weights: number[][][]
  /** Length of what each head writes to the stream from each key, |v_j W_O^h|: `[head][key]`. */
  readonly valueNorms: number[][]
}

/**
 * The attention weights and value norms of every head, recomputed from the stream entering each block (after any
 * hook) as the engine's own forward pass computes them: normalise, project, turn queries and keys by the rotary angles,
 * causal softmax; each head's values pass through its own columns of the output projection.
 *
 * @param lm - A pre-norm `TransformerLM` without grouped key and value heads.
 * @param model - Its residual-stream view.
 * @param tokens - One prompt.
 * @param hook - A hook applied during the run (a knock-out, say).
 * @returns One readout per block.
 */
export function headReadouts(
  lm: blocks.TransformerLM,
  model: ResidualModel,
  tokens: readonly number[],
  hook?: SiteHook,
): HeadReadout[] {
  const run = model.run([tokens], hook)
  const stack = lm.part<blocks.TransformerStack>('stack')
  const stackParams = lm.params['stack'] as Params
  const length = tokens.length
  return stack.blockList.map((block, l) => {
    const bp = (stackParams['blocks'] as Params)[String(l)] as Params
    const ap = bp['attn'] as Params
    const attn = block.part('attn') as unknown as { numHeads: number; headDim: number; rope: number | false }
    const normed = block.part('attn_norm').apply(bp['attn_norm'] as Params, run.residual[l] as Value) as Value
    const proj = (name: string): Value => linear(normed, (ap[name] as Params)['weight'] as Value)
    let q = splitHeads(proj('q_proj'), attn.numHeads)
    let k = splitHeads(proj('k_proj'), attn.numHeads)
    const v = splitHeads(proj('v_proj'), attn.numHeads)
    if (attn.rope !== false) {
      const angles = rotaryAngles(length, attn.headDim, { base: attn.rope })
      q = applyRotary(q, angles)
      k = applyRotary(k, angles)
    }
    const weights = (toArray(attention(q, k, v, { causal: true }).weights) as number[][][][])[0] ?? []
    const wo = (ap['o_proj'] as Params)['weight'] as Value
    const valueNorms = Array.from({ length: attn.numHeads }, (_, h) => {
      const vh = reshape(sliceAxis(v, 1, h, h + 1), [1, length, attn.headDim])
      const written = toArray(linear(vh, sliceAxis(wo, 1, h * attn.headDim, (h + 1) * attn.headDim))) as number[][][]
      return (written[0] ?? []).map((row) => Math.hypot(...row))
    })
    return { weights, valueNorms }
  })
}

/**
 * The attention weights of every head (see {@link headReadouts}).
 *
 * @returns Weights `[layer][head][query][key]`.
 */
export function attentionPatterns(
  lm: blocks.TransformerLM,
  model: ResidualModel,
  tokens: readonly number[],
  hook?: SiteHook,
): number[][][][] {
  return headReadouts(lm, model, tokens, hook).map((r) => r.weights)
}

/**
 * The cross-entropy of each next token: entry p is minus the log probability the model gives token p + 1 after reading
 * tokens 0 to p.
 *
 * @param model - The residual-stream view.
 * @param tokens - One prompt.
 * @param hook - A hook applied during the run.
 * @returns One loss per position but the last, in nats.
 */
export function nextTokenLosses(model: ResidualModel, tokens: readonly number[], hook?: SiteHook): number[] {
  const logp = toArray(logSoftmax(model.run([tokens], hook).logits, -1)) as number[][][]
  const rows = logp[0] ?? []
  return tokens.slice(1).map((t, p) => -(rows[p]?.[t] ?? Number.NaN))
}

/**
 * The next-token distribution at every position.
 *
 * @param model - The residual-stream view.
 * @param tokens - One prompt.
 * @param hook - A hook applied during the run.
 * @returns Probabilities `[position][token]`.
 */
export function nextTokenProbabilities(model: ResidualModel, tokens: readonly number[], hook?: SiteHook): number[][] {
  const logp = toArray(logSoftmax(model.run([tokens], hook).logits, -1)) as number[][][]
  return (logp[0] ?? []).map((row) => row.map(Math.exp))
}
