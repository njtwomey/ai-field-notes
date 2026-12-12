/**
 * Matryoshka training against ordinary training, and compressed embeddings (matryoshka-and-compressed-embeddings
 * figure). Two copies of the bag-of-words bi-encoder of `retrieval.ts` (32 dimensions) are trained by Adam with the same
 * seed and batches on the paraphrase corpus: one on omai-engine `infoNce` of the full vectors, one on the engine's
 * `matryoshkaLoss`, the mean of `infoNce` over the nested prefixes of 2, 4, 8, 16 and 32 coordinates (Kusupati et
 * al., 2022). On 300 held-out pairs, each model's vectors are cut to their first m coordinates and scored, and the
 * Matryoshka vectors are also stored as 8-bit integers (omai-engine `quantParams`, `quantise`, per dimension) and as
 * one sign bit per coordinate, compared by Hamming distance, with and without rescoring the 40 best by the dot product
 * of the float query with the passages' signs (the asymmetric rescoring of Shakir, Aarsen and Lee, 2024).
 */

import { valueAndGrad } from 'omai-engine/autodiff'
import { infoNce, matryoshkaLoss } from 'omai-engine/losses'
import { dequantise, quantise, quantParams } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { tensor, toArray, type Value } from 'omai-engine/tensor'
import { retrievalPairs, sharedSpellings, uniformStream } from './corpora'
import {
  biEncoder,
  cosineScores,
  rankingScores,
  retrievalVocabulary,
  unitRows,
  type BiEncoderParams,
} from './retrieval'

export interface MatryoshkaInput {
  readonly steps: number
  readonly seed: number
}

/** Recall at 1 of one storage format at each kept dimension, with the bytes each vector takes. */
export interface Curve {
  readonly dims: number[]
  readonly bytes: number[]
  readonly recall1: number[]
}

export interface MatryoshkaResult {
  readonly ordinary: Curve
  readonly matryoshka: Curve
  readonly int8: Curve
  readonly binary: Curve
  readonly binaryRescored: Curve
}

const TRAIN = 1500
const TEST = 300
const DIMENSION = 32
const NESTED = [2, 4, 8, 16, 32]
const KEPT = [1, 2, 4, 8, 16, 32]
const BATCH = 32
const TEMPERATURE = 0.05
const RATE = 0.01
const SHARED = 0.3
const RESCORE = 40

/** Sign bits of rows, compared by the number of agreeing bits (the dimension minus the Hamming distance). */
function agreeingBits(queries: readonly (readonly number[])[], passages: readonly (readonly number[])[]): number[][] {
  const sign = (r: readonly number[]): number[] => r.map((x) => (x >= 0 ? 1 : 0))
  const qb = queries.map(sign)
  const pb = passages.map(sign)
  return qb.map((q) => pb.map((p) => q.reduce((s, b, k) => s + (b === p[k] ? 1 : 0), 0)))
}

export function matryoshkaStudy(input: MatryoshkaInput, progress: (fraction: number) => void): MatryoshkaResult {
  const spelling = sharedSpellings(SHARED, input.seed)
  const train = retrievalPairs(TRAIN, spelling, input.seed, 0)
  const test = retrievalPairs(TEST, spelling, input.seed, 1)
  const id = retrievalVocabulary([...train, ...test])
  const ids = (words: readonly string[]) => words.map((w) => id.get(w) ?? 0)
  const encoder = biEncoder(id.size, DIMENSION)

  const fit = (nested: boolean, share: [number, number]): BiEncoderParams => {
    const u = uniformStream(input.seed, 62)
    let params = encoder.init(keyFromPath(input.seed, 61))
    const optimiser = adam({ learningRate: RATE })
    let state = optimiser.init(params)
    for (let step = 1; step <= input.steps; step++) {
      const rows = Array.from({ length: BATCH }, () => Math.min(TRAIN - 1, Math.floor(u() * TRAIN)))
      const q = rows.map((r) => ids(train[r]?.query ?? []))
      const p = rows.map((r) => ids(train[r]?.passage ?? []))
      const loss = (w: BiEncoderParams): Value => {
        const zq = encoder.encode(w, q)
        const zp = encoder.encode(w, p)
        return nested
          ? matryoshkaLoss(zq, zp, { nested: NESTED, temperature: TEMPERATURE })
          : infoNce(zq, zp, { temperature: TEMPERATURE })
      }
      const { grad } = valueAndGrad(loss)(params)
      const update = optimiser.update(grad, state, params)
      state = update.state
      params = applyUpdates(params, update.updates) as BiEncoderParams
      if (step % 20 === 0) progress(share[0] + (share[1] - share[0]) * (step / input.steps))
    }
    return params
  }

  const raw = (p: BiEncoderParams) => ({
    q: toArray(
      encoder.encode(
        p,
        test.map((x) => ids(x.query)),
      ),
    ) as number[][],
    p: toArray(
      encoder.encode(
        p,
        test.map((x) => ids(x.passage)),
      ),
    ) as number[][],
  })
  const cut = (rows: number[][], m: number) => rows.map((r) => r.slice(0, m))
  const recallAt = (q: number[][], p: number[][]) => rankingScores(cosineScores(unitRows(q), unitRows(p))).recall1

  const a = raw(fit(false, [0, 0.5]))
  const b = raw(fit(true, [0.5, 0.95]))
  const floatCurve = (e: { q: number[][]; p: number[][] }): Curve => ({
    dims: KEPT,
    bytes: KEPT.map((m) => 4 * m),
    recall1: KEPT.map((m) => recallAt(cut(e.q, m), cut(e.p, m))),
  })

  // 8-bit codes: one symmetric scale per dimension, fitted on the stored passages; queries stay in float.
  const int8 = KEPT.map((m) => {
    const passages = cut(b.p, m)
    const qp = quantParams(tensor(passages), { bits: 8, axis: 1 })
    const restored = toArray(dequantise(quantise(tensor(passages), qp), qp)) as number[][]
    return recallAt(cut(b.q, m), restored)
  })

  const binary = KEPT.map((m) => {
    const bits = agreeingBits(cut(b.q, m), cut(b.p, m))
    const plain = rankingScores(bits).recall1
    // Asymmetric scores: the float query against each passage's signs (+1 or -1), no float passages needed.
    const signs = cut(b.p, m).map((r) => r.map((x) => (x >= 0 ? 1 : -1)))
    const asymmetric = cosineScores(unitRows(cut(b.q, m)), signs)
    // Rescore: keep the 40 passages with most agreeing bits (ties by index), rank those by the asymmetric score.
    const rescored = bits.map((row, i) => {
      const top = row
        .map((s, j) => [s, j] as const)
        .sort((x, y) => y[0] - x[0] || x[1] - y[1])
        .slice(0, RESCORE)
        .map(([, j]) => j)
      return row.map((_, j) => (top.includes(j) ? 1e6 + (asymmetric[i]?.[j] ?? 0) : 0))
    })
    return { plain, rescored: rankingScores(rescored).recall1 }
  })
  progress(1)
  return {
    ordinary: floatCurve(a),
    matryoshka: floatCurve(b),
    int8: { dims: KEPT, bytes: KEPT, recall1: int8 },
    binary: { dims: KEPT, bytes: KEPT.map((m) => m / 8), recall1: binary.map((x) => x.plain) },
    binaryRescored: { dims: KEPT, bytes: KEPT.map((m) => m / 8), recall1: binary.map((x) => x.rescored) },
  }
}
