/**
 * Figure-specific computations for the sequence-to-sequence learning notes, composed from omai-engine calls:
 *
 * - an exposure-bias simulator (a two-state Markov model of generation, with its exact expected error counts and
 *   seeded sample paths) for teacher forcing and exposure bias;
 * - frame-level class probabilities for a toy CTC network and the lattice quantities read off the engine's
 *   `ctcTrellis`, `ctcForcedAlignment` and `ctcGreedyDecode`;
 * - Luong's dot, general and concat attention scores and the local-p window (stand-ins for a missing engine
 *   `attentionScore`, see OMAI_ENGINE_GAPS.md);
 * - the pointer-generator mixture of a vocabulary distribution and a copy distribution (a stand-in for a missing engine
 *   `pointerGeneratorMixture`).
 */

import { ctcForcedAlignment, ctcGreedyDecode, ctcTrellis } from 'omai-engine/losses'
import { Generator, keyFromPath } from 'omai-engine/random'
import { logSoftmax, softmax, toFlat } from 'omai-engine/tensor'

// ---------------------------------------------------------------------------------------------- exposure bias

/** The Markov error model of free-running generation. */
export interface ExposureModel {
  /** Probability of a wrong token when the prefix so far is correct (the teacher-forced error rate), in [0, 1]. */
  readonly stepError: number
  /** Probability of a wrong token once the prefix holds an error, for a model trained by teacher forcing. */
  readonly offTrackError: number
  /** Share of training inputs drawn from the model itself (scheduled sampling), in [0, 1]; 0 is teacher forcing. */
  readonly samplingShare: number
  /** Number of generated tokens. */
  readonly length: number
}

/**
 * The error rate after a first mistake for a model that saw a share `samplingShare` of its own tokens in training: the
 * model's assumption is that this rate falls linearly from `offTrackError` (pure teacher forcing) to `stepError`
 * (a model that handles a wrong prefix as well as a clean one).
 */
export function trainedOffTrackError(m: ExposureModel): number {
  return m.stepError + (m.offTrackError - m.stepError) * (1 - m.samplingShare)
}

/**
 * Expected cumulative number of wrong tokens after each step, `[0, e_1, e_1 + e_2, ...]`, when the prefix is clean
 * with probability `(1 - stepError)^(t-1)` at step t and a clean prefix errs with `stepError`, a dirty one with
 * `offError`.
 */
export function expectedErrors(stepError: number, offError: number, length: number): number[] {
  const out = [0]
  let clean = 1
  let total = 0
  for (let t = 1; t <= length; t++) {
    total += clean * stepError + (1 - clean) * offError
    out.push(total)
    clean *= 1 - stepError
  }
  return out
}

/** The three curves the figure draws: teacher-forced evaluation, and free running with and without scheduled sampling. */
export function exposureCurves(m: ExposureModel): {
  readonly steps: number[]
  readonly teacherForced: number[]
  readonly freeRunning: number[]
  readonly scheduled: number[]
} {
  const steps = Array.from({ length: m.length + 1 }, (_, t) => t)
  return {
    steps,
    teacherForced: steps.map((t) => t * m.stepError),
    freeRunning: expectedErrors(m.stepError, m.offTrackError, m.length),
    scheduled: expectedErrors(m.stepError, trainedOffTrackError(m), m.length),
  }
}

/**
 * Sample paths of the cumulative error count under the Markov model, one per draw, each from its own key
 * `keyFromPath(seed, draw)`; the same uniforms drive both models, so the two paths of a draw share their first error.
 */
export function exposureRollouts(
  m: ExposureModel,
  seed: number,
  draws: number,
): { readonly freeRunning: number[][]; readonly scheduled: number[][] } {
  const off = [m.offTrackError, trainedOffTrackError(m)]
  const paths: number[][][] = [[], []]
  for (let d = 0; d < draws; d++) {
    const u = toFlat(new Generator(keyFromPath(seed, d)).uniform([m.length]))
    off.forEach((rate, k) => {
      let dirty = false
      let total = 0
      const path = [0]
      for (let t = 0; t < m.length; t++) {
        const wrong = (u[t] ?? 1) < (dirty ? rate : m.stepError)
        if (wrong) {
          total += 1
          dirty = true
        }
        path.push(total)
      }
      paths[k]?.push(path)
    })
  }
  return { freeRunning: paths[0] ?? [], scheduled: paths[1] ?? [] }
}

// ---------------------------------------------------------------------------------------------- CTC

/**
 * Frame log-probabilities of a toy CTC network, `[T][C]` with class 0 the blank: label k of the target has a bump of
 * logit centred on frame `centres[k]` (frames are numbered 1 to T), the blank has logit 0, and every class far from its
 * bumps has logit `-sharpness`. A class that occurs twice in the target takes the larger of its bumps.
 */
export function ctcFrameLogProbs(
  target: readonly number[],
  centres: readonly number[],
  options: { readonly classes: number; readonly frames: number; readonly sharpness: number; readonly width: number },
): number[][] {
  const { classes, frames, sharpness, width } = options
  return Array.from({ length: frames }, (_, i) => {
    const t = i + 1
    const logits = Array.from({ length: classes }, (_, c) => {
      if (c === 0) return 0
      let bump = 0
      target.forEach((label, k) => {
        if (label === c) bump = Math.max(bump, Math.exp(-((t - (centres[k] ?? 0)) ** 2) / (2 * width * width)))
      })
      return sharpness * (2 * bump - 1)
    })
    return toFlat(logSoftmax(logits))
  })
}

/** Everything the CTC figure reads off one set of frame log-probabilities. */
export interface CtcView {
  /** The blank-extended target (blank, l1, blank, ..., blank). */
  readonly extended: readonly number[]
  /** Forward probabilities normalised over states at each frame, `[T][2S + 1]`. */
  readonly forward: number[][]
  /** Posterior probability of each extended state at each frame, `[T][2S + 1]`. */
  readonly posterior: number[][]
  /** p(target | input). */
  readonly likelihood: number
  /** Number of frame-level paths that collapse to the target. */
  readonly alignments: number
  /** The state index at each frame on the most probable path (forced alignment). */
  readonly bestStates: number[]
  /** The class at each frame on that path. */
  readonly bestPath: number[]
  /** The greedy (best-path) decoding of the frames, without blanks. */
  readonly greedy: number[]
}

/** Recover the extended-state index at each frame from a class path that is known to be a valid alignment. */
function statesOfPath(path: readonly number[], extended: readonly number[]): number[] {
  const out: number[] = []
  let s = path[0] === extended[0] ? 0 : 1
  path.forEach((c, t) => {
    if (t > 0 && c !== extended[s]) s = c === extended[s + 1] ? s + 1 : s + 2
    out.push(s)
  })
  return out
}

/** The CTC lattice of a target under frame log-probabilities `[T][C]`, from the engine's forward-backward. */
export function ctcView(logProbs: readonly (readonly number[])[], target: readonly number[]): CtcView {
  const trellis = ctcTrellis(logProbs as number[][], target)
  const forward = trellis.alpha.map((row) => {
    const top = Math.max(...row)
    if (!Number.isFinite(top)) return row.map(() => 0)
    return toFlat(softmax(row.map((v) => (Number.isFinite(v) ? v : -1e30))))
  })
  const counting = ctcTrellis(
    logProbs.map((row) => row.map(() => 0)),
    target,
  )
  const feasible = Number.isFinite(trellis.logLikelihood)
  const best = feasible ? ctcForcedAlignment(logProbs as number[][], target).path : []
  return {
    extended: trellis.extended,
    forward,
    posterior: trellis.statePosterior.map((row) => [...row]),
    likelihood: Math.exp(trellis.logLikelihood),
    alignments: Math.round(Math.exp(counting.logLikelihood)),
    bestStates: statesOfPath(best, trellis.extended),
    bestPath: best,
    greedy: ctcGreedyDecode(logProbs as number[][]),
  }
}

// ---------------------------------------------------------------------------------------------- Luong attention

/** Luong's three content-based score functions. */
export type ScoreKind = 'dot' | 'general' | 'concat'

/** Weights of the concat score `v^T tanh(Wq q + Wk k)` for 2-vectors: `Wq` and `Wk` are `[K][2]`, `v` is `[K]`. */
export interface ConcatWeights {
  readonly wq: number[][]
  readonly wk: number[][]
  readonly v: number[]
}

/** A concat layer of `hidden` tanh units with standard normal weights times `scale`, drawn from `keyFromPath(seed, 1)`. */
export function concatWeights(seed: number, hidden: number, scale: number): ConcatWeights {
  const z = toFlat(new Generator(keyFromPath(seed, 1)).normal([hidden * 5])).map((v) => v * scale)
  return {
    wq: Array.from({ length: hidden }, (_, j) => [z[5 * j] ?? 0, z[5 * j + 1] ?? 0]),
    wk: Array.from({ length: hidden }, (_, j) => [z[5 * j + 2] ?? 0, z[5 * j + 3] ?? 0]),
    v: Array.from({ length: hidden }, (_, j) => z[5 * j + 4] ?? 0),
  }
}

/** The 2 x 2 matrix of a rotation by `angle` radians times `scale`. */
export function scaledRotation(angle: number, scale: number): number[][] {
  return [
    [scale * Math.cos(angle), -scale * Math.sin(angle)],
    [scale * Math.sin(angle), scale * Math.cos(angle)],
  ]
}

/** `W^T q`: the direction the general score projects keys onto. */
export function effectiveQuery(w: readonly (readonly number[])[], q: readonly number[]): [number, number] {
  return [
    (w[0]?.[0] ?? 0) * (q[0] ?? 0) + (w[1]?.[0] ?? 0) * (q[1] ?? 0),
    (w[0]?.[1] ?? 0) * (q[0] ?? 0) + (w[1]?.[1] ?? 0) * (q[1] ?? 0),
  ]
}

/** One score of a decoder state `q` against an encoder state `k` (both 2-vectors). */
export function score(
  kind: ScoreKind,
  q: readonly number[],
  k: readonly number[],
  w: readonly (readonly number[])[],
  concat: ConcatWeights,
): number {
  const [q0 = 0, q1 = 0] = q
  const [k0 = 0, k1 = 0] = k
  if (kind === 'dot') return q0 * k0 + q1 * k1
  if (kind === 'general') {
    const [a, b] = effectiveQuery(w, q)
    return a * k0 + b * k1
  }
  return concat.v.reduce((sum, vj, j) => {
    const [a = 0, b = 0] = concat.wq[j] ?? []
    const [c = 0, d = 0] = concat.wk[j] ?? []
    return sum + vj * Math.tanh(a * q0 + b * q1 + c * k0 + d * k1)
  }, 0)
}

/**
 * Attention weights over source positions 1..S from scores: the softmax over all positions (global), or Luong's
 * local-p weights, the softmax over the window [p - D, p + D] times exp(-(s - p)^2 / (2 sigma^2)) with sigma = D / 2,
 * zero outside the window (they then sum to less than one, as in the paper).
 */
export function attentionWeights(
  scores: readonly number[],
  local?: { readonly centre: number; readonly halfWidth: number },
): number[] {
  if (local === undefined) return toFlat(softmax([...scores]))
  const { centre, halfWidth } = local
  const inside = scores.map((_, i) => Math.abs(i + 1 - centre) <= halfWidth)
  if (!inside.some(Boolean)) return scores.map(() => 0)
  const p = toFlat(softmax(scores.filter((_, i) => inside[i])))
  const sigma = halfWidth / 2
  let j = 0
  return scores.map((_, i) => {
    if (!inside[i]) return 0
    const a = p[j++] ?? 0
    return a * Math.exp(-((i + 1 - centre) ** 2) / (2 * sigma * sigma))
  })
}

// ---------------------------------------------------------------------------------------------- pointer-generator

/**
 * The pointer-generator output distribution over an extended vocabulary (See et al., 2017):
 * `P(w) = pGen * Pvocab(w) + (1 - pGen) * sum of the attention on source positions holding w`. `vocab` lists the
 * fixed vocabulary in the order of `pVocab`; `source` the source tokens in the order of `attention`. Source tokens
 * outside the vocabulary are appended to it.
 */
export function pointerGenerator(
  vocab: readonly string[],
  pVocab: readonly number[],
  source: readonly string[],
  attention: readonly number[],
  pGen: number,
): { readonly words: string[]; readonly generate: number[]; readonly copy: number[] } {
  const words = [...vocab, ...source.filter((w, i) => !vocab.includes(w) && source.indexOf(w) === i)]
  const generate = words.map((_, i) => (i < vocab.length ? pGen * (pVocab[i] ?? 0) : 0))
  const copy = words.map((w) =>
    source.reduce((sum, s, i) => (s === w ? sum + (1 - pGen) * (attention[i] ?? 0) : sum), 0),
  )
  return { words, generate, copy }
}
