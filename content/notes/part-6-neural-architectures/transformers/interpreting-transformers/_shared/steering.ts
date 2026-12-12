/**
 * Activation steering of the planted induction model (`circuits.ts`), for the figure of activation-steering: a
 * steering vector read from the model's own activations as a difference of means, added with a scale to the residual
 * stream through a hook, and the effect on the next-token distribution swept over the scale.
 */
import { keyFromPath, normal } from 'omai-engine/random'
import { add, mul, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { DIM, nextTokenProbabilities, plantedInduction, repeatedSequence } from './circuits'

/** Where the vector is added: the stream after block 0 (before the induction head) or after block 1. */
export type SteeringSite = 'layer0.out' | 'layer1.out'

/** The input of {@link steeringStudy}. */
export interface SteeringInput {
  readonly site: SteeringSite
  /** The token to steer towards. */
  readonly target: number
  readonly direction: 'mean-difference' | 'random'
  /** Add at the last position only, or at every position. */
  readonly where: 'last' | 'all'
  readonly promptSeed: number
  /** The sweep runs from 0 to this scale. */
  readonly maxScale: number
}

/** The sweep over the steering scale. */
export interface SteeringResult {
  readonly input: SteeringInput
  readonly prompt: number[]
  /** The token the unsteered model predicts at the last position. */
  readonly answer: number
  /** Length of the steering vector, and the typical length of the stream at that site, for scale. */
  readonly norm: number
  readonly streamNorm: number
  /** Prompts with the target as their answer, and the others, that the mean difference was read from. */
  readonly positives: number
  readonly negatives: number
  readonly scales: number[]
  /** At each scale: probability of the target and of the original answer at the last position. */
  readonly targetProbability: number[]
  readonly answerProbability: number[]
  /** At each scale: share of the earlier repeated positions where the top prediction is still the right next token. */
  readonly copying: number[]
  /** At each scale: the next-token distribution at the last position. */
  readonly distributions: number[][]
}

const PROMPTS = 120
const GRID = 41

/** Read the steering vector and sweep its scale (about 0.4 s). */
export function steeringStudy(input: SteeringInput, progress: (fraction: number) => void = () => {}): SteeringResult {
  const { model } = plantedInduction()
  const depth = input.site === 'layer0.out' ? 1 : 2
  // Prompts: the beginning token, six distinct tokens, then the first five again; the answer at the end is token 6.
  const rows = Array.from({ length: PROMPTS }, (_, s) => repeatedSequence(1000 + s, 6, 5))
  const lastOf = (tokens: number[]): number[] => {
    const stream = toArray(model.run([tokens]).residual[depth] as Value) as number[][][]
    return stream[0]?.at(-1) ?? []
  }
  const pos: number[][] = []
  const neg: number[][] = []
  rows.forEach((r) => (r[6] === input.target ? pos : neg).push(lastOf(r)))
  const mean = (a: number[][]) =>
    Array.from({ length: DIM }, (_, j) => a.reduce((s, r) => s + (r[j] ?? 0), 0) / Math.max(1, a.length))
  const meanPos = mean(pos)
  const meanNeg = mean(neg)
  const difference = meanPos.map((v, j) => v - (meanNeg[j] ?? 0))
  const norm = Math.hypot(...difference)
  const streamNorm = Math.hypot(...mean(rows.map(lastOf)))
  let vector = difference
  if (input.direction === 'random') {
    const r = Array.from(toFlat(normal(keyFromPath(input.promptSeed, 31), [DIM])))
    const rn = Math.hypot(...r) || 1
    vector = r.map((v) => (v * norm) / rn)
  }
  progress(0.4)
  const prompt = repeatedSequence(input.promptSeed, 6, 5)
  const length = prompt.length
  const mask = Array.from({ length }, (_, p) => (input.where === 'all' || p === length - 1 ? 1 : 0))
  const pattern = tensor(mask.map((m) => vector.map((v) => m * v)))
  const scales = Array.from({ length: GRID }, (_, i) => (input.maxScale * i) / (GRID - 1))
  const distributions: number[][] = []
  const targetProbability: number[] = []
  const answerProbability: number[] = []
  const copying: number[] = []
  let answer = -1
  scales.forEach((alpha, i) => {
    const shift = mul(pattern, alpha) as Value
    const hook = (name: string, v: Value): Value | undefined => (name === input.site ? add(v, shift) : undefined)
    const probs = nextTokenProbabilities(model, prompt, hook)
    const last = probs[length - 1] ?? []
    if (i === 0) answer = last.indexOf(Math.max(...last))
    distributions.push(last)
    targetProbability.push(last[input.target] ?? 0)
    answerProbability.push(last[answer] ?? 0)
    // Repeated positions before the last: 7 .. length - 2 predict tokens 8 .. length - 1.
    let right = 0
    let total = 0
    for (let p = 7; p < length - 1; p++) {
      const row = probs[p] ?? []
      if (row.indexOf(Math.max(...row)) === prompt[p + 1]) right++
      total++
    }
    copying.push(total === 0 ? 1 : right / total)
    if (i % 10 === 0) progress(0.4 + (0.6 * i) / GRID)
  })
  return {
    input,
    prompt,
    answer,
    norm,
    streamNorm,
    positives: pos.length,
    negatives: neg.length,
    scales,
    targetProbability,
    answerProbability,
    copying,
    distributions,
  }
}
