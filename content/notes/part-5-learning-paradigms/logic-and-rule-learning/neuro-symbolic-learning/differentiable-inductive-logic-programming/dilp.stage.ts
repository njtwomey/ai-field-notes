/**
 * Differentiable ILP on the family database, in the stage worker: omai-engine's `diffIlp` problem for the grandparent
 * or the ancestor task, its cross-entropy minimised by Adam through the engine's solver slot, recorded step by step.
 * Returns about 60 frames of the clause probabilities of each template and of the target relation's valuation over all
 * 49 pairs, with the program extracted at the end.
 */
import { dilpClauseText, diffIlp, diffIlpAlgorithm } from 'omai-engine/logic'
import { smoothSolverConfig } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { sliceAxis, softmax, tensor, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { type FamilyTask, familyTask, PEOPLE } from '../_shared/family'

export interface DilpInput {
  readonly task: FamilyTask
  readonly steps: number
  readonly rate: number
  readonly noise: number
  readonly seed: number
}

/** One template's most probable candidates at the end, tracked over the run. */
export interface DilpSlot {
  readonly candidates: number
  /** Clause texts of the tracked candidates, most probable last first. */
  readonly clauses: string[]
  /** `[clause][frame]` probabilities. */
  readonly probability: number[][]
}

export interface DilpResult {
  readonly input: DilpInput
  /** The optimiser step at each frame. */
  readonly frames: number[]
  readonly loss: number[]
  readonly slots: DilpSlot[]
  /** `[frame][x][y]` valuation of target(x, y), x and y indexing PEOPLE. */
  readonly valuation: number[][][]
  /** Clean labels `[x][y]` and the flipped examples as [x, y] index pairs. */
  readonly clean: number[][]
  readonly flipped: [number, number][]
  /** The extracted program and the fraction of clean labels it reproduces. */
  readonly program: { text: string; probability: number }[]
  readonly accuracy: number
}

const TRACKED = 4

/** Train and record. */
export function trainDilp(input: DilpInput, progress: (fraction: number) => void): DilpResult {
  const n = PEOPLE.length
  const { task, clean, flipped } = familyTask(input.task, input.noise, input.seed)
  const ilp = diffIlp(task, keyFromPath(input.seed, 2))
  const sizes = ilp.candidates.map((c) => c.clauses.length)
  const offsets = sizes.map((_, i) => sizes.slice(0, i).reduce((s, v) => s + v, 0))
  // The target is the last predicate declared, so its block is the end of the valuation.
  const algorithm = diffIlpAlgorithm(ilp, {
    solver: smoothSolverConfig({ kind: 'gradient', optimiser: { kind: 'adam' }, learningRate: input.rate }),
    key: keyFromPath(input.seed, 3),
    start: ilp.init(keyFromPath(input.seed, 4)),
  })
  const stride = Math.max(1, Math.ceil(input.steps / 60))
  const frames: number[] = []
  const loss: number[] = []
  const weights: number[][] = []
  const valuation: number[][][] = []
  for (const step of iterate(algorithm, { key: keyFromPath(input.seed, 5), maxSteps: input.steps })) {
    if (step.t % stride !== 0 && step.t !== input.steps) continue
    const state = step.state as { x: ArrayLike<number>; value: number }
    const x = Array.from(state.x)
    const v = Array.from(toFlat(ilp.valuation(x)))
    const block = v.slice(v.length - n * n)
    frames.push(step.t)
    loss.push(Number(state.value))
    weights.push(x)
    valuation.push(PEOPLE.map((_, i) => block.slice(i * n, (i + 1) * n)))
    progress(step.t / Math.max(1, input.steps))
  }
  const last = weights[weights.length - 1] ?? ilp.x0.slice()
  const slots: DilpSlot[] = ilp.candidates.map((c, s) => {
    const probs = weights.map((w) =>
      Array.from(toFlat(softmax(sliceAxis(tensor(w), 0, offsets[s], offsets[s] + sizes[s]), 0))),
    )
    const final = probs[probs.length - 1] ?? []
    const top = final
      .map((p, i) => [p, i] as const)
      .sort((a, b) => b[0] - a[0])
      .slice(0, TRACKED)
      .map(([, i]) => i)
    return {
      candidates: sizes[s],
      clauses: top.map((i) => dilpClauseText(c.clauses[i])),
      probability: top.map((i) => probs.map((p) => p[i] ?? 0)),
    }
  })
  const extracted = ilp.extract(last)
  const program = extracted.clauses.map((c) => ({ text: dilpClauseText(c), probability: c.probability }))
  const derived = ilp.derive(extracted.clauses)
  const target = input.task
  let agree = 0
  PEOPLE.forEach((a, i) =>
    PEOPLE.forEach((b, j) => {
      if ((derived.has(`${target}(${a},${b})`) ? 1 : 0) === clean[i * n + j]) agree++
    }),
  )
  return {
    input,
    frames,
    loss,
    slots,
    valuation,
    clean: PEOPLE.map((_, i) => clean.slice(i * n, (i + 1) * n)),
    flipped: flipped.map((k) => [Math.floor(k / n), k % n] as [number, number]),
    program,
    accuracy: agree / (n * n),
  }
}
