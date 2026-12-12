/**
 * Neural Turing machine addressing for the memory-network figure, composed from omai-engine tensor operations. The
 * four stages (content weighting by cosine similarity and a softmax with key strength β, interpolation with the previous
 * weighting, a circular shift by convolution, sharpening by a power γ) and the erase-and-add write stand in for a missing
 * engine `ntmAddressing`; the cosine similarity is the engine's `cosineSimilarity`. `copyTaskTrace` drives them with a hand-set controller on the copy task.
 */
import { cosineSimilarity } from 'omai-engine/distances'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, matmul, mul, pow, roll, softmax, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'

/** Cosine similarity of the key with each memory row (engine `cosineSimilarity`: scale-free, an all-zero row scores 0). */
export function cosineSimilarities(memory: readonly (readonly number[])[], key: readonly number[]): number[] {
  return toFlat(cosineSimilarity.compute(tensor(memory.map((row) => [...row])), tensor([[...key]]), {}))
}

/** Content weighting: softmax over slots of β times the cosine similarity between the key and each memory row. */
export function contentWeights(memory: readonly (readonly number[])[], key: readonly number[], beta: number): number[] {
  return toFlat(softmax(mul(beta, tensor(cosineSimilarities(memory, key)))))
}

/** Interpolation w = g w_content + (1 − g) w_previous. */
export function interpolate(content: readonly number[], previous: readonly number[], g: number): number[] {
  return toFlat(add(mul(g, tensor([...content])), mul(1 - g, tensor([...previous]))))
}

/** Circular shift by convolution: w̃_i = Σ_j w_j s(i − j), with `kernel` mapping a shift (an integer) to its weight. */
export function shift(w: readonly number[], kernel: ReadonlyMap<number, number>): number[] {
  let out: Value = mul(0, tensor([...w]))
  for (const [by, weight] of kernel) out = add(out, mul(weight, roll(tensor([...w]), by)))
  return toFlat(out)
}

/** Sharpening w_i^γ / Σ_j w_j^γ. */
export function sharpen(w: readonly number[], gamma: number): number[] {
  const p = pow(tensor(w.map((v) => Math.max(v, 0))), gamma)
  return toFlat(mul(p, 1 / (toFlat(sum(p))[0] ?? 1)))
}

/** The read vector Σ_i w_i M_i. */
export function read(memory: readonly (readonly number[])[], w: readonly number[]): number[] {
  return toFlat(matmul(tensor([[...w]]), tensor(memory.map((row) => [...row]))))
}

/** Erase then add: M_i ← M_i ⊙ (1 − w_i e) + w_i a. */
export function write(
  memory: readonly (readonly number[])[],
  w: readonly number[],
  erase: readonly number[],
  addVector: readonly number[],
): number[][] {
  const m = tensor(memory.map((row) => [...row]))
  const wCol = tensor(w.map((v) => [v]))
  const kept = mul(m, sub(1, matmul(wCol, tensor([[...erase]]))))
  const out = add(kept, matmul(wCol, tensor([[...addVector]])))
  const flat = toFlat(out)
  const width = erase.length
  return memory.map((_, i) => flat.slice(i * width, (i + 1) * width))
}

/** Settings of the copy-task walk-through. */
export interface CopySettings {
  /** Number of vectors to copy. */
  readonly length: number
  readonly slots: number
  readonly width: number
  /** Weight the shift kernel puts on each neighbour of the intended shift (0 is an exact shift). */
  readonly blur: number
  /** Sharpening exponent γ ≥ 1. */
  readonly gamma: number
  /** Key strength β of the content lookup that starts the read phase. */
  readonly beta: number
  readonly seed: number
}

/** One step of the walk-through (step 0 is the empty memory before the first write). */
export interface CopyStep {
  readonly phase: 'start' | 'write' | 'read'
  /** The head's weighting over slots at this step (zeros at step 0). */
  readonly weights: number[]
  /** The memory after this step, [slots][width]. */
  readonly memory: number[][]
  /** The read vector (read steps only). */
  readonly readVector?: number[]
  /** The vector the read step should reproduce, or the vector written. */
  readonly target?: number[]
}

/** The copy task's random binary inputs: `length` vectors of `width` bits, none all zero. */
export function copyInputs(length: number, width: number, seed: number): number[][] {
  const r = new Generator(keyFromPath(seed, length, width))
  const bits = toFlat(r.uniform([length, width]))
  return Array.from({ length }, (_, t) => {
    const row: number[] = Array.from({ length: width }, (_, j) => ((bits[t * width + j] ?? 0) < 0.5 ? 1 : 0))
    if (!row.includes(1)) row[t % width] = 1
    return row
  })
}

/**
 * The copy task run by a hand-set controller through NTM addressing. Write phase: the write head starts on slot 0
 * and moves one slot per step by location addressing (shift +1, blurred and then sharpened) and writes each input with a full erase. Read
 * phase: the first read finds the first input by content (key = that input, strength β); later reads shift +1 from the
 * previous read weighting. A trained controller emits these head parameters itself; here they are fixed.
 */
export function copyTaskTrace(settings: CopySettings): { inputs: number[][]; steps: CopyStep[] } {
  const { length, slots, width, blur, gamma, beta, seed } = settings
  const inputs = copyInputs(length, width, seed)
  const kernel = new Map<number, number>([
    [0, blur],
    [1, 1 - 2 * blur],
    [2, blur],
  ])
  let memory = Array.from({ length: slots }, () => new Array<number>(width).fill(0))
  const steps: CopyStep[] = [{ phase: 'start', weights: new Array<number>(slots).fill(0), memory }]
  // The write head starts on slot 0 and shifts by one slot before every later write.
  let w: number[] = Array.from({ length: slots }, (_, i) => (i === 0 ? 1 : 0))
  const ones = new Array<number>(width).fill(1)
  for (const [t, x] of inputs.entries()) {
    if (t > 0) w = sharpen(shift(w, kernel), gamma)
    memory = write(memory, w, ones, x)
    steps.push({ phase: 'write', weights: w, memory, target: x })
  }
  let r: number[] = []
  inputs.forEach((x, t) => {
    if (t === 0) r = sharpen(interpolate(contentWeights(memory, x, beta), r.length ? r : w, 1), gamma)
    else r = sharpen(shift(r, kernel), gamma)
    steps.push({ phase: 'read', weights: r, memory, readVector: read(memory, r), target: x })
  })
  return { inputs, steps }
}
