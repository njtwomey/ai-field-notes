/**
 * Neural-guided enumerative program search over a small list DSL, after DeepCoder (Balog et al., 2017): a network reads
 * input-output examples and predicts which functions the program uses, and enumeration checks programs in order of the
 * predicted probability of their function set instead of by size.
 *
 * The DSL is a straight-line pipeline of one to three functions from integer lists to integer lists (sorting,
 * reversing, five maps, four filters and a running sum), a twelve-function cut of DeepCoder's language. A program is a
 * list of function indices applied left to right.
 *
 * Stands in for neural-guided program enumeration, which omai-engine does not have (see the
 * "neuro-symbolic-learning-2" section of OMAI_ENGINE_GAPS.md): the enumerator and the ranking by attribute
 * probabilities are written here; the attribute predictor is an omai-engine `mlp` trained by `fit` on
 * `binaryCrossEntropyWithLogits`, scored with `rocAucScore`, with every draw from keyed `Generator`s.
 */
import { xy } from 'omai-engine/data'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { rocAucScore } from 'omai-engine/metrics'
import { fit, mlp, Tanh } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, mean, reshape, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** A function of the DSL: a name for display and its meaning on a list. */
export interface ListFunction {
  readonly name: string
  readonly apply: (xs: readonly number[]) => number[]
}

const mod2 = (x: number) => ((x % 2) + 2) % 2

/** The twelve functions, in the fixed order that enumeration by size uses to break ties. */
export const FUNCTIONS: readonly ListFunction[] = [
  { name: 'sort', apply: (xs) => [...xs].sort((a, b) => a - b) },
  { name: 'reverse', apply: (xs) => [...xs].reverse() },
  { name: 'map (+1)', apply: (xs) => xs.map((x) => x + 1) },
  { name: 'map (−1)', apply: (xs) => xs.map((x) => x - 1) },
  { name: 'map (×2)', apply: (xs) => xs.map((x) => 2 * x) },
  { name: 'map (×−1)', apply: (xs) => xs.map((x) => -x) },
  { name: 'map (²)', apply: (xs) => xs.map((x) => x * x) },
  { name: 'filter (>0)', apply: (xs) => xs.filter((x) => x > 0) },
  { name: 'filter (<0)', apply: (xs) => xs.filter((x) => x < 0) },
  { name: 'filter (even)', apply: (xs) => xs.filter((x) => mod2(x) === 0) },
  { name: 'filter (odd)', apply: (xs) => xs.filter((x) => mod2(x) === 1) },
  { name: 'scan (+)', apply: (xs) => xs.map((_, i) => xs.slice(0, i + 1).reduce((s, v) => s + v, 0)) },
]

/** One input-output example. */
export interface ListExample {
  readonly input: number[]
  readonly output: number[]
}

/** The longest list (inputs are 3 to 6 long and no function lengthens a list). */
export const MAX_LENGTH = 6
/** The longest program. */
export const MAX_PROGRAM = 3
/** Features of one example: values and presence flags of the padded input and output. */
export const EXAMPLE_FEATURES = 4 * MAX_LENGTH

/** A program run on a list. */
export function runProgram(program: readonly number[], input: readonly number[], fns = FUNCTIONS): number[] {
  let xs = [...input]
  for (const f of program) xs = (fns[f] as ListFunction).apply(xs)
  return xs
}

/** A program as text, such as `filter (>0) → map (+1)`. */
export function programText(program: readonly number[], fns = FUNCTIONS): string {
  return program.map((f) => fns[f]?.name ?? '?').join(' → ')
}

const sameList = (a: readonly number[], b: readonly number[]) => a.length === b.length && a.every((v, i) => v === b[i])

/** Whether a program maps every example input to its output. */
export function consistent(program: readonly number[], examples: readonly ListExample[], fns = FUNCTIONS): boolean {
  return examples.every((e) => sameList(runProgram(program, e.input, fns), e.output))
}

/** Every program of one to `maxLength` functions, by length and then lexicographically in function order. */
export function programsBySize(functions: number, maxLength: number): number[][] {
  const out: number[][] = []
  let level: number[][] = [[]]
  for (let t = 1; t <= maxLength; t++) {
    level = level.flatMap((p) => Array.from({ length: functions }, (_, f) => [...p, f]))
    out.push(...level)
  }
  return out
}

/**
 * The programs in order of the probability of their attributes, the set of functions they use, under independent
 * predicted probabilities `q`: the log probability of a set $S$ is $\sum_{f \in S} \operatorname{logit} q_f$ plus a
 * constant, so programs are sorted by that sum, high first, and ties (the same set) by length and then by size order.
 *
 * @param programs Programs in size order (from `programsBySize`).
 * @param q The predicted probability that each function appears.
 * @returns Indices into `programs`, in search order.
 */
export function orderByAttributes(programs: readonly (readonly number[])[], q: readonly number[]): number[] {
  const logit = q.map((p) => {
    const c = Math.min(Math.max(p, 1e-6), 1 - 1e-6)
    return Math.log(c / (1 - c))
  })
  const score = programs.map((p) => [...new Set(p)].reduce((s, f) => s + (logit[f] ?? 0), 0))
  return programs
    .map((_, i) => i)
    .sort(
      (a, b) => (score[b] ?? 0) - (score[a] ?? 0) || (programs[a]?.length ?? 0) - (programs[b]?.length ?? 0) || a - b,
    )
}

/**
 * How many programs a search checks, in the given order, until one is consistent with the examples (counting that
 * one), and which program it is; `checked` is the number of programs plus one when none is.
 */
export function firstConsistent(
  programs: readonly (readonly number[])[],
  order: readonly number[],
  examples: readonly ListExample[],
  fns = FUNCTIONS,
): { checked: number; program: number[] | null } {
  for (let k = 0; k < order.length; k++) {
    const p = programs[order[k] as number] as number[]
    if (consistent(p, examples, fns)) return { checked: k + 1, program: p }
  }
  return { checked: order.length + 1, program: null }
}

/** A task: the program that made it and its examples. */
export interface ListTask {
  readonly program: number[]
  readonly examples: ListExample[]
}

/**
 * A random task: a program of the given length (functions drawn uniformly) and `m` random inputs, 3 to 6 integers in
 * $[-5, 5]$, with their outputs. With `minimal`, a task that a shorter program also solves is redrawn, as is a task
 * whose outputs are all empty.
 */
export function sampleTask(gen: Generator, length: number, m: number, minimal: boolean, shorter: number[][]): ListTask {
  for (let attempt = 0; attempt < 1000; attempt++) {
    const program = Array.from(toFlat(gen.integers(0, FUNCTIONS.length, [length])))
    const examples = Array.from({ length: m }, () => {
      const n = 3 + (toFlat(gen.integers(0, MAX_LENGTH - 2, [1]))[0] ?? 0)
      const input = Array.from(toFlat(gen.integers(-5, 6, [n])))
      return { input, output: runProgram(program, input) }
    })
    if (examples.every((e) => e.output.length === 0)) continue
    if (minimal && shorter.some((p) => consistent(p, examples))) continue
    return { program, examples }
  }
  throw new Error('sampleTask: no task found in 1000 draws')
}

const symlog = (v: number) => (Math.sign(v) * Math.log1p(Math.abs(v))) / 4

/** The features of a task's examples, `EXAMPLE_FEATURES` per example, written into `out` at `offset`. */
export function encodeExamples(examples: readonly ListExample[], out: Float64Array, offset: number) {
  examples.forEach((e, k) => {
    const base = offset + k * EXAMPLE_FEATURES
    for (let i = 0; i < MAX_LENGTH; i++) {
      const a = e.input[i]
      const b = e.output[i]
      out[base + i] = a === undefined ? 0 : symlog(a)
      out[base + MAX_LENGTH + i] = a === undefined ? 0 : 1
      out[base + 2 * MAX_LENGTH + i] = b === undefined ? 0 : symlog(b)
      out[base + 3 * MAX_LENGTH + i] = b === undefined ? 0 : 1
    }
  })
}

/** Which functions a program uses, as 0/1 per function. */
export function attributes(program: readonly number[]): number[] {
  return FUNCTIONS.map((_, f) => (program.includes(f) ? 1 : 0))
}

export interface GuidedSearchInput {
  /** Training tasks (programs of one to three functions). */
  readonly tasks: number
  /** Examples per task, training and test. */
  readonly examples: number
  readonly epochs: number
  readonly rate: number
  readonly seed: number
}

export interface GuidedSearchResult {
  readonly input: GuidedSearchInput
  /** Size of the search space (programs of one to three functions). */
  readonly space: number
  /** Training loss per epoch. */
  readonly losses: number[]
  /** Mean area under the ROC curve of the attribute predictions on the test tasks, over functions. */
  readonly auc: number
  /** Per test task: programs checked by size order, by the learnt prior and by the true attributes. */
  readonly bySize: number[]
  readonly byPrior: number[]
  readonly byOracle: number[]
  /** Per test task: the predicted probability of each function. */
  readonly q: number[][]
  /** Per test task: the program that generated it and the programs each order finds first. */
  readonly truth: number[][]
  readonly foundBySize: (number[] | null)[]
  readonly foundByPrior: (number[] | null)[]
  readonly tasks: ListExample[][]
}

/** Test tasks, all of three functions with no shorter consistent program. */
export const TEST_TASKS = 100
const HIDDEN = 64
const BATCH = 32
const SEED = 7301

/**
 * The study of the figure: train the attribute predictor on random tasks, then search for the program of each test
 * task in three orders (by size, by the learnt prior, by the true attributes) and count the programs checked.
 */
export function guidedSearch(
  input: GuidedSearchInput,
  progress: (fraction: number) => void = () => {},
): GuidedSearchResult {
  const { tasks, examples: m, epochs, rate, seed } = input
  const programs = programsBySize(FUNCTIONS.length, MAX_PROGRAM)
  const shorter = programs.filter((p) => p.length < MAX_PROGRAM)

  // Training data: programs of one to three functions, their examples encoded and their attributes.
  const trainGen = new Generator(keyFromPath(seed, SEED, 1))
  const width = m * EXAMPLE_FEATURES
  const x = new Float64Array(tasks * width)
  const y = new Float64Array(tasks * FUNCTIONS.length)
  for (let n = 0; n < tasks; n++) {
    const length = 1 + (toFlat(trainGen.integers(0, MAX_PROGRAM, [1]))[0] ?? 0)
    const task = sampleTask(trainGen, length, m, false, [])
    encodeExamples(task.examples, x, n * width)
    y.set(attributes(task.program), n * FUNCTIONS.length)
  }
  const testGen = new Generator(keyFromPath(seed, SEED, 2))
  const test = Array.from({ length: TEST_TASKS }, () => sampleTask(testGen, MAX_PROGRAM, m, true, shorter))
  progress(0.1)

  // The attribute predictor: one MLP per example, logits averaged over the task's examples (DeepCoder's pooling).
  const net = mlp([EXAMPLE_FEATURES, HIDDEN, HIDDEN, FUNCTIONS.length], {
    activation: () => new Tanh(),
    key: keyFromPath(seed, SEED, 3),
  })
  const pooled = (logits: Value) => mean(reshape(logits, [-1, m, FUNCTIONS.length]), 1)
  const run = fit(
    net,
    xy(fromStorage(x, [tasks, width], 'float64'), fromStorage(y, [tasks, FUNCTIONS.length], 'float64')),
    {
      objective: (p, batch, scope) => {
        const logits = scope.apply(p, reshape(batch.x, [-1, EXAMPLE_FEATURES]))
        return binaryCrossEntropyWithLogits(pooled(logits), batch.y)
      },
      optimizer: adam({ learningRate: rate }),
      epochs,
      batchSize: BATCH,
      key: keyFromPath(seed, SEED, 4),
    },
  )
  progress(0.8)
  const perEpoch = Math.ceil(tasks / BATCH)
  const stepLosses = [...run.losses]
  const losses = Array.from({ length: epochs }, (_, e) => {
    const chunk = stepLosses.slice(e * perEpoch, (e + 1) * perEpoch)
    return chunk.reduce((s, v) => s + v, 0) / Math.max(1, chunk.length)
  })

  // Predicted probabilities on the test tasks.
  const tx = new Float64Array(TEST_TASKS * width)
  test.forEach((t, n) => encodeExamples(t.examples, tx, n * width))
  const logits = net.forward(
    reshape(fromStorage(tx, [TEST_TASKS, width], 'float64'), [TEST_TASKS * m, EXAMPLE_FEATURES]),
  )
  const q = (toArray(pooled(logits)) as number[][]).map((row) => row.map((v) => 1 / (1 + Math.exp(-v))))
  const truthAttrs = test.map((t) => attributes(t.program))
  const aucs = FUNCTIONS.map((_, f) => {
    const labels = truthAttrs.map((a) => a[f] ?? 0)
    if (!labels.includes(1) || !labels.includes(0)) return Number.NaN
    return rocAucScore(
      labels,
      q.map((row) => row[f] ?? 0),
    ).estimate.value
  }).filter((v) => Number.isFinite(v))

  // The three searches.
  const sizeOrder = programs.map((_, i) => i)
  const bySize: number[] = []
  const byPrior: number[] = []
  const byOracle: number[] = []
  const foundBySize: (number[] | null)[] = []
  const foundByPrior: (number[] | null)[] = []
  test.forEach((t, n) => {
    const s = firstConsistent(programs, sizeOrder, t.examples)
    const l = firstConsistent(programs, orderByAttributes(programs, q[n] ?? []), t.examples)
    const o = firstConsistent(
      programs,
      orderByAttributes(
        programs,
        attributes(t.program).map((a) => (a ? 0.99 : 0.01)),
      ),
      t.examples,
    )
    bySize.push(s.checked)
    byPrior.push(l.checked)
    byOracle.push(o.checked)
    foundBySize.push(s.program)
    foundByPrior.push(l.program)
  })
  progress(1)
  return {
    input,
    space: programs.length,
    losses,
    auc: aucs.reduce((s, v) => s + v, 0) / Math.max(1, aucs.length),
    bySize,
    byPrior,
    byOracle,
    q,
    truth: test.map((t) => t.program),
    foundBySize,
    foundByPrior,
    tasks: test.map((t) => t.examples),
  }
}
