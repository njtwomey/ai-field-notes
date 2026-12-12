/**
 * Learning digits from sums, in the stage worker, on omai-engine's 8×8 digits. Pairs of training images are labelled
 * only with the sum of their digits. Three models are trained by `fit` with Adam:
 *
 * - the DeepProbLog model: one digit classifier (a 64-32-10 MLP) applied to both images, its two softmax outputs the
 *   annotated disjunctions of a ProbLog addition program, whose success probability for each sum,
 *   P(sum = s) = Σ_{i+j=s} p1(i) p2(j), is the engine's `compileProblogQuery` circuit evaluated on the softmax tensors,
 *   trained on -log P(observed sum);
 * - a direct baseline: a 128-64-19 MLP that reads both images and predicts the sum as one of 19 classes;
 * - a supervised reference: the same digit classifier trained on the digit labels of the same images.
 *
 * Returns accuracies per epoch on held-out images and pairs, and the DeepProbLog classifier's confusion matrix at the
 * end.
 */
import { xy } from 'omai-engine/data'
import { digits } from 'omai-engine/datasets'
import { compileProblogQuery } from 'omai-engine/logic'
import { crossEntropy } from 'omai-engine/losses'
import { fit, mlp } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { clip, fromStorage, log, sliceAxis, softmax, stack, toArray, toFlat, type Value } from 'omai-engine/tensor'

export interface AdditionInput {
  readonly pairs: number
  readonly epochs: number
  readonly rate: number
  readonly seed: number
}

export interface AdditionResult {
  readonly input: AdditionInput
  readonly epochs: number[]
  /** Digit accuracy on held-out images: DeepProbLog classifier and the supervised reference. */
  readonly digitProgram: number[]
  readonly digitSupervised: number[]
  /** Sum accuracy on held-out pairs: DeepProbLog (most probable sum) and the direct baseline. */
  readonly sumProgram: number[]
  readonly sumDirect: number[]
  /** `[true digit][predicted digit]` counts on the held-out images, DeepProbLog classifier at the end. */
  readonly confusion: number[][]
  readonly testImages: number
  readonly testPairs: number
}

const K = 10
const SUMS = 2 * K - 1
const TEST = 500
const BATCH = 32
const SEED = 'deepproblog-addition'

/**
 * The addition program: the digit of each image is an annotated disjunction over 0..9 (the classifier's softmax), and
 * the certain facts add(i, j, i + j) do the arithmetic, since the engine's programs are function-free.
 */
const PROGRAM = {
  facts: [],
  certain: Array.from({ length: K * K }, (_, q) => `add(${Math.floor(q / K)},${q % K},${Math.floor(q / K) + (q % K)})`),
  rules: ['addition(S) :- digit1(N1), digit2(N2), add(N1, N2, S)'],
  disjunctions: [
    { name: 'digit1', heads: Array.from({ length: K }, (_, i) => `digit1(${i})`) },
    { name: 'digit2', heads: Array.from({ length: K }, (_, i) => `digit2(${i})`) },
  ],
}

/** The query addition(s) for every sum, each compiled once to a circuit. */
const QUERIES = Array.from({ length: SUMS }, (_, s) => compileProblogQuery(PROGRAM, `addition(${s})`))

/** P(sum = s) for every pair in a batch, `[B, 19]`, from the two digit distributions `[B, 10]`. */
export function sumDistribution(p1: Value, p2: Value): Value {
  return stack(
    QUERIES.map((q) => q.probability({ digit1: p1, digit2: p2 })),
    1,
  )
}

const argmax = (row: readonly number[]) => row.reduce((best, v, k) => (v > (row[best] ?? -Infinity) ? k : best), 0)

/** Train the three models and record their accuracies once per epoch. */
export function trainAddition(input: AdditionInput, progress: (fraction: number) => void): AdditionResult {
  const data = digits()
  const pixels = Float64Array.from(toFlat(data.x), (v) => v / 16)
  const labels = Array.from(toFlat(data.y))
  const n = labels.length
  const order = Array.from(toFlat(new Generator(keyFromPath(input.seed, 1)).permutation(n)))
  const test = order.slice(0, TEST)
  const pool = order.slice(TEST)
  const image = (k: number) => pixels.subarray(k * 64, k * 64 + 64)

  // Training pairs drawn without replacement from the pool, cycling when more pairs are asked for than it holds.
  const pairs = Array.from(
    { length: input.pairs },
    (_, q) => [pool[(2 * q) % pool.length], pool[(2 * q + 1) % pool.length]] as const,
  )
  const pairX = new Float64Array(input.pairs * 128)
  const pairSum = new Float64Array(input.pairs)
  pairs.forEach(([a, b], q) => {
    pairX.set(image(a ?? 0), q * 128)
    pairX.set(image(b ?? 0), q * 128 + 64)
    pairSum[q] = (labels[a ?? 0] ?? 0) + (labels[b ?? 0] ?? 0)
  })
  const sumsData = xy(fromStorage(pairX, [input.pairs, 128], 'float64'), fromStorage(pairSum, [input.pairs], 'float64'))
  // The same images with their digit labels, for the supervised reference.
  const singles = pairs.flatMap(([a, b]) => [a ?? 0, b ?? 0])
  const digitData = xy(
    fromStorage(Float64Array.from(singles.flatMap((k) => Array.from(image(k)))), [singles.length, 64], 'float64'),
    fromStorage(
      Float64Array.from(singles, (k) => labels[k] ?? 0),
      [singles.length],
      'float64',
    ),
  )

  const testX = fromStorage(Float64Array.from(test.flatMap((k) => Array.from(image(k)))), [TEST, 64], 'float64')
  const testY = test.map((k) => labels[k] ?? 0)
  const testPairs = Array.from({ length: TEST / 2 }, (_, q) => [test[2 * q] ?? 0, test[2 * q + 1] ?? 0] as const)
  const testPairX = fromStorage(
    Float64Array.from(testPairs.flatMap(([a, b]) => [...image(a), ...image(b)])),
    [testPairs.length, 128],
    'float64',
  )
  const testSum = testPairs.map(([a, b]) => (labels[a] ?? 0) + (labels[b] ?? 0))

  const digitAccuracy = (net: ReturnType<typeof mlp>, p: unknown) => {
    const rows = toArray(net.apply(p as never, testX)) as number[][]
    return rows.filter((row, i) => argmax(row) === testY[i]).length / TEST
  }
  const programSumAccuracy = (net: ReturnType<typeof mlp>, p: unknown) => {
    const p1 = softmax(net.apply(p as never, sliceAxis(testPairX, 1, 0, 64)), -1)
    const p2 = softmax(net.apply(p as never, sliceAxis(testPairX, 1, 64, 128)), -1)
    const rows = toArray(sumDistribution(p1, p2)) as number[][]
    return rows.filter((row, i) => argmax(row) === testSum[i]).length / testPairs.length
  }
  const directSumAccuracy = (net: ReturnType<typeof mlp>, p: unknown) => {
    const rows = toArray(net.apply(p as never, testPairX)) as number[][]
    return rows.filter((row, i) => argmax(row) === testSum[i]).length / testPairs.length
  }

  const perEpoch = Math.ceil(input.pairs / BATCH)
  const total = 3 * input.epochs
  let done = 0
  const tick = () => {
    done += 1
    progress(Math.min(1, done / total))
  }

  // DeepProbLog: the digit classifier inside the addition program.
  const program = mlp([64, 32, K], { key: keyFromPath(input.seed, SEED, 'program') })
  const digitProgram: number[] = []
  const sumProgram: number[] = []
  fit(program, sumsData, {
    objective: (p, batch, scope) => {
      const p1 = softmax(scope.apply(p, sliceAxis(batch.x, 1, 0, 64)), -1)
      const p2 = softmax(scope.apply(p, sliceAxis(batch.x, 1, 64, 128)), -1)
      return crossEntropy(log(clip(sumDistribution(p1, p2), 1e-9, 1)), batch.y)
    },
    optimizer: adam({ learningRate: input.rate }),
    epochs: input.epochs,
    batchSize: BATCH,
    key: keyFromPath(input.seed, SEED, 'program-order'),
    readouts: {
      digits: {
        read: (p) => {
          digitProgram.push(digitAccuracy(program, p))
          sumProgram.push(programSumAccuracy(program, p))
          tick()
          return 0
        },
        every: perEpoch,
      },
    },
  })

  // The direct baseline: both images in, the sum out.
  const direct = mlp([128, 64, SUMS], { key: keyFromPath(input.seed, SEED, 'direct') })
  const sumDirect: number[] = []
  fit(direct, sumsData, {
    objective: (p, batch, scope) => crossEntropy(scope.apply(p, batch.x), batch.y),
    optimizer: adam({ learningRate: input.rate }),
    epochs: input.epochs,
    batchSize: BATCH,
    key: keyFromPath(input.seed, SEED, 'direct-order'),
    readouts: {
      sums: {
        read: (p) => {
          sumDirect.push(directSumAccuracy(direct, p))
          tick()
          return 0
        },
        every: perEpoch,
      },
    },
  })

  // The supervised reference: the digit labels of the same images.
  const supervised = mlp([64, 32, K], { key: keyFromPath(input.seed, SEED, 'supervised') })
  const digitSupervised: number[] = []
  fit(supervised, digitData, {
    objective: (p, batch, scope) => crossEntropy(scope.apply(p, batch.x), batch.y),
    optimizer: adam({ learningRate: input.rate }),
    epochs: input.epochs,
    batchSize: BATCH,
    key: keyFromPath(input.seed, SEED, 'supervised-order'),
    readouts: {
      digits: {
        read: (p) => {
          digitSupervised.push(digitAccuracy(supervised, p))
          tick()
          return 0
        },
        every: 2 * perEpoch,
      },
    },
  })

  const confusion = Array.from({ length: K }, () => new Array<number>(K).fill(0))
  ;(toArray(program.forward(testX)) as number[][]).forEach((row, i) => {
    const truth = testY[i] ?? 0
    const r = confusion[truth]
    if (r) r[argmax(row)] = (r[argmax(row)] ?? 0) + 1
  })
  const count = Math.min(digitProgram.length, sumDirect.length, digitSupervised.length)
  return {
    input,
    epochs: Array.from({ length: count }, (_, e) => e),
    digitProgram: digitProgram.slice(0, count),
    digitSupervised: digitSupervised.slice(0, count),
    sumProgram: sumProgram.slice(0, count),
    sumDirect: sumDirect.slice(0, count),
    confusion,
    testImages: TEST,
    testPairs: testPairs.length,
  }
}
