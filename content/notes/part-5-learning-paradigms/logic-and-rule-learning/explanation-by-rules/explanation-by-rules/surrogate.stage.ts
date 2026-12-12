/**
 * Global surrogate rules for a network on two moons, in the stage worker. A multilayer perceptron (omai
 * `mlpClassifier`) is trained on noisy two moons and labels a fresh sample of inputs. CART trees with 2 to 30 leaves
 * (omai `decisionTreeClassifier` with `maxLeafNodes`, best-first growth) and two rule-list learners (omai
 * `ripperClassifier` and `cn2Classifier`) are fitted to those labels. Fidelity to the network and accuracy against
 * the true classes (omai `fidelity`) are measured on 2000 further draws.
 */
import { fidelity } from 'omai-engine/explain'
import { mlpClassifier } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { cn2Classifier, ripperClassifier } from 'omai-engine/rules'
import { type Tensor, toFlat } from 'omai-engine/tensor'
import { decisionTreeClassifier } from 'omai-engine/trees'
import {
  type BoxRule,
  boxText,
  leafBoxes,
  literalsBox,
  MOONS_X,
  MOONS_Y,
  moonRows,
  predictionGrid,
  type Rows,
} from '../_shared/rule-boxes'

export interface SurrogateInput {
  readonly noise: number
  /** Units in each of the two hidden layers. */
  readonly hidden: number
  readonly epochs: number
  readonly rate: number
  readonly seed: number
}

/** A surrogate tree of one size: its leaf rules, fidelity, accuracy and the test points where it disagrees. */
export interface SurrogateSize {
  readonly leaves: number
  readonly fidelity: number
  readonly accuracy: number
  readonly boxes: BoxRule[]
  /** Indices into the test points where the tree and the network disagree. */
  readonly disagree: number[]
}

/** A rule list learned from the network's labels. */
export interface ListSurrogate {
  readonly name: string
  readonly rules: number
  readonly conditions: number
  readonly fidelity: number
  readonly accuracy: number
  readonly text: string[]
}

export interface SurrogateResult {
  readonly input: SurrogateInput
  readonly train: Rows
  readonly test: Rows
  readonly nSample: number
  readonly gx: number[]
  readonly gy: number[]
  /** The network's probability of class 1 on the grid, row-major with y outer. */
  readonly prob: number[]
  readonly netAccuracy: number
  readonly sizes: SurrogateSize[]
  readonly lists: ListSurrogate[]
}

const N_TRAIN = 300
const N_SAMPLE = 1000
const N_TEST = 2000
const NX = 61
const NY = 41
const LEAVES = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 25, 30]

const labelsOf = (t: Tensor) => Array.from(toFlat(t), Number)

/** Train the network and fit the surrogates. */
export function fitSurrogates(input: SurrogateInput, progress: (fraction: number) => void): SurrogateResult {
  const { noise, hidden, epochs, rate, seed } = input
  const train = moonRows(seed, 1, N_TRAIN, noise)
  const sample = moonRows(seed, 3, N_SAMPLE, noise)
  const test = moonRows(seed, 2, N_TEST, noise)
  const net = mlpClassifier({ hidden: [hidden, hidden], activation: 'tanh', epochs, learningRate: rate }).fit(
    { x: train.x, y: train.y },
    { key: keyFromPath(seed, 'network') },
  )
  progress(0.5)
  const predict = net.predict
  if (!predict) throw new Error('fitSurrogates: the network has no predict')
  const ySample = labelsOf(predict(sample.x))
  const yTest = labelsOf(predict(test.x))
  const grid = predictionGrid(MOONS_X, MOONS_Y, NX, NY)
  const proba = net.predictProba
  const p = proba ? toFlat(proba(grid.rows)) : new Float64Array(2 * grid.rows.length)
  const prob = Array.from({ length: grid.rows.length }, (_, i) => p[2 * i + 1])

  const sizes: SurrogateSize[] = []
  for (const k of LEAVES) {
    const tree = decisionTreeClassifier({ maxLeafNodes: k }).fit({ x: sample.x, y: ySample })
    const boxes = leafBoxes(tree.params)
    if (sizes.length > 0 && sizes[sizes.length - 1].leaves >= boxes.length) continue
    const pred = labelsOf(tree.predict(test.x))
    sizes.push({
      leaves: boxes.length,
      fidelity: fidelity(yTest, pred, 'classification'),
      accuracy: fidelity(test.y, pred, 'classification'),
      boxes,
      disagree: pred.flatMap((v, i) => (v === yTest[i] ? [] : [i])),
    })
  }
  progress(0.8)

  const lists: ListSurrogate[] = []
  const learners = [
    {
      name: 'RIPPER',
      fit: () => ripperClassifier().fit({ x: sample.x, y: ySample }, { key: keyFromPath(seed, 'ripper') }),
    },
    { name: 'CN2', fit: () => cn2Classifier().fit({ x: sample.x, y: ySample }) },
  ]
  for (const l of learners) {
    const model = l.fit()
    const pred = labelsOf(model.predict(test.x))
    const rules = model.params.rules
    const classes = model.params.classes
    const boxesOf = rules.map((r) => literalsBox(r.literals, 2))
    const conditions = boxesOf.reduce(
      (a, b) => a + b.lower.filter(Number.isFinite).length + b.upper.filter(Number.isFinite).length,
      0,
    )
    const counts = model.params.defaultCounts
    const defaultClass = classes[counts.indexOf(Math.max(...counts))]
    lists.push({
      name: l.name,
      rules: rules.length,
      conditions,
      fidelity: fidelity(yTest, pred, 'classification'),
      accuracy: fidelity(test.y, pred, 'classification'),
      text: [
        ...rules.map((r, k) => `${k === 0 ? 'if' : 'else if'} ${boxText(boxesOf[k])} then class ${classes[r.label]}`),
        `else class ${defaultClass}`,
      ],
    })
  }
  progress(1)
  return {
    input,
    train,
    test,
    nSample: N_SAMPLE,
    gx: grid.gx,
    gy: grid.gy,
    prob,
    netAccuracy: fidelity(test.y, yTest, 'classification'),
    sizes,
    lists,
  }
}
