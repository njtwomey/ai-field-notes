/**
 * A tiny CLIP trained in the site's stage worker for the modality-gap figure: two engine MLP towers (one ReLU hidden
 * layer of 32) map the images and captions of `paired-shapes` into a shared 16-dimensional space, trained by Adam at a
 * fixed temperature on CLIP's loss (`two-tower`). Every 20 steps it records the test embeddings, their gap statistics
 * and the effect of shifting the embeddings along the gap by λ from −1 to 1 in steps of 0.2 (`gap-geometry`).
 */
import { keyFromPath } from 'omai-engine/random'
import { gapStats, shiftMetrics, type GapStats, type ShiftMetrics } from './gap-geometry'
import { pairedShapes } from './paired-shapes'
import { embed, makeTower, trainPairs } from './two-tower'

export type GapInput = { temperature: number; steps: number; seed: number }

export interface GapCheckpoint extends GapStats {
  readonly step: number
  /** Unit embeddings of the test images, their captions and the 24 class captions. */
  readonly images: number[][]
  readonly texts: number[][]
  readonly prototypes: number[][]
  /** Shift metrics for λ = −1, −0.8, …, 1. */
  readonly curve: ShiftMetrics[]
}

export interface GapResult {
  readonly checkpoints: GapCheckpoint[]
  readonly combination: number[]
  readonly heldOut: number[]
}

const DIM = 16
const HIDDEN = 32
const RATE = 0.003
const EVERY = 20
export const LAMBDAS = Array.from({ length: 11 }, (_, i) => Math.round((i / 5 - 1) * 10) / 10)

export function modalityGap(input: GapInput, progress: (fraction: number) => void): GapResult {
  const train = pairedShapes(keyFromPath(0, 1), { n: 300 })
  const test = pairedShapes(keyFromPath(0, 2), { n: 120 })
  const imageTower = makeTower([train.a[0].length, HIDDEN, DIM], keyFromPath(input.seed, 10))
  const textTower = makeTower([train.b[0].length, HIDDEN, DIM], keyFromPath(input.seed, 11))
  const checkpoints: GapCheckpoint[] = []
  const record = (step: number) => {
    const images = embed(imageTower, test.a)
    const texts = embed(textTower, test.b)
    const prototypes = embed(textTower, test.prototypes)
    const view = { images, texts, prototypes, combination: test.combination, heldOut: test.heldOut }
    checkpoints.push({
      step,
      ...gapStats(images, texts),
      images,
      texts,
      prototypes,
      curve: LAMBDAS.map((lambda) => shiftMetrics(view, lambda)),
    })
    progress(step / input.steps)
  }
  record(0)
  trainPairs(imageTower, textTower, train.a, train.b, {
    steps: input.steps,
    temperature: input.temperature,
    learningRate: RATE,
    key: keyFromPath(input.seed, 12),
    every: EVERY,
    onCheckpoint: record,
  })
  return { checkpoints, combination: test.combination, heldOut: test.heldOut }
}
