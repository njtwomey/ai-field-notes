/**
 * Binding a third modality to an image–caption space through images alone, trained in the site's stage worker for the
 * multimodal-embedding-spaces figure. Phase 1 trains a tiny CLIP (`two-tower`) on image–caption pairs of
 * `paired-shapes`. Phase 2 trains a sound tower on image–sound pairs of other objects (`object-sounds`), with the image
 * tower frozen, as ImageBind does, or still training. Sounds and captions never appear together in training. Every 20
 * steps of phase 2 it records how well sounds retrieve images (trained), captions (never trained) and class names
 * (emergent zero-shot classification), and the similarity of each class's sounds to each class's caption.
 */
import { keyFromPath } from 'omai-engine/random'
import { matmul, mean, tensor, toArray, transpose } from 'omai-engine/tensor'
import { objectSounds } from './object-sounds'
import { pairedShapes } from './paired-shapes'
import { embed, makeTower, trainPairs, unitRows } from './two-tower'

export type BindingInput = { anchorSteps: number; soundSteps: number; freezeImages: boolean; seed: number }

export interface BindingCheckpoint {
  readonly step: number
  /** Top-1 retrieval on test objects: the nearest item counts when it shows the same kind of object. */
  readonly imageToCaption: number
  readonly soundToImage: number
  readonly soundToCaption: number
  /** Share of test sounds whose nearest class caption names their class. */
  readonly zeroShot: number
  /** Cosine similarity of the mean sound embedding of class r (rows) with the caption of class c (columns), 24 × 24. */
  readonly classSimilarity: number[][]
}

export interface BindingResult {
  readonly checkpoints: BindingCheckpoint[]
  /** Top-1 caption retrieval for test images at the end of phase 1. */
  readonly anchorImageToCaption: number
}

const DIM = 16
const HIDDEN = 32
const TEMPERATURE = 0.1
const RATE = 0.01
const EVERY = 20
export const CLASSES = 24

/** Share of queries whose most similar key shows the same class. */
function top1(queries: number[][], keys: number[][], queryClass: readonly number[], keyClass: readonly number[]) {
  const scores = toArray(matmul(tensor(queries), transpose(tensor(keys)))) as number[][]
  let right = 0
  scores.forEach((row, i) => {
    let best = 0
    for (let j = 1; j < row.length; j++) if (row[j] > row[best]) best = j
    if (keyClass[best] === queryClass[i]) right++
  })
  return right / queries.length
}

export function binding(input: BindingInput, progress: (fraction: number) => void): BindingResult {
  const imageCaption = pairedShapes(keyFromPath(0, 21), { n: 300 })
  const imageSound = pairedShapes(keyFromPath(0, 22), { n: 300 })
  const sounds = objectSounds(keyFromPath(0, 23), imageSound.combination)
  const test = pairedShapes(keyFromPath(0, 24), { n: 120, heldOut: 0 })
  const testSounds = objectSounds(keyFromPath(0, 25), test.combination)
  const classes = Array.from({ length: CLASSES }, (_, k) => k)

  const images = makeTower([imageCaption.a[0].length, HIDDEN, DIM], keyFromPath(input.seed, 30))
  const captions = makeTower([imageCaption.b[0].length, HIDDEN, DIM], keyFromPath(input.seed, 31))
  const audio = makeTower([sounds[0].length, HIDDEN, DIM], keyFromPath(input.seed, 32))
  const total = input.anchorSteps + input.soundSteps
  if (input.anchorSteps > 0)
    trainPairs(images, captions, imageCaption.a, imageCaption.b, {
      steps: input.anchorSteps,
      temperature: TEMPERATURE,
      learningRate: RATE,
      key: keyFromPath(input.seed, 33),
      every: EVERY,
      onCheckpoint: (step) => progress(step / total),
    })
  const textEmbeddings = embed(captions, test.b)
  const classCaptions = embed(captions, test.prototypes)
  const anchorImageToCaption = top1(embed(images, test.a), textEmbeddings, test.combination, test.combination)

  const checkpoints: BindingCheckpoint[] = []
  const record = (step: number) => {
    const imageEmbeddings = embed(images, test.a)
    const soundEmbeddings = embed(audio, testSounds)
    const classSounds = classes.map((k) => {
      const rows = soundEmbeddings.filter((_, i) => test.combination[i] === k)
      return rows.length ? (toArray(mean(tensor(rows), 0)) as number[]) : new Array(DIM).fill(0)
    })
    const unitClassSounds = toArray(unitRows(tensor(classSounds))) as number[][]
    checkpoints.push({
      step,
      imageToCaption: top1(imageEmbeddings, textEmbeddings, test.combination, test.combination),
      soundToImage: top1(soundEmbeddings, imageEmbeddings, test.combination, test.combination),
      soundToCaption: top1(soundEmbeddings, textEmbeddings, test.combination, test.combination),
      zeroShot: top1(soundEmbeddings, classCaptions, test.combination, classes),
      classSimilarity: toArray(matmul(tensor(unitClassSounds), transpose(tensor(classCaptions)))) as number[][],
    })
    progress((input.anchorSteps + step) / total)
  }
  record(0)
  trainPairs(images, audio, imageSound.a, sounds, {
    steps: input.soundSteps,
    temperature: TEMPERATURE,
    learningRate: RATE,
    trainA: !input.freezeImages,
    key: keyFromPath(input.seed, 34),
    every: EVERY,
    onCheckpoint: record,
  })
  return { checkpoints, anchorImageToCaption }
}
