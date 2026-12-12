import { generate, type ClassificationData } from 'omai-engine/data'
import { circles, makeBlobs, moons, xor } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'

/** The 2-D datasets the classify and cluster pages share, all from omai-engine's generators with fixed keys. */
export const DATASETS = {
  blobs: {
    label: 'three blobs',
    make: (): ClassificationData =>
      makeBlobs(keyFromPath(0, 'lab/classify/blobs'), {
        n: 150,
        centers: [
          [-2, -1],
          [2, -1],
          [0, 2],
        ],
        sd: 0.9,
      }).data,
  },
  moons: {
    label: 'two moons',
    make: (): ClassificationData =>
      generate(moons, { knobs: { n: 160, noise: 0.15 }, key: keyFromPath(0, 'lab/classify/moons') }).data,
  },
  circles: {
    label: 'two circles',
    make: (): ClassificationData =>
      generate(circles, { knobs: { n: 160, noise: 0.08, factor: 0.45 }, key: keyFromPath(0, 'lab/classify/circles') })
        .data,
  },
  xor: {
    label: 'XOR',
    make: (): ClassificationData =>
      generate(xor, { knobs: { n: 160, noise: 0.45 }, key: keyFromPath(0, 'lab/classify/xor') }).data,
  },
} as const

export type DatasetName = keyof typeof DATASETS

export const DATASET_OPTIONS = (Object.keys(DATASETS) as DatasetName[]).map((value) => ({
  value,
  label: DATASETS[value].label,
}))
