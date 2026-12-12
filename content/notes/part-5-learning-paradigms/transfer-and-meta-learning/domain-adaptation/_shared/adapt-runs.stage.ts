/**
 * The heavy runs of the domain adaptation figures, for the site's stage worker: each function trains several networks
 * with `adapt` of `adaptation.ts` and returns plain arrays.
 */
import {
  adapt,
  type AdaptResult,
  DEFAULT_WEIGHT,
  labelSpaceBlobs,
  type Method,
  METHODS,
  rotatedMoons,
} from './adaptation'

/** The problem and training settings shared by the rotated-moons runs. */
export interface MoonsSettings {
  readonly angle: number
  /** The target's share of class 1 (the source's is one half). */
  readonly share: number
  readonly n: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

/** A run's result without the per-row arrays that the comparison figure does not draw. */
export type Summary = Omit<AdaptResult, 'sourceFeatures' | 'targetFeatures' | 'targetPrediction' | 'targetConfidence'>

const summary = (r: AdaptResult): Summary => ({
  method: r.method,
  sourceAccuracy: r.sourceAccuracy,
  targetAccuracy: r.targetAccuracy,
  gridClass: r.gridClass,
  gridConfidence: r.gridConfidence,
  featureMmd: r.featureMmd,
  featureCoral: r.featureCoral,
  classWeights: r.classWeights,
})

/** Every method of `METHODS` on one rotated-moons problem, with its decision regions on the grid. */
export function compareMethods(
  input: MoonsSettings & { readonly grid: number[][] },
  progress: (fraction: number) => void,
): Summary[] {
  const d = rotatedMoons({ angle: input.angle, n: input.n, seed: input.seed, targetShare: input.share })
  return METHODS.map((m, i) => {
    const r = adapt({ ...d, ...input, classes: 2, method: m.value, weight: DEFAULT_WEIGHT[m.value] })
    progress((i + 1) / METHODS.length)
    return summary(r)
  })
}

/** Target accuracy of every method at each angle: `accuracy[m][a]` for method m of `METHODS` and angle a. */
export function angleSweep(
  input: Omit<MoonsSettings, 'angle'> & { readonly angles: number[] },
  progress: (fraction: number) => void,
): { angles: number[]; accuracy: number[][] } {
  const accuracy = METHODS.map(() => [] as number[])
  const total = input.angles.length * METHODS.length
  let done = 0
  for (const angle of input.angles) {
    const d = rotatedMoons({ angle, n: input.n, seed: input.seed, targetShare: input.share })
    METHODS.forEach((m, i) => {
      const r = adapt({ ...d, ...input, classes: 2, method: m.value, weight: DEFAULT_WEIGHT[m.value], grid: [] })
      accuracy[i]?.push(r.targetAccuracy)
      progress(++done / total)
    })
  }
  return { angles: input.angles, accuracy }
}

/**
 * Source only, CORAL and MMD on one rotated-moons problem, with the learnt features and the labels of both domains
 * (feature-alignment figure).
 */
export function alignmentRuns(
  input: MoonsSettings & { readonly weights: Record<'coral' | 'mmd', number> },
  progress: (fraction: number) => void,
): { ys: number[]; yt: number[]; runs: AdaptResult[] } {
  const d = rotatedMoons({ angle: input.angle, n: input.n, seed: input.seed, targetShare: input.share })
  const methods: ('source-only' | 'coral' | 'mmd')[] = ['source-only', 'coral', 'mmd']
  const runs = methods.map((method, i) => {
    const weight = method === 'source-only' ? 0 : input.weights[method]
    const r = adapt({ ...d, ...input, classes: 2, method, weight, grid: [] })
    progress((i + 1) / methods.length)
    return r
  })
  return { ys: d.ys, yt: d.yt, runs }
}

/** What a label-space run needs. */
export interface LabelSpaceSettings {
  readonly setting: 'partial' | 'open-set'
  readonly offset: [number, number]
  /** Rows per class in each domain. */
  readonly n: number
  /** Weight of the adversarial term. */
  readonly weight: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
  readonly grid: number[][]
}

/**
 * Three source classes and a target whose label set differs: source only, adversarial alignment and, for the partial
 * setting, adversarial alignment with class weights. Returns the data with the runs.
 */
export function labelSpaceRuns(
  input: LabelSpaceSettings,
  progress: (fraction: number) => void,
): { xs: number[][]; ys: number[]; xt: number[][]; yt: number[]; runs: (AdaptResult & { weighted: boolean })[] } {
  const d = labelSpaceBlobs(input)
  const plan: [Method, boolean][] =
    input.setting === 'partial'
      ? [
          ['source-only', false],
          ['dann', false],
          ['dann', true],
        ]
      : [
          ['source-only', false],
          ['dann', false],
        ]
  const runs = plan.map(([method, weighted], i) => {
    const r = adapt({ ...d, ...input, classes: 3, method, classWeighting: weighted })
    progress((i + 1) / plan.length)
    return { ...r, weighted }
  })
  return { ...d, runs }
}
