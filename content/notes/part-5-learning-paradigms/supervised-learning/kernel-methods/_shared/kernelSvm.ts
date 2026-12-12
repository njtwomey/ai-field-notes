/**
 * Kernel SVM studies for the kernel-support-vector-machine note, composed from engine calls: two-class data from the
 * engine's generators (`circles`, `moons`, `xor`), RBF support vector classifiers fitted by `svc` (SMO), the decision
 * function on a grid, and the held-out accuracy over a grid of (C, γ).
 */
import { generate } from 'omai-engine/data'
import { circles, moons, xor } from 'omai-engine/datasets'
import { rbfKernel } from 'omai-engine/kernels'
import { keyFromPath } from 'omai-engine/random'
import { svc } from 'omai-engine/svm'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'

export type Shape = 'circles' | 'moons' | 'xor'
export const SHAPES: { value: Shape; label: string }[] = [
  { value: 'circles', label: 'rings' },
  { value: 'moons', label: 'moons' },
  { value: 'xor', label: 'XOR' },
]

/** A fixed window per data set, so the axes hold still across seeds and noise levels. */
export const WINDOW: Record<Shape, { x: [number, number]; y: [number, number] }> = {
  circles: { x: [-1.6, 1.6], y: [-1.6, 1.6] },
  moons: { x: [-1.6, 2.6], y: [-1.3, 1.8] },
  xor: { x: [-2.6, 2.6], y: [-2.6, 2.6] },
}

/** Labelled points: rows [n, 2] and labels 0 or 1. */
export interface Labelled {
  readonly x: number[][]
  readonly y: number[]
}

/**
 * n points of one of the engine's two-class generators. `part` separates independent draws of the same setting (1 for
 * training, 2 for held-out data).
 */
export function classificationData(shape: Shape, n: number, noise: number, seed: number, part = 1): Labelled {
  const key = keyFromPath(
    0,
    seed,
    SHAPES.findIndex((s) => s.value === shape),
    part,
  )
  const d =
    shape === 'circles'
      ? generate(circles, { knobs: { n, noise, factor: 0.5 }, key }).data
      : shape === 'moons'
        ? generate(moons, { knobs: { n, noise }, key }).data
        : generate(xor, { knobs: { n, separation: 1, noise: Math.max(0.01, 0.2 + noise) }, key }).data
  return { x: toArray(d.x) as number[][], y: toFlat(d.y) }
}

/** The RBF kernel exp(−γ‖x − x'‖²) written with the length-scale ℓ = 1/√(2γ). */
export const gammaToLengthScale = (gamma: number) => 1 / Math.sqrt(2 * gamma)

/** An RBF support vector classifier with penalty C and length-scale ℓ. */
export const rbfSvc = (C: number, lengthScale: number) => svc.with({ C, kernel: rbfKernel({ lengthScale }) })

/** A fitted classifier's decision function f on a grid over the window (rows bottom-up), its support vectors and errors. */
export function decisionField(train: Labelled, C: number, lengthScale: number, shape: Shape, size = 49) {
  const model = rbfSvc(C, lengthScale).fit(train)
  const w = WINDOW[shape]
  const gx = toFlat(linspace(w.x[0], w.x[1], size))
  const gy = toFlat(linspace(w.y[0], w.y[1], size))
  const f = toFlat(model.decisionFunction(gy.flatMap((b) => gx.map((a) => [a, b]))))
  const field = gy.map((_, r) => f.slice(r * size, (r + 1) * size))
  const coef = model.params.pairs[0]?.coef ?? []
  const atBound = coef.filter((c) => Math.abs(c) >= C * (1 - 1e-6)).length
  const fitted = toFlat(model.predict(train.x))
  return {
    gx,
    gy,
    field,
    support: model.params.supportIndex,
    atBound,
    trainErrors: fitted.filter((v, i) => v !== train.y[i]).length,
  }
}

/** The (C, γ) grid of the held-out study, in log₁₀ units. */
export const LOG_C = toFlat(linspace(-1, 3, 9))
export const LOG_GAMMA = toFlat(linspace(-2, 2, 9))

/** The settings of the held-out study. */
export interface GridSetting {
  readonly shape: Shape
  readonly n: number
  readonly noise: number
  readonly seed: number
}

/**
 * Held-out accuracy of the RBF SVM at every (C, γ) of the grid: rows follow γ (bottom-up), columns follow C. Trains on
 * n points and scores on 500 fresh points of the same generator.
 */
export function heldOutGrid(s: GridSetting, progress: (fraction: number) => void = () => {}): number[][] {
  const train = classificationData(s.shape, s.n, s.noise, s.seed, 1)
  const test = classificationData(s.shape, 500, s.noise, s.seed, 2)
  return LOG_GAMMA.map((lg, r) => {
    const row = LOG_C.map((lc) =>
      rbfSvc(10 ** lc, gammaToLengthScale(10 ** lg))
        .fit(train)
        .score(test),
    )
    progress((r + 1) / LOG_GAMMA.length)
    return row
  })
}
