import { contourLines } from 'omai-engine/numerics/geometry'
import { oneClassSvm, type NoveltyParams, type NoveltyVerbs } from 'omai-engine/svm'
import { toFlat } from 'omai-engine/tensor'

export type Point = [number, number]

/** The fitted one-class SVM of omai-engine: libsvm's scale, with the dual weights summing to νn. */
type OneClassModel = NoveltyVerbs & { params: NoveltyParams }

export type OcSvmFit = {
  /** Dual variables, one per training point, in [0, C] and summing to 1. */
  alpha: number[]
  /** The upper bound C = 1/(νn). */
  C: number
  /** Offset: the decision function is f(x) = Σ αᵢ k(xᵢ, x) − ρ. */
  rho: number
  /** f at each training point. */
  f: number[]
  /** νn, the factor between libsvm's scale (omai's) and this one. */
  _scale: number
  _model: OneClassModel
}

/**
 * Train a one-class SVM with the Gaussian kernel exp(−γ‖x − y‖²), backed by omai-engine's SMO. omai (as libsvm and
 * scikit-learn) scales the dual weights and ρ by νn; they are divided back so the weights sum to 1 and lie in [0, C].
 */
export function trainOcSvm(x: Point[], nu: number, gamma: number): OcSvmFit {
  const n = x.length
  const scale = nu * n
  const model = oneClassSvm.with({ nu, gamma, tol: 1e-8 }).fit({ x })
  const alpha = new Array<number>(n).fill(0)
  model.params.supportIndex.forEach((i, j) => {
    alpha[i] = model.params.coef[j] / scale
  })
  return {
    alpha,
    C: 1 / scale,
    rho: model.params.rho / scale,
    f: toFlat(model.decisionFunction(x)).map((v) => v / scale),
    _scale: scale,
    _model: model,
  }
}

/** Evaluate the decision function f(at), backed by omai-engine. */
export function decision(fit: OcSvmFit, _x: Point[], _gamma: number, at: Point): number {
  return toFlat(fit._model.decisionFunction([at]))[0] / fit._scale
}

export type Shape = 'blob' | 'blobs' | 'ring' | 'banana'
type Rng = { uniform: () => number; normal: () => number }

export const N_INLIERS = 110
export const N_OUTLIERS = 6

/** N_INLIERS points of the chosen shape, then N_OUTLIERS points drawn uniformly over [−3.6, 3.6]². */
export function makeData(shape: Shape, g: Rng): Point[] {
  const pts: Point[] = []
  for (let i = 0; i < N_INLIERS; i++) {
    if (shape === 'blob') pts.push([0.8 * g.normal(), 0.8 * g.normal()])
    else if (shape === 'blobs') {
      const c = i % 2 === 0 ? -1.4 : 1.4
      pts.push([c + 0.5 * g.normal(), c + 0.5 * g.normal()])
    } else if (shape === 'ring') {
      const t = 2 * Math.PI * g.uniform()
      const r = 2 + 0.25 * g.normal()
      pts.push([r * Math.cos(t), r * Math.sin(t)])
    } else {
      // A crescent: an arc of the circle of radius 2.2 centred at (0, −1.6), thickest in the middle.
      const t = Math.PI * (0.15 + 0.7 * g.uniform())
      const r = 2.2 + 0.3 * Math.sin(t) * g.normal()
      pts.push([r * Math.cos(t), r * Math.sin(t) - 1.6])
    }
  }
  for (let i = 0; i < N_OUTLIERS; i++) pts.push([-3.6 + 7.2 * g.uniform(), -3.6 + 7.2 * g.uniform()])
  return pts
}

/**
 * The zero level set of a grid by marching squares (omai-engine's contourLines), as one polyline whose pieces are
 * separated by NaN points, which a line series draws as gaps. z[r][c] is the value at (xs[c], ys[r]).
 */
export function zeroContour(xs: number[], ys: number[], z: number[][]): { x: number[]; y: number[] } {
  const ox: number[] = []
  const oy: number[] = []
  for (const path of contourLines(z, 0, { x: xs, y: ys })) {
    for (const [px, py] of path) {
      ox.push(px)
      oy.push(py)
    }
    ox.push(NaN)
    oy.push(NaN)
  }
  return { x: ox, y: oy }
}
