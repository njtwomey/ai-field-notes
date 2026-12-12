/**
 * A stream of sparse binary features for the AdaGrad and RMSProp note: feature j is present in an example with
 * probability π_j = min(1, 0.8 j^(−a)), so a few features are common and most are rare, and the target is linear in the
 * features plus Gaussian noise. A linear model ŷ = wᵀx is fitted one example at a time by an engine optimiser
 * (`sgd`, `adagrad`, `rmsprop`, with `inverseSqrtDecay` for SGD's decaying schedule), each update applied with
 * `applyUpdates`. The gradient of the squared error ½(wᵀx − y)² of one example is (wᵀx − y)x, written out because an
 * autodiff pass per example would cost more than the whole update. `sparseStream` stands in for a missing engine dataset
 * generator (`sparseFeatureRegression`, sketched in OMAI_ENGINE_GAPS.md under training-3).
 */
import { adagrad, applyUpdates, inverseSqrtDecay, rmsprop, sgd, type GradientTransformation } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'

export type SparseMethod = 'sgd' | 'adagrad' | 'rmsprop'
export type SgdSchedule = 'decay' | 'constant'

export const SPARSE_METHODS: { id: SparseMethod; label: string }[] = [
  { id: 'sgd', label: 'SGD' },
  { id: 'adagrad', label: 'AdaGrad' },
  { id: 'rmsprop', label: 'RMSProp' },
]

export interface StreamOptions {
  readonly features: number
  readonly examples: number
  readonly noise: number
  /** Exponent a of the frequency law π_j = min(1, 0.8 j^(−a)). */
  readonly exponent: number
  readonly seed: number
}

export interface SparseStream {
  /** One row per example: the indices of the features present (each with value 1). */
  readonly active: number[][]
  readonly targets: number[]
  /** The true weights, drawn from N(0, 1). */
  readonly wStar: number[]
  /** How many examples contain each feature. */
  readonly counts: number[]
}

export function sparseStream(o: StreamOptions): SparseStream {
  const gen = new Generator(keyFromPath(0, 7500, o.seed))
  const d = o.features
  const pi = Array.from({ length: d }, (_, j) => Math.min(1, 0.8 * (j + 1) ** -o.exponent))
  const wStar = Array.from(toFlat(gen.normal([d])), Number)
  const u = toFlat(gen.uniform([o.examples, d]))
  const eps = toFlat(gen.normal([o.examples]))
  const counts = new Array<number>(d).fill(0)
  const active: number[][] = []
  const targets: number[] = []
  for (let t = 0; t < o.examples; t++) {
    const row: number[] = []
    let y = o.noise * Number(eps[t])
    for (let j = 0; j < d; j++) {
      if (Number(u[t * d + j]) < (pi[j] ?? 0)) {
        row.push(j)
        y += wStar[j] ?? 0
        counts[j] = (counts[j] ?? 0) + 1
      }
    }
    active.push(row)
    targets.push(y)
  }
  return { active, targets, wStar, counts }
}

function optimiser(method: SparseMethod, eta: number, schedule: SgdSchedule): GradientTransformation {
  switch (method) {
    case 'sgd':
      return sgd({ learningRate: schedule === 'decay' ? inverseSqrtDecay(eta) : eta })
    case 'adagrad':
      return adagrad({ learningRate: eta, eps: 1e-8 })
    case 'rmsprop':
      return rmsprop({ learningRate: eta, decay: 0.9, eps: 1e-8 })
  }
}

/** One pass over the stream from w = 0; returns the final weights (NaN where the run diverged). */
export function fitStream(stream: SparseStream, method: SparseMethod, eta: number, schedule: SgdSchedule): number[] {
  const d = stream.wStar.length
  const transform = optimiser(method, eta, schedule)
  let params: Value = tensor(new Array<number>(d).fill(0))
  let state = transform.init(params)
  const g = new Array<number>(d).fill(0)
  for (let t = 0; t < stream.active.length; t++) {
    const w = toFlat(params)
    const row = stream.active[t] ?? []
    let residual = -(stream.targets[t] ?? 0)
    for (const j of row) residual += Number(w[j])
    if (!Number.isFinite(residual) || Math.abs(residual) > 1e6) return new Array<number>(d).fill(NaN)
    g.fill(0)
    for (const j of row) g[j] = residual
    const out = transform.update(tensor(g), state, params)
    state = out.state
    params = applyUpdates(params, out.updates) as Value
  }
  return Array.from(toFlat(params), Number)
}

/** |w_j − w*_j| for every feature. */
export function featureErrors(stream: SparseStream, w: number[]): number[] {
  return w.map((v, j) => Math.abs(v - (stream.wStar[j] ?? 0)))
}

/** The features split by frequency: the more frequent half and the rarer half (features are ordered by π_j). */
export function halves(errors: number[]): { frequent: number; rare: number } {
  const h = Math.floor(errors.length / 2)
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length)
  return { frequent: mean(errors.slice(0, h)), rare: mean(errors.slice(h)) }
}

/** Step sizes of the sweep: four per decade from 0.003 to 3. */
export const SWEEP_ETAS = Array.from({ length: 13 }, (_, i) => 0.003 * 10 ** (i / 4))

/** Mean error of the frequent and the rare half of the features after one pass, for each method and step size. */
export function sweepStream(
  stream: SparseStream,
  schedule: SgdSchedule,
): Record<SparseMethod, { frequent: number[]; rare: number[] }> {
  const out = {} as Record<SparseMethod, { frequent: number[]; rare: number[] }>
  for (const { id } of SPARSE_METHODS) {
    const frequent: number[] = []
    const rare: number[] = []
    for (const eta of SWEEP_ETAS) {
      const h = halves(featureErrors(stream, fitStream(stream, id, eta, schedule)))
      frequent.push(h.frequent)
      rare.push(h.rare)
    }
    out[id] = { frequent, rare }
  }
  return out
}
