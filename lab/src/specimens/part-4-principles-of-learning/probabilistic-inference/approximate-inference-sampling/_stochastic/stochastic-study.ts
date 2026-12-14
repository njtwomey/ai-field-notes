/**
 * The computations of the stochastic-inference specimens (./figures.tsx), on omai-engine/sampling: the targets and
 * their plotting coordinates, Gaussian conditionals for Gibbs blocks (composed from omai-engine/numerics/linalg), and
 * the studies that run in ./stochastic.worker.ts: a sweep of random-walk proposal scales, Gibbs chains, block Gibbs with
 * Rao–Blackwellisation, dual-averaging warmup, unadjusted against Metropolis-adjusted Langevin, Metropolis chains from
 * dispersed starts, and a bootstrap particle filter (omai-engine/dynamics).
 */
import { filtering } from 'omai-engine/dynamics'
import { chainDiagnostics, type ChainDiagnostics } from 'omai-engine/exposition'
import { cholesky, solve } from 'omai-engine/numerics/linalg'
import { foldIn, keyFromPath, normal, type Key } from 'omai-engine/random'
import {
  autocorrelation,
  banana,
  blockedGibbs,
  dualAveragingFinal,
  dualAveragingInit,
  dualAveragingUpdate,
  ess,
  hmcKernel,
  malaKernel,
  mcse,
  nealsFunnel,
  numericTarget,
  nutsKernel,
  parameterDraws,
  randomWalkMetropolis,
  rhat,
  sampleChains,
  ulaKernel,
  type GibbsBlock,
  type HMCState,
  type LogDensity,
  type MCMCKernel,
} from 'omai-engine/sampling'
import { histogram } from 'omai-engine/stats'
import { add, div, mul, square, sub, sum, toFlat, type Value } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

export type Box = { x: [number, number]; y: [number, number] }
export type P2 = [number, number]

/** Haario's banana with curvature 1 and unit scale: x ~ N(0, 1), y | x ~ N(x² − 1, 1). */
export const BANANA = banana({ curvature: 1, scale: 1 })
export const BANANA_BOX: Box = { x: [-3.5, 3.5], y: [-2.5, 8] }

/** A bivariate normal with unit variances and correlation ρ, with its gradient. */
export function correlatedGaussian(rho: number): LogDensity {
  const q = 1 - rho * rho
  const c = -Math.log(2 * Math.PI) - 0.5 * Math.log(q)
  return numericTarget(
    (x) => c - (0.5 * ((x[0] ?? 0) ** 2 - 2 * rho * (x[0] ?? 0) * (x[1] ?? 0) + (x[1] ?? 0) ** 2)) / q,
    2,
    {
      grad: (x) => [-((x[0] ?? 0) - rho * (x[1] ?? 0)) / q, -((x[1] ?? 0) - rho * (x[0] ?? 0)) / q],
    },
  )
}

// ── Targets drawn on a plane ────────────────────────────────────────────────────────────────────────────────────────

export type TargetName = 'banana' | 'correlated Gaussian' | 'funnel'
export const TARGET_NAMES: readonly TargetName[] = ['banana', 'correlated Gaussian', 'funnel']

export interface TargetSpec {
  readonly target: LogDensity
  readonly box: Box
  readonly axes: readonly [string, string]
  /** The sampler's position to plot coordinates, and back (Neal's funnel is sampled as (v, x), drawn x across). */
  readonly toPlot: (p: ArrayLike<number>) => P2
  readonly fromPlot: (q: P2) => number[]
  /** The default start, in plot coordinates. */
  readonly start: P2
}

const identity = {
  toPlot: (p: ArrayLike<number>): P2 => [p[0] ?? 0, p[1] ?? 0],
  fromPlot: (q: P2) => [q[0], q[1]],
}

const SPECS: Record<TargetName, TargetSpec> = {
  banana: { target: BANANA, box: BANANA_BOX, axes: ['θ₀', 'θ₁'], start: [-2, 4], ...identity },
  'correlated Gaussian': {
    target: correlatedGaussian(0.95),
    box: { x: [-3.5, 3.5], y: [-3.5, 3.5] },
    axes: ['θ₀', 'θ₁'],
    start: [-2.5, -1],
    ...identity,
  },
  // Neal's funnel: v ~ N(0, 3²) and x | v ~ N(0, e^v).
  funnel: {
    target: nealsFunnel(2),
    box: { x: [-7, 7], y: [-8, 8] },
    axes: ['x', 'v'],
    start: [2, 3],
    toPlot: (p) => [p[1] ?? 0, p[0] ?? 0],
    fromPlot: (q) => [q[1], q[0]],
  },
}

export const targetSpec = (name: TargetName): TargetSpec => SPECS[name]

/** The density exp(log π) on a grid of the plot, rows up the y axis. */
export function densityGrid(spec: Pick<TargetSpec, 'target' | 'box' | 'fromPlot'>, n = 90) {
  const lin = (lo: number, hi: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
  const x = lin(spec.box.x[0], spec.box.x[1])
  const y = lin(spec.box.y[0], spec.box.y[1])
  const z = y.map((yi) => x.map((xj) => Math.exp(spec.target.logDensity(spec.fromPlot([xj, yi])))))
  return { x, y, z }
}

// ── Gaussian conditionals ───────────────────────────────────────────────────────────────────────────────────────────

/**
 * A Gibbs block of a zero-mean Gaussian with covariance Σ: x_A | x_B ~ N(Σ_AB Σ_BB⁻¹ x_B, Σ_AA − Σ_AB Σ_BB⁻¹ Σ_BA),
 * with the conditional mean of the block (for Rao–Blackwellisation).
 */
export function gaussianBlock(cov: readonly (readonly number[])[], indices: readonly number[]) {
  const d = cov.length
  const A = [...indices]
  const B = Array.from({ length: d }, (_, i) => i).filter((i) => !A.includes(i))
  const pick = (rows: readonly number[], cols: readonly number[]) => rows.map((r) => cols.map((c) => cov[r]?.[c] ?? 0))
  // coef = Σ_AB Σ_BB⁻¹, |A| × |B|: the transpose of Σ_BB⁻¹ Σ_BA.
  const solved = B.length ? toFlat(solve(pick(B, B), pick(B, A))) : []
  const coef = A.map((_, i) => B.map((_, j) => solved[j * A.length + i] ?? 0))
  const condCov = A.map((r, i) =>
    A.map((c) => (cov[r]?.[c] ?? 0) - B.reduce((s, b, j) => s + (coef[i]?.[j] ?? 0) * (cov[b]?.[c] ?? 0), 0)),
  )
  const L = toFlat(cholesky(condCov))
  const mean = (x: ArrayLike<number>) => coef.map((row) => row.reduce((s, w, j) => s + w * (x[B[j] ?? 0] ?? 0), 0))
  const block: GibbsBlock = {
    indices: A,
    sample: (key: Key, x: Float64Array) => {
      const m = mean(x)
      const z = normal(key, [A.length]).data
      return m.map(
        (mu, i) => mu + A.reduce((s, _, k) => s + (k <= i ? (L[i * A.length + k] ?? 0) * (z[k] ?? 0) : 0), 0),
      )
    },
  }
  return { block, mean, rest: B }
}

/** The two conditionals of the bivariate normal with unit variances and correlation ρ. */
export function bivariateGibbs(rho: number): MCMCKernel {
  const cov = [
    [1, rho],
    [rho, 1],
  ]
  return blockedGibbs(2, [gaussianBlock(cov, [0]).block, gaussianBlock(cov, [1]).block], {
    target: correlatedGaussian(rho),
  })
}

/** Run a kernel from a start, keeping every position. */
export function runChain(kernel: MCMCKernel, start: ArrayLike<number>, steps: number, key: Key) {
  let state = kernel.init(start)
  const positions: number[][] = [Array.from(state.position)]
  let accepted = 0
  for (let i = 0; i < steps; i++) {
    const t = kernel.step(foldIn(key, i), state)
    state = t.state
    if (t.info.accepted) accepted++
    positions.push(Array.from(state.position))
  }
  return { positions, rate: steps > 0 ? accepted / steps : Number.NaN }
}

/** The integrated autocorrelation time of one chain: its length over its effective sample size (unsplit). */
export const iact = (x: readonly number[]) => x.length / ess(x, { method: 'identity' })

const columnsOf = (draws: Float64Array, chains: number, n: number) =>
  Array.from({ length: chains }, (_, c) => Array.from(draws.subarray(c * n, (c + 1) * n)))

/** A chain record of named quantities by chain, with bulk ESS and R̂ in its summary. */
function record(draws: Readonly<Record<string, number[][]>>): { record: ChainDiagnostics; rows: QuantityRow[] } {
  const rows = Object.entries(draws).map(([name, x]) => ({
    name,
    rhat: x.length > 1 ? rhat(x) : Number.NaN,
    ess: ess(x),
    draws: x.reduce((a, c) => a + c.length, 0),
  }))
  return { record: chainDiagnostics(draws, { summary: rows.map((r) => ({ site: r.name, ...r })) }), rows }
}

export interface QuantityRow {
  readonly name: string
  readonly rhat: number
  readonly ess: number
  readonly draws: number
}

// ── Studies ─────────────────────────────────────────────────────────────────────────────────────────────────────────

export const SCALES = Array.from(
  { length: 25 },
  (_, i) => 10 ** (Math.log10(0.03) + ((Math.log10(10) - Math.log10(0.03)) * i) / 24),
)
export const ACF_LAGS = 40
export const TRACE_SHOWN = 300
export const BLOCK_SAMPLERS = [
  { key: 'single', name: 'single-site {x₀}, {x₁}, {x₂}', partition: [[0], [1], [2]] },
  { key: 'block', name: 'block {x₀, x₁}, {x₂}', partition: [[0, 1], [2]] },
] as const
export const RESAMPLING: readonly filtering.Resampling[] = ['multinomial', 'systematic', 'stratified', 'residual']
export const PF_T = 60
export const H_GRID = Array.from({ length: 12 }, (_, i) => 0.05 + ((1.5 - 0.05) * i) / 11)
export const EDGES = Array.from({ length: 46 }, (_, i) => -4.5 + (9 * i) / 45)

export type StochasticJob =
  | { readonly kind: 'banana-sweep' }
  | { readonly kind: 'gibbs-chains'; readonly rho: number; readonly steps: number }
  | { readonly kind: 'block-gibbs'; readonly rho: number; readonly c: number; readonly steps: number }
  | {
      readonly kind: 'warmup'
      readonly target: TargetName
      readonly sampler: 'NUTS' | 'HMC'
      readonly L: number
      readonly eps0: number
      readonly delta: number
      readonly warmup: number
    }
  | { readonly kind: 'langevin'; readonly h: number }
  | { readonly kind: 'langevin-curve' }
  | { readonly kind: 'diagnostics'; readonly chains: number; readonly steps: number; readonly scale: number }
  | { readonly kind: 'particle'; readonly N: number; readonly scheme: filtering.Resampling; readonly threshold: number }

/** Acceptance rate and ESS per step of y over the proposal scales (one 2000-step chain each, from the mode). */
export function bananaSweep(progress: (f: number) => void) {
  const rate: number[] = []
  const essPerStep: number[] = []
  SCALES.forEach((s, i) => {
    const run = runChain(randomWalkMetropolis(BANANA, { scale: s }), [0, 0], 2000, keyFromPath(0, 'lab/mh-sweep', i))
    const y = run.positions.slice(1).map((p) => p[1] ?? 0)
    rate.push(run.rate)
    essPerStep.push(ess(y, { method: 'mean' }) / y.length)
    progress((i + 1) / SCALES.length)
  })
  return { rate, ess: essPerStep }
}

/** Four Gibbs chains from a circle of radius 3, as a chain record. */
export function gibbsChains(input: { rho: number; steps: number }) {
  const chains = sampleChains(bivariateGibbs(input.rho), {
    key: keyFromPath(0, 'lab/gibbs-chains'),
    numChains: 4,
    numDraws: input.steps,
    init: Array.from({ length: 4 }, (_, k) => [3 * Math.cos(k * 1.7), 3 * Math.sin(k * 1.7)]),
  })
  const n = input.steps
  return record({
    'x₀': columnsOf(Float64Array.from(toFlat(parameterDraws(chains, 0))), 4, n),
    'x₁': columnsOf(Float64Array.from(toFlat(parameterDraws(chains, 1))), 4, n),
  })
}

/** Single-site against block Gibbs on a trivariate Gaussian, with the Rao–Blackwellised MCSE of the mean of x₀. */
export function blockGibbs(input: { rho: number; c: number; steps: number }) {
  const cov = [
    [1, input.rho, input.c],
    [input.rho, 1, input.c],
    [input.c, input.c, 1],
  ]
  return BLOCK_SAMPLERS.map(({ key, name, partition }) => {
    const blocks = partition.map((p) => gaussianBlock(cov, p))
    const kernel = blockedGibbs(
      3,
      blocks.map((b) => b.block),
    )
    const chains = sampleChains(kernel, {
      key: keyFromPath(0, 'lab/block-gibbs', key),
      numChains: 4,
      numDraws: input.steps,
      init: Array.from({ length: 4 }, (_, k) => [3 * Math.cos(k * 1.7), 3 * Math.sin(k * 1.7), 0]),
    })
    const n = input.steps
    const flat = Float64Array.from(toFlat(chains.draws))
    const x0 = Array.from({ length: 4 }, (_, k) => Array.from({ length: n }, (_, i) => flat[(k * n + i) * 3] ?? 0))
    // E[x₀ | the coordinates outside x₀'s block] at every draw: a chain of its own.
    const own = blocks.find((b) => b.block.indices.includes(0)) ?? blocks[0]
    const at = own?.block.indices.indexOf(0) ?? 0
    const rb0 = Array.from({ length: 4 }, (_, k) =>
      Array.from({ length: n }, (_, i) => own?.mean(flat.subarray((k * n + i) * 3, (k * n + i) * 3 + 3))[at] ?? 0),
    )
    const first = x0[0] ?? []
    return {
      name,
      trace: first.slice(0, TRACE_SHOWN),
      acf: Array.from(toFlat(autocorrelation(first))).slice(0, ACF_LAGS + 1),
      ess: ess(x0),
      draws: 4 * n,
      mcse: mcse(x0),
      mcseRb: mcse(rb0),
    }
  })
}

/** Dual averaging of the step size over the warmup, then sampling at the averaged ε̄ (Hoffman and Gelman, §3.2). */
export function warmupRun(input: Extract<StochasticJob, { kind: 'warmup' }>, progress: (f: number) => void) {
  const t = targetSpec(input.target).target
  const make = (eps: number): MCMCKernel<HMCState> =>
    input.sampler === 'HMC'
      ? hmcKernel(t, { stepSize: eps, numIntegrationSteps: input.L })
      : nutsKernel(t, { stepSize: eps })
  const N = 2 * input.warmup
  const key = keyFromPath(0, 'lab/hmc-warmup')
  let da = dualAveragingInit(input.eps0)
  let eps = input.eps0
  let state = make(eps).init([0.5, 0.5])
  const stepSize: number[] = []
  const stepSizeBar: number[] = []
  const accept: number[] = []
  let divergent = 0
  for (let i = 0; i < N; i++) {
    const tr = make(eps).step(foldIn(key, i), state)
    state = tr.state
    stepSize.push(eps)
    accept.push(tr.info.acceptanceRate)
    if (tr.info.divergent) divergent++
    if (i < input.warmup) {
      da = dualAveragingUpdate(da, tr.info.acceptanceRate, { targetAcceptance: input.delta })
      eps = i === input.warmup - 1 ? dualAveragingFinal(da) : Math.exp(da.logStepSize)
    }
    stepSizeBar.push(dualAveragingFinal(da))
    if (i % 20 === 0) progress(i / N)
  }
  let s = 0
  const runningMean = accept.map((a, k) => (k < input.warmup ? (s += a) / (k + 1) : Number.NaN))
  const post = accept.slice(input.warmup)
  return {
    iteration: accept.map((_, k) => k + 1),
    stepSize,
    stepSizeBar,
    accept,
    runningMean,
    postMean: post.reduce((a, b) => a + b, 0) / Math.max(1, post.length),
    divergent,
  }
}

const STD_NORMAL = numericTarget((x) => -0.5 * (x[0] ?? 0) ** 2 - 0.5 * Math.log(2 * Math.PI), 1, {
  grad: (x) => [-(x[0] ?? 0)],
})

/** Two chains of ULA or MALA on N(0, 1) after 100 discarded steps, pooled. */
function langevinDraws(kind: 'ula' | 'mala', h: number, steps: number): Float64Array {
  const kernel = kind === 'ula' ? ulaKernel(STD_NORMAL, { stepSize: h }) : malaKernel(STD_NORMAL, { stepSize: h })
  const chains = sampleChains(kernel, {
    key: keyFromPath(0, 'lab/langevin', kind),
    numChains: 2,
    numDraws: steps,
    numWarmup: 100,
    init: [[0], [0]],
  })
  return Float64Array.from(toFlat(parameterDraws(chains, 0)))
}

const varianceOf = (x: ArrayLike<number>) => {
  let m = 0
  for (let i = 0; i < x.length; i++) m += x[i] ?? 0
  m /= x.length
  let v = 0
  for (let i = 0; i < x.length; i++) v += ((x[i] ?? 0) - m) ** 2
  return v / (x.length - 1)
}

export function langevin(h: number) {
  const ula = langevinDraws('ula', h, 10000)
  const mala = langevinDraws('mala', h, 10000)
  return { ula, mala, ulaVar: varianceOf(ula), malaVar: varianceOf(mala) }
}

export function langevinCurve(progress: (f: number) => void) {
  const u: number[] = []
  const m: number[] = []
  H_GRID.forEach((h, i) => {
    u.push(varianceOf(langevinDraws('ula', h, 4000)))
    m.push(varianceOf(langevinDraws('mala', h, 4000)))
    progress((i + 1) / H_GRID.length)
  })
  return { u, m }
}

/** Random-walk Metropolis chains on the banana from dispersed starts (x ~ N(0, 2²), y ~ N(3, 3²)), as a chain record. */
export function diagnostics(input: { chains: number; steps: number; scale: number }) {
  const starts = keyFromPath(0, 'lab/dispersed')
  const chains = sampleChains(randomWalkMetropolis(BANANA, { scale: input.scale }), {
    key: keyFromPath(0, 'lab/diagnostics'),
    numChains: input.chains,
    numDraws: input.steps,
    init: Array.from({ length: input.chains }, (_, k) => {
      const z = normal(foldIn(starts, k), [2]).data
      return [2 * (z[0] ?? 0), 3 + 3 * (z[1] ?? 0)]
    }),
  })
  const n = input.steps
  return record({
    x: columnsOf(Float64Array.from(toFlat(parameterDraws(chains, 0))), input.chains, n),
    y: columnsOf(Float64Array.from(toFlat(parameterDraws(chains, 1))), input.chains, n),
  })
}

/** The growth model's drift: x/2 + 25x/(1 + x²) + 8 cos(1.2 t). */
const drift = (x: number, t: number) => x / 2 + (25 * x) / (1 + x * x) + 8 * Math.cos(1.2 * t)

/** The nonlinear growth model's true states and observations y = x²/20 + N(0, 1), drawn once with a fixed key. */
export function growthWorld() {
  const key = keyFromPath(0, 'lab/growth-model')
  const xs: number[] = []
  const ys: number[] = []
  let x = Math.sqrt(5) * (normal(foldIn(key, 0), [1]).data[0] ?? 0)
  for (let t = 0; t < PF_T; t++) {
    if (t > 0) x = drift(x, t) + Math.sqrt(10) * (normal(foldIn(foldIn(key, 1), t), [1]).data[0] ?? 0)
    xs.push(x)
    ys.push((x * x) / 20 + (normal(foldIn(foldIn(key, 2), t), [1]).data[0] ?? 0))
  }
  return { xs, ys }
}

/** A bootstrap particle filter (omai-engine/dynamics) on the growth model, with up to 300 particles kept per step. */
export function particle(input: { N: number; scheme: filtering.Resampling; threshold: number }) {
  const world = growthWorld()
  const model = {
    initial: (key: Key, n: number): Value => mul(normal(key, [n, 1]), Math.sqrt(5)),
    // The first observation is of the initial state, so the transition into t = 0 keeps the particles.
    transition: (key: Key, x: Value, t: number): Value =>
      t === 0
        ? x
        : add(
            add(add(div(x, 2), div(mul(x, 25), add(square(x), 1))), 8 * Math.cos(1.2 * t)),
            mul(normal(key, x.shape), Math.sqrt(10)),
          ),
    logLikelihood: (z: Value, x: Value): Value =>
      sub(mul(sum(square(sub(z, div(square(x), 20))), -1), -0.5), 0.5 * Math.log(2 * Math.PI)),
  }
  const state = runAlgorithm(
    filtering.bootstrapParticleAlgorithm(
      model,
      world.ys.map((y) => [y]),
      { particles: input.N, resampling: input.scheme, essThreshold: input.threshold, key: keyFromPath(0, 'lab/pf') },
    ),
    { maxSteps: PF_T },
  ).state
  const every = Math.max(1, Math.floor(input.N / 300))
  const mean: number[] = []
  const sd: number[] = []
  const clouds: number[][] = []
  state.history.forEach((p, t) => {
    const x = toFlat(p)
    const w = state.weights[t] ?? new Float64Array(0)
    let m = 0
    for (let i = 0; i < x.length; i++) m += (w[i] ?? 0) * (x[i] ?? 0)
    let v = 0
    for (let i = 0; i < x.length; i++) v += (w[i] ?? 0) * ((x[i] ?? 0) - m) ** 2
    mean.push(m)
    sd.push(Math.sqrt(v))
    clouds.push(Array.from(x).filter((_, i) => i % every === 0))
  })
  // The ESS after weighting at each step, and whether the particles were resampled after it (before the next move).
  const essAfter = state.weights.map((w) => 1 / w.reduce((a, v) => a + v * v, 0))
  const resampledAfter = essAfter.map((_, t): number => (state.resampled[t + 1] ? 1 : 0))
  return {
    world,
    mean,
    sd,
    ess: essAfter,
    resampled: resampledAfter,
    logEvidence: state.logEvidence,
    clouds,
  }
}

/** The densities of a histogram over EDGES (omai-engine/stats), for drawing beside a curve. */
export function densityBars(x: ArrayLike<number>) {
  const counts = histogram(Array.from(x), { bins: EDGES }).counts
  const width = (EDGES[1] ?? 0) - (EDGES[0] ?? 0)
  return Array.from(toFlat(counts), (c) => c / (x.length * width))
}

export function runStudy(input: StochasticJob, progress: (f: number) => void) {
  switch (input.kind) {
    case 'banana-sweep':
      return bananaSweep(progress)
    case 'gibbs-chains':
      return gibbsChains(input)
    case 'block-gibbs':
      return blockGibbs(input)
    case 'warmup':
      return warmupRun(input, progress)
    case 'langevin':
      return langevin(input.h)
    case 'langevin-curve':
      return langevinCurve(progress)
    case 'diagnostics':
      return diagnostics(input)
    case 'particle':
      return particle(input)
  }
}

export type BananaSweep = ReturnType<typeof bananaSweep>
export type ChainRecord = ReturnType<typeof gibbsChains>
export type BlockGibbsResult = ReturnType<typeof blockGibbs>
export type WarmupResult = ReturnType<typeof warmupRun>
export type LangevinResult = ReturnType<typeof langevin>
export type LangevinCurve = ReturnType<typeof langevinCurve>
export type ParticleResult = ReturnType<typeof particle>
