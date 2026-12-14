import { useCallback, useMemo } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { asGenerated, withCorrelatedFeatures, xy } from 'omai-engine/data'
import { filterFactors, landweberAlgorithm, spectralData, tikhonovPath } from 'omai-engine/numerics/inverse'
import { norm } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import { iterate } from 'omai-engine/trace'
import { add, item, matmul, sub, tensor, toFlat, zeros } from 'omai-engine/tensor'
import { useLastResult } from '../../_shared/figureHooks'

const P = 20
const N = 40
const T = 5000
const SMOOTH = Array.from({ length: P }, (_, j) => Math.sin((Math.PI * (j + 1)) / (P + 1)))
/** The steps the player visits: 0, then about 120 log-spaced steps up to T. */
const STEPS = [
  0,
  ...new Set(Array.from({ length: 121 }, (_, i) => Math.max(1, Math.round(10 ** ((i * Math.log10(T)) / 120))))),
]

const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

/**
 * n rows of d standard-normal features, AR(1)-correlated along the feature index (corr(x_j, x_k) = ρ^|j − k|, by
 * `withCorrelatedFeatures`), and targets y = Xw + σε with ε ~ N(0, 1).
 */
function linearRegressionData(key: Key, n: number, weights: readonly number[], noise: number, correlation: number) {
  const g = new Generator(key)
  const raw = g.normal([n, weights.length])
  const x = withCorrelatedFeatures(asGenerated(xy(raw, zeros([n]))), { rho: correlation }).data.x
  const y = add(matmul(x, tensor(weights)), g.normal([n], 0, noise))
  return { x, y }
}

/** What the run gives the figure: Landweber's and Tikhonov's filter factors and errors at each visited step. */
interface Study {
  readonly omega: number
  readonly singular: number[]
  readonly landweber: number[][]
  readonly tikhonov: number[][]
  readonly error: number[]
  readonly residual: number[]
  readonly tikhonovError: number[]
  readonly lambdas: number[]
  readonly delta: number
  readonly stop: number
}

/**
 * Landweber's iterates (`landweberAlgorithm`, step ω = 1/d₁²) for T steps, kept at the visited steps, with the filter
 * factors 1 − (1 − ωdⱼ²)^k, against Tikhonov at λ = 1/(ωk) (`tikhonovPath`, `filterFactors`). A generator: it yields
 * the fraction done, so the page stays responsive while it runs.
 */
function* study(noise: number, correlation: number, seed: number) {
  const data = linearRegressionData(keyFromPath(0, 'landweber', seed, 'train'), N, SMOOTH, noise, correlation)
  const spectral = spectralData(data.x, data.y)
  const singular = Array.from(toFlat(spectral.s))
  const omega = 1 / singular[0] ** 2
  const wanted = new Set(STEPS)
  const error: number[] = []
  const residual: number[] = []
  let k = 0
  for (const { state } of iterate(landweberAlgorithm(data.x, data.y, { omega, xTrue: SMOOTH }), { maxSteps: T })) {
    if (wanted.has(k)) {
      error.push(state.error)
      residual.push(state.residualNorm)
    }
    k += 1
    if (k % 200 === 0) yield k / T
  }
  // Landweber's filter factors after k steps, 1 − (1 − ωdⱼ²)^k (the engine's filterFactors has Tikhonov's and TSVD's).
  const landweber = STEPS.map((s) => singular.map((d) => 1 - (1 - omega * d * d) ** s))
  // At step 0 nothing is fitted, which Tikhonov matches only as λ → ∞.
  const lambdas = STEPS.map((s) => (s === 0 ? 1e12 : 1 / (omega * s)))
  // Tikhonov on omai, whose parameter multiplies ‖w‖ (λ²‖w‖² in Hansen's form), so it is √λ here.
  const truth = tensor(SMOOTH)
  const path = tikhonovPath(spectral, data.y, lambdas.map(Math.sqrt))
  const tikhonovError = path.map((p) => item(norm(sub(p.x, truth))))
  const delta = noise * Math.sqrt(N)
  const stop = residual.findIndex((v) => v <= delta)
  const result: Study = {
    omega,
    singular,
    landweber,
    tikhonov: lambdas.map((l) => Array.from(toFlat(filterFactors(singular, Math.sqrt(l))))),
    error,
    residual,
    tikhonovError,
    lambdas,
    delta,
    stop,
  }
  return result
}

const EMPTY: Study = {
  omega: NaN,
  singular: [],
  landweber: STEPS.map(() => []),
  tikhonov: STEPS.map(() => []),
  error: STEPS.map(() => NaN),
  residual: STEPS.map(() => NaN),
  tikhonovError: STEPS.map(() => NaN),
  lambdas: STEPS.map(() => NaN),
  delta: NaN,
  stop: -1,
}

/**
 * Landweber iteration on a correlated regression: its filter factors at step k beside Tikhonov's at λ = 1/(ωk), and
 * the semiconvergence of the error, with the discrepancy-principle stop.
 */
export function LandweberAgainstTikhonov() {
  const { values: state, set } = useParams({ noise: 1, correlation: 0.95, seed: 1 })
  const { noise, correlation, seed } = state
  const playback = usePlayback(STEPS.length, { fps: 60 })

  const stages = useMemo(
    () => [{ name: 'iterating', run: () => study(noise, correlation, seed) }],
    [noise, correlation, seed],
  )
  const job = useJob<Study>({ stages, inputs: [noise, correlation, seed] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined) ?? EMPTY
  const stale = job.phase === 'running'
  const i = Math.min(playback.frame, STEPS.length - 1)
  const bestStep = useMemo(() => r.error.reduce((b, v, j) => (v < r.error[b] ? j : b), 0), [r])
  const bestTikhonov = useMemo(() => Math.min(...r.tikhonovError), [r])
  const later = STEPS.slice(1)

  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildFilters = useCallback(
    (fig: Figure) =>
      cartesian(
        r.singular.length === 0
          ? []
          : [
              lines([
                {
                  name: 'Landweber',
                  x: r.singular,
                  y: r.landweber[i],
                  colour: t.tab0,
                  width: 2,
                  markers: true,
                  opacity,
                },
                {
                  name: 'Tikhonov, $\\lambda = 1/(\\omega k)$',
                  x: r.singular,
                  y: r.tikhonov[i],
                  colour: t.tab1,
                  width: 2,
                  dash: 'dashed',
                  markers: true,
                  opacity,
                },
              ]),
            ],
        {
          figure: fig,
          x: { label: 'singular value $d_j$', scale: 'log' },
          y: { label: 'filter factor $\\varphi_j$', limits: [0, 1.05] },
        },
      ),
    [r, i, opacity, t],
  )
  const buildNorms = useCallback(
    (fig: Figure) =>
      cartesian(
        r.singular.length === 0
          ? []
          : [
              lines([
                { name: 'error $\\|w_k - w^*\\|$', x: later, y: r.error.slice(1), colour: t.fg, width: 2, opacity },
                {
                  name: 'Tikhonov error',
                  x: later,
                  y: r.tikhonovError.slice(1),
                  colour: t.tab1,
                  width: 2,
                  dash: 'dashed',
                  opacity,
                },
                {
                  name: 'residual $\\|y - Xw_k\\|$',
                  x: later,
                  y: r.residual.slice(1),
                  colour: t.tab2,
                  width: 2,
                  opacity,
                },
              ]),
              referenceLines(
                { y: [{ value: r.delta, label: '$\\delta = \\sigma\\sqrt{n}$' }] },
                { colour: t.muted, dash: 'dashed' },
              ),
              ...(r.stop > 0
                ? [
                    referenceLines(
                      { x: [{ value: STEPS[r.stop], label: 'discrepancy stop' }] },
                      { colour: t.tab2, dash: 'dashed' },
                    ),
                  ]
                : []),
              ...(i > 0
                ? [
                    referenceLines(
                      { x: [{ value: STEPS[i], label: `$k$ = ${STEPS[i]}` }] },
                      { colour: t.fg, dash: 'solid' },
                    ),
                  ]
                : []),
            ],
        {
          figure: fig,
          x: { label: 'step $k$', scale: 'log', limits: [1, T] },
          y: { label: 'norm', scale: 'log' },
        },
      ),
    [r, i, later, opacity, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Landweber iteration filters like Tikhonov"
      caption={`Landweber iteration (gradient descent with step $\\omega = 1/d_1^2$) from zero on ${N} rows of ${P} standard-normal predictors, neighbours correlated $\\rho$, with smooth true coefficients $\\sin(\\pi j/21)$ and noise $\\sigma$. Left: the filter factor of each singular direction after $k$ steps, $1 - (1 - \\omega d_j^2)^k$ (blue), beside Tikhonov's $d_j^2/(d_j^2 + \\lambda)$ at $\\lambda = 1/(\\omega k)$ (orange, dashed). Right: the error $\\|w_k - w^*\\|$ (ink) falls and then rises (semiconvergence) while the residual $\\|y - Xw_k\\|$ (green) falls throughout; orange, dashed, the error of Tikhonov at $\\lambda = 1/(\\omega k)$. The discrepancy principle stops at the first step whose residual is below $\\delta = \\sigma\\sqrt{n}$ (green dashed line). Play the steps to watch the weak directions being fitted.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.25}
            max={3}
            step={0.25}
          />
          <NumberField
            label="neighbour correlation $\rho$"
            value={correlation}
            onChange={(v) => set({ correlation: v })}
            min={0}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="data set (seed)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            ladder={[1, 2, 3]}
          />
        </>
      }
      readouts={[
        { label: 'step $k$', value: String(STEPS[i]) },
        { label: 'matching $\\lambda = 1/(\\omega k)$', value: STEPS[i] === 0 ? '∞' : fmt(r.lambdas[i]) },
        { label: 'error at $k$', value: fmt(r.error[i]) },
        { label: 'best step', value: `k = ${STEPS[bestStep]}, error ${fmt(r.error[bestStep])}` },
        {
          label: 'discrepancy stop',
          value: r.stop < 0 ? 'not reached' : `k = ${STEPS[r.stop]}, error ${fmt(r.error[r.stop])}`,
        },
        { label: 'best Tikhonov error on the grid', value: fmt(bestTikhonov) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `step ${STEPS[Math.min(f, STEPS.length - 1)]}`} />
        </div>
        {job.phase === 'running' && (
          <div className="text-xs text-muted-foreground">iterating… {Math.round(100 * job.progress)}%</div>
        )}
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildFilters} />
          <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildNorms} />
        </div>
      </div>
    </FigureFrame>
  )
}
