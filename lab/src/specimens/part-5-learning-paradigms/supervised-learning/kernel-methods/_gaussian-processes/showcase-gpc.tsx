/**
 * Gaussian-process classification on two moons by Laplace and EP, on omai-engine: `gpClassifier` for the field and the
 * cut, `laplaceMarginal` / `epMarginal` for the evidence (and its gradient in the log hyperparameters), and the
 * hyperparameter fit as an `lbfgsAlgorithm` run on the negated evidence (a `customVjp` objective whose rule is that
 * gradient) whose iterates are played back.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { customVjp } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { epMarginal, gpClassifier, laplaceMarginal } from 'omai-engine/gp'
import { rbfKernel, scaleKernel, type Kernel } from 'omai-engine/kernels'
import { lbfgsAlgorithm } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { mul, tensor, toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { band, cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  Choice,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'

const f3 = (v: number) => (Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : String(v))
const grid = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
type P2 = [number, number]
type Method = 'laplace' | 'ep'

const DATA = generate(moons, { knobs: { n: 50, noise: 0.25 }, key: keyFromPath(0, 'showcase-gpc') })
const X = toArray(DATA.data.x) as number[][]
const LABELS = Array.from(toFlat(DATA.data.y as Parameters<typeof toFlat>[0]), (v) => (v > 0.5 ? 1 : 0))
const BOX = { x: [-1.8, 2.8] as P2, y: [-1.4, 1.9] as P2 }
const GX = grid(BOX.x[0], BOX.x[1], 46)
const GY = grid(BOX.y[0], BOX.y[1], 36)
const GRID = GY.flatMap((y) => GX.map((x) => [x, y]))
const CUT_POINTS = 90
/** The decision boundary is drawn within this distance of a training point. */
const BOUNDARY_REACH = 0.35
/** Per grid cell (row-major, as the field): whether a training point lies within BOUNDARY_REACH. */
const NEAR_DATA = GRID.map(([x = 0, y = 0]) => X.some(([a = 0, b = 0]) => Math.hypot(a - x, b - y) < BOUNDARY_REACH))

const METHODS = [
  { value: 'laplace' as const, label: 'Laplace' },
  { value: 'ep' as const, label: 'EP' },
]
const METHOD_NAME: Record<Method, string> = { laplace: 'Laplace', ep: 'EP' }
const ELL = { min: 0.05, max: 4 }
const VAR = { min: 0.3, max: 1000 }
const HYPERPRIOR_SD = 2

/** The RBF kernel with signal variance σ²; its theta is (log ℓ, log σ²). */
const kernelOf = (ell: number, variance: number): Kernel => scaleKernel(rbfKernel({ lengthScale: ell }), variance)

/**
 * The approximate log marginal likelihood and its gradient in theta. Both methods use the probit likelihood Φ(f), so
 * their evidences compare directly.
 */
const marginal = (method: Method, kernel: Kernel, theta?: readonly number[]) =>
  method === 'ep'
    ? epMarginal(kernel, X, LABELS, { theta: theta === undefined ? undefined : [...theta], tol: 1e-5 })
    : laplaceMarginal(kernel, X, LABELS, { likelihood: 'probit', theta: theta === undefined ? undefined : [...theta] })

// The evidence surface over (log₁₀ ℓ, log₁₀ σ²), per method, one approximation per cell, computed a row per slice.
const LOG_ELL = grid(-1, 0.6, 15)
const LOG_VAR = grid(-0.5, 3, 15)
const surfaces: Partial<Record<Method, number[][]>> = {}
function* evidenceSurface(method: Method): Generator<number, number[][]> {
  const cached = surfaces[method]
  if (cached) return cached
  const rows: number[][] = []
  for (const lv of LOG_VAR) {
    rows.push(LOG_ELL.map((le) => marginal(method, kernelOf(10 ** le, 10 ** lv)).value))
    yield rows.length / LOG_VAR.length
  }
  surfaces[method] = rows
  return rows
}

type FitStep = { ell: number; variance: number; logMarginal: number }

/**
 * Maximise the evidence (plus, with the hyperprior, a Gaussian log-prior of sd 2 on each log hyperparameter about its
 * start) by L-BFGS on theta = (log ℓ, log σ²), keeping every iterate.
 */
function fitPath(method: Method, ell: number, variance: number, hyperprior: boolean): FitStep[] {
  const start = [Math.log(ell), Math.log(variance)]
  const base = kernelOf(ell, variance)
  const s2 = HYPERPRIOR_SD ** 2
  let last: { key: string; value: number; gradient: number[]; logMarginal: number } | undefined
  const at = (theta: readonly number[]) => {
    const key = theta.join(',')
    if (last?.key === key) return last
    const m = marginal(method, base, theta)
    const prior = hyperprior ? theta.map((v, i) => (v - (start[i] ?? 0)) / s2) : theta.map(() => 0)
    const logPrior = hyperprior ? -0.5 * theta.reduce((s, v, i) => s + (v - (start[i] ?? 0)) ** 2 / s2, 0) : 0
    last = {
      key,
      value: m.value + logPrior,
      gradient: Array.from(m.gradient, (g, i) => g - (prior[i] ?? 0)),
      logMarginal: m.value,
    }
    return last
  }
  const objective = customVjp({
    name: 'gpcNegativeEvidence',
    forward: (x) => {
      const v = -at(Array.from(toFlat(x))).value
      return tensor(Number.isFinite(v) ? v : 1e25)
    },
    vjp: (g, [x]) => (x ? [mul(g, tensor(at(Array.from(toFlat(x))).gradient.map((v) => -v)))] : [null]),
  })
  const out: FitStep[] = []
  for (const { state } of iterate(lbfgsAlgorithm(objective, tensor(start), { maxIterations: 60 }), { maxSteps: 61 })) {
    const theta = Array.from(state.x)
    out.push({ ell: Math.exp(theta[0] ?? 0), variance: Math.exp(theta[1] ?? 0), logMarginal: at(theta).logMarginal })
  }
  return out
}

export function GpClassification() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'laplace' as Method,
    ell: 0.2,
    variance: 4,
    latent: false as boolean,
    boundary: true as boolean,
    hyperprior: true as boolean,
  })
  const { method, latent, hyperprior } = values
  // A fit's path, played; any hand change of the kernel, the method or the hyperprior leaves it.
  const [fit, setFit] = useState<FitStep[] | null>(null)
  const change = useCallback(
    (patch: Partial<typeof values>) => {
      setFit(null)
      set(patch)
    },
    [set],
  )
  const playback = usePlayback(Math.max(1, fit?.length ?? 1), { fps: 6 })
  const { pause, seek, play } = playback
  useEffect(() => {
    if (!fit) return
    pause()
    seek(0)
    play()
  }, [fit, pause, seek, play])
  const hp = fit ? (fit[Math.min(playback.frame, fit.length - 1)] ?? values) : values

  const kernel = useMemo(() => kernelOf(hp.ell, hp.variance), [hp.ell, hp.variance])
  const fitted = useMemo(() => {
    const model = gpClassifier.with({ kernel, method, likelihood: 'probit', optimise: false }).fit({ x: X, y: LABELS })
    const m = marginal(method, kernel)
    const v = latent ? toFlat(model.latent(GRID).mean) : toFlat(model.predictProba(GRID)).filter((_, i) => i % 2 === 1)
    const rows = (a: ArrayLike<number>) => GY.map((_, i) => Array.from(a).slice(i * GX.length, (i + 1) * GX.length))
    // The boundary is drawn only near the data: far from it π* is ½ everywhere and the ½ contour only traces noise.
    const informed = Array.from(v, (x, k) => (NEAR_DATA[k] ? x : Number.NaN))
    const steps = 'sweeps' in m ? m.sweeps : 'iterations' in m ? m.iterations : Number.NaN
    return { model, logMarginal: m.value, steps, field: rows(v), boundary: rows(informed) }
  }, [kernel, method, latent])
  const { model, field, boundary } = fitted

  // The evidence surface of the chosen method; Laplace's stands in while EP's is computed.
  const stages = useMemo(() => [{ name: 'evidence surface', run: () => evidenceSurface(method) }], [method])
  const surfaceJob = useJob<number[][]>({ stages, inputs: [stages] })
  const laplaceStages = useMemo(() => [{ name: 'Laplace surface', run: () => evidenceSurface('laplace') }], [])
  const laplaceJob = useJob<number[][]>({ stages: laplaceStages, inputs: [laplaceStages], active: method === 'ep' })
  const evidence =
    surfaceJob.phase === 'done' && surfaceJob.result
      ? surfaceJob.result
      : (surfaces.laplace ?? laplaceJob.result ?? null)

  // The cut: two draggable ends on the field; the latent band along it.
  const [cut, setCut] = useState<[P2, P2]>([
    [-1.2, 1.2],
    [2.2, -0.8],
  ])
  const along = useMemo(() => {
    const [a, b] = cut
    const s = grid(0, 1, CUT_POINTS)
    const pts = s.map((u) => [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])])
    const q = model.latent(pts)
    const mean = Array.from(toFlat(q.mean))
    const sd = Array.from(toFlat(q.variance), (v) => Math.sqrt(Math.max(v, 0)))
    const length = Math.hypot(b[0] - a[0], b[1] - a[1])
    return {
      s: s.map((u) => u * length),
      mean,
      upper: mean.map((m, i) => m + 2 * (sd[i] ?? 0)),
      lower: mean.map((m, i) => m - 2 * (sd[i] ?? 0)),
      prob: Array.from(toFlat(model.predictProba(pts)))
        .filter((_, i) => i % 2 === 1)
        .map((p) => 10 * p),
    }
  }, [model, cut])

  const fieldLayer = useMemo(
    () =>
      heatmap(field, {
        x: GX,
        y: GY,
        ramp: 'rdbu',
        range: latent ? [-6, 6] : [0, 1],
        centre: latent ? 0 : 0.5,
        label: latent ? 'f̄' : 'π*',
      }),
    [field, latent],
  )
  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          fieldLayer,
          ...(values.boundary
            ? [
                contours(boundary, {
                  x: GX,
                  y: GY,
                  levels: [latent ? 0 : 0.5],
                  colour: t.fg,
                  labels: false,
                  width: 1.5,
                }),
              ]
            : []),
          points(
            [0, 1].map((c) => ({
              name: `class ${c}`,
              x: X.filter((_, i) => LABELS[i] === c).map((r) => r[0] ?? 0),
              y: X.filter((_, i) => LABELS[i] === c).map((r) => r[1] ?? 0),
              colour: c === 1 ? t.tab3 : t.tab0,
              size: 7,
              symbol: c === 1 ? 'rect' : 'circle',
            })),
          ),
          lines([
            {
              name: 'line cut',
              x: [cut[0][0], cut[1][0]],
              y: [cut[0][1], cut[1][1]],
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: BOX.x }, y: { label: 'x₂', limits: BOX.y } },
      ),
    [fieldLayer, boundary, values.boundary, latent, cut, t],
  )
  const buildCut = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            { name: 'f̄ ± 2 sd', x: along.s, lower: along.lower, upper: along.upper, colour: t.tab4, opacity: 0.25 },
          ]),
          lines([
            { name: 'latent mean f̄', x: along.s, y: along.mean, colour: t.tab4 },
            { name: 'predictive π* (×10)', x: along.s, y: along.prob, colour: t.tab5, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'distance along the cut' }, y: { label: 'f̄ and 10·π*', limits: [-8, 10] } },
      ),
    [along, t],
  )
  const path = useMemo(() => {
    if (!fit) return null
    const upto = fit.slice(0, playback.frame + 1)
    return { x: upto.map((p) => Math.log10(p.ell)), y: upto.map((p) => Math.log10(p.variance)) }
  }, [fit, playback.frame])
  const evidenceLayer = useMemo(
    () => (evidence ? heatmap(evidence, { x: LOG_ELL, y: LOG_VAR, ramp: 'viridis', label: 'log evidence' }) : null),
    [evidence],
  )
  const buildEvidence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(evidenceLayer ? [evidenceLayer] : []),
          ...(path ? [lines([{ name: 'L-BFGS iterates', x: path.x, y: path.y, colour: t.tab1, markers: true }])] : []),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'log₁₀ ℓ', limits: [LOG_ELL[0] ?? -1, LOG_ELL.at(-1) ?? 0.6] },
          y: { label: 'log₁₀ σ²', limits: [LOG_VAR[0] ?? -0.5, LOG_VAR.at(-1) ?? 3] },
        },
      ),
    [evidenceLayer, path, t],
  )
  const surfaceStatus =
    surfaceJob.phase === 'done'
      ? 'complete'
      : `${Math.round(100 * surfaceJob.progress)}%${method === 'ep' ? ' (Laplace shown meanwhile)' : ''}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gaussian-process classification by Laplace and EP"
      purpose="The latent posterior's variance pulls the predictive probability π* towards ½ away from the data; the lengthscale sets how far each point's evidence reaches, and the approximate evidence picks it."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Choice
              label="1 · approximation"
              value={method}
              options={METHODS}
              onChange={(v) => change({ method: v })}
            />
            <NumberField
              label="2 · lengthscale ℓ"
              value={hp.ell}
              onChange={(v) => change({ ell: v })}
              min={ELL.min}
              max={ELL.max}
              step={0.01}
              log
            />
            <NumberField
              label="signal variance σ²"
              value={hp.variance}
              onChange={(v) => change({ variance: v })}
              min={VAR.min}
              max={VAR.max}
              step={0.1}
              log
            />
            <Toggle label="latent mean f̄ instead of π*" value={latent} onChange={(v) => set({ latent: v })} />
            <Toggle label="decision boundary" value={values.boundary} onChange={(v) => set({ boundary: v })} />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <Toggle
              label="weak hyperprior (log θ ~ N(start, 2²))"
              value={hyperprior}
              onChange={(v) => change({ hyperprior: v })}
            />
            <button
              type="button"
              className="rounded-md border px-2.5 py-1 text-sm hover:bg-muted"
              onClick={() => {
                set({ ell: hp.ell, variance: hp.variance })
                setFit(fitPath(method, hp.ell, hp.variance, hyperprior))
              }}
            >
              Fit hyperparameters (L-BFGS)
            </button>
          </div>
          {fit && <Player controller={playback} stamp={(k) => `L-BFGS step ${k} of ${fit.length - 1}`} />}
        </div>
      }
      playback={fit ? playback : undefined}
      readouts={[
        { label: `${METHOD_NAME[method]} log p(y | X, θ)`, value: f3(fitted.logMarginal) },
        { label: 'ℓ', value: f3(hp.ell) },
        { label: 'σ²', value: f3(hp.variance) },
        { label: method === 'ep' ? 'EP sweeps to convergence' : 'Newton steps to the mode', value: fitted.steps },
        { label: 'evidence surface', value: surfaceStatus },
      ]}
      caption="Left: 50 points from two noisy moons (omai moons; blue class 0, red class 1) over the predictive probability π*(x) (or the latent posterior mean f̄), from omai's gpClassifier with an RBF kernel and the probit likelihood, its posterior approximated by Laplace (Newton to the mode) or EP (moment-matched sites); the ink line is π* = ½, drawn within 0.35 of a training point (far from the data π* is ½ everywhere, so a boundary there means nothing). Drag the two ends of the dashed cut, and drag the round handle on the evidence surface to set (ℓ, σ²). Top right: along the cut, f̄ with ± 2 posterior sd (the band) and π* scaled by 10 (dashed): between and beyond the moons the band widens and π* falls back towards ½ even where f̄ does not. Bottom right: the chosen approximation's log marginal likelihood over log₁₀ ℓ and log₁₀ σ² (one fit per cell), the current hyperparameters (the handle) and, after “Fit hyperparameters”, the L-BFGS path, played as it climbs (by default with a weak Gaussian hyperprior on each log hyperparameter, sd 2 about its start, since on these nearly separable moons the evidence keeps rising with σ²); its gradient is the evidence's analytic gradient through the Gram matrix (implicitly through the Laplace mode, at the EP fixed point). EP's evidence is at or above Laplace's where σ² is large and the posterior skewed. A very short ℓ overfits each point, a long one underfits to a nearly linear boundary; the evidence peaks between."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[7fr_5fr]">
        <ResponsiveChart
          aspect={1.42}
          build={buildField}
          overlay={
            <DraggablePoints
              points={cut}
              constrain={chain(inBox(BOX.x, BOX.y))}
              colour={t.fg}
              labels={['cut start', 'cut end']}
              onChange={(next) =>
                setCut([
                  [clamp(next[0]?.[0] ?? 0, ...BOX.x), clamp(next[0]?.[1] ?? 0, ...BOX.y)],
                  [clamp(next[1]?.[0] ?? 0, ...BOX.x), clamp(next[1]?.[1] ?? 0, ...BOX.y)],
                ])
              }
            />
          }
        />
        <div className="flex flex-col gap-1">
          <ResponsiveChart aspect={1.6} build={buildCut} />
          <ResponsiveChart
            aspect={1.4}
            build={buildEvidence}
            overlay={
              <DraggablePoints
                points={[[Math.log10(hp.ell), Math.log10(hp.variance)]]}
                constrain={chain(
                  inBox([LOG_ELL[0] ?? -1, LOG_ELL.at(-1) ?? 0.6], [LOG_VAR[0] ?? -0.5, LOG_VAR.at(-1) ?? 3]),
                )}
                colour={t.fg}
                labels={['(ℓ, σ²)']}
                onChange={([p]) =>
                  p &&
                  change({ ell: clamp(10 ** p[0], ELL.min, ELL.max), variance: clamp(10 ** p[1], VAR.min, VAR.max) })
                }
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
