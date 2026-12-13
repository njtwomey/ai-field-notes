import { useCallback, useEffect, useMemo, useState } from 'react'
import { curve } from 'omai-engine/datasets'
import { gpRegression, sparseBound, sparseGp, type SparseApproximation } from 'omai-engine/gp'
import { hyperparameters, rbfKernel, scaleKernel, withTheta, type Kernel } from 'omai-engine/kernels'
import { keyFromPath, permutation } from 'omai-engine/random'
import { tensor, toFlat } from 'omai-engine/tensor'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  ControlPanel,
  DraggablePoints,
  Equation,
  FigureFrame,
  NumberField,
  onSegment,
  Player,
  Readouts,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { f3 } from './incremental'

const RANGE: [number, number] = [0, 10]
const GRID_X = Array.from({ length: 201 }, (_, i) => RANGE[0] + ((RANGE[1] - RANGE[0]) * i) / 200)
const GRID_ROWS = GRID_X.map((x) => [x])
/** Where the inducing inputs are marked, just above the bottom of the data plot. */
const MARK_Y = -2.6
/** The kernel (σ_f² · RBF) and noise every run starts from (and holds, when growing without re-optimisation). */
const TEMPLATE: Kernel = scaleKernel(rbfKernel({ lengthScale: 1 }), 1)
const START_NOISE = 0.1
/** L-BFGS steps in "optimise all". */
const STEPS = 120
/** Candidate training inputs scored at each greedy step. */
const CANDIDATES = 60

const METHODS: { value: SparseApproximation; label: string }[] = [
  { value: 'vfe', label: 'VFE (Titsias)' },
  { value: 'fitc', label: 'FITC' },
  { value: 'dtc', label: 'DTC' },
  { value: 'sor', label: 'SoR' },
]
type Mode = 'grow' | 'optimise'
const MODES: { value: Mode; label: string }[] = [
  { value: 'grow', label: 'grow greedily' },
  { value: 'optimise', label: 'optimise all (L-BFGS)' },
]

/** One played state, as plain numbers. */
type Frame = {
  z: number[]
  /** Whether the last inducing input was added at this step (growth). */
  added: boolean
  objective: number
  exact: number
  theta: number[]
  noise: number
}

type Data = { x: number[][]; y: number[] }

/** The value of a kernel hyperparameter whose name ends with `name`. */
const hyper = (k: Kernel, name: string) => hyperparameters(k).find((h) => h.name.endsWith(name))?.value[0] ?? Number.NaN

/** The exact GP's log marginal likelihood at a kernel and noise (the sparse bound with Z = X). */
const exactEvidence = (k: Kernel, data: Data, noise: number) =>
  sparseBound('vfe', k, data.x, data.y, data.x, noise, 1e-9)

/** Every L-BFGS iterate of the sparse GP from Z evenly spaced on [0.5, 9.5], one frame per step. */
function* optimiseFrames(data: Data, method: SparseApproximation, m: number): Generator<number, Frame[]> {
  const z0 = Array.from({ length: m }, (_, i) => [0.5 + (9 * i) / Math.max(1, m - 1)])
  const session = sparseGp
    .with({ kernel: TEMPLATE, approximation: method, inducing: z0, noise: START_NOISE, maxIter: STEPS })
    .session(data, { mode: 'live', steps: STEPS })
  let done = 0
  while (true) {
    const slice = session.advance({ steps: 5 })
    done = slice.t
    if (slice.status !== undefined || slice.t >= STEPS) break
    yield (0.5 * done) / STEPS
  }
  const frames: Frame[] = []
  for (let t = 0; t <= done; t++) {
    const p = session.fittedAt(t).params
    const k = withTheta(TEMPLATE, p.theta)
    frames.push({
      z: p.z.map((r) => r[0]),
      added: false,
      objective: p.bound,
      exact: exactEvidence(k, data, p.noise),
      theta: p.theta,
      noise: p.noise,
    })
    if (t % 10 === 0) yield 0.5 + (0.5 * t) / Math.max(1, done)
  }
  return frames
}

/**
 * Greedy growth: from no inducing inputs, add at each step the one of CANDIDATES random training inputs that most raises
 * the objective (each candidate scored exactly), then optionally re-optimise the hyperparameters and Z by L-BFGS.
 */
function* growFrames(
  data: Data,
  method: SparseApproximation,
  maxM: number,
  reoptimise: number,
  seed: number,
): Generator<number, Frame[]> {
  const n = data.x.length
  // log ℓ = 0 and log σ_f² = 0: the template's kernel.
  let theta = [0, 0]
  let noise = START_NOISE
  let z: number[][] = []
  const used = new Set<number>()
  const frames: Frame[] = []
  for (let m = 1; m <= maxM; m++) {
    const k = withTheta(TEMPLATE, theta)
    const order = Array.from(toFlat(permutation(keyFromPath(0, 'lab/sparse-grow', seed, m), n)))
    const candidates = order.filter((i) => !used.has(i)).slice(0, CANDIDATES)
    let best = -1
    let bestValue = Number.NEGATIVE_INFINITY
    for (const i of candidates) {
      const value = sparseBound(method, k, data.x, data.y, [...z, data.x[i]], noise)
      if (value > bestValue) {
        bestValue = value
        best = i
      }
    }
    if (best < 0) break
    used.add(best)
    z = [...z, data.x[best]]
    let objective = bestValue
    if (reoptimise > 0) {
      const p = sparseGp
        .with({ kernel: withTheta(TEMPLATE, theta), approximation: method, inducing: z, noise, maxIter: reoptimise })
        .fit(data).params
      theta = p.theta
      noise = p.noise
      z = p.z
      objective = p.bound
    }
    frames.push({
      z: z.map((r) => r[0]),
      added: true,
      objective,
      exact: exactEvidence(withTheta(TEMPLATE, theta), data, noise),
      theta,
      noise,
    })
    yield m / maxM
  }
  return frames
}

/** The sparse GP at a frame's hyperparameters and inducing inputs z, its objective and the terms of the VFE bound. */
function sparseAt(frame: Frame, z: number[], data: Data, method: SparseApproximation) {
  const k = withTheta(TEMPLATE, frame.theta)
  const rows = z.map((u) => [u])
  const fitted = sparseGp
    .with({ kernel: k, approximation: method, inducing: rows, noise: frame.noise, optimise: false })
    .fit(data)
  const p = fitted.predictWithStd(GRID_ROWS)
  const mean = Array.from(toFlat(p.mean))
  const sd = Array.from(toFlat(p.std))
  // log N(y | 0, Q + σ²I) is the DTC objective; VFE subtracts the trace term from it.
  const fit = sparseBound('dtc', k, data.x, data.y, rows, frame.noise)
  return {
    objective: fitted.params.bound,
    fitTerm: fit,
    trace: fitted.params.bound - fit,
    mean,
    upper: mean.map((v, i) => v + 2 * sd[i]),
    lower: mean.map((v, i) => v - 2 * sd[i]),
  }
}

export function SparseGpShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams({
    n: 120,
    noise: 0.2,
    seed: 1,
    method: 'vfe' as SparseApproximation,
    mode: 'grow' as Mode,
    m: 8,
    maxM: 15,
    reoptimise: 0,
  })
  const { n, noise, seed, method, mode, m, maxM, reoptimise } = v

  const data = useMemo(() => {
    const d = curve(keyFromPath(0, 'lab/sparse-gp', seed), {
      fn: (x) => tensor(Array.from(toFlat(x), Math.sin)),
      range: RANGE,
      design: 'gapped',
      n,
      noise,
    }).data
    const xs = Array.from(toFlat(d.x))
    return { x: xs.map((u) => [u]), y: Array.from(toFlat(d.y)), xs }
  }, [n, noise, seed])

  // ── The run: every state of the L-BFGS fit or of the greedy growth, computed in slices ──
  const runKey = JSON.stringify([n, noise, seed, method, mode, mode === 'grow' ? [maxM, reoptimise] : m])
  const job = useJob<{ key: string; grow: boolean; frames: Frame[] }>({
    stages: [
      {
        name: 'run',
        run: function* () {
          const frames =
            mode === 'optimise'
              ? yield* optimiseFrames(data, method, m)
              : yield* growFrames(data, method, maxM, reoptimise, seed)
          return { key: runKey, grow: mode === 'grow', frames }
        },
      },
    ],
    inputs: [runKey, data],
  })
  const [last, setLast] = useState(job.result)
  if (job.result !== undefined && job.result !== last) setLast(job.result)
  const run = job.result ?? last
  const frames = run?.frames ?? []
  const grow = run?.grow ?? mode === 'grow'
  const playback = usePlayback(Math.max(1, frames.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const pos = Math.min(playback.frame, Math.max(0, frames.length - 1))
  const frame = frames[pos] ?? null

  // ── Inducing inputs dragged by hand at the shown step (cleared by any other change) ──
  const [dragged, setDragged] = useState<{ key: string; z: number[] } | null>(null)
  const dragKey = `${run?.key}|${pos}`
  const isDragged = dragged !== null && dragged.key === dragKey
  const z = useMemo(() => (isDragged ? dragged.z : (frame?.z ?? [])), [isDragged, dragged, frame])

  // ── The exact GP at the shown hyperparameters, and the sparse GP at the shown (or dragged) Z ──
  const exact = useMemo(() => {
    if (!frame) return null
    const k = withTheta(TEMPLATE, frame.theta)
    const p = gpRegression.with({ kernel: k, alpha: frame.noise, optimise: false }).fit(data).predictWithStd(GRID_ROWS)
    const mean = Array.from(toFlat(p.mean))
    const sd = Array.from(toFlat(p.std))
    return {
      logMarginal: frame.exact,
      mean,
      upper: mean.map((u, i) => u + 2 * sd[i]),
      lower: mean.map((u, i) => u - 2 * sd[i]),
    }
  }, [frame, data])
  const model = useMemo(
    () => (frame && z.length > 0 ? sparseAt(frame, z, data, method) : null),
    [frame, z, data, method],
  )
  const objective = model?.objective ?? Number.NaN
  const gap = (exact?.logMarginal ?? Number.NaN) - objective
  const kernel = frame ? withTheta(TEMPLATE, frame.theta) : null

  // ── Curves over the run: the objective, the exact evidence at the same hyperparameters, and the gap ──
  const series = useMemo(() => {
    const xs = frames.map((f, k) => (grow ? f.z.length : k))
    return {
      x: xs,
      objective: frames.map((f) => f.objective),
      exact: frames.map((f) => f.exact),
      gap: frames.map((f) => Math.max(f.exact - f.objective, 1e-3)),
    }
  }, [frames, grow])
  const at = series.x[pos] ?? 0
  const stepRange = useMemo(
    (): [number, number] => (series.x.length > 1 ? [series.x[0], series.x[series.x.length - 1]] : [0, 1]),
    [series.x],
  )
  const stepLabel = grow ? 'inducing inputs m' : 'L-BFGS step'
  const name = method === 'vfe' ? 'ELBO 𝓕' : `${method.toUpperCase()} log marginal`

  const buildData = useCallback(
    (fig: Figure) => {
      const newest = frame?.added && z.length ? [z[z.length - 1]] : []
      return cartesian(
        [
          points([{ name: 'data', x: data.xs, y: data.y, colour: t.muted, size: 4, opacity: 0.6 }]),
          ...(model
            ? [
                band([
                  {
                    name: 'sparse ± 2 sd',
                    x: GRID_X,
                    lower: model.lower,
                    upper: model.upper,
                    colour: slot(t, 0),
                    opacity: 0.2,
                  },
                ]),
              ]
            : []),
          lines([
            ...(exact
              ? [
                  {
                    name: 'exact GP mean',
                    x: GRID_X,
                    y: exact.mean,
                    colour: t.fg,
                    dash: 'dashed' as const,
                    width: 1.5,
                  },
                  {
                    name: 'exact ± 2 sd',
                    x: GRID_X,
                    y: exact.upper,
                    colour: t.fg,
                    dash: 'dashed' as const,
                    width: 0.8,
                  },
                  {
                    name: 'exact ± 2 sd',
                    x: GRID_X,
                    y: exact.lower,
                    colour: t.fg,
                    dash: 'dashed' as const,
                    width: 0.8,
                  },
                ]
              : []),
            ...(model ? [{ name: 'sparse mean', x: GRID_X, y: model.mean, colour: slot(t, 0) }] : []),
          ]),
          ...(z.length
            ? [points([{ name: 'inducing inputs Z', x: z, y: z.map(() => MARK_Y), colour: slot(t, 1), size: 8 }])]
            : []),
          ...(grow && newest.length
            ? [points([{ name: 'just added', x: newest, y: [MARK_Y], colour: t.fg, symbol: 'emptyCircle', size: 16 }])]
            : []),
        ],
        { figure: fig, x: { label: 'x', limits: RANGE }, y: { label: 'y', limits: [-3, 3] } },
      )
    },
    [t, data, model, exact, z, frame, grow],
  )
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name, x: series.x, y: series.objective, colour: slot(t, 0), markers: grow },
            { name: 'exact log p(y)', x: series.x, y: series.exact, colour: t.fg, dash: 'dashed' },
          ]),
          points([{ name: 'shown', x: [at], y: [objective], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: stepLabel, limits: stepRange }, y: { label: 'nats' } },
      ),
    [t, series, at, objective, name, grow, stepLabel, stepRange],
  )
  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'gap', x: series.x, y: series.gap, colour: slot(t, 2), markers: grow }]),
          points([{ name: 'shown', x: [at], y: [Math.max(gap, 1e-3)], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: stepLabel, limits: stepRange },
          y: { label: 'exact − approximate (nats)', scale: 'log', limits: { kind: 'auto' } },
        },
      ),
    [t, series, at, gap, grow, stepLabel, stepRange],
  )

  const Q = String.raw`\mathbf Q_{nn} = \mathbf K_{nm}\mathbf K_{mm}^{-1}\mathbf K_{mn}`
  const equation =
    method === 'vfe' ? (
      <Equation>
        {tex`\begin{aligned} &${Q}, \quad \mathcal F = \log\mathcal N(\mathbf y \mid \mathbf 0, \mathbf Q_{nn} + \sigma^2\mathbf I) - \tfrac{1}{2\sigma^2}\operatorname{tr}(\mathbf K_{nn} - \mathbf Q_{nn}) = ${live(model?.fitTerm ?? Number.NaN, { digits: 4 })} + (${live(model?.trace ?? Number.NaN, { digits: 3 })}) \\ &= ${live(objective, { digits: 4, strong: true })}, \qquad \log p(\mathbf y) - \mathcal F = \mathrm{KL}\big[q(\mathbf f, \mathbf u) \,\|\, p(\mathbf f, \mathbf u \mid \mathbf y)\big] = ${live(gap, { digits: 3 })} \end{aligned}`}
      </Equation>
    ) : (
      <Equation>
        {tex`\begin{aligned} &${Q}, \quad \log q(\mathbf y) = \log\mathcal N(\mathbf y \mid \mathbf 0, ${method === 'fitc' ? String.raw`\mathbf Q_{nn} + \operatorname{diag}(\mathbf K_{nn} - \mathbf Q_{nn}) + \sigma^2\mathbf I` : String.raw`\mathbf Q_{nn} + \sigma^2\mathbf I`}) = ${live(objective, { digits: 4, strong: true })}, \\ & \log p(\mathbf y) - \log q(\mathbf y) = ${live(gap, { digits: 3 })} \end{aligned}`}
      </Equation>
    )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sparse GPs, inducing point by inducing point"
      purpose="A sparse GP sees the data only through its m inducing inputs: grown greedily or optimised by L-BFGS, they settle where the data are dense and informative, and the gap to the exact GP's evidence closes."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <NumberField label="n" value={n} onChange={(x) => set({ n: x })} min={20} max={300} step={1} integer />
            <NumberField
              label="noise sd"
              value={noise}
              onChange={(x) => set({ noise: x })}
              min={0.02}
              max={0.6}
              step={0.01}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={1}
              max={999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · approximation and fit" columns={4}>
            <Select label="method" value={method} options={METHODS} onChange={(x) => set({ method: x })} />
            <Select label="mode" value={mode} options={MODES} onChange={(x) => set({ mode: x })} />
            {mode === 'optimise' ? (
              <NumberField
                label="inducing inputs m"
                value={m}
                onChange={(x) => set({ m: x })}
                min={2}
                max={30}
                step={1}
                integer
              />
            ) : (
              <>
                <NumberField
                  label="grow to m"
                  value={maxM}
                  onChange={(x) => set({ maxM: x })}
                  min={2}
                  max={40}
                  step={1}
                  integer
                />
                <NumberField
                  label="L-BFGS steps per addition"
                  value={reoptimise}
                  onChange={(x) => set({ reoptimise: x })}
                  min={0}
                  max={500}
                  step={1}
                  integer
                  ladder={[0, 3, 10]}
                />
              </>
            )}
          </ControlPanel>
          <ControlPanel title="3 · play">
            <Player controller={playback} stamp={(p) => (grow ? `m = ${frames[p]?.z.length ?? '…'}` : `step ${p}`)} />
          </ControlPanel>
        </div>
      }
      caption={`${n} noisy observations of sin x on [0, 10] with a gap in the inputs (omai-engine’s curve, design “gapped”). Top: the sparse GP’s mean ± 2 sd (blue band) against the exact GP with the same hyperparameters (ink, dashed), and the inducing inputs Z as markers along the bottom, the one just added ringed in ink. “Grow greedily” starts from no inducing inputs and adds, at each step, the one of ${CANDIDATES} candidate training inputs that most raises the objective (each candidate scored exactly with sparseBound); with L-BFGS steps per addition the hyperparameters and Z are then re-optimised (sparseGp). “Optimise all” starts Z evenly spaced (some in the gap) and plays L-BFGS-B on the kernel's log hyperparameters, log σ² and Z together (omai-engine’s sparseGp, one iteration per step). Bottom left: the objective (VFE's ELBO 𝓕, otherwise the approximation's log marginal likelihood) and the exact log marginal likelihood at the same hyperparameters (ink, dashed). Bottom right: their gap on a log scale; for VFE it is KL(q ‖ p) ≥ 0 and it never grows as Z grows. FITC's and DTC's objectives are not bounds and can exceed the exact evidence (the gap is then drawn at its floor, 10⁻³). Drag an inducing input's marker to move it at the shown step; the play or any other change returns to the run.`}
    >
      <div className="flex flex-col gap-3">
        {equation}
        <div className={job.phase === 'running' ? 'opacity-60' : ''}>
          <ResponsiveChart
            aspect={720 / 290}
            narrowAspect={1.3}
            build={buildData}
            overlay={
              z.length ? (
                <DraggablePoints
                  points={z.map((u) => [u, MARK_Y] as [number, number])}
                  constrain={onSegment([RANGE[0], MARK_Y], [RANGE[1], MARK_Y])}
                  colour={slot(t, 1)}
                  onChange={(ps) => setDragged({ key: dragKey, z: ps.map((p) => p[0]) })}
                />
              ) : undefined
            }
          />
        </div>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={360 / 220} build={buildObjective} />
          <ResponsiveChart aspect={360 / 220} build={buildGap} />
        </div>
        <div className="flex flex-wrap gap-x-8 gap-y-2">
          <div className="flex flex-col gap-1">
            <div className="text-xs font-medium text-muted-foreground">at this step</div>
            <Readouts
              items={[
                { label: 'm', value: String(z.length) },
                { label: name, value: f3(objective) },
                { label: 'exact log p(y)', value: f3(exact?.logMarginal ?? Number.NaN) },
                { label: method === 'vfe' ? 'gap = KL' : 'gap', value: f3(gap) },
                ...(isDragged ? [{ label: 'Z', value: 'dragged by hand' }] : []),
              ]}
            />
          </div>
          <div className="flex flex-col gap-1">
            <div className="text-xs font-medium text-muted-foreground">hyperparameters</div>
            <Readouts
              items={[
                { label: 'ℓ', value: f3(kernel ? hyper(kernel, 'lengthScale') : Number.NaN) },
                { label: 'σ_f²', value: f3(kernel ? hyper(kernel, 'outputScale') : Number.NaN) },
                { label: 'σ²', value: f3(frame?.noise ?? Number.NaN) },
                ...(job.phase === 'running'
                  ? [{ label: 'run', value: `computing… ${Math.round(100 * job.progress)}%` }]
                  : []),
                ...(job.phase === 'error' ? [{ label: 'run', value: `failed: ${String(job.error)}` }] : []),
              ]}
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
