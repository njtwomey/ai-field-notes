/**
 * Showcase: mixture of experts. Linear or MLP experts behind a softmax, top-k, noisy top-k, Switch, expert-choice or
 * hierarchical gate, trained in the page's worker (`moe-run.ts`) by EM (omai-engine's mixtureOfExpertsAlgorithm) or
 * by Adam or L-BFGS with omai-engine's load-balancing and router z losses, on regime data whose true regimes score the
 * gate (`regimes.ts`). The panels evaluate the checkpoint chosen on the player on a grid with `moeFit`.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { slot } from '@lab/kit/plot/data'
import { bars, cartesian, contours, heatmap, lines, points, referenceLines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import {
  moeFit,
  problemOf,
  type ExpertKind,
  type GateKind,
  type Method,
  type MoeRun,
  type MoeRunInput,
  type Objective,
} from './moe-run'
import { regimeData, SETS, type SetName } from './regimes'

const createWorker = () => new Worker(new URL('./moe.worker.ts', import.meta.url), { type: 'module' })

const SET_OPTIONS = (Object.keys(SETS) as SetName[]).map((value) => ({ value, label: SETS[value].label }))
const GATES: { value: GateKind; label: string }[] = [
  { value: 'softmax', label: 'softmax (dense)' },
  { value: 'top-k', label: 'top-k' },
  { value: 'noisy-top-k', label: 'noisy top-k' },
  { value: 'switch', label: 'Switch (top-1)' },
  { value: 'expert-choice', label: 'expert choice' },
  { value: 'hierarchical', label: 'hierarchical (2 groups)' },
]
const CAPACITY = [
  { value: 0, label: '∞ (no dropping)' },
  { value: 2, label: '2' },
  { value: 1.25, label: '1.25' },
  { value: 1, label: '1' },
  { value: 0.75, label: '0.75' },
]
const EXPERTS: { value: ExpertKind; label: string }[] = [
  { value: 'linear', label: 'linear' },
  { value: 'mlp', label: 'MLP (16 tanh units)' },
]
const OBJECTIVES: { value: Objective; label: string }[] = [
  { value: 'mixture', label: 'mixture likelihood (classic)' },
  { value: 'blend', label: 'blended output (sparse layer)' },
]
const METHODS: { value: Method; label: string }[] = [
  { value: 'em', label: 'EM' },
  { value: 'adam', label: 'Adam' },
  { value: 'lbfgs', label: 'L-BFGS (full batch)' },
]
const sparse = (g: GateKind) => g === 'top-k' || g === 'noisy-top-k' || g === 'switch' || g === 'expert-choice'

/** The controls a preset sets before it trains. */
type Values = {
  dataset: SetName
  expert: ExpertKind
  experts: number
  objective: Objective
  gate: GateKind
  k: number
  temperature: number
  capacity: number
  method: Method
  emSteps: number
  adamSteps: number
  memory: number
  stepSize: number
  balance: number
  z: number
  seed: number
}
const PRESETS: Record<string, { label: string; values: Partial<Values> }> = {
  em: {
    label: 'EM on piecewise linear',
    values: {
      dataset: 'piecewise',
      expert: 'linear',
      experts: 3,
      objective: 'mixture',
      gate: 'softmax',
      temperature: 1,
      capacity: 0,
      method: 'em',
      emSteps: 40,
      seed: 0,
    },
  },
  balanced: {
    label: 'top-2 with balancing on the checkerboard',
    values: {
      dataset: 'checkerboard',
      expert: 'linear',
      experts: 4,
      objective: 'mixture',
      gate: 'top-k',
      k: 2,
      temperature: 1,
      capacity: 0,
      method: 'adam',
      balance: 0.1,
      z: 0,
      adamSteps: 600,
      stepSize: 0.03,
      seed: 1,
    },
  },
  collapse: {
    label: 'expert collapse (Switch, α = 0)',
    values: {
      dataset: 'quadrants',
      expert: 'linear',
      experts: 8,
      objective: 'blend',
      gate: 'switch',
      temperature: 1,
      capacity: 0,
      method: 'adam',
      balance: 0,
      z: 0,
      adamSteps: 400,
      stepSize: 0.03,
      seed: 2,
    },
  },
}

const fmt = (v: number | undefined, digits = 3) =>
  v === undefined || !Number.isFinite(v) ? '—' : Number(v.toPrecision(digits)).toString()
const GRID_1D = 200
const GRID_2D = 56

/** The evaluation grid over the data's box: rows [M][d] and the axes. */
function gridOf(lower: readonly number[], upper: readonly number[]) {
  if (lower.length === 1) {
    const xs = Array.from(
      { length: GRID_1D },
      (_, i) => (lower[0] ?? 0) + (((upper[0] ?? 0) - (lower[0] ?? 0)) * i) / (GRID_1D - 1),
    )
    return { dims: 1 as const, xs, ys: [] as number[], rows: xs.map((x) => [x]) }
  }
  const xs = Array.from(
    { length: GRID_2D },
    (_, j) => (lower[0] ?? 0) + ((j + 0.5) * ((upper[0] ?? 0) - (lower[0] ?? 0))) / GRID_2D,
  )
  const ys = Array.from(
    { length: GRID_2D },
    (_, i) => (lower[1] ?? 0) + ((i + 0.5) * ((upper[1] ?? 0) - (lower[1] ?? 0))) / GRID_2D,
  )
  return { dims: 2 as const, xs, ys, rows: ys.flatMap((y) => xs.map((x) => [x, y])) }
}

/** A grid's values in row-major order (y rows of x columns), as a heatmap's rows (row 0 at the bottom). */
const rowsOfGrid = (values: readonly number[]) =>
  Array.from({ length: GRID_2D }, (_, i) => values.slice(i * GRID_2D, (i + 1) * GRID_2D))

function lossTitle(objective: Objective, classification: boolean): string {
  if (objective === 'mixture') return 'mixture negative log-likelihood (mean)'
  return classification ? 'log-loss of the blend' : 'squared error of the blend'
}

export function MixtureOfExpertsShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams({
    dataset: 'piecewise' as SetName,
    expert: 'linear' as ExpertKind,
    experts: 3,
    objective: 'mixture' as Objective,
    gate: 'softmax' as GateKind,
    k: 2,
    temperature: 1,
    capacity: 0,
    method: 'em' as Method,
    emSteps: 40,
    adamSteps: 600,
    memory: 10,
    stepSize: 0.03,
    balance: 0,
    z: 0,
    seed: 0,
    boundary: true as boolean,
  })
  const settings: MoeRunInput = {
    dataset: v.dataset,
    expert: v.expert,
    experts: v.experts,
    objective: v.objective,
    gate: v.gate,
    k: v.k,
    temperature: v.temperature,
    capacityFactor: v.capacity,
    method: v.method,
    memory: v.memory,
    steps: v.method === 'em' ? v.emSteps : v.adamSteps,
    balance: v.balance,
    z: v.z,
    stepSize: v.stepSize,
    seed: v.seed,
  }
  const problem = problemOf(settings)
  const trained = useWorkerRun<MoeRunInput, MoeRun>(settings, (s) => s, createWorker)
  // A preset sets the controls, then trains once they have landed.
  const [pending, setPending] = useState(false)
  const settingsKey = JSON.stringify(settings)
  const { train } = trained
  useEffect(() => {
    if (!pending) return
    setPending(false)
    if (problem === null) train()
  }, [pending, settingsKey, problem, train])

  const run = trained.shown?.result ?? null
  const shown = trained.shown?.settings ?? settings
  const data = useMemo(() => regimeData(shown.dataset), [shown.dataset])
  const grid = useMemo(() => gridOf(data.model.lower, data.model.upper), [data])
  const checkpoints = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(playback.frame, Math.max(0, checkpoints.length - 1))
  const checkpoint = checkpoints[at]
  const pickStep = (step: number) => {
    let best = 0
    checkpoints.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs((checkpoints[best]?.step ?? 0) - step)) best = i
    })
    pause()
    seek(best)
  }
  const fit = useMemo(() => {
    if (!run || !checkpoint) return null
    return { grid: moeFit(run.input, checkpoint, grid.rows), train: moeFit(run.input, checkpoint, data.x) }
  }, [run, checkpoint, grid, data])

  const h = run?.history
  const hi = h && checkpoint ? h.step.indexOf(checkpoint.step) : -1
  const N = run?.input.experts ?? settings.experts
  const expertNames = Array.from({ length: N }, (_, i) => `expert ${i + 1}`)
  const dims = SETS[shown.dataset].dims
  const classification = SETS[shown.dataset].task === 'classification'
  const stepsShown = run?.input.steps ?? shown.steps
  const stepLabel = shown.method === 'em' ? 'EM iteration' : shown.method === 'lbfgs' ? 'L-BFGS iteration' : 'Adam step'
  const x0 = data.x.map((r) => r[0] ?? 0)
  const x1 = dims === 1 ? data.y : data.x.map((r) => r[1] ?? 0)
  const yRange = useMemo((): [number, number] => {
    const lo = Math.min(...data.y)
    const hiY = Math.max(...data.y)
    const pad = 0.1 * (hiY - lo || 1)
    return [lo - pad, hiY + pad]
  }, [data])
  const boundary = v.boundary

  const buildData = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (dims === 1) {
        if (fit) {
          layers.push(
            points(
              expertNames.map((name, e) => {
                const rows = fit.train.assignment.flatMap((a, i) => (a === e ? [i] : []))
                return {
                  name,
                  x: rows.map((i) => x0[i] ?? 0),
                  y: rows.map((i) => x1[i] ?? 0),
                  colour: slot(t, e),
                  size: 5,
                }
              }),
            ),
          )
          layers.push(
            lines(
              expertNames.flatMap((name, e) => {
                const mean = fit.grid.experts.map((r) => r[e] ?? Number.NaN)
                const owned = mean.map((m, j) => ((fit.grid.gate[j]?.[e] ?? 0) >= 0.5 ? m : Number.NaN))
                return [
                  { x: grid.xs, y: mean, colour: slot(t, e), width: 1, dash: 'dashed' as const },
                  { name: `${name} where it holds ≥ ½`, x: grid.xs, y: owned, colour: slot(t, e), width: 3 },
                ]
              }),
            ),
          )
          layers.push(lines([{ name: 'E[y | x]', x: grid.xs, y: fit.grid.prediction, colour: t.fg, width: 2 }]))
        } else layers.push(points([{ name: 'rows', x: x0, y: x1, colour: t.muted, size: 5 }]))
        return cartesian(layers, {
          figure: fig,
          title: "data and each expert's fit",
          legend: fit !== null && N <= 4,
          x: { label: 'x', limits: [data.model.lower[0] ?? -3, data.model.upper[0] ?? 3] },
          y: { label: 'y', limits: yRange },
        })
      }
      if (fit) {
        const top = fit.grid.assignment
        expertNames.forEach((name, e) => {
          const owned = rowsOfGrid(top.map((a) => (a === e ? 1 : Number.NaN)))
          if (!owned.some((r) => r.some((c) => c === 1))) return
          layers.push(
            heatmap(owned, {
              x: grid.xs,
              y: grid.ys,
              smooth: 'cells',
              ramp: [slot(t, e), slot(t, e)],
              range: [0, 1],
              opacity: 0.45,
              name,
            }),
          )
          if (boundary)
            layers.push(
              contours(rowsOfGrid(top.map((a) => (a === e ? 1 : 0))), {
                x: grid.xs,
                y: grid.ys,
                levels: [0.5],
                colour: t.fg,
                width: 1,
                labels: false,
              }),
            )
        })
      }
      layers.push(
        points([
          classification
            ? {
                x: x0,
                y: x1,
                groups: data.y,
                groupNames: { 0: 'class 0', 1: 'class 1' },
                shapes: true,
                colour: t.fgSecondary,
                size: 4,
              }
            : { name: 'rows', x: x0, y: x1, colour: t.fgSecondary, size: 4 },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        title: 'gate partition (colour: top expert)',
        legend: false,
        x: { label: 'x₁', limits: [-2, 2] },
        y: { label: 'x₂', limits: [-2, 2] },
      })
    },
    [dims, fit, expertNames, x0, x1, grid, data, yRange, classification, boundary, N, t],
  )

  const buildGate = useCallback(
    (fig: Figure) => {
      if (dims === 1)
        return cartesian(
          fit
            ? [
                lines(
                  expertNames.map((name, e) => ({
                    name,
                    x: grid.xs,
                    y: fit.grid.gate.map((g) => g[e] ?? 0),
                    colour: slot(t, e),
                    width: 2,
                  })),
                ),
              ]
            : [lines([{ x: grid.xs, y: grid.xs.map(() => 0), colour: t.grid, width: 0.5 }])],
          {
            figure: fig,
            title: 'gate weights gᵢ(x)',
            legend: fit !== null && N <= 4,
            x: { label: 'x', limits: [data.model.lower[0] ?? -3, data.model.upper[0] ?? 3] },
            y: { label: 'gate weight gᵢ(x)', limits: [0, 1] },
          },
        )
      const layers: Layer[] = []
      if (fit) {
        const z = rowsOfGrid(fit.grid.prediction)
        layers.push(
          heatmap(z, {
            x: grid.xs,
            y: grid.ys,
            smooth: 'cells',
            ramp: 'blues',
            ...(classification ? { range: [0, 1] as [number, number] } : {}),
            opacity: 0.8,
            label: classification ? 'P(y = 1)' : 'E[y | x]',
            colourBar: true,
          }),
        )
        if (classification && boundary)
          layers.push(contours(z, { x: grid.xs, y: grid.ys, levels: [0.5], colour: t.fg, width: 1.5, labels: false }))
      }
      layers.push(
        points([
          classification
            ? { x: x0, y: x1, groups: data.y, groupNames: { 0: 'class 0', 1: 'class 1' }, shapes: true, size: 4 }
            : { name: 'rows', x: x0, y: x1, colour: t.fgSecondary, size: 4 },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        title: classification ? 'P(y = 1 | x) of the mixture' : 'the mixture’s prediction E[y | x]',
        legend: false,
        x: { label: 'x₁', limits: [-2, 2] },
        y: { label: 'x₂', limits: [-2, 2] },
      })
    },
    [dims, fit, expertNames, grid, data, classification, boundary, x0, x1, N, t],
  )

  const loadNow = h && hi >= 0 ? h.load[hi] : null
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            expertNames.map((_, e) => `E${e + 1}`),
            expertNames.map((name, e) => ({
              name,
              values: expertNames.map((_, j) => (j === e ? (loadNow?.[e] ?? 0) : 0)),
              colour: slot(t, e),
            })),
            { stacked: true },
          ),
          referenceLines({ y: [{ value: 1 / N, label: 'even share 1/N' }] }, { dash: 'dashed' }),
        ],
        {
          figure: fig,
          title: 'load at this checkpoint',
          legend: false,
          x: { label: 'expert (dense gate: mean weight)' },
          y: { label: 'share of assignments', limits: [0, 1] },
        },
      ),
    [expertNames, loadNow, N, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            h
              ? [{ name: 'data loss', x: h.step, y: h.loss, colour: t.fg, width: 2 }]
              : [{ x: [0, stepsShown], y: [0, 0], colour: t.grid, width: 0.5 }],
          ),
        ],
        {
          figure: fig,
          title: lossTitle(run?.input.objective ?? settings.objective, classification),
          legend: false,
          x: { label: stepLabel, limits: [0, stepsShown] },
          y: { label: 'data loss' },
        },
      ),
    [h, stepsShown, run, settings.objective, classification, stepLabel, t],
  )
  const buildLoad = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            h
              ? expertNames.map((name, e) => ({
                  name,
                  x: h.step,
                  y: h.load.map((l) => l[e] ?? 0),
                  colour: slot(t, e),
                  width: 1.5,
                }))
              : [{ x: [0, stepsShown], y: [0, 0], colour: t.grid, width: 0.5 }],
          ),
        ],
        {
          figure: fig,
          title: 'load per expert over training',
          legend: false,
          x: { label: stepLabel, limits: [0, stepsShown] },
          y: { label: 'share of assignments', limits: [0, 1] },
        },
      ),
    [h, expertNames, stepsShown, stepLabel, t],
  )
  const buildScore = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [{ value: Math.log(N), label: 'log N' }] }, { dash: 'dashed' }),
          lines(
            h
              ? [
                  { name: 'regime agreement (ARI)', x: h.step, y: h.agreement, colour: t.fg, width: 2 },
                  {
                    name: 'router entropy (nats)',
                    x: h.step,
                    y: h.entropy,
                    colour: t.muted,
                    width: 1.5,
                    dash: 'dashed' as const,
                  },
                ]
              : [{ x: [0, stepsShown], y: [0, 0], colour: t.grid, width: 0.5 }],
          ),
        ],
        {
          figure: fig,
          title: 'router entropy and regime recovery',
          legend: h !== undefined,
          x: { label: stepLabel, limits: [0, stepsShown] },
          y: {
            label: 'nats · ARI',
            limits: [Math.min(-0.1, ...(h?.agreement ?? [0])), Math.max(1, Math.log(N)) + 0.05],
          },
        },
      ),
    [h, N, stepsShown, stepLabel, t],
  )
  const marker = checkpoint ? (
    <DraggableLine
      axis="x"
      value={checkpoint.step}
      onChange={pickStep}
      min={0}
      max={stepsShown}
      label={`${checkpoint.step}`}
    />
  ) : undefined

  const status = trained.running
    ? `${Math.round(trained.progress * settings.steps)} / ${settings.steps} ${settings.method === 'em' ? 'EM iterations' : 'steps'}`
    : problem
      ? `Cannot train: ${problem}.`
      : run
        ? `${checkpoints[checkpoints.length - 1]?.step ?? 0} ${run.input.method === 'em' ? 'EM iterations' : 'steps'} trained`
        : 'Not trained yet: choose the settings or a preset, then press Train.'
  const presets = (
    <>
      {Object.entries(PRESETS).map(([key, preset]) => (
        <button
          key={key}
          type="button"
          aria-label={`preset: ${preset.label}`}
          disabled={trained.running}
          className="rounded-md border border-border px-2 py-1 hover:bg-muted disabled:opacity-50"
          onClick={() => {
            set(preset.values)
            setPending(true)
          }}
        >
          {preset.label}
        </button>
      ))}
    </>
  )
  const method = run?.input.method ?? settings.method

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Showcase: mixture of experts"
      purpose="A gate splits the input space among experts; each expert fits its own region. EM and gradient descent fit the classic mixture, and without a balancing loss top-1 routing starves most experts."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data">
            <Select label="dataset" value={v.dataset} options={SET_OPTIONS} onChange={(dataset) => set({ dataset })} />
          </ControlPanel>
          <ControlPanel title="2 · experts" columns={3}>
            <Select label="expert" value={v.expert} options={EXPERTS} onChange={(expert) => set({ expert })} />
            <NumberField
              label="experts N"
              value={v.experts}
              onChange={(experts) => set({ experts })}
              min={2}
              max={8}
              step={1}
              integer
            />
            <Select
              label="objective"
              value={v.objective}
              options={OBJECTIVES}
              onChange={(objective) => set({ objective })}
            />
          </ControlPanel>
          <ControlPanel title="3 · gate" columns={4}>
            <Select label="gate" value={v.gate} options={GATES} onChange={(gate) => set({ gate })} />
            {(v.gate === 'top-k' || v.gate === 'noisy-top-k' || v.gate === 'expert-choice') && (
              <NumberField
                label="experts per token k"
                value={v.k}
                onChange={(k) => set({ k })}
                min={1}
                max={4}
                step={1}
                integer
              />
            )}
            <NumberField
              label="temperature τ (small: hard)"
              value={v.temperature}
              onChange={(temperature) => set({ temperature })}
              min={0.1}
              max={3}
              step={0.05}
            />
            {sparse(v.gate) && (
              <Select
                label="capacity factor"
                value={v.capacity}
                options={CAPACITY}
                onChange={(capacity) => set({ capacity })}
              />
            )}
          </ControlPanel>
          <ControlPanel title="4 · training" columns={4}>
            <Select label="training" value={v.method} options={METHODS} onChange={(m) => set({ method: m })} />
            {v.method === 'em' ? (
              <NumberField
                label="EM iterations"
                value={v.emSteps}
                onChange={(emSteps) => set({ emSteps })}
                min={1}
                max={500}
                step={1}
                integer
                ladder={[20, 40, 80]}
              />
            ) : (
              <NumberField
                label="steps"
                value={v.adamSteps}
                onChange={(adamSteps) => set({ adamSteps })}
                min={1}
                max={5000}
                step={1}
                integer
                ladder={[300, 600, 1200]}
              />
            )}
            {v.method === 'lbfgs' && (
              <NumberField
                label="L-BFGS memory m"
                value={v.memory}
                onChange={(memory) => set({ memory })}
                min={1}
                max={50}
                step={1}
                integer
              />
            )}
            {v.method === 'adam' && (
              <NumberField
                label="step size"
                value={v.stepSize}
                onChange={(stepSize) => set({ stepSize })}
                min={1e-4}
                max={1}
                step={1e-4}
                log
                ladder={[0.003, 0.01, 0.03, 0.1]}
              />
            )}
            {v.method !== 'em' && (
              <>
                <NumberField
                  label="load-balancing weight α"
                  value={v.balance}
                  onChange={(balance) => set({ balance })}
                  min={0}
                  max={1}
                  step={0.01}
                />
                <NumberField
                  label="router z-loss weight"
                  value={v.z}
                  onChange={(z) => set({ z })}
                  min={0}
                  max={0.05}
                  step={0.001}
                />
              </>
            )}
            <NumberField
              label="seed"
              value={v.seed}
              onChange={(seed) => set({ seed })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="5 · show">
            <Toggle label="decision boundaries" value={v.boundary} onChange={(b) => set({ boundary: b })} />
          </ControlPanel>
          <TrainBar
            run={{ ...trained, train: problem === null ? trained.train : () => undefined }}
            status={status}
            actions={presets}
          />
          {checkpoints.length > 0 && (
            <Player
              controller={playback}
              stamp={(p) => `checkpoint: ${stepLabel} ${checkpoints[Math.min(p, checkpoints.length - 1)]?.step ?? 0}`}
            />
          )}
        </div>
      }
      readouts={[
        { label: `data loss at step ${checkpoint?.step ?? 0}`, value: fmt(h?.loss[hi]) },
        { label: 'load-balancing loss', value: fmt(h?.balance[hi]) },
        { label: 'router z-loss', value: fmt(h?.z[hi]) },
        { label: 'router entropy (nats)', value: fmt(h?.entropy[hi]) },
        { label: 'idle experts (< 1% of assignments)', value: h && hi >= 0 ? `${h.idle[hi] ?? 0} of ${N}` : '—' },
        { label: 'assignments dropped', value: h && hi >= 0 ? `${(100 * (h.dropped[hi] ?? 0)).toFixed(1)}%` : '—' },
        { label: 'regime agreement (ARI)', value: fmt(h?.agreement[hi]) },
        { label: 'true regimes', value: String(data.model.regimes) },
        { label: classification ? 'Bayes error' : 'Bayes risk (squared error)', value: fmt(data.bayesRisk) },
      ]}
      caption={`${data.description} Trained in the page's worker (composed from omai-engine): ${
        method === 'em'
          ? "omai-engine mixtureOfExpertsAlgorithm, whose E-step computes each expert's responsibility for every row and whose M-step refits each linear-Gaussian expert by weighted least squares and the softmax gate by damped Newton steps"
          : `${method === 'lbfgs' ? 'full-batch L-BFGS (lbfgsAlgorithm)' : 'full-batch Adam (minimizer)'} on the data loss + α·loadBalancingLoss + the z-loss weight·routerZLoss, the gate routed by omai-engine's softmaxRouting, topKRouting, noisyTopKRouting, switchRouting or expertChoiceRouting (the hierarchical gate is a softmax over two groups times a softmax within each)`
      }. Press Train (or a preset), then play the checkpoints or drag the marker on a curve: the top panels show the experts and the gate at the chosen checkpoint on a grid, without capacity limits (solid where an expert holds at least half the gate weight), the lower panels the whole run. ARI compares each row's largest-weight expert with the regime that generated it. With decision boundaries on, ink lines mark where the gate's top expert changes and, for classification, the P(y = 1) = 0.5 contour. Try the collapse preset, then raise α and retrain: the idle experts come back.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1.1} build={buildData} />
        <ResponsiveChart aspect={1.1} build={buildGate} />
        <ResponsiveChart aspect={1.1} build={buildBars} />
        <ResponsiveChart aspect={1.1} build={buildLoss} overlay={marker} />
        <ResponsiveChart aspect={1.1} build={buildLoad} overlay={marker} />
        <ResponsiveChart aspect={1.1} build={buildScore} overlay={marker} />
      </div>
    </FigureFrame>
  )
}
