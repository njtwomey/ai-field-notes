/**
 * "Neural ODEs with stochastic vector field mixtures: the toy tasks": the failure cases of fig. 1 and moons, nested
 * circles and XOR (§4.1.1), trained in the page's worker (svfm-run.ts, composed on omai-engine) with any member of fig.
 * 6's lattice, its losses, K and the component selection; the learned transforms over time (figs. 8–9), each
 * component's field and the component posterior along a pinned path.
 */
import { useCallback, useMemo, useState } from 'react'
import {
  cartesian,
  contours,
  heatmap,
  lines,
  points,
  vectorField,
  type FieldArrow,
  type Layer,
  type PointSet,
} from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import {
  architecture,
  arrows,
  f3,
  FIELD_DEFAULTS,
  FieldControls,
  isMixture,
  LOSS_DEFAULTS,
  LossControls,
  meanOf,
  modelName,
  modelOptions,
  MODELS,
  pathLosses,
  PI_DEFAULTS,
  PiControls,
  rows,
  SELECTIONS,
  solverDefaults,
  SolverControls,
  typicalLength,
  useCheckpoint,
  usePick,
  type ModelKind,
  type Selection,
} from './shared'
import type { FailureKind } from './svfm-data'
import type { SvfmJob } from './svfm-run'
import type { SvfmRun } from './svfm-types'
import { TrainingFigure } from './training-figure'
import {
  createSvfmWorker,
  posteriorLayers,
  present,
  tab,
  TRAIN_DEFAULTS,
  TrainingControls,
  useTimePlayer,
} from './view-kit'

const TASKS = [
  { value: 'crossing', label: 'crossing (fig. 1a)' },
  { value: 'splitting', label: 'splitting (fig. 1b)' },
  { value: 'scaling', label: 'scaling (fig. 1c)' },
  { value: 'moons', label: 'moons' },
  { value: 'circles', label: 'nested circles' },
  { value: 'xor', label: 'XOR' },
] as const
type TaskKind = (typeof TASKS)[number]['value']
const isOneD = (task: TaskKind): task is FailureKind =>
  task === 'crossing' || task === 'splitting' || task === 'scaling'
const COMPONENTS: readonly { value: number; label: string }[] = [2, 4, 8].map((k) => ({ value: k, label: String(k) }))

/** Every setting of a run: task and model, then the rows of shared.tsx and the training row. */
const DEFAULTS = {
  task: 'splitting' as TaskKind,
  model: 'svfm' as ModelKind,
  components: 4,
  selection: 'pick-and-stick' as Selection,
  augment: false as boolean,
  ...LOSS_DEFAULTS,
  ...PI_DEFAULTS,
  ...FIELD_DEFAULTS,
  ...solverDefaults(5, 200),
  shown: 200,
  ...TRAIN_DEFAULTS,
}
type Values = typeof DEFAULTS

/** The worker job of the settings: the data (1,000 points for the 2-d sets, as §4.1.1; 200 starts in 1-d) and the run. */
function jobOf(v: Values): SvfmJob {
  return {
    data: isOneD(v.task)
      ? { kind: 'failure', case: v.task, n: 200, seed: v.seed + 1 }
      : { kind: 'classes', set: v.task, n: 1000, seed: v.seed + 1 },
    options: {
      ...modelOptions(v.model, v.components, v.selection, v.augment),
      shown: isOneD(v.task) ? 120 : 200,
      ...architecture(v, v, v),
      losses: pathLosses(v.path, v.lambdaT, v.lambdaV),
      steps: v.steps,
      learningRate: v.learningRate,
      seed: v.seed,
    },
  }
}

type Polyline = { x: number[]; y: number[] }

export function SvfmToyShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams(DEFAULTS)
  const trained = useWorkerRun<Values, SvfmRun>(v, jobOf, createSvfmWorker)
  const run = trained.shown?.result ?? null
  const runKey = trained.shown
  const trainedTask = trained.shown?.settings.task ?? v.task
  const { shot, marker, slider } = useCheckpoint(run, runKey)
  const [pinned, setPinned] = usePick(runKey)
  const [component, setComponent] = useState(0)
  const [boundaries, setBoundaries] = useState(true)

  const P = run?.shown.length ?? 0
  const S = run?.stateDim ?? 2
  const D = run?.dim ?? 2
  const K = run?.components ?? 1
  const T = run ? run.gridTimes.length - 1 : 1
  const F = run ? run.frameTimes.length : 1
  const { playback, frame: f } = useTimePlayer(run, F)
  const now = run?.frameTimes[f] ?? 0
  const gi = Math.round(now * T)
  const k = Math.min(component, K - 1)
  const pin = Math.min(pinned, Math.max(0, P - 1))
  const oneD = D === 1
  const classes = run?.task === 'classification' ? run.classes : 2
  const groupOf = useMemo(() => (run ? Array.from(run.shown, (i) => run.groups[i]) : []), [run])
  const groupNames = useMemo(
    () =>
      run?.task === 'classification'
        ? Array.from({ length: classes }, (_, c) => 'class ' + c)
        : trainedTask === 'scaling'
          ? ['points']
          : trainedTask === 'crossing'
            ? ['x(0) < 0', 'x(0) > 0']
            : ['to −1', 'to +1'],
    [run, classes, trainedTask],
  )
  const box = run?.box ?? 2
  // Held for the run: the paths' extent over every frame and checkpoint (98% of the first coordinates), between the
  // data's box and twice it.
  const extent = useMemo(() => {
    if (!run) return box
    const all: number[] = []
    for (const c of run.checkpoints) for (let i = 0; i < c.paths.length; i += S) all.push(Math.abs(c.paths[i]))
    all.sort((p, q) => p - q)
    const m = all.length ? all[Math.floor(0.98 * (all.length - 1))] : box
    return Math.ceil(Math.min(Math.max(m * 1.1, box), 2 * box) * 2) / 2
  }, [run, box, S])

  const xy = useCallback(
    (g: number, b: number): [number, number] =>
      !run || !shot
        ? [0, 0]
        : oneD
          ? [run.frameTimes[g], shot.paths[(g * P + b) * S]]
          : [shot.paths[(g * P + b) * S], shot.paths[(g * P + b) * S + 1]],
    [run, shot, oneD, P, S],
  )
  const drawn = useMemo(() => {
    if (!run || !shot) return null
    const groups = Math.max(1, ...groupOf.map((g) => g + 1))
    const trails: Polyline[] = Array.from({ length: groups }, () => ({ x: [], y: [] }))
    for (let b = 0; b < P; b++) {
      const line = trails[groupOf[b]]
      for (let g = 0; g <= f; g++) {
        const [x, y] = xy(g, b)
        line.x.push(x)
        line.y.push(y)
      }
      line.x.push(Number.NaN)
      line.y.push(Number.NaN)
    }
    const nowAt = Array.from({ length: P }, (_, b) => xy(f, b))
    const pinPath: Polyline = { x: [], y: [] }
    for (let g = 0; g <= f; g++) {
      const [x, y] = xy(g, pin)
      pinPath.x.push(x)
      pinPath.y.push(y)
    }
    return { trails, nowAt, pinPath }
  }, [run, shot, f, P, groupOf, pin, xy])

  // The pinned path is the shown path nearest where the pin is dropped (at the frame shown).
  const pinAt = (p: readonly [number, number]) => {
    if (!drawn) return
    let best = 0
    let bestD = Infinity
    drawn.nowAt.forEach(([x, y], b) => {
      const d = oneD ? Math.abs(y - p[1]) : Math.hypot(x - p[0], y - p[1])
      if (d < bestD) {
        bestD = d
        best = b
      }
    })
    setPinned(best)
  }

  const quiver = useMemo((): FieldArrow[] => {
    if (!run || !shot) return []
    const field = shot.fields[k]
    if (!field) return []
    if (!oneD) {
      const cell = Math.abs(run.fieldAxis[1] - run.fieldAxis[0])
      return arrows(field[gi], run.fieldAxis, (0.7 * cell) / typicalLength(field))
    }
    // 1-d: the direction field (1, f(t, h)) on the (t, h) grid, scaled per axis.
    const xs = run.fieldAxis
    const dt = 1 / T
    const dx = Math.abs(xs[1] - xs[0])
    let m = 0
    for (const g of field) for (const value of g) m = Math.max(m, Math.abs(value))
    const out: FieldArrow[] = []
    for (let i = 0; i <= T; i++)
      for (let j = 0; j < xs.length; j++) {
        const slope = (field[i][j] / Math.max(1e-9, m)) * (dx / dt)
        const len = Math.hypot(1, slope)
        const step = (0.6 * dt) / len
        out.push({
          from: [run.gridTimes[i], xs[j]],
          to: [run.gridTimes[i] + step, xs[j] + step * slope],
          magnitude: Math.abs(field[i][j]),
        })
      }
    return out
  }, [run, shot, k, gi, oneD, T])

  const decision = useMemo(
    () => (run && shot && shot.decision.length ? rows(shot.decision, run.rasterAxis.length) : null),
    [run, shot],
  )
  const prior = useMemo(() => {
    if (!run || !shot || K === 1 || !shot.prior.length) return null
    const g = run.rasterAxis.length
    if (oneD)
      return {
        curves: Array.from({ length: K }, (_, c) => Array.from({ length: g }, (__, i) => shot.prior[i * K + c])),
        regions: null,
        margins: [],
      }
    // Regions: the most probable component at t₀; boundaries: the level-0 contours of πₖ − max over j ≠ k of πⱼ.
    const regions = rows(
      Array.from({ length: g * g }, (_, i) => {
        let best = 0
        for (let c = 1; c < K; c++) if (shot.prior[i * K + c] > shot.prior[i * K + best]) best = c
        return best
      }),
      g,
    )
    const margins = Array.from({ length: K === 2 ? 1 : K }, (_, c) =>
      rows(
        Array.from({ length: g * g }, (_, i) => {
          let other = -Infinity
          for (let j = 0; j < K; j++) if (j !== c) other = Math.max(other, shot.prior[i * K + j])
          return shot.prior[i * K + c] - other
        }),
        g,
      ),
    )
    return { curves: null, regions, margins }
  }, [run, shot, K, oneD])
  // 1-d: the predictive density at each grid time, averaged over the shown points (fig. 1's Gaussian PDFs).
  const densities = useMemo(() => {
    if (!run || !shot || !oneD) return null
    const xs = Array.from({ length: 201 }, (_, i) => -box + (2 * box * i) / 200)
    const ys = Array.from({ length: T + 1 }, (_, g) =>
      xs.map((x) => {
        let s = 0
        for (let b = 0; b < P; b++)
          for (let c = 0; c < K; c++) {
            const at = ((g * P + b) * K + c) * 3
            const [w, mu, sd] = [shot.mixture[at], shot.mixture[at + 1], shot.mixture[at + 2]]
            s += (w * Math.exp(-0.5 * ((x - mu) / sd) ** 2)) / (sd * Math.sqrt(2 * Math.PI))
          }
        return s / Math.max(1, P)
      }),
    )
    let top = 0
    for (const y of ys) for (const value of y) if (Number.isFinite(value)) top = Math.max(top, value)
    return { x: xs, ys, top: top || 1 }
  }, [run, shot, oneD, T, P, K, box])
  const data2d = useMemo(() => {
    if (!run || oneD) return null
    const n = run.data.length / 2
    return {
      x: Array.from({ length: n }, (_, i) => run.data[2 * i]),
      y: Array.from({ length: n }, (_, i) => run.data[2 * i + 1]),
      g: Array.from(run.groups),
    }
  }, [run, oneD])

  /** Points split by group, one colour per group (empty groups left out). */
  const byGroup = (p: { x: number[]; y: number[] }, group: readonly number[], size: number, opacity = 1): PointSet[] =>
    groupNames.flatMap((name, c) => {
      const idx = group.flatMap((g, i) => (g === c ? [i] : []))
      return idx.length
        ? [
            {
              name,
              x: idx.map((i) => p.x[i]),
              y: idx.map((i) => p.y[i]),
              colour: tab(t, c),
              size,
              opacity,
              outline: false,
            },
          ]
        : []
    })

  const pending = !trained.shown ? (trained.running ? 'training…' : 'press Train to start') : undefined
  const name = modelName(run, trained.shown?.settings.path)
  const buildFlow = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = present([
        quiver.length > 0 && vectorField(quiver, { colour: t.muted, head: oneD ? 3 : 4, width: 1 }),
        drawn &&
          lines(
            drawn.trails.flatMap((s, c) =>
              s.x.length > 0
                ? [{ name: groupNames[c] ?? 'points', ...s, colour: tab(t, c), width: 1, opacity: 0.45 }]
                : [],
            ),
          ),
        drawn && points(byGroup({ x: drawn.nowAt.map((p) => p[0]), y: drawn.nowAt.map((p) => p[1]) }, groupOf, 4)),
        drawn && lines([{ name: 'pinned path', ...drawn.pinPath, colour: t.fg, width: 2.5 }]),
      ])
      return cartesian(layers, {
        figure: fig,
        title: pending ?? name + ': the flow at time t',
        legend: false,
        ...(oneD ? {} : { aspect: 'equal' as const }),
        x: oneD ? { label: 't', limits: [0, 1] } : { label: 'h₁', limits: [-extent, extent] },
        y: { label: oneD ? 'h(t)' : 'h₂', limits: [-extent, extent] },
      })
    },
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- byGroup follows groupNames and t
    [quiver, drawn, groupOf, groupNames, pending, name, oneD, extent, t],
  )
  const buildRight = useCallback(
    (fig: Figure) => {
      if (oneD) {
        const rugTop = 0.05 * (densities?.top ?? 1)
        const rug: { x: number[]; y: number[] } = { x: [], y: [] }
        if (run)
          for (const value of run.targets) {
            rug.x.push(value, value, Number.NaN)
            rug.y.push(0, rugTop, Number.NaN)
          }
        return cartesian(
          present([
            densities &&
              lines([{ name: 'predictive density', x: densities.x, y: densities.ys[gi], colour: tab(t, 2), width: 2 }]),
            rug.x.length > 0 && lines([{ name: 'targets', ...rug, colour: t.fg, width: 1, opacity: 0.5 }]),
          ]),
          {
            figure: fig,
            title: 'predictive density at t = ' + f3(run?.gridTimes[gi] ?? 0),
            legend: false,
            x: { label: 'h', limits: [-box, box] },
            y: { label: 'density', limits: [0, 1.05 * (densities?.top ?? 1)] },
          },
        )
      }
      const layers = present([
        decision &&
          run &&
          heatmap(decision, {
            x: Array.from(run.rasterAxis),
            y: Array.from(run.rasterAxis),
            ramp: 'rdbu',
            range: [0, 1],
            centre: 0.5,
            label: 'P(class 1)',
            opacity: 0.7,
          }),
        decision &&
          run &&
          boundaries &&
          contours(decision, {
            x: Array.from(run.rasterAxis),
            y: Array.from(run.rasterAxis),
            levels: [0.5],
            colour: t.fg,
            width: 1.5,
            labels: false,
          }),
        data2d && points(byGroup(data2d, data2d.g, 3, 0.6)),
      ])
      return cartesian(layers, {
        figure: fig,
        title: 'P(class 1) over the inputs',
        legend: false,
        aspect: 'equal',
        x: { label: 'x₁', limits: [-box, box] },
        y: { label: 'x₂', limits: [-box, box] },
      })
    },
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- byGroup follows groupNames and t
    [oneD, densities, gi, run, decision, boundaries, data2d, groupNames, box, t],
  )
  const buildPosterior = useCallback(
    (fig: Figure) =>
      cartesian(run && shot ? posteriorLayers(t, run.gridTimes, shot.weights, P, K, pin, now) : [], {
        figure: fig,
        title: K > 1 ? 'component posterior π(t) along the pinned path' : 'one VF: π = 1',
        legend: false,
        x: { label: 't', limits: [0, 1] },
        y: { label: 'πₖ(t)', limits: [0, 1] },
      }),
    [run, shot, P, K, pin, now, t],
  )
  const buildPrior = useCallback(
    (fig: Figure) => {
      const axis = run ? Array.from(run.rasterAxis) : []
      const colours = Array.from({ length: K }, (_, c) => tab(t, c))
      const layers = present([
        prior?.regions &&
          heatmap(prior.regions, {
            x: axis,
            y: axis,
            ramp: colours,
            range: [0, Math.max(1, K - 1)],
            smooth: 'cells',
            colourBar: false,
            label: 'most probable component',
            opacity: 0.55,
          }),
        ...(boundaries && prior
          ? prior.margins.map((m) =>
              contours(m, { x: axis, y: axis, levels: [0], colour: t.fg, width: 1, labels: false }),
            )
          : []),
        prior?.curves &&
          lines(
            prior.curves.map((y, c) => ({ name: 'component ' + (c + 1), x: axis, y, colour: tab(t, c), width: 2 })),
          ),
        data2d &&
          points([{ name: 'data', x: data2d.x, y: data2d.y, colour: t.muted, size: 2, opacity: 0.5, outline: false }]),
      ])
      return cartesian(layers, {
        figure: fig,
        title:
          K > 1 ? (oneD ? 'prior π(t₀) over the start h(t₀)' : 'most probable component at t₀') : 'one VF: no prior',
        legend: false,
        ...(oneD ? {} : { aspect: 'equal' as const }),
        x: { label: oneD ? 'h' : 'x₁', limits: [-box, box] },
        y: oneD ? { label: 'πₖ(t₀)', limits: [0, 1] } : { label: 'x₂', limits: [-box, box] },
      })
    },
    [run, prior, boundaries, data2d, K, oneD, box, t],
  )
  const pinNow = drawn ? drawn.nowAt[pin] : undefined
  const pinTool = pinNow ? (
    <DraggablePoints
      points={[pinNow]}
      onChange={(pts) => {
        if (pts[0]) pinAt(pts[0])
      }}
      place
      colour={t.fg}
      labels={['pinned path']}
    />
  ) : null

  const status = trained.running
    ? Math.round(trained.progress * v.steps) + ' / ' + v.steps + ' iterations'
    : run
      ? run.done + ' iterations trained' + (run.error ? ' (stopped: ' + run.error + ')' : '')
      : ''
  const controls = (
    <div className="flex w-full flex-col gap-3">
      <ControlPanel title="1 · task and model" columns={3}>
        <Select label="task" value={v.task} options={TASKS} onChange={(task) => set({ task })} />
        <Select label="model" value={v.model} options={MODELS} onChange={(model) => set({ model })} />
        {isMixture(v.model) && (
          <Choice
            label="components K"
            value={v.components}
            options={COMPONENTS}
            onChange={(components) => set({ components })}
          />
        )}
        {isMixture(v.model) && (
          <Select
            label="component selection"
            value={v.selection}
            options={SELECTIONS}
            onChange={(selection) => set({ selection })}
          />
        )}
        <Toggle
          label="augmented (A-, one extra dimension)"
          value={v.augment}
          onChange={(augment) => set({ augment })}
        />
      </ControlPanel>
      <LossControls values={v} onChange={set} title="2 · path losses" />
      <PiControls values={v} onChange={set} />
      <FieldControls values={v} onChange={set} />
      <SolverControls
        values={v}
        onChange={({ shown, ...p }) => set(shown === null || shown === undefined ? p : { ...p, shown })}
      />
      <TrainingControls values={v} onChange={set} />
      <TrainBar run={trained} status={status} />
      <ControlPanel title="view" columns={3}>
        <Select
          label="field shown"
          value={k}
          options={Array.from({ length: K }, (_, c) => ({ value: c, label: 'component ' + (c + 1) }))}
          onChange={setComponent}
        />
        <Toggle label="boundaries (argmax of π(t₀), P(class 1) = 0.5)" value={boundaries} onChange={setBoundaries} />
        {slider}
      </ControlPanel>
      <Player controller={playback} stamp={(i) => 't = ' + f3(run?.frameTimes[i] ?? 0)} />
    </div>
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="The learned transform"
        purpose="Where each model carries the points over the integration interval, with each component's field and the component posterior along a path."
        playback={playback}
        controls={controls}
        readouts={[
          { label: 'model', value: name || '—' },
          { label: 'iteration', value: shot ? String(shot.step) : '—' },
          {
            label: run?.task === 'classification' ? 'accuracy' : 'predictive loss',
            value: run?.task === 'classification' ? f3(shot?.accuracy) : f3(shot?.predictive),
          },
          { label: 'TLoss / VLoss', value: shot ? f3(shot.transport) + ' / ' + f3(shot.variance) : '—' },
          {
            label: 'NFE mean per point / all as one',
            value: shot ? f3(meanOf(shot.nfe)) + ' / ' + shot.batchNfe : '—',
          },
          { label: 'parameters', value: run ? String(run.parameters) : '—' },
        ]}
        caption={
          'An SVFM run composed on omai-engine in the page' +
          "'" +
          's worker (svfm-run.ts): a neural ODE ∇h(t) = f(h(t), t) whose VF is one of K components; π chooses which field and the fields carry the dynamics, so π is simple (linear by default, at most one layer of 16) and the capacity sits in the component VFs. The components are VF units (fig. 2a) or stochastic SVF units (fig. 3: a direction on the sphere and a log-normal length), chosen by pick and stick (π fixed at π(t₀), eq. 2) or by forward filtering (π(tᵢ) ∝ Ψ(tᵢ)ᵀ(ψ(tᵢ) ⊙ π(tᵢ₋₁)), eq. 5) on a grid of 5 intervals; the moments are carried through omai odeSolver and trained by Adam on minibatches of 50 with the mixture density loss (eq. 10, omai mixtureDensityNll; cross-entropy or squared error for a single VF) plus λ times TLoss and VLoss as chosen. Top left: realised paths of the shown points (one component draw and one field sample per path, held for the whole solve as in §3, solved by omai solveIvp) up to the time t, coloured by ' +
          (oneD ? 'their start or target side' : 'class') +
          ", over component k's mean field at the nearest grid time. A 1-d neural ODE cannot cross or split; mixtures take one component per branch, and stochastic VFs spread along one direction (scaling). Top right: " +
          (oneD
            ? 'the predictive density at the grid time shown, averaged over the points (the targets as ticks)'
            : 'P(class 1) over the inputs (as figs. 8–9), its 0.5 contour in ink while the boundaries are on') +
          '. Bottom: the component posterior π(t) along the pinned path (drag the ink handle on the flow, or click there, to pin the nearest path) and where each component is the most probable at t₀ (π(t₀), the pick-and-stick choice), with ink lines where the most probable component changes (the level-0 contours of πₖ − max over j ≠ k of πⱼ). Results vary with the seed: a mixture can gate a component off before it has specialised. Play time t; the model field (or the training figure' +
          "'" +
          's marker) picks the checkpoint.' +
          (run?.error ? ' Run stopped: ' + run.error : '')
        }
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1.1} build={buildFlow} overlay={pinTool} />
          <ResponsiveChart aspect={1.1} build={buildRight} />
          <ResponsiveChart aspect={1.4} build={buildPosterior} />
          <ResponsiveChart aspect={1.4} build={buildPrior} />
        </div>
      </FigureFrame>
      <TrainingFigure run={run} marker={marker} lossLabel="objective" />
    </>
  )
}
