/**
 * "Neural ODEs with stochastic vector field mixtures: behaviour": forecasting walks in a house (§4.4, fig. 12) on a
 * synthetic analogue of the paper's data, with fig. 6's lattice of models trained in the page's worker (svfm-run.ts,
 * composed on omai-engine): a VF goes to the mean of the four destinations, components of a mixture take the branches,
 * and stochastic VFs spread the forecasts along them.
 */
import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, lines, points, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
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
  SELECTIONS,
  solverDefaults,
  SolverControls,
  useCheckpoint,
  usePick,
  type ModelKind,
  type Selection,
} from './shared'
import { atNight, FLOORPLAN, type TimeOfDay } from './svfm-data'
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

const TARGETS = FLOORPLAN.targets.map((t) => t.name)
const WHEN: readonly { value: TimeOfDay; label: string }[] = [
  { value: 'day', label: 'by day (targets equally likely)' },
  { value: 'night', label: 'by night (landing 0.9, kitchen 0.1)' },
  { value: 'mixed', label: 'half by day, half by night' },
]
const LOSSES: readonly { value: 'forecast' | 'end'; label: string }[] = [
  { value: 'forecast', label: 'FLoss: the whole path (eq. 11)' },
  { value: 'end', label: 'the end point only' },
]
const SHOWN: readonly { value: 'all' | 'day' | 'night'; label: string }[] = [
  { value: 'all', label: 'all' },
  { value: 'day', label: 'by day' },
  { value: 'night', label: 'by night' },
]
const COMPONENTS: readonly { value: number; label: string }[] = [2, 4, 8].map((k) => ({ value: k, label: String(k) }))

const DEFAULTS = {
  timeOfDay: 'day' as TimeOfDay,
  walks: 160,
  context: false as boolean,
  model: 'svfm' as ModelKind,
  components: 4,
  selection: 'pick-and-stick' as Selection,
  augment: false as boolean,
  loss: 'forecast' as 'forecast' | 'end',
  ...LOSS_DEFAULTS,
  ...PI_DEFAULTS,
  ...FIELD_DEFAULTS,
  ...solverDefaults(10, 200),
  shown: 200,
  ...TRAIN_DEFAULTS,
}
type Values = typeof DEFAULTS

/** The worker job: the walks and a forecasting run over 10 grid intervals (FLoss, or the end point with TLoss/VLoss). */
function jobOf(v: Values): SvfmJob {
  return {
    data: { kind: 'walks', n: v.walks, timeOfDay: v.timeOfDay, context: v.context, seed: v.seed + 1 },
    options: {
      ...modelOptions(v.model, v.components, v.selection, v.augment),
      task: 'forecast',
      grid: 10,
      stepSize: 0.1,
      shown: 200,
      ...architecture(v, v, v),
      losses: v.loss === 'forecast' ? pathLosses('none', 0, 0, true) : pathLosses(v.path, v.lambdaT, v.lambdaV),
      steps: v.steps,
      learningRate: v.learningRate,
      seed: v.seed,
      framesPerInterval: 3,
      fieldGrid: 9,
      decisionGrid: 8,
    },
  }
}

const nearestTarget = (x: number, y: number) => {
  let best = 0
  FLOORPLAN.targets.forEach((t, i) => {
    const b = FLOORPLAN.targets[best].at
    if (Math.hypot(t.at[0] - x, t.at[1] - y) < Math.hypot(b[0] - x, b[1] - y)) best = i
  })
  return best
}

type Polyline = { x: number[]; y: number[] }
/** Segments [x₁, y₁, x₂, y₂] as one NaN-broken polyline. */
const segmentsLine = (segs: readonly (readonly [number, number, number, number])[]): Polyline => ({
  x: segs.flatMap((s) => [s[0], s[2], Number.NaN]),
  y: segs.flatMap((s) => [s[1], s[3], Number.NaN]),
})
const WALLS = segmentsLine(FLOORPLAN.walls)
const FURNITURE = segmentsLine(FLOORPLAN.furniture)

export function SvfmBehaviourShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams(DEFAULTS)
  const trained = useWorkerRun<Values, SvfmRun>(v, jobOf, createSvfmWorker)
  const run = trained.shown?.result ?? null
  const runKey = trained.shown
  const { shot, marker, slider } = useCheckpoint(run, runKey)
  const [pinned, setPinned] = usePick(runKey)
  const [when, setWhen] = useState<'all' | 'day' | 'night'>('all')

  const P = run?.shown.length ?? 0
  const S = run?.stateDim ?? 2
  const K = run?.components ?? 1
  const T = run ? run.gridTimes.length - 1 : 1
  const F = run?.frameTimes.length ?? 1
  const { playback, frame: f } = useTimePlayer(run, F)
  const now = run?.frameTimes[f] ?? 0
  const pin = Math.min(pinned, Math.max(0, P - 1))
  const toM = useCallback(
    (z0: number, z1: number): [number, number] =>
      run ? [run.shift[0] + run.scale * z0, run.shift[1] + run.scale * z1] : [z0, z1],
    [run],
  )

  // Which shown walks are drawn: all, or those of the day or the night (the mixed walks alternate day and night).
  const mask = useMemo(() => {
    if (!run) return new Uint8Array(0)
    const timeOfDay = trained.shown?.settings.timeOfDay ?? 'day'
    return Uint8Array.from(run.shown, (i) => {
      const night = atNight(timeOfDay, i)
      return when === 'all' || (when === 'night') === night ? 1 : 0
    })
  }, [run, trained.shown, when])

  const forecasts = useMemo(() => {
    if (!run || !shot) return null
    const at = (g: number, b: number) => toM(shot.paths[(g * P + b) * S], shot.paths[(g * P + b) * S + 1])
    const target = Int32Array.from({ length: P }, (_, b) => nearestTarget(...at(F - 1, b)))
    const trails: Polyline[] = TARGETS.map(() => ({ x: [], y: [] }))
    const idx = Array.from({ length: P }, (_, b) => b).filter((b) => mask[b] === 1)
    for (const b of idx) {
      const line = trails[target[b]]
      for (let g = 0; g <= f; g++) {
        const [x, y] = at(g, b)
        line.x.push(x)
        line.y.push(y)
      }
      line.x.push(Number.NaN)
      line.y.push(Number.NaN)
    }
    const nowAt = Array.from({ length: P }, (_, b) => at(f, b))
    const share = TARGETS.map((_, k) => idx.filter((b) => target[b] === k).length / Math.max(1, idx.length))
    const pinPath: Polyline = { x: [], y: [] }
    for (let g = 0; g <= f; g++) {
      const [x, y] = at(g, pin)
      pinPath.x.push(x)
      pinPath.y.push(y)
    }
    return { trails, nowAt, idx, target, share, pinPath }
  }, [run, shot, f, F, P, S, pin, mask, toM])
  const walks = useMemo(() => {
    if (!run) return null
    const line: Polyline = { x: [], y: [] }
    const G = T + 1
    const counts = TARGETS.map(() => 0)
    let m = 0
    for (let b = 0; b < P; b++) {
      if (mask[b] !== 1) continue
      for (let g = 0; g < G; g++) {
        const [x, y] = toM(run.targets[(b * G + g) * 2], run.targets[(b * G + g) * 2 + 1])
        line.x.push(x)
        line.y.push(y)
      }
      line.x.push(Number.NaN)
      line.y.push(Number.NaN)
      counts[run.groups[run.shown[b]]]++
      m++
    }
    return { line, share: counts.map((c) => c / Math.max(1, m)) }
  }, [run, T, P, mask, toM])

  const pinAt = (p: readonly [number, number]) => {
    if (!forecasts) return
    let best = forecasts.idx[0] ?? 0
    for (const b of forecasts.idx)
      if (
        Math.hypot(forecasts.nowAt[b][0] - p[0], forecasts.nowAt[b][1] - p[1]) <
        Math.hypot(forecasts.nowAt[best][0] - p[0], forecasts.nowAt[best][1] - p[1])
      )
        best = b
    setPinned(best)
  }

  const name = modelName(run, trained.shown?.settings.loss === 'end' ? trained.shown.settings.path : undefined)
  const pending = !trained.shown ? (trained.running ? 'training…' : 'press Train to start') : undefined
  const buildHouse = useCallback(
    (fig: Figure) => {
      const heads: PointSet[] = forecasts
        ? TARGETS.flatMap((label, k) => {
            const idx = forecasts.idx.filter((b) => forecasts.target[b] === k)
            return idx.length
              ? [
                  {
                    name: label,
                    x: idx.map((b) => forecasts.nowAt[b][0]),
                    y: idx.map((b) => forecasts.nowAt[b][1]),
                    colour: tab(t, k),
                    size: 4,
                  },
                ]
              : []
          })
        : []
      const layers: Layer[] = present([
        walks &&
          walks.line.x.length > 0 &&
          lines([{ name: 'walks', ...walks.line, colour: t.muted, width: 1, opacity: 0.35 }]),
        lines([
          { name: 'furniture', ...FURNITURE, colour: t.muted, width: 1 },
          { name: 'walls', ...WALLS, colour: t.fg, width: 3 },
        ]),
        points([
          {
            name: 'rooms',
            x: FLOORPLAN.rooms.map((r) => r.at[0]),
            y: FLOORPLAN.rooms.map((r) => r.at[1]),
            labels: FLOORPLAN.rooms.map((r) => r.name),
            labelPosition: 'inside',
            labelColour: t.muted,
            symbol: 'none',
            colour: t.muted,
          },
          {
            name: 'sofa',
            x: [FLOORPLAN.origin[0]],
            y: [FLOORPLAN.origin[1]],
            labels: ['sofa (start)'],
            labelPosition: 'right',
            colour: t.fg,
            size: 6,
          },
        ]),
        forecasts &&
          lines(
            forecasts.trails.flatMap((s, k) =>
              s.x.length > 0 ? [{ name: TARGETS[k], ...s, colour: tab(t, k), width: 1, opacity: 0.5 }] : [],
            ),
          ),
        heads.length > 0 && points(heads),
        forecasts && lines([{ name: 'pinned forecast', ...forecasts.pinPath, colour: t.fg, width: 2.5 }]),
      ])
      return cartesian(layers, {
        figure: fig,
        title: pending ?? name + ': forecasts at t = ' + f3(now),
        legend: false,
        aspect: 'equal',
        x: { label: 'x (m)', limits: [-0.6, FLOORPLAN.width + 0.6] },
        y: { label: 'y (m)', limits: [-0.6, FLOORPLAN.height + 0.6] },
      })
    },
    [forecasts, walks, pending, name, now, t],
  )
  const buildPosterior = useCallback(
    (fig: Figure) =>
      cartesian(run && shot ? posteriorLayers(t, run.gridTimes, shot.weights, P, K, pin, now) : [], {
        figure: fig,
        title: K > 1 ? 'π(t) along the pinned forecast' : 'one VF: π = 1',
        legend: false,
        x: { label: 't (× 10 s)', limits: [0, 1] },
        y: { label: 'πₖ(t)', limits: [0, 1] },
      }),
    [run, shot, P, K, pin, now, t],
  )
  const buildShares = useCallback(
    (fig: Figure) =>
      cartesian(
        walks
          ? [
              bars(TARGETS, [
                { name: 'walks', values: walks.share, colour: t.muted },
                ...(forecasts ? [{ name: 'forecasts', values: forecasts.share, colour: t.fg }] : []),
              ]),
            ]
          : [],
        { figure: fig, title: 'where the walks and the forecasts end', y: { label: 'share', limits: [0, 1] } },
      ),
    [walks, forecasts, t],
  )
  const pinNow = forecasts ? forecasts.nowAt[pin] : undefined
  const pinTool = pinNow ? (
    <DraggablePoints
      points={[pinNow]}
      onChange={(pts) => {
        if (pts[0]) pinAt(pts[0])
      }}
      place
      colour={t.fg}
      labels={['pinned forecast']}
    />
  ) : null

  const status = trained.running
    ? Math.round(trained.progress * v.steps) + ' / ' + v.steps + ' iterations'
    : run
      ? run.done + ' iterations trained' + (run.error ? ' (stopped: ' + run.error + ')' : '')
      : ''
  const controls = (
    <div className="flex w-full flex-col gap-3">
      <ControlPanel title="1 · walks (synthetic)" columns={3}>
        <Select label="when" value={v.timeOfDay} options={WHEN} onChange={(timeOfDay) => set({ timeOfDay })} />
        <NumberField
          label="walks"
          value={v.walks}
          onChange={(walks) => set({ walks })}
          min={8}
          max={1000}
          step={1}
          integer
          ladder={[80, 160, 320]}
        />
        <Toggle
          label="time of day as an input (cyclic, §4.2)"
          value={v.context}
          onChange={(context) => set({ context })}
        />
      </ControlPanel>
      <ControlPanel title="2 · model (fig. 6)" columns={3}>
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
        <Toggle label="augmented (A-)" value={v.augment} onChange={(augment) => set({ augment })} />
      </ControlPanel>
      <ControlPanel title="3 · losses" columns={2}>
        <Select label="predictive loss" value={v.loss} options={LOSSES} onChange={(loss) => set({ loss })} />
      </ControlPanel>
      {/* FLoss penalises any deviation from the path, so TLoss and VLoss are offered only without it (§4.1.3). */}
      {v.loss === 'end' && <LossControls values={v} onChange={set} title="TLoss and VLoss (end point only)" />}
      <PiControls values={v} onChange={set} />
      <FieldControls values={v} onChange={set} />
      <SolverControls
        values={v}
        onChange={({ shown, ...p }) => set(shown === null || shown === undefined ? p : { ...p, shown })}
      />
      <TrainingControls values={v} onChange={set} />
      <TrainBar run={trained} status={status} />
      <ControlPanel title="view" columns={2}>
        <Select label="starts shown" value={when} options={SHOWN} onChange={setWhen} />
        {slider}
      </ControlPanel>
      <Player
        controller={playback}
        stamp={(i) => 't = ' + f3(run?.frameTimes[i] ?? 0) + ' (' + f3(10 * (run?.frameTimes[i] ?? 0)) + ' s)'}
      />
    </div>
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Forecasts in the house"
        purpose="Where each model expects a person leaving the sofa to walk, against where the walks went."
        playback={playback}
        controls={controls}
        readouts={[
          { label: 'model', value: name || '—' },
          { label: 'iteration', value: shot ? String(shot.step) : '—' },
          { label: 'predictive loss', value: f3(shot?.predictive) },
          {
            label: 'forecasts ending at door / kitchen / landing / study',
            value: forecasts ? forecasts.share.map((s) => Math.round(100 * s) + '%').join(' / ') : '—',
          },
          { label: 'NFE mean per path', value: f3(shot ? meanOf(shot.nfe) : undefined) },
        ]}
        caption={
          'The walks are synthetic (svfm-data.ts floorplanWalks, on omai random keys), made to stand in for the paper' +
          "'" +
          's LiDAR and SLAM recordings, which are not available. An SVFM run composed on omai-engine (svfm-run.ts) trains a model to forecast the walk from the sofa over 10 s (t ∈ [0, 1], a grid of 10 intervals) with FLoss (eq. 11: the mixture density, or the squared error for one VF, at every grid time against the walk interpolated by omai cubicSpline) or on the end point alone. Left: the house, the shown walks (grey) and 200 forecasts from their starts up to the time t, each a realised path (§3: one component draw from π and one sample of the stochastic VF per path, solved by omai solveIvp), coloured by the target its end lies nearest. π chooses which field (linear by default) and the fields carry the dynamics. A single VF forecasts one path, toward the mean of the four destinations; components of a mixture take the branches where the walks split at the doorways (fig. 4a), and stochastic VFs spread the forecasts along each branch (figs. 4b–c, 6). Top right: the component posterior π(t) along the pinned forecast (drag the ink handle, or click on the house, to pin the nearest forecast): flat under pick and stick, filtered at every grid time under forward filtering (eq. 5). Bottom right: where the forecasts end against where the walks went. With walks by day and by night and the time of day as an input, the forecasts for night starts favour the landing (fig. 12b); choose which starts to show below. Play time t; the model field (or the training figure' +
          "'" +
          's marker) picks the checkpoint.' +
          (run?.error ? ' Run stopped: ' + run.error : '')
        }
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
          <div className="md:col-span-2">
            <ResponsiveChart aspect={12.6 / 7.6} build={buildHouse} overlay={pinTool} />
          </div>
          <div className="flex flex-col gap-2">
            <ResponsiveChart aspect={1.3} build={buildPosterior} />
            <ResponsiveChart aspect={1.3} build={buildShares} />
          </div>
        </div>
      </FigureFrame>
      <TrainingFigure run={run} marker={marker} lossLabel="objective" />
    </>
  )
}
