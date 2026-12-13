/**
 * Showcase: your classifier is secretly an energy-based model. Two classifiers trained side by side in the page's worker
 * (`jem-run.ts`, composed from omai-engine): by cross-entropy, and by JEM (cross-entropy plus contrastive divergence on
 * E(x) = −logsumexp f(x) with Langevin negatives). A logit shift c(x), added on the page, leaves p(y | x) alone and moves
 * the energy.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  cartesian,
  decisionRegions,
  heatmap,
  histogram,
  lines,
  points,
  type Layer,
  type PointSet,
} from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { add, logsumexp, neg, ravel, softmax, tensor, toArray, toFlat } from 'omai-engine/tensor'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import { classifierNet, type JemCheckpoint, type JemData, type JemInput, type JemRun } from './jem-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

const createWorker = () => new Worker(new URL('./jem.worker.ts', import.meta.url), { type: 'module' })

const DATASETS: readonly { value: JemData; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'blobs', label: 'three blobs' },
  { value: 'rings', label: 'two rings' },
  { value: 'four', label: 'four blobs' },
]
type ShiftKind = 'none' | 'radial' | 'tilt' | 'bump'
const SHIFTS: readonly { value: ShiftKind; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'radial', label: 'a‖x‖²' },
  { value: 'tilt', label: 'a·x₁' },
  { value: 'bump', label: 'a·exp(−‖x‖²/2)' },
]

/** The logit shift c(x) at a point. */
function shiftAt(kind: ShiftKind, a: number, x: number, y: number): number {
  if (kind === 'radial') return a * (x * x + y * y)
  if (kind === 'tilt') return a * x
  if (kind === 'bump') return a * Math.exp(-(x * x + y * y) / 2)
  return 0
}

/** Fields of one model at a checkpoint after the logit shift: class probability grids and the energy, as rows. */
function fieldsOf(shot: JemCheckpoint, gridX: readonly number[], shift: readonly number[]) {
  const G = gridX.length
  const logits = add(tensor(shot.logits), tensor(shift.map((c) => [c])))
  const probs = toArray(softmax(logits, -1)) as number[][]
  const energy = toFlat(neg(logsumexp(logits, -1)))
  const K = shot.logits[0]?.length ?? 1
  const rows = (v: (i: number) => number) =>
    Array.from({ length: G }, (_, i) => Array.from({ length: G }, (_, j) => v(i * G + j)))
  return {
    probabilities: Array.from({ length: K }, (_, k) => rows((p) => probs[p]?.[k] ?? 0)),
    energy: rows((p) => energy[p] ?? Number.NaN),
  }
}

type Fields = ReturnType<typeof fieldsOf>

/** The training points as one muted layer. */
const dataLayer = (data: readonly (readonly number[])[], t: Tok): Layer =>
  points([
    {
      name: 'data',
      x: data.map((p) => p[0] ?? 0),
      y: data.map((p) => p[1] ?? 0),
      colour: t.muted,
      size: 3,
      opacity: 0.5,
      outline: false,
    },
  ])

/** A plane chart on the box, equal aspect; an empty layer list keeps the axes. */
function plane(fig: Figure, layers: readonly Layer[], box: number, title: string, t: Tok) {
  return cartesian(
    layers.length > 0 ? [...layers] : [lines([{ x: [-box, box], y: [0, 0], colour: t.grid, width: 0.5 }])],
    {
      figure: fig,
      aspect: 'equal',
      legend: false,
      title,
      x: { label: 'x₁', limits: [-box, box] },
      y: { label: 'x₂', limits: [-box, box] },
    },
  )
}

/** Decision regions (with their boundaries when asked) under the training points. */
function regionLayers(
  fields: Fields | null,
  gridX: readonly number[],
  colours: readonly string[],
  boundary: boolean,
  classPoints: Layer | null,
): Layer[] {
  const layers: Layer[] = []
  if (fields)
    layers.push(
      decisionRegions(fields.probabilities, { x: gridX, y: gridX, colours, boundaries: boundary, opacity: 0.35 }),
    )
  if (classPoints) layers.push(classPoints)
  return layers
}

/** The energy on one colour range per model, the data, and Langevin samples of p(x) in ink. */
function energyLayers(
  fields: Fields | null,
  shot: JemCheckpoint | undefined,
  range: [number, number],
  gridX: readonly number[],
  data: Layer | null,
  t: Tok,
): Layer[] {
  const layers: Layer[] = []
  if (fields)
    layers.push(heatmap(fields.energy, { x: gridX, y: gridX, ramp: 'blues', range, label: 'E(x)', opacity: 0.85 }))
  if (data) layers.push(data)
  if (shot)
    layers.push(
      points([
        {
          name: 'Langevin samples of p(x)',
          x: shot.samples.map((p) => p[0] ?? 0),
          y: shot.samples.map((p) => p[1] ?? 0),
          colour: t.fg,
          size: 4,
        },
      ]),
    )
  return layers
}

/** The data and the samples of each p(x | y), one colour per class. */
function conditionalLayers(
  shot: JemCheckpoint | undefined,
  names: readonly string[],
  data: Layer | null,
  t: Tok,
): Layer[] {
  const layers: Layer[] = []
  if (data) layers.push(data)
  if (shot)
    layers.push(
      points(
        shot.conditional.map((s, k) => ({
          name: `samples of p(x | ${names[k] ?? k})`,
          x: s.map((p) => p[0] ?? 0),
          y: s.map((p) => p[1] ?? 0),
          colour: tab(t, k),
          size: 4,
        })),
      ),
    )
  return layers
}

/** A metric of both models against the update. */
function metricChart(
  fig: Figure,
  title: string,
  label: string,
  x: readonly number[],
  ceY: readonly number[],
  jemY: readonly number[],
  steps: number,
  t: Tok,
  limits?: [number, number],
) {
  return cartesian(
    x.length > 0
      ? [
          lines([
            { name: 'cross-entropy', x: [...x], y: [...ceY], colour: tab(t, 4), markers: true },
            { name: 'JEM', x: [...x], y: [...jemY], colour: tab(t, 5), markers: true },
          ]),
        ]
      : [lines([{ x: [0, steps], y: [0, 0], colour: t.grid, width: 0.5 }])],
    { figure: fig, title, x: { label: 'update', limits: [0, steps] }, y: { label, ...(limits ? { limits } : {}) } },
  )
}

/** Histograms of the energy at the test points and at the far shell, on shared bins. */
function oodChart(fig: Figure, title: string, shot: JemCheckpoint | undefined, t: Tok) {
  if (!shot) return cartesian([lines([{ x: [0, 1], y: [0, 0], colour: t.grid, width: 0.5 }])], { figure: fig, title })
  const all = [...shot.testEnergy, ...shot.oodEnergy]
  const range: [number, number] = [Math.min(...all), Math.max(...all)]
  return cartesian(
    [
      histogram(shot.testEnergy, {
        bins: 30,
        range,
        density: true,
        name: 'test points',
        colour: tab(t, 4),
        opacity: 0.6,
      }),
      histogram(shot.oodEnergy, {
        bins: 30,
        range,
        density: true,
        name: 'out-of-distribution shell',
        colour: tab(t, 5),
        opacity: 0.6,
      }),
    ],
    { figure: fig, title, x: { label: 'energy E(x)' }, y: { label: 'density' } },
  )
}

export function JemShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    data: 'moons' as JemData,
    hidden: 64,
    steps: 600,
    seed: 1,
    langevinSteps: 20,
    langevinStepSize: 0.02,
    reinitialise: 0.05,
    regularisation: 0.1,
    shift: 'radial' as ShiftKind,
    amount: 0,
    boundary: true as boolean,
  })
  const { shift: shiftKind, amount, boundary, ...rest } = values
  const settings: JemInput = { ...rest }
  const trained = useWorkerRun<JemInput, JemRun>(settings, (s) => s, createWorker)
  const result = trained.shown?.result ?? null
  const K = result?.classes ?? 2
  const ceShots = useMemo(() => result?.crossEntropy ?? [], [result])
  const jemShots = useMemo(() => result?.jem ?? [], [result])
  const count = Math.min(ceShots.length, jemShots.length)
  const playback = usePlayback(Math.max(1, count), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, count - 1))
  const ce = ceShots[index]
  const jem = jemShots[index]
  const pickStep = (s: number) => {
    let best = 0
    for (let i = 0; i < count; i++)
      if (Math.abs((ceShots[i]?.step ?? 0) - s) < Math.abs((ceShots[best]?.step ?? 0) - s)) best = i
    pause()
    seek(best)
  }

  const gridX = useMemo(() => result?.gridX ?? [], [result])
  const shift = useMemo(
    () => gridX.flatMap((gy) => gridX.map((gx) => shiftAt(shiftKind, amount, gx, gy))),
    [gridX, shiftKind, amount],
  )
  const ceFields = useMemo(() => (ce ? fieldsOf(ce, gridX, shift) : null), [ce, gridX, shift])
  const jemFields = useMemo(() => (jem ? fieldsOf(jem, gridX, shift) : null), [jem, gridX, shift])
  // One colour range per model for the whole run (from the unshifted final energies), so checkpoints compare.
  const rangeOf = useCallback(
    (shots: readonly JemCheckpoint[]): [number, number] => {
      const last = shots.at(-1)
      if (!last) return [0, 1]
      const e = fieldsOf(last, gridX, new Array<number>(last.logits.length).fill(0)).energy.flat()
      return [Math.min(...e), Math.max(...e)]
    },
    [gridX],
  )
  const ceRange = useMemo(() => rangeOf(ceShots), [rangeOf, ceShots])
  const jemRange = useMemo(() => rangeOf(jemShots), [rangeOf, jemShots])

  // The probe: p(y | x) and the energy of both models at a draggable point.
  const [probe, setProbe] = useState<[number, number]>([0.5, 0.25])
  const hidden = result?.input.hidden ?? values.hidden
  const net = useMemo(() => classifierNet(hidden, K), [hidden, K])
  const unravel = useMemo(() => ravel(net.params).unravel, [net])
  const probeAt = (shot: JemCheckpoint | undefined) => {
    if (!shot) return null
    const c = shiftAt(shiftKind, amount, probe[0], probe[1])
    const logits = add(net.apply(unravel(shot.params), tensor([probe])), c)
    return { p: toFlat(softmax(logits, -1)), energy: toFlat(neg(logsumexp(logits, -1)))[0] }
  }
  const ceProbe = probeAt(ce)
  const jemProbe = probeAt(jem)

  const box = result?.box ?? 3
  const title = !result ? (trained.running ? 'training…' : 'press Train to start') : undefined
  const names = useMemo(() => Array.from({ length: K }, (_, k) => `class ${k + 1}`), [K])
  const classPoints = useMemo((): Layer | null => {
    if (!result) return null
    const sets: PointSet[] = names.map((name, k) => {
      const own = result.data.filter((_, i) => result.labels[i] === k)
      return {
        name,
        x: own.map((p) => p[0] ?? 0),
        y: own.map((p) => p[1] ?? 0),
        colour: tab(t, k),
        size: 3,
        outline: false,
      }
    })
    return points(sets)
  }, [result, names, t])
  const mutedData = useMemo((): Layer | null => (result ? dataLayer(result.data, t) : null), [result, t])
  const colours = useMemo(() => names.map((_, k) => tab(t, k)), [names, t])

  const ceRegions = useMemo(
    () => regionLayers(ceFields, gridX, colours, boundary, classPoints),
    [ceFields, gridX, colours, boundary, classPoints],
  )
  const jemRegions = useMemo(
    () => regionLayers(jemFields, gridX, colours, boundary, classPoints),
    [jemFields, gridX, colours, boundary, classPoints],
  )
  const trueLayers = useMemo((): Layer[] => {
    const layers: Layer[] = []
    if (result?.trueLogDensity) {
      // The true energy −log p(x), its colour range capped 12 nats above the minimum (it grows without bound off the data).
      const G = gridX.length
      const e = result.trueLogDensity.map((v) => -v)
      const lo = Math.min(...e)
      const z = Array.from({ length: G }, (_, i) => e.slice(i * G, (i + 1) * G))
      layers.push(
        heatmap(z, { x: gridX, y: gridX, ramp: 'blues', range: [lo, lo + 12], label: '−log p(x)', opacity: 0.85 }),
      )
    }
    if (mutedData) layers.push(mutedData)
    return layers
  }, [result, gridX, mutedData])
  const ceEnergy = useMemo(
    () => energyLayers(ceFields, ce, ceRange, gridX, mutedData, t),
    [ceFields, ce, ceRange, gridX, mutedData, t],
  )
  const jemEnergy = useMemo(
    () => energyLayers(jemFields, jem, jemRange, gridX, mutedData, t),
    [jemFields, jem, jemRange, gridX, mutedData, t],
  )
  const ceConditional = useMemo(() => conditionalLayers(ce, names, mutedData, t), [ce, names, mutedData, t])
  const jemConditional = useMemo(() => conditionalLayers(jem, names, mutedData, t), [jem, names, mutedData, t])

  const buildCeRegions = useCallback(
    (fig: Figure) => plane(fig, ceRegions, box, title ?? 'cross-entropy: decision regions', t),
    [ceRegions, box, title, t],
  )
  const buildJemRegions = useCallback(
    (fig: Figure) => plane(fig, jemRegions, box, title ?? 'JEM: decision regions', t),
    [jemRegions, box, title, t],
  )
  const buildTrue = useCallback(
    (fig: Figure) => plane(fig, trueLayers, box, title ?? 'true energy −log p(x)', t),
    [trueLayers, box, title, t],
  )
  const buildCeEnergy = useCallback(
    (fig: Figure) => plane(fig, ceEnergy, box, title ?? 'cross-entropy: energy and samples', t),
    [ceEnergy, box, title, t],
  )
  const buildJemEnergy = useCallback(
    (fig: Figure) => plane(fig, jemEnergy, box, title ?? 'JEM: energy and samples', t),
    [jemEnergy, box, title, t],
  )
  const buildCeConditional = useCallback(
    (fig: Figure) => plane(fig, ceConditional, box, title ?? 'cross-entropy: samples of p(x | y)', t),
    [ceConditional, box, title, t],
  )
  const buildJemConditional = useCallback(
    (fig: Figure) => plane(fig, jemConditional, box, title ?? 'JEM: samples of p(x | y)', t),
    [jemConditional, box, title, t],
  )

  const steps = result?.input.steps ?? values.steps
  const metrics = useMemo(() => {
    const c = ceShots.slice(0, count)
    const j = jemShots.slice(0, count)
    return {
      x: c.map((s) => s.step),
      ceEce: c.map((s) => s.ece),
      jemEce: j.map((s) => s.ece),
      ceAuc: c.map((s) => s.oodAuroc),
      jemAuc: j.map((s) => s.oodAuroc),
    }
  }, [ceShots, jemShots, count])
  const buildEce = useCallback(
    (fig: Figure) => metricChart(fig, 'calibration', 'test ECE', metrics.x, metrics.ceEce, metrics.jemEce, steps, t),
    [metrics, steps, t],
  )
  const buildAuc = useCallback(
    (fig: Figure) =>
      metricChart(
        fig,
        'out-of-distribution detection',
        'OOD AUROC of −E(x)',
        metrics.x,
        metrics.ceAuc,
        metrics.jemAuc,
        steps,
        t,
        [0, 1],
      ),
    [metrics, steps, t],
  )
  const buildCeOod = useCallback(
    (fig: Figure) => oodChart(fig, title ?? 'cross-entropy: E(x) on test and far points', ce, t),
    [ce, title, t],
  )
  const buildJemOod = useCallback(
    (fig: Figure) => oodChart(fig, title ?? 'JEM: E(x) on test and far points', jem, t),
    [jem, title, t],
  )

  const probeOverlay = (
    <DraggablePoints
      points={[probe]}
      onChange={(ps) => {
        const p = ps[0]
        if (p) setProbe([p[0], p[1]])
      }}
      constrain={inBox([-3, 3], [-3, 3])}
      labels={['probe']}
    />
  )
  const marker =
    ce && result ? (
      <DraggableLine
        axis="x"
        value={ce.step}
        onChange={pickStep}
        min={0}
        max={result.input.steps}
        label={`update ${ce.step}`}
      />
    ) : undefined
  const status = trained.running
    ? `${Math.round(trained.progress * values.steps)} / ${values.steps} updates`
    : result
      ? `${result.input.steps} updates trained`
      : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Your classifier is secretly an energy-based model"
      purpose="Adding any c(x) to every logit leaves p(y | x) unchanged, so a softmax classifier leaves its density p(x) ∝ Σ_y exp f(x)[y] free; JEM trains that density too, and only then do its energy and Langevin samples follow the data."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data and model" columns={4}>
            <Select label="data" value={values.data} options={DATASETS} onChange={(v) => set({ data: v })} />
            <NumberField
              label="hidden width (2 layers, SiLU)"
              value={values.hidden}
              onChange={(v) => set({ hidden: v })}
              min={4}
              max={256}
              step={1}
              integer
              ladder={[32, 64]}
            />
            <NumberField
              label="updates"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={10000}
              step={1}
              integer
              ladder={[300, 600, 1000]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · Langevin negatives (JEM)" columns={4}>
            <NumberField
              label="steps per draw K"
              value={values.langevinSteps}
              onChange={(v) => set({ langevinSteps: v })}
              min={1}
              max={100}
              step={1}
              integer
              ladder={[5, 10, 20, 40]}
            />
            <NumberField
              label="step size α"
              value={values.langevinStepSize}
              onChange={(v) => set({ langevinStepSize: v })}
              min={1e-4}
              max={1}
              step={1e-4}
              log
              ladder={[0.005, 0.01, 0.02, 0.05]}
            />
            <NumberField
              label="restart probability ρ"
              value={values.reinitialise}
              onChange={(v) => set({ reinitialise: v })}
              min={0}
              max={1}
              step={0.01}
              ladder={[0, 0.05, 0.2]}
            />
            <NumberField
              label="energy penalty"
              value={values.regularisation}
              onChange={(v) => set({ regularisation: v })}
              min={0}
              max={10}
              step={0.01}
              ladder={[0, 0.1, 1]}
            />
          </ControlPanel>
          <ControlPanel title="3 · logit shift c(x), added to every logit after training" columns={3}>
            <Select label="c(x)" value={shiftKind} options={SHIFTS} onChange={(v) => set({ shift: v })} />
            <NumberField label="a" value={amount} onChange={(v) => set({ amount: v })} min={-3} max={3} step={0.1} />
            <Toggle label="decision boundaries" value={boundary} onChange={(v) => set({ boundary: v })} />
          </ControlPanel>
          <TrainBar run={trained} status={status} />
          <Player
            controller={playback}
            stamp={(i) => `checkpoint: update ${ceShots[Math.min(i, ceShots.length - 1)]?.step ?? 0}`}
          />
        </div>
      }
      readouts={[
        {
          label: 'probe: p(y | x), cross-entropy',
          value: ceProbe ? Array.from(ceProbe.p, (v) => f3(v)).join(' · ') : '—',
        },
        { label: 'probe: p(y | x), JEM', value: jemProbe ? Array.from(jemProbe.p, (v) => f3(v)).join(' · ') : '—' },
        { label: 'probe: E(x) − c(x), cross-entropy', value: ceProbe ? f3(ceProbe.energy) : '—' },
        { label: 'probe: E(x) − c(x), JEM', value: jemProbe ? f3(jemProbe.energy) : '—' },
        {
          label: `update ${ce?.step ?? 0}: accuracy CE / JEM`,
          value: ce && jem ? `${f3(ce.accuracy)} / ${f3(jem.accuracy)}` : '—',
        },
        { label: 'test ECE CE / JEM', value: ce && jem ? `${f3(ce.ece)} / ${f3(jem.ece)}` : '—' },
        { label: 'OOD AUROC CE / JEM', value: ce && jem ? `${f3(ce.oodAuroc)} / ${f3(jem.oodAuroc)}` : '—' },
      ]}
      caption={`The run in the page's worker, composed from omai-engine: two MLP classifiers (2 → ${hidden} → ${hidden} → K, SiLU) from the same initial parameters and minibatches (64 points, Adam at 0.001); one trained by softmax cross-entropy, one by JEM (cross-entropy plus persistent contrastive divergence on E(x) = −logsumexp f(x), negatives by short-run Langevin from a replay buffer of 1000). The test set is a second draw; the far points are 200 uniform on the shell 3 ≤ ‖x‖ ≤ 4. Rows: decision regions (with the decision boundaries on, ink lines where the argmax class changes) and the true energy −log p(x) from the dataset's density; the energy with 150 Langevin samples of p(x) started uniform on the box (ink) and the test calibration error; samples of each p(x | y) ∝ exp f(x)[y] and the OOD AUROC of −E(x); the energy at test points against the far shell. The logit shift adds c(x) to both models' logits: the regions and p(y | x) at the probe do not move while the energy does. Drag the probe on the region plots; play the checkpoints or drag the update marker.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1} build={buildCeRegions} overlay={probeOverlay} />
        <ResponsiveChart aspect={1} build={buildJemRegions} overlay={probeOverlay} />
        <ResponsiveChart aspect={1} build={buildTrue} />
        <ResponsiveChart aspect={1} build={buildCeEnergy} />
        <ResponsiveChart aspect={1} build={buildJemEnergy} />
        <ResponsiveChart aspect={1} build={buildEce} overlay={marker} />
        <ResponsiveChart aspect={1} build={buildCeConditional} />
        <ResponsiveChart aspect={1} build={buildJemConditional} />
        <ResponsiveChart aspect={1} build={buildAuc} overlay={marker} />
      </div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={2} build={buildCeOod} />
        <ResponsiveChart aspect={2} build={buildJemOod} />
      </div>
    </FigureFrame>
  )
}
