/**
 * Shared pieces of the stochastic vector field mixture pages: model settings with their defaults and control panels,
 * their run options, plain-array geometry and the checkpoint picker (the training figure is in training-figure.tsx).
 * The run's types are in svfm-types.ts.
 */
import { useState, type ReactNode } from 'react'
import { item, mean } from 'omai-engine/tensor'
import { quantile } from 'omai-engine/stats'
import type { FieldArrow } from 'omai-render/charts'
import { ControlPanel, DraggableLine, NumberField, Toggle, Select } from 'omai-render/react'
import { formatValue } from '@lab/views/format'
import type { SvfmLossSettings, SvfmRun, SvfmRunOptions } from './svfm-types'

export const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'

/** The lattice of fig. 6 without augmentation: a VF, one stochastic VF, a mixture of VFs, a mixture of SVFs. */
export const MODELS = [
  { value: 'vf', label: 'VF (a neural ODE)' },
  { value: 'svf', label: 'SVF (one stochastic VF)' },
  { value: 'vfm', label: 'VFM (a mixture of VFs)' },
  { value: 'svfm', label: 'SVFM (a mixture of stochastic VFs)' },
] as const
export type ModelKind = (typeof MODELS)[number]['value']
export const isMixture = (m: unknown) => m === 'vfm' || m === 'svfm'

export const SELECTIONS = [
  { value: 'pick-and-stick', label: 'pick and stick' },
  { value: 'forward-filtering', label: 'forward filtering' },
] as const
export type Selection = (typeof SELECTIONS)[number]['value']

/** TLoss, VLoss and both (TVLoss): the path regularisers of §2.3.1. */
export const PATH_LOSSES = [
  { value: 'none', label: 'none' },
  { value: 'T', label: 'TLoss' },
  { value: 'V', label: 'VLoss' },
  { value: 'TV', label: 'TVLoss (both)' },
] as const
export type PathLoss = (typeof PATH_LOSSES)[number]['value']

/** The model fields of a run's options. */
export function modelOptions(
  model: ModelKind,
  components: number,
  selection: string,
  augment: boolean,
): Pick<SvfmRunOptions, 'components' | 'stochastic' | 'selection' | 'augment'> {
  return {
    components: isMixture(model) ? components : 1,
    stochastic: model === 'svf' || model === 'svfm',
    selection: selection as SvfmRunOptions['selection'],
    augment: augment ? 1 : 0,
  }
}

/** The loss settings of a path regulariser (TLoss and VLoss are refused with FLoss by the run as well). */
export function pathLosses(path: PathLoss, lambdaT: number, lambdaV = lambdaT, forecast = false): SvfmLossSettings {
  if (forecast) return { forecast: true }
  return {
    transport: path === 'T' || path === 'TV',
    variance: path === 'V' || path === 'TV',
    transportWeight: lambdaT,
    varianceWeight: lambdaV,
  }
}

// ── Settings: defaults (spread into one useParams per figure) and the control panel of each row ────────────────────

/** A row's values and how to change some of them (`set` of useParams, or any patch setter). */
type RowProps<V> = { readonly values: V; readonly onChange: (patch: Partial<V>) => void; readonly title?: ReactNode }

/** The TLoss / VLoss row: which, and the weight λ of each (§2.3.1). */
export const LOSS_DEFAULTS = { path: 'none' as PathLoss, lambdaT: 0.1, lambdaV: 0.1 }
export type LossValues = typeof LOSS_DEFAULTS
const LAMBDA_LADDER = [0.01, 0.1, 1]
export function LossControls({ values, onChange, title = 'path losses' }: RowProps<LossValues>) {
  return (
    <ControlPanel title={title} columns={3}>
      <Select label="TLoss / VLoss" value={values.path} options={PATH_LOSSES} onChange={(path) => onChange({ path })} />
      {(values.path === 'T' || values.path === 'TV') && (
        <NumberField
          label="λ of TLoss"
          value={values.lambdaT}
          onChange={(lambdaT) => onChange({ lambdaT })}
          min={1e-6}
          log
          ladder={LAMBDA_LADDER}
        />
      )}
      {(values.path === 'V' || values.path === 'TV') && (
        <NumberField
          label="λ of VLoss"
          value={values.lambdaV}
          onChange={(lambdaV) => onChange({ lambdaV })}
          min={1e-6}
          log
          ladder={LAMBDA_LADDER}
        />
      )}
    </ControlPanel>
  )
}

const ACTIVATIONS = [
  { value: 'relu', label: 'rectified (the paper)' },
  { value: 'tanh', label: 'tanh' },
  { value: 'softplus', label: 'softplus' },
] as const
type Activation = (typeof ACTIVATIONS)[number]['value']

/**
 * The π networks (eqs. 2–4): f_{π_t0} for π(t₀), and f_ψ, f_Ψ for forward filtering. π chooses which field and the
 * fields carry the dynamics, so π is kept simple: a constant, linear, or one small hidden layer (≤ 16 units).
 */
export const PI_DEFAULTS = {
  prior: 'state' as 'state' | 'constant',
  piLayers: 0,
  piHidden: 8,
  piActivation: 'relu' as Activation,
  temperature: 1,
  emissions: 'learned' as 'learned' | 'uniform',
  transitions: 'learned' as 'learned' | 'fixed',
  stickiness: 0.9,
}
export type PiValues = typeof PI_DEFAULTS
export function PiControls({ values, onChange, title = 'π network' }: RowProps<PiValues>) {
  return (
    <ControlPanel title={title} columns={4}>
      <Select
        label="π(t₀)"
        value={values.prior}
        options={[
          { value: 'state', label: 'a function of (h(t₀), t₀) (eq. 2)' },
          { value: 'constant', label: 'a learned constant' },
        ]}
        onChange={(prior) => onChange({ prior })}
      />
      <NumberField
        label="hidden layers (0: linear)"
        value={values.piLayers}
        onChange={(piLayers) => onChange({ piLayers })}
        min={0}
        max={1}
        integer
        ladder={[0, 1]}
      />
      {values.piLayers > 0 && (
        <NumberField
          label="hidden units"
          value={values.piHidden}
          onChange={(piHidden) => onChange({ piHidden })}
          min={1}
          max={16}
          integer
          ladder={[4, 8, 16]}
        />
      )}
      {values.piLayers > 0 && (
        <Select
          label="activation"
          value={values.piActivation}
          options={ACTIVATIONS}
          onChange={(piActivation) => onChange({ piActivation })}
        />
      )}
      <NumberField
        label="π(t₀) temperature"
        value={values.temperature}
        onChange={(temperature) => onChange({ temperature })}
        min={0.01}
        max={10}
        log
        ladder={[0.5, 1, 2]}
      />
      <Select
        label="emissions ψ (filtering, eq. 4)"
        value={values.emissions}
        options={[
          { value: 'learned', label: 'learned' },
          { value: 'uniform', label: 'uniform' },
        ]}
        onChange={(emissions) => onChange({ emissions })}
      />
      <Select
        label="transitions Ψ (filtering, eq. 3)"
        value={values.transitions}
        options={[
          { value: 'learned', label: 'learned' },
          { value: 'fixed', label: 'fixed' },
        ]}
        onChange={(transitions) => onChange({ transitions })}
      />
      <NumberField
        label="P(stay): fixed, or initial"
        value={values.stickiness}
        onChange={(stickiness) => onChange({ stickiness })}
        min={0.001}
        max={0.999}
        ladder={[0.5, 0.9, 0.99]}
      />
    </ControlPanel>
  )
}

/** The component VFs (figs. 2–3): their networks and the SVF variance heads. */
export const FIELD_DEFAULTS = {
  hidden: 32,
  layers: 1,
  activation: 'relu' as Activation,
  sharedTrunk: false as boolean,
  timeDependent: true as boolean,
  maxVariance: 0.5,
  varianceBias: -5,
  learnVariance: true as boolean,
}
export type FieldValues = typeof FIELD_DEFAULTS
export function FieldControls({ values, onChange, title = 'vector fields' }: RowProps<FieldValues>) {
  return (
    <ControlPanel title={title} columns={4}>
      <NumberField
        label="hidden units"
        value={values.hidden}
        onChange={(hidden) => onChange({ hidden })}
        min={1}
        max={256}
        integer
        ladder={[16, 32, 64]}
      />
      <NumberField
        label="hidden layers"
        value={values.layers}
        onChange={(layers) => onChange({ layers })}
        min={1}
        max={4}
        integer
        ladder={[1, 2]}
      />
      <Select
        label="activation"
        value={values.activation}
        options={ACTIVATIONS}
        onChange={(activation) => onChange({ activation })}
      />
      <NumberField
        label="largest SVF variance τ"
        value={values.maxVariance}
        onChange={(maxVariance) => onChange({ maxVariance })}
        min={0.001}
        max={2}
        ladder={[0.1, 0.25, 0.5, 1]}
      />
      <NumberField
        label="variance head initial bias"
        value={values.varianceBias}
        onChange={(varianceBias) => onChange({ varianceBias })}
        min={-10}
        max={5}
        ladder={[-5, -2, 0]}
      />
      <Toggle
        label="shared trunk (one output layer per component)"
        value={values.sharedTrunk}
        onChange={(sharedTrunk) => onChange({ sharedTrunk })}
      />
      <Toggle
        label="time-dependent f(h, t)"
        value={values.timeDependent}
        onChange={(timeDependent) => onChange({ timeDependent })}
      />
      <Toggle
        label="learn the variances (else held)"
        value={values.learnVariance}
        onChange={(learnVariance) => onChange({ learnVariance })}
      />
    </ControlPanel>
  )
}

/** The solver (training: fixed steps through the grid; evaluation: Dormand–Prince) and the grid. */
export const solverDefaults = (grid: number, shown: number | null) => ({
  method: 'rk4' as 'rk4' | 'euler' | 'dormand-prince',
  stepSize: 1 / grid,
  grid,
  rtol: 1e-4,
  /** Sampled paths shown (null: the figure draws none). */
  shown: shown as number | null,
})
export type SolverValues = ReturnType<typeof solverDefaults>
export function SolverControls({ values, onChange, title = 'solver' }: RowProps<SolverValues>) {
  return (
    <ControlPanel title={title} columns={values.shown === null ? 4 : 5}>
      <Select
        label="training solver"
        value={values.method}
        options={[
          { value: 'rk4', label: 'RK4' },
          { value: 'euler', label: 'Euler' },
          { value: 'dormand-prince', label: 'Dormand–Prince' },
        ]}
        onChange={(method) => onChange({ method })}
      />
      <NumberField
        label="step (fixed-step solvers)"
        value={values.stepSize}
        onChange={(stepSize) => onChange({ stepSize })}
        min={0.001}
        max={1}
        ladder={[0.05, 0.1, 0.2]}
      />
      <NumberField
        label="grid intervals T"
        value={values.grid}
        onChange={(grid) => onChange({ grid })}
        min={1}
        max={50}
        integer
        ladder={[5, 10, 20]}
      />
      <NumberField
        label="NFE rtol"
        value={values.rtol}
        onChange={(rtol) => onChange({ rtol })}
        min={1e-8}
        max={0.1}
        log
        ladder={[1e-3, 1e-4, 1e-6]}
      />
      {values.shown !== null && (
        <NumberField
          label="sampled paths shown"
          value={values.shown}
          onChange={(shown) => onChange({ shown })}
          min={1}
          max={1000}
          integer
          ladder={[50, 100, 200, 400]}
        />
      )}
    </ControlPanel>
  )
}

/** Run options from the π, field and solver rows. */
export function architecture(pi: PiValues, fields: FieldValues, solver: SolverValues | null): Partial<SvfmRunOptions> {
  return {
    hidden: fields.hidden,
    layers: fields.layers,
    activation: fields.activation,
    maxVariance: fields.maxVariance,
    ...(solver
      ? {
          grid: solver.grid,
          stepSize: solver.stepSize,
          rtol: solver.rtol,
          ...(solver.shown === null ? {} : { shown: solver.shown }),
        }
      : {}),
    architecture: {
      sharedTrunk: fields.sharedTrunk,
      timeDependent: fields.timeDependent,
      varianceBias: fields.varianceBias,
      learnVariance: fields.learnVariance,
      prior: pi.prior,
      piHidden: pi.piHidden,
      piLayers: pi.piLayers,
      piActivation: pi.piActivation,
      temperature: pi.temperature,
      emissions: pi.emissions,
      transitions: pi.transitions,
      stickiness: pi.stickiness,
      ...(solver ? { method: solver.method } : {}),
    },
  }
}

/** The name of a configuration, for titles: "SVFM (K = 4, pick and stick) + TVLoss". */
export function modelName(run: SvfmRun | null, path?: string): string {
  if (!run) return ''
  const kind = run.components > 1 ? (run.stochastic ? 'SVFM' : 'VFM') : run.stochastic ? 'SVF' : 'VF'
  const aug = run.stateDim > run.dim ? 'A-' : ''
  const k = run.components > 1 ? ` (K = ${run.components}, ${run.selection.replace(/-/g, ' ')})` : ''
  return `${aug}${kind}${k}${path && path !== 'none' ? ` + ${path === 'TV' ? 'TVLoss' : `${path}Loss`}` : ''}`
}

/**
 * Arrows of a field on a plane grid (x inner, y outer), scaled to `scale` data units per unit of field, capped at 0.9
 * of a cell: arrows for omai-render's `vectorField` (draw them in one muted colour).
 */
export function arrows(field: ArrayLike<number>, axis: ArrayLike<number>, scale: number): FieldArrow[] {
  const out: FieldArrow[] = []
  const cell = Math.abs(axis[1] - axis[0])
  const g = axis.length
  for (let i = 0; i < g; i++)
    for (let j = 0; j < g; j++) {
      const k = i * g + j
      let u = field[2 * k] * scale
      let v = field[2 * k + 1] * scale
      const len = Math.hypot(u, v)
      if (len < 1e-9) continue
      if (len > 0.9 * cell) {
        u *= (0.9 * cell) / len
        v *= (0.9 * cell) / len
      }
      out.push({ from: [axis[j], axis[i]], to: [axis[j] + u, axis[i] + v], magnitude: Math.hypot(u, v) })
    }
  return out
}

/** The 95th percentile of the arrow lengths of fields [g² × 2]. */
export function typicalLength(fields: readonly ArrayLike<number>[]): number {
  const lengths: number[] = []
  for (const f of fields) for (let i = 0; i < f.length / 2; i++) lengths.push(Math.hypot(f[2 * i], f[2 * i + 1]))
  return (lengths.length ? quantile(lengths, 0.95) : 0) || 1
}

/** A row-major g × g array as rows (for a heatmap). */
export const rows = (v: ArrayLike<number>, g: number, map: (x: number) => number = (x) => x) =>
  Array.from({ length: g }, (_, i) => Array.from({ length: g }, (__, j) => map(v[i * g + j])))

/** Every k-th entry of a long curve, with 1-based iterations. */
export function thin(values: Float64Array, max = 600): { x: number[]; y: number[] } {
  const stride = Math.max(1, Math.floor(values.length / max))
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < values.length; i += stride) {
    x.push(i)
    y.push(values[i])
  }
  return { x, y }
}

/** A choice that belongs to the run it was made on: a new run starts again from `fallback`. */
export function usePick(run: unknown, fallback = 0) {
  const [picked, setPicked] = useState<{ run: unknown; index: number } | null>(null)
  const index = picked && picked.run === run ? picked.index : fallback
  return [index, (i: number) => setPicked({ run, index: i })] as const
}

/**
 * The checkpoint shown (the latest by default), a marker for the training figure (a `DraggableLine` to pass as a
 * ResponsiveChart `overlay` on a chart whose x axis is the iteration) and a stepping field over the checkpoints.
 */
export function useCheckpoint(run: SvfmRun | null, runKey: unknown) {
  const shots = run?.checkpoints ?? []
  const [picked, pick] = usePick(runKey, Infinity)
  const index = Math.min(picked, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const pickStep = (step: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs(shots[best].step - step)) best = i
    })
    pick(best)
  }
  const marker = shot ? (
    <DraggableLine
      axis="x"
      value={shot.step}
      onChange={pickStep}
      min={0}
      max={shots[shots.length - 1]?.step ?? 0}
      label={`iteration ${shot.step}`}
    />
  ) : null
  const slider = (
    <NumberField
      label="model shown (training iteration)"
      value={index}
      onChange={(v) => pick(Math.round(v))}
      min={0}
      max={Math.max(1, shots.length - 1)}
      step={1}
      integer
      disabled={shots.length < 2}
      format={(i) => `iteration ${shots[Math.round(i)]?.step ?? 0}`}
    />
  )
  return { shot, index, marker, slider }
}

/** The mean of an array (NaN when empty). */
export const meanOf = (a: ArrayLike<number>) => (a.length ? item(mean(Array.from(a))) : Number.NaN)
