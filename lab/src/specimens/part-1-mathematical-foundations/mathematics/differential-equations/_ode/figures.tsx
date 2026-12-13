import {
  BACKWARD_EULER,
  DORMAND_PRINCE,
  EULER,
  HEUN,
  RK4,
  STORMER_VERLET,
  SYMPLECTIC_EULER,
  TRAPEZOID,
  VELOCITY_VERLET,
  backwardEuler,
  bdf,
  boundaryLocus,
  explicitRk,
  rk45,
  stabilityFunction,
  stabilityRegion,
  symplecticIntegrate,
  type OdeVectorField,
  type RungeKuttaCoefficients,
  type SeparableSystem,
  type SplittingMethod,
  type Stepper,
  type StepperState,
} from 'omai-engine/dynamics/ode'
import { mul, neg, sin, sub, tensor, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number) => formatNumber(v)

/** The index of the last entry of an ascending `ts` at or before `t` (0 if none). */
function upTo(ts: readonly number[], t: number): number {
  let lo = 0
  let hi = ts.length - 1
  if (hi < 0 || (ts[0] ?? 0) > t) return 0
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if ((ts[mid] ?? Infinity) <= t) lo = mid
    else hi = mid - 1
  }
  return lo
}

/** The extent of several arrays, ignoring non-finite values, padded by `pad` of its span. */
function extent(arrays: readonly (readonly number[])[], pad = 0.05): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const a of arrays)
    for (const v of a)
      if (Number.isFinite(v)) {
        lo = Math.min(lo, v)
        hi = Math.max(hi, v)
      }
  if (!(hi >= lo)) return [0, 1]
  const d = (hi - lo || Math.abs(hi) || 1) * pad
  return [lo - d, hi + d]
}

/** A log axis range: whole decades around the positive values. */
function decades(arrays: readonly (readonly number[])[]): [number, number] {
  const [lo, hi] = extent(
    arrays.map((a) => a.filter((v) => v > 0)),
    0,
  )
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

/** Frames of a Player over [0, tEnd]: `n` + 1 equally spaced times. */
const frameTime = (i: number, n: number, tEnd: number) => (tEnd * i) / n

/** One run of a stepper: the accepted steps' times, states, step sizes, rejections so far and evaluations so far. */
type Run = { t: number[]; y: number[][]; h: number[]; rejected: number[]; nfev: number[]; states: StepperState[] }

/** Drive an omai-engine stepper from (0, y0) to tEnd, one accepted step at a time (at most `maxSteps`). */
function march<S extends StepperState>(
  stepper: Stepper<S>,
  f: OdeVectorField,
  y0: readonly number[],
  tEnd: number,
  maxSteps: number,
  keep = 1,
): Run {
  let s = stepper.init(f, 0, tensor([...y0]), tEnd)
  const run: Run = { t: [0], y: [[...y0]], h: [NaN], rejected: [0], nfev: [s.counts.nfev], states: [s] }
  let rejected = 0
  for (let k = 1; s.status === 'running' && k <= maxSteps; k++) {
    s = stepper.step(s)
    rejected += Math.max(0, s.attempts.length - 1)
    if (k % keep === 0 || s.status !== 'running') {
      run.t.push(s.t)
      run.y.push(toFlat(s.y))
      run.h.push(Math.abs(s.t - s.tOld))
      run.rejected.push(rejected)
      run.nfev.push(s.counts.nfev)
      run.states.push(s)
    }
  }
  return run
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. A stiff problem: x′ = −λ(x − cos t). After a fast transient the solution follows the slow cos t, but an explicit
// method's step stays capped by stability however smooth the solution is.

const STIFF_END = 6
const STIFF_FRAMES = 240

function stiffRuns(lambda: number, h: number) {
  // Written with tensor operations, so the implicit methods take the Jacobian (−λ) by autodiff.
  const f: OdeVectorField = (t, x) => mul(-lambda, sub(x, Math.cos(t)))
  return [
    {
      name: 'Dormand–Prince (adaptive)',
      slot: 0,
      run: march(rk45({ rtol: 1e-4, atol: 1e-7 }), f, [0], STIFF_END, 200_000),
    },
    { name: 'implicit Euler (fixed h)', slot: 1, run: march(backwardEuler({ dt: h }), f, [0], STIFF_END, 200_000) },
    {
      name: 'BDF (adaptive, orders 1–5)',
      slot: 2,
      run: march(bdf({ rtol: 1e-4, atol: 1e-7 }), f, [0], STIFF_END, 200_000),
    },
  ]
}

export function StiffStepsSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ logLambda: 2.5, h: 0.1 })
  const { logLambda, h } = values
  const playback = usePlayback(STIFF_FRAMES + 1, { fps: 30 })
  const lambda = 10 ** logLambda
  const runs = useMemo(() => stiffRuns(lambda, h), [lambda, h])
  const exact = useMemo(() => {
    const ts = Array.from({ length: 400 }, (_, i) => (STIFF_END * i) / 399)
    const k = lambda * lambda + 1
    return {
      x: ts,
      y: ts.map(
        (s) => (lambda * (lambda * Math.cos(s) + Math.sin(s))) / k - ((lambda * lambda) / k) * Math.exp(-lambda * s),
      ),
    }
  }, [lambda])
  const ranges = useMemo(
    () => ({
      x: extent([exact.y, ...runs.map((r) => r.run.y.map((v) => v[0] ?? NaN))]),
      h: decades(runs.map((r) => r.run.h)),
    }),
    [exact, runs],
  )
  const tNow = frameTime(playback.frame, STIFF_FRAMES, STIFF_END)
  const at = runs.map((r) => upTo(r.run.t, tNow + 1e-12))
  const colours = [t.tab0, t.tab1, t.tab2]
  const dp = runs[0]?.run
  const dpAt = at[0] ?? 0
  const buildX = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact', x: exact.x, y: exact.y, colour: t.muted },
            ...runs.map((r, i) => ({
              name: r.name,
              x: r.run.t.slice(0, (at[i] ?? 0) + 1),
              y: r.run.y.slice(0, (at[i] ?? 0) + 1).map((v) => v[0] ?? NaN),
              colour: colours[r.slot] ?? t.fg,
            })),
          ]),
          points(
            runs.map((r, i) => ({
              name: `${r.name} now`,
              x: [r.run.t[at[i] ?? 0] ?? 0],
              y: [r.run.y[at[i] ?? 0]?.[0] ?? 0],
              colour: colours[r.slot] ?? t.fg,
              size: 8,
            })),
          ),
        ],
        { figure: fig, x: { label: 't', limits: [0, STIFF_END] }, y: { label: 'x', limits: ranges.x } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [exact, runs, at.join(','), ranges, t],
  )
  const buildH = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            runs.map((r, i) => ({
              name: r.name,
              x: r.run.t.slice(1, (at[i] ?? 0) + 1),
              y: r.run.h.slice(1, (at[i] ?? 0) + 1),
              colour: colours[r.slot] ?? t.fg,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 't', limits: [0, STIFF_END] },
          y: { label: 'step size h', scale: 'log', limits: ranges.h },
          legend: false,
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [runs, at.join(','), ranges, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Step sizes on a stiff problem"
      purpose="Stiffness caps an explicit method's step by stability, not accuracy: once the transient has died, Dormand–Prince still takes steps of about 3/λ, while implicit Euler and BDF follow the slow solution with large steps."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · problem and implicit step" columns={2}>
            <NumberField
              label="log₁₀ stiffness λ"
              value={logLambda}
              onChange={(v) => set({ logLambda: v })}
              min={0}
              max={3.5}
              step={0.1}
            />
            <NumberField
              label="h (implicit Euler)"
              value={h}
              onChange={(v) => set({ h: v })}
              min={0.02}
              max={1}
              step={0.02}
              ladder={[0.02, 0.05, 0.1, 0.2, 0.5, 1]}
            />
          </ControlPanel>
          <ControlPanel title="2 · time t">
            <Player controller={playback} stamp={(i) => `t = ${frameTime(i, STIFF_FRAMES, STIFF_END).toFixed(3)}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 't', value: tNow.toFixed(3) },
        { label: 'Dormand–Prince steps', value: `${dpAt} (${dp?.rejected[dpAt] ?? 0} rejected)` },
        { label: 'Dormand–Prince evaluations', value: String(dp?.nfev[dpAt] ?? 0) },
        { label: 'BDF evaluations', value: String(runs[2]?.run.nfev[at[2] ?? 0] ?? 0) },
        { label: 'Dormand–Prince step now', value: dpAt > 0 ? fmt(dp?.h[dpAt] ?? NaN) : '–' },
        { label: 'stability cap 3.3/λ', value: fmt(3.3 / lambda) },
      ]}
      caption="x′ = −λ(x − cos t), x(0) = 0 on [0, 6], by omai-engine's rk45 (Dormand–Prince), backwardEuler (fixed h) and bdf (scipy's variable-order BDF). Play to watch the three solvers advance, each with its current point. Top: the solutions so far and the exact one (grey). Bottom: the size of every step taken so far (log scale). Dormand–Prince's steps grow through the transient and then plateau at its stability limit; raise λ and the plateau falls in proportion, and the work grows with it. BDF's steps grow with the smooth solution regardless of λ."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={buildX} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2} build={buildH} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Energy drift on the pendulum: H(q, p) = ½p² − cos q.

const PENDULUM: SeparableSystem = {
  velocity: (p: Value) => p,
  force: (q: Value) => neg(sin(q)),
  energy: (q: Value, p: Value) => {
    const qq = toFlat(q)[0] ?? 0
    const pp = toFlat(p)[0] ?? 0
    return 0.5 * pp * pp - Math.cos(qq)
  },
}
const pendulumField: OdeVectorField = (_t, y) => {
  const [q = 0, p = 0] = toFlat(y)
  return tensor([p, -Math.sin(q)])
}
const pendulumEnergy = (q: number, p: number) => 0.5 * p * p - Math.cos(q)

type EnergyMethod = 'rk4' | 'euler' | 'symplecticEuler' | 'leapfrog' | 'velocityVerlet'
const ENERGY_METHODS: { value: EnergyMethod; label: string; slot: number; splitting?: SplittingMethod }[] = [
  { value: 'rk4', label: 'RK4', slot: 0 },
  { value: 'euler', label: 'explicit Euler', slot: 1 },
  { value: 'symplecticEuler', label: 'symplectic Euler', slot: 2, splitting: SYMPLECTIC_EULER },
  { value: 'leapfrog', label: 'leapfrog (Störmer–Verlet)', slot: 3, splitting: STORMER_VERLET },
  { value: 'velocityVerlet', label: 'velocity Verlet', slot: 4, splitting: VELOCITY_VERLET },
]

const ENERGY_END = 2000
const ENERGY_FRAMES = 400

function energyRun(m: (typeof ENERGY_METHODS)[number], h: number, q0: number) {
  const steps = Math.round(ENERGY_END / h)
  const every = Math.max(1, Math.floor(steps / 1500))
  if (m.splitting === undefined) {
    const run = march(
      explicitRk(m.value === 'rk4' ? RK4 : EULER, { dt: h }),
      pendulumField,
      [q0, 0],
      ENERGY_END,
      steps,
      every,
    )
    const q = run.y.map((v) => v[0] ?? NaN)
    const p = run.y.map((v) => v[1] ?? NaN)
    const e0 = pendulumEnergy(q0, 0)
    return { t: run.t, q, p, error: q.map((v, i) => pendulumEnergy(v, p[i] ?? NaN) - e0) }
  }
  const tr = symplecticIntegrate(PENDULUM, [q0], [0], [0, ENERGY_END], { dt: h, method: m.splitting, every })
  const e0 = tr.energy[0] ?? 0
  return {
    t: [...tr.t],
    q: toFlat(tr.q as Tensor),
    p: toFlat(tr.p as Tensor),
    error: tr.energy.map((e) => e - e0),
  }
}

export function EnergyDriftSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    q0: 2,
    h: 0.5,
    rk4: true as boolean,
    euler: false as boolean,
    symplecticEuler: false as boolean,
    leapfrog: true as boolean,
    velocityVerlet: false as boolean,
  })
  const { q0, h } = values
  const playback = usePlayback(ENERGY_FRAMES + 1, { fps: 30 })
  const key = ENERGY_METHODS.map((m) => (values[m.value] ? 1 : 0)).join('')
  const runs = useMemo(
    () => ENERGY_METHODS.filter((_, k) => key[k] === '1').map((m) => ({ ...m, r: energyRun(m, h, q0) })),
    [h, q0, key],
  )
  const colours = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4]
  const driftRange = useMemo(() => extent(runs.map(({ r }) => r.error)), [runs])
  const tNow = frameTime(playback.frame, ENERGY_FRAMES, ENERGY_END)
  const at = runs.map(({ r }) => upTo(r.t, tNow + 1e-9))
  const atKey = at.join(',')
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...runs.map(({ label, slot, r }) => ({
              name: `${label} (whole run)`,
              x: r.q,
              y: r.p,
              colour: colours[slot] ?? t.fg,
              width: 0.5,
              opacity: 0.3,
            })),
            ...runs.map(({ label, slot, r }, i) => ({
              name: label,
              x: r.q.slice(0, (at[i] ?? 0) + 1),
              y: r.p.slice(0, (at[i] ?? 0) + 1),
              colour: colours[slot] ?? t.fg,
              width: 1,
            })),
          ]),
          points(
            runs.map(({ label, slot, r }, i) => ({
              name: `${label} now`,
              x: [r.q[at[i] ?? 0] ?? 0],
              y: [r.p[at[i] ?? 0] ?? 0],
              colour: colours[slot] ?? t.fg,
              size: 8,
            })),
          ),
        ],
        { figure: fig, x: { label: 'q', limits: [-3.5, 3.5] }, y: { label: 'p', limits: [-2.5, 2.5] }, legend: false },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [runs, atKey, t],
  )
  const buildDrift = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...runs.map(({ label, slot, r }) => ({
              name: `${label} (whole run)`,
              x: r.t,
              y: r.error,
              colour: colours[slot] ?? t.fg,
              width: 0.5,
              opacity: 0.3,
            })),
            ...runs.map(({ label, slot, r }, i) => ({
              name: label,
              x: r.t.slice(0, (at[i] ?? 0) + 1),
              y: r.error.slice(0, (at[i] ?? 0) + 1),
              colour: colours[slot] ?? t.fg,
            })),
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, ENERGY_END] }, y: { label: 'H − H₀', limits: driftRange } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [runs, atKey, driftRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Energy drift on the pendulum"
      purpose="A symplectic integrator keeps the pendulum's energy error bounded for ever; RK4, though more accurate per step, lets it drift steadily, so its orbit spirals inwards."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · start and step" columns={2}>
            <NumberField label="q₀ (rad)" value={q0} onChange={(v) => set({ q0: v })} min={-3} max={3} step={0.05} />
            <NumberField
              label="step h"
              value={h}
              onChange={(v) => set({ h: v })}
              min={0.05}
              max={0.8}
              step={0.05}
              ladder={[0.05, 0.1, 0.2, 0.5, 0.8]}
            />
          </ControlPanel>
          <ControlPanel title="2 · integrators" columns={3}>
            {ENERGY_METHODS.map((m) => (
              <Toggle key={m.value} label={m.label} value={values[m.value]} onChange={(v) => set({ [m.value]: v })} />
            ))}
          </ControlPanel>
          <ControlPanel title="3 · time t">
            <Player controller={playback} stamp={(i) => `t = ${Math.round(frameTime(i, ENERGY_FRAMES, ENERGY_END))}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={runs.map(({ label, r }, i) => ({ label: `${label}: H − H₀`, value: fmt(r.error[at[i] ?? 0] ?? NaN) }))}
      caption="Pendulum H = ½p² − cos q from (q₀, 0) over t ∈ [0, 2000], by omai-engine's explicitRk (RK4, Euler) and symplecticIntegrate (symplectic Euler, Störmer–Verlet leapfrog, velocity Verlet). Play to trace the orbits and the energy error in time; the whole runs are drawn faintly behind. Left: the orbits so far in the phase plane, with each integrator's current point (drag the q₀ line). Right: H − H₀ so far. Leapfrog and velocity Verlet oscillate within O(h²); symplectic Euler within O(h); RK4 loses energy steadily; explicit Euler gains it and spirals out."
    >
      <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-[1fr_1.4fr]">
        <div className="min-w-0">
          <ResponsiveChart
            aspect={1.2}
            build={buildPhase}
            overlay={
              <DraggableLine
                axis="x"
                value={q0}
                onChange={(v) => set({ q0: v })}
                min={-3}
                max={3}
                step={0.05}
                label="q₀"
              />
            }
          />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={1.6} build={buildDrift} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Stability regions.

type StabilityName =
  'euler' | 'heun' | 'rk4' | 'dormand-prince' | 'implicit-euler' | 'implicit-trapezoid' | 'bdf2' | 'bdf3'
const STABILITY_METHODS: { value: StabilityName; label: string }[] = [
  { value: 'euler', label: 'explicit Euler' },
  { value: 'heun', label: 'Heun' },
  { value: 'rk4', label: 'RK4' },
  { value: 'dormand-prince', label: 'Dormand–Prince' },
  { value: 'implicit-euler', label: 'implicit Euler' },
  { value: 'implicit-trapezoid', label: 'implicit trapezoid' },
  { value: 'bdf2', label: 'BDF2' },
  { value: 'bdf3', label: 'BDF3' },
]
const RK_TABLEAUX: Partial<Record<StabilityName, RungeKuttaCoefficients>> = {
  euler: EULER,
  heun: HEUN,
  rk4: RK4,
  'dormand-prince': DORMAND_PRINCE,
  'implicit-euler': BACKWARD_EULER,
  'implicit-trapezoid': TRAPEZOID,
}
/** BDF coefficients Σ αⱼ y_{n+j} = h βₖ f_{n+k}, lowest power first. */
const BDF_COEFFICIENTS: Partial<Record<StabilityName, { alpha: number[]; beta: number[] }>> = {
  bdf2: { alpha: [0.5, -2, 1.5], beta: [0, 0, 1] },
  bdf3: { alpha: [-1 / 3, 1.5, -3, 11 / 6], beta: [0, 0, 0, 1] },
}
const RE: [number, number] = [-6, 3]
const IM: [number, number] = [-4.5, 4.5]

export function StabilityRegionSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ method: 'rk4' as StabilityName, zr: -2, zi: 1.5 })
  const { method, zr, zi } = values
  const tableau = RK_TABLEAUX[method]
  const multistep = BDF_COEFFICIENTS[method]
  const region = useMemo(() => {
    if (tableau === undefined) return null
    const r = stabilityRegion(tableau, { re: RE, im: IM, n: 91 })
    // log₁₀ of the amplification, clipped, so 0 (the boundary) sits in the middle of a diverging scale.
    return {
      x: [...r.re],
      y: [...r.im],
      z: r.modulus.map((row) => row.map((v) => Math.max(-1.5, Math.min(1.5, Math.log10(v))))),
    }
  }, [tableau])
  const locus = useMemo(
    () => (multistep === undefined ? null : boundaryLocus(multistep.alpha, multistep.beta, 400)),
    [multistep],
  )
  const amplification = useMemo(() => {
    if (tableau === undefined) return NaN
    const r = stabilityFunction(tableau, { re: zr, im: zi })
    return Math.hypot(r.re, r.im)
  }, [tableau, zr, zi])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(region === null
            ? []
            : [
                heatmap(region.z, {
                  x: region.x,
                  y: region.y,
                  smooth: 'bilinear',
                  ramp: 'rdbu',
                  centre: 0,
                  range: [-1.5, 1.5],
                  label: 'log₁₀ amplification',
                }),
                contours(region.z, { x: region.x, y: region.y, levels: [0], colour: t.fg, labels: false }),
              ]),
          ...(locus === null ? [] : [lines([{ name: 'boundary locus', x: locus.re, y: locus.im, colour: t.fg }])]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'Re z', limits: RE },
          y: { label: 'Im z', limits: IM },
          legend: false,
        },
      ),
    [region, locus, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Stability regions"
      purpose="A method is stable on x′ = λx when z = hλ lies where its amplification is at most 1 (blue); an explicit method's region is bounded, so a large negative λ forces a small h."
      controls={
        <Select label="method" value={method} options={STABILITY_METHODS} onChange={(v) => set({ method: v })} />
      }
      readouts={[
        { label: 'z = hλ', value: `${fmt(zr)} ${zi < 0 ? '−' : '+'} ${fmt(Math.abs(zi))}i` },
        { label: 'amplification |R(z)|', value: tableau === undefined ? '– (multistep)' : fmt(amplification) },
        { label: 'stable', value: tableau === undefined ? '–' : amplification <= 1 + 1e-12 ? 'yes' : 'no' },
      ]}
      caption="Colour: log₁₀ of the amplification |R(z)| from omai-engine's stabilityRegion and stabilityFunction on each method's Butcher tableau, clipped to ±1.5; the contour is the boundary |R| = 1. Drag z. The implicit methods contain the whole left half-plane (A-stability). BDF2 and BDF3 are multistep methods with no single R(z): for them the curve is omai-engine's boundaryLocus, outside which the method is stable; BDF2's curve stays in the right half-plane (A-stable), BDF3's dips just left of the imaginary axis."
    >
      <ResponsiveChart
        aspect={(RE[1] - RE[0]) / (IM[1] - IM[0]) + 0.25}
        build={build}
        overlay={
          <DraggablePoints
            points={[[zr, zi]]}
            onChange={(p) => {
              const [x, y] = p[0] ?? [zr, zi]
              set({ zr: Math.min(RE[1], Math.max(RE[0], x)), zi: Math.min(IM[1], Math.max(IM[0], y)) })
            }}
            labels={['z']}
          />
        }
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Dormand–Prince step by step.

const lotkaVolterra: OdeVectorField = (_t, x) => {
  const [a = 0, b = 0] = toFlat(x)
  return tensor([1.5 * a - a * b, a * b - 3 * b])
}

export function AdaptiveTraceSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ logTol: -4 })
  const { logTol } = values
  const run = useMemo(
    () => march(rk45({ rtol: 10 ** logTol, atol: 10 ** (logTol - 3) }), lotkaVolterra, [10, 5], 15, 5000),
    [logTol],
  )
  const count = run.t.length
  const playback = usePlayback(count, { fps: 30 })
  const position = Math.min(playback.frame, count - 1)
  const state = run.states[position]
  const path = useMemo(() => ({ x: run.y.map((v) => v[0] ?? NaN), y: run.y.map((v) => v[1] ?? NaN) }), [run])
  const errors = useMemo(() => run.states.map((s) => s.attempts.find((a) => a.accepted)?.error ?? NaN), [run])
  const index = useMemo(() => run.t.map((_, i) => i), [run])
  const buildOrbit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'orbit', x: path.x, y: path.y, colour: t.muted },
            {
              name: 'accepted steps',
              x: path.x.slice(0, position + 1),
              y: path.y.slice(0, position + 1),
              colour: t.tab0,
            },
          ]),
          points([
            {
              name: 'steps',
              x: path.x.slice(0, position + 1),
              y: path.y.slice(0, position + 1),
              colour: t.tab0,
              size: 4,
            },
            { name: 'current', x: [path.x[position] ?? 0], y: [path.y[position] ?? 0], colour: t.fg, size: 10 },
          ]),
        ],
        { figure: fig, x: { label: 'prey' }, y: { label: 'predators' }, legend: false },
      ),
    [path, position, t],
  )
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'step size', x: index.slice(1), y: run.h.slice(1), colour: t.tab0 },
            { name: 'error estimate', x: index.slice(1), y: errors.slice(1), colour: t.tab1 },
          ]),
          points([
            { name: 'step size now', x: [position], y: [run.h[position] ?? NaN], colour: t.tab0, size: 8 },
            { name: 'error now', x: [position], y: [errors[position] ?? NaN], colour: t.tab1, size: 8 },
          ]),
        ],
        { figure: fig, x: { label: 'accepted step', limits: [0, count - 1] }, y: { label: 'value', scale: 'log' } },
      ),
    [index, run, errors, position, count, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dormand–Prince step by step"
      purpose="An adaptive Runge–Kutta method picks each step so its error estimate meets the tolerance: steps shrink where the orbit turns fast, grow on the slow stretches, and a step that misses is retried smaller."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · tolerance">
            <NumberField
              label="log₁₀ rtol"
              value={logTol}
              onChange={(v) => set({ logTol: v })}
              min={-8}
              max={-1}
              step={0.5}
            />
          </ControlPanel>
          <ControlPanel title="2 · accepted steps">
            <Player controller={playback} stamp={(i) => `step ${i} of ${count - 1}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      caption="Lotka–Volterra from (10, 5) on t ∈ [0, 15] by omai-engine's rk45. Play or step: each position is one accepted step, drawn as a point on the orbit so far; the readouts list that step's attempts (a rejected attempt had scaled error norm above 1). Right: the step size and the accepted error norm per step (log scale). The step size shrinks where the orbit turns fast and grows along the slow stretches."
    >
      <div className="flex w-full flex-col gap-2">
        <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-2">
          <div className="min-w-0">
            <ResponsiveChart aspect={1.2} build={buildOrbit} />
          </div>
          <div className="min-w-0">
            <ResponsiveChart aspect={1.2} build={buildSeries} />
          </div>
        </div>
        <Readouts
          items={[
            { label: 't', value: fmt(state?.t ?? 0) },
            { label: 'step size', value: position > 0 ? fmt(run.h[position] ?? NaN) : '–' },
            {
              label: 'attempts (h → error norm)',
              value:
                position > 0
                  ? (state?.attempts ?? [])
                      .map((a) => `${fmt(a.h)} → ${fmt(a.error)}${a.accepted ? ' ✓' : ' ✗'}`)
                      .join(', ')
                  : '–',
            },
            { label: 'rejected so far', value: String(run.rejected[position] ?? 0) },
            { label: 'evaluations so far', value: String(run.nfev[position] ?? 0) },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
