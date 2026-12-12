import {
  fieldJacobian,
  fixedPoints,
  limitCycle,
  poincareSection,
  streamline,
  type FixedPointReport,
} from 'omai-engine/dynamics'
import { event, odeint, solveIvp, type OdeVectorField } from 'omai-engine/dynamics/ode'
import { eig } from 'omai-engine/numerics/linalg'
import { keyFromPath, normal } from 'omai-engine/random'
import { add, concat, mul, neg, sin, sliceAxis, sub, toArray, toFlat, zerosLike, type Value } from 'omai-engine/tensor'
import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { directionField, nullclines, type Segments } from '@lab/drawing/fields'

type Box = readonly [readonly [number, number], readonly [number, number]]
type Path = { x: number[]; y: number[] }

const fmt = (v: number) => formatNumber(Math.abs(v) < 1e-12 ? 0 : v)

/** Segments as one line series, NaN-separated, so a whole level set is one legend entry. */
function segmentLine(s: Segments): Path {
  const a = toFlat(s.start)
  const b = toFlat(s.end)
  const x: number[] = []
  const y: number[] = []
  for (let k = 0; 2 * k + 1 < a.length; k++) {
    x.push(a[2 * k] ?? NaN, b[2 * k] ?? NaN, NaN)
    y.push(a[2 * k + 1] ?? NaN, b[2 * k + 1] ?? NaN, NaN)
  }
  return { x, y }
}

/** Rows [x, y] of a stacked path as two arrays. */
const curve = (m: Value): Path => {
  const r = toArray(m) as number[][]
  return { x: r.map((p) => p[0] ?? NaN), y: r.map((p) => p[1] ?? NaN) }
}

/** Several paths as one NaN-separated series. */
const join = (cs: readonly Path[]): Path => ({
  x: cs.flatMap((c) => [...c.x, NaN]),
  y: cs.flatMap((c) => [...c.y, NaN]),
})

/** Coordinate i of states [..., 2], kept as a trailing axis of length one, so fields work on one state or a batch. */
const coord = (y: Value, i: number) => sliceAxis(y, -1, i, i + 1)

/**
 * A trajectory of f from y0 sampled at `points` equal times over [0, tEnd] (tEnd < 0 runs backwards), by omai-engine's
 * solveIvp (RK45), stopped by a terminal event as it leaves the box.
 */
function boxedPath(f: OdeVectorField, y0: readonly number[], tEnd: number, pointCount: number, box: Box): Path {
  const [[x0, x1], [y0b, y1]] = box
  const leave = event(
    (_t, y) => {
      const [a = 0, b = 0] = toFlat(y)
      return Math.min(a - x0, x1 - a, b - y0b, y1 - b) + 1e-9
    },
    { terminal: true },
  )
  const sol = solveIvp(f, [0, tEnd], [...y0], {
    tEval: Array.from({ length: pointCount }, (_, i) => (tEnd * i) / (pointCount - 1)),
    events: [leave],
    rtol: 1e-6,
    atol: 1e-9,
  })
  const pts = sol.ys.map((y) => toFlat(y))
  return { x: pts.map((p) => p[0] ?? NaN), y: pts.map((p) => p[1] ?? NaN) }
}

/**
 * The stable and unstable manifolds of a saddle: start 1e-6 along each real eigenvector of the Jacobian (omai-engine's
 * fieldJacobian and eig) on both sides and follow the flow backwards (stable) or forwards (unstable) until the box's
 * edge or |t| = tEnd.
 */
function saddleManifolds(f: OdeVectorField, saddle: readonly number[], box: Box, tEnd: number, pointCount: number) {
  const J = fieldJacobian(f, [...saddle])
  const { values, vectors } = eig(J)
  const re = toFlat(values.re)
  const out: { kind: 'stable' | 'unstable'; path: Path }[] = []
  re.forEach((lambda, k) => {
    const v = [vectors.re.data[k] ?? 0, vectors.re.data[2 + k] ?? 0]
    const kind = lambda < 0 ? 'stable' : 'unstable'
    for (const side of [1, -1])
      out.push({
        kind,
        path: boxedPath(
          f,
          saddle.map((s, i) => s + side * 1e-6 * (v[i] ?? 0)),
          kind === 'stable' ? -tEnd : tEnd,
          pointCount,
          box,
        ),
      })
  })
  return out
}

// ---------------------------------------------------------------------------------------------------------------------
// Planar systems, written with tensor primitives so that fixed points and manifolds can use their Jacobians.

type SystemName = 'pendulum' | 'van-der-pol' | 'duffing' | 'lotka-volterra'

type System = {
  value: SystemName
  label: string
  param: { label: string; min: number; max: number; initial: number }
  field: (p: number) => OdeVectorField
  box: Box
  start: [number, number]
  /** Whether the system has a limit cycle (crossing x = 0 upwards). */
  cycle?: boolean
}

const SYSTEM_LIST: System[] = [
  {
    value: 'pendulum',
    label: 'damped pendulum',
    param: { label: 'damping c', min: 0, max: 1, initial: 0.15 },
    field: (c) => (_t, x) => concat([coord(x, 1), sub(neg(sin(coord(x, 0))), mul(c, coord(x, 1)))], -1),
    box: [
      [-7, 7],
      [-3.5, 3.5],
    ],
    start: [-6, 2.6],
  },
  {
    value: 'van-der-pol',
    label: 'Van der Pol oscillator',
    param: { label: 'μ', min: 0.1, max: 4, initial: 1 },
    field: (mu) => (_t, x) => {
      const [a, b] = [coord(x, 0), coord(x, 1)]
      return concat([b, sub(mul(mul(mu, sub(1, mul(a, a))), b), a)], -1)
    },
    box: [
      [-3, 3],
      [-5, 5],
    ],
    start: [0.3, 0.2],
    cycle: true,
  },
  {
    value: 'duffing',
    label: 'damped Duffing oscillator',
    param: { label: 'damping δ', min: 0, max: 1, initial: 0.25 },
    field: (d) => (_t, x) => {
      const [a, b] = [coord(x, 0), coord(x, 1)]
      return concat([b, sub(sub(a, mul(a, mul(a, a))), mul(d, b))], -1)
    },
    box: [
      [-2, 2],
      [-1.5, 1.5],
    ],
    start: [-1.2, 1.3],
  },
  {
    value: 'lotka-volterra',
    label: 'Lotka–Volterra with crowding',
    param: { label: 'crowding ε', min: 0, max: 0.5, initial: 0 },
    field: (e) => (_t, x) => {
      const [a, b] = [coord(x, 0), coord(x, 1)]
      return concat([mul(a, sub(sub(1, b), mul(e, a))), mul(b, sub(a, 1))], -1)
    },
    box: [
      [0, 3.5],
      [0, 3],
    ],
    start: [0.5, 0.6],
  },
]

const SYSTEMS = Object.fromEntries(SYSTEM_LIST.map((s) => [s.value, s])) as Record<SystemName, System>
const SYSTEM_OPTIONS = SYSTEM_LIST.map((s) => ({ value: s.value, label: s.label }))
/** Each system keeps its own parameter and its own start x₀ (placed on the chart, moved by its handle). */
const INITIAL_CASES = Object.fromEntries(
  SYSTEM_LIST.map((s) => [s.value, { p: s.param.initial, sx: s.start[0], sy: s.start[1] }]),
) as Record<SystemName, { p: number; sx: number; sy: number }>

/** The time a phase portrait plays over, and its frames. */
const PORTRAIT_T = 15
const PORTRAIT_FRAMES = 150
/** Solution points per frame of the main trajectory. */
const PATH_SUBSTEPS = 6

const FIXED_LABEL: Record<FixedPointReport['type'], string> = {
  'stable-node': 'stable node',
  'unstable-node': 'unstable node',
  'stable-spiral': 'stable spiral',
  'unstable-spiral': 'unstable spiral',
  saddle: 'saddle',
  center: 'centre',
  degenerate: 'degenerate',
}

/** Readouts in titled groups, drawn under the chart. */
function ReadoutGroups(props: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="mt-3 flex flex-col gap-3">
      {props.groups.map((g) => (
        <div key={g.title}>
          <div className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

export function PhasePortraitSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({
    which: 'duffing' as SystemName,
    showNullclines: true as boolean,
    showManifolds: true as boolean,
    showCycle: false as boolean,
    showParticles: true as boolean,
  })
  const { which, showNullclines, showManifolds, showParticles } = values
  const system = SYSTEMS[which]
  // Each system keeps its own parameter and start, so switching back finds them as they were.
  const [cases, setCases] = useState(INITIAL_CASES)
  const { p, sx, sy } = cases[which]
  const setCase = (patch: Partial<{ p: number; sx: number; sy: number }>) =>
    setCases((c) => ({ ...c, [which]: { ...c[which], ...patch } }))
  const x0 = useMemo((): [number, number] => [sx, sy], [sx, sy])
  const showCycle = values.showCycle && system.cycle === true
  const playback = usePlayback(PORTRAIT_FRAMES + 1, { fps: 60 })
  const frame = playback.frame

  const f = useMemo(() => system.field(p), [system, p])
  const box = system.box
  const grid = useMemo(() => ({ x: system.box[0], y: system.box[1] }), [system])
  const arrows = useMemo(
    () => segmentLine(directionField(f, { x: grid.x, y: grid.y, nx: 24, ny: 18 }, { scale: 0.6 })),
    [f, grid],
  )
  const clines = useMemo(() => nullclines(f, { x: grid.x, y: grid.y, nx: 81, ny: 81 }).map(segmentLine), [f, grid])
  // Newton's method from a 9 × 9 grid of seeds over the box.
  const fps = useMemo(() => {
    const [[a0, a1], [b0, b1]] = box
    const seeds = Array.from({ length: 81 }, (_, k) => [
      a0 + ((Math.floor(k / 9) + 0.5) * (a1 - a0)) / 9,
      b0 + (((k % 9) + 0.5) * (b1 - b0)) / 9,
    ])
    return fixedPoints(f, { seeds }).filter((q) => {
      const [a = NaN, b = NaN] = toFlat(q.point)
      return a >= a0 && a <= a1 && b >= b0 && b <= b1
    })
  }, [f, box])
  const manifolds = useMemo(() => {
    if (!showManifolds) return []
    return fps.filter((q) => q.type === 'saddle').flatMap((q) => saddleManifolds(f, toFlat(q.point), box, 30, 1500))
  }, [f, fps, box, showManifolds])
  // The limit cycle: Poincaré crossings of x = 0 from x₀ give a point near the orbit and a period, then shooting
  // (limitCycle) converges on it and its Floquet multipliers.
  const cycle = useMemo(() => {
    if (!showCycle) return null
    const section = poincareSection(f, x0, (y) => y.data[0] ?? 0, { crossings: 4, direction: 1, tEnd: 200 })
    const crossings = toArray(section.points) as number[][]
    const last = crossings[crossings.length - 1]
    const [tA, tB] = [section.t[section.t.length - 2], section.t[section.t.length - 1]]
    if (last === undefined || tA === undefined || tB === undefined) return null
    const lc = limitCycle(f, last, tB - tA)
    const orbit = curve(streamline(f, lc.y0, { tEnd: lc.period, points: 400 }).points)
    // The non-trivial multiplier: the one farthest from 1.
    const moduli = lc.multipliers.re.map((re, i) => Math.hypot(re, lc.multipliers.im[i] ?? 0))
    const multiplier = moduli.reduce((m, v) => (Math.abs(v - 1) > Math.abs(m - 1) ? v : m), 1)
    return { orbit, period: lc.period, multiplier, converged: lc.converged }
  }, [f, x0, showCycle])
  // The trajectory from x₀, PATH_SUBSTEPS points per frame; it may stop early at the box's edge.
  const path = useMemo(() => boxedPath(f, x0, PORTRAIT_T, PORTRAIT_FRAMES * PATH_SUBSTEPS + 1, box), [f, x0, box])
  // A cloud of particles on a grid over the box, each carried by the flow (RK4, all at once): its position per frame.
  const particles = useMemo(() => {
    if (!showParticles) return null
    const [[x0l, x1l], [y0l, y1l]] = system.box
    const nx = 12
    const ny = 10
    const starts = Array.from({ length: nx * ny }, (_, k) => [
      x0l + ((Math.floor(k / ny) + 0.5) * (x1l - x0l)) / nx,
      y0l + (((k % ny) + 0.5) * (y1l - y0l)) / ny,
    ])
    const times = Array.from({ length: PORTRAIT_FRAMES + 1 }, (_, k) => (PORTRAIT_T * k) / PORTRAIT_FRAMES)
    const states = toArray(
      odeint(f, starts, times, { method: 'RK4', dt: PORTRAIT_T / PORTRAIT_FRAMES }),
    ) as number[][][]
    // A particle that has left the box (or blown up) is dropped rather than drawn at the edge.
    return states.map((rows) => {
      const inside = (r: number[]) =>
        (r[0] ?? NaN) >= x0l && (r[0] ?? NaN) <= x1l && (r[1] ?? NaN) >= y0l && (r[1] ?? NaN) <= y1l
      return {
        x: rows.map((r) => (inside(r) ? (r[0] ?? NaN) : NaN)),
        y: rows.map((r) => (inside(r) ? (r[1] ?? NaN) : NaN)),
      }
    })
  }, [f, system, showParticles])

  const stable = useMemo(() => join(manifolds.filter((m) => m.kind === 'stable').map((m) => m.path)), [manifolds])
  const unstable = useMemo(() => join(manifolds.filter((m) => m.kind === 'unstable').map((m) => m.path)), [manifolds])
  const fixed = useMemo(
    () => ({ x: fps.map((q) => toFlat(q.point)[0] ?? NaN), y: fps.map((q) => toFlat(q.point)[1] ?? NaN) }),
    [fps],
  )
  // The moving parts: the particles, the trajectory so far and its head.
  const upTo = Math.min(path.x.length - 1, frame * PATH_SUBSTEPS)
  const cloud = particles?.[frame]
  const time = (k: number) => `t = ${formatNumber((PORTRAIT_T * k) / PORTRAIT_FRAMES)}`
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ x: arrows.x, y: arrows.y, colour: tk.muted, width: 1 }]),
          ...(showNullclines
            ? [
                lines([
                  {
                    name: 'ẋ = 0 nullcline',
                    x: clines[0]?.x ?? [],
                    y: clines[0]?.y ?? [],
                    colour: tk.tab1,
                    dash: 'dashed',
                  },
                  {
                    name: 'ẏ = 0 nullcline',
                    x: clines[1]?.x ?? [],
                    y: clines[1]?.y ?? [],
                    colour: tk.tab2,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
          ...(manifolds.length > 0
            ? [
                lines([
                  { name: 'stable manifolds', x: stable.x, y: stable.y, colour: tk.tab3 },
                  { name: 'unstable manifolds', x: unstable.x, y: unstable.y, colour: tk.tab4 },
                ]),
              ]
            : []),
          ...(cycle ? [lines([{ name: 'limit cycle', x: cycle.orbit.x, y: cycle.orbit.y, colour: tk.tab5 }])] : []),
          ...(fixed.x.length > 0
            ? [points([{ name: 'fixed points', x: fixed.x, y: fixed.y, colour: tk.fg, size: 9 }])]
            : []),
          ...(cloud ? [points([{ name: 'particles', x: cloud.x, y: cloud.y, colour: tk.muted, size: 4 }])] : []),
          lines([{ name: 'trajectory', x: path.x.slice(0, upTo + 1), y: path.y.slice(0, upTo + 1), colour: tk.tab0 }]),
          points([{ name: 'x(t)', x: [path.x[upTo] ?? NaN], y: [path.y[upTo] ?? NaN], colour: tk.fg, size: 8 }]),
          points([{ x: [sx], y: [sy], symbol: 'none', labels: ['x₀'], labelOffset: [8, -10], labelColour: tk.fg }]),
        ],
        { figure: fig, x: { label: 'x', limits: [...box[0]] }, y: { label: 'y', limits: [...box[1]] } },
      ),
    [arrows, showNullclines, clines, manifolds, stable, unstable, cycle, fixed, cloud, path, upTo, sx, sy, box, tk],
  )
  const fixedItems: ReadoutItem[] = fps.map((q) => {
    const [a = NaN, b = NaN] = toFlat(q.point)
    const lambda = q.eigenvalues.re
      .map((re, i) => {
        const im = q.eigenvalues.im[i] ?? 0
        return Math.abs(im) < 1e-9 ? fmt(re) : `${fmt(re)} ${im < 0 ? '−' : '+'} ${fmt(Math.abs(im))}i`
      })
      .join(', ')
    return { label: `(${fmt(a)}, ${fmt(b)})`, value: `${FIXED_LABEL[q.type]}; λ = ${lambda}` }
  })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Phase portrait"
      purpose="Fixed points, their linearisation and the nullclines organise every trajectory of a planar flow: drag the start and play the flow to watch the path and a cloud of particles follow the arrows towards an attractor."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · system" columns={2}>
            <Select label="system" value={which} options={SYSTEM_OPTIONS} onChange={(v) => set({ which: v })} />
            <NumberField
              label={system.param.label}
              value={p}
              onChange={(v) => setCase({ p: v })}
              min={system.param.min}
              max={system.param.max}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · reveal" columns={4}>
            <Toggle label="nullclines" value={showNullclines} onChange={(v) => set({ showNullclines: v })} />
            <Toggle label="saddle manifolds" value={showManifolds} onChange={(v) => set({ showManifolds: v })} />
            <Toggle
              label="limit cycle (Van der Pol)"
              value={values.showCycle}
              onChange={(v) => set({ showCycle: v })}
            />
            <Toggle label="particles" value={showParticles} onChange={(v) => set({ showParticles: v })} />
          </ControlPanel>
          <div className="w-full">
            <Player controller={playback} stamp={time} />
          </div>
        </div>
      }
      caption={`Grey ticks: the direction field. Dashed: the nullclines, where the flow is vertical (ẋ = 0) or horizontal (ẏ = 0); fixed points (ink) sit where they cross, found by Newton's method and classified by the eigenvalues of the Jacobian. Play the time: the trajectory from x₀ is drawn up to t, and 120 particles that start on a grid over the box move with the flow (by RK4) and gather on the attractors. Drag x₀ to start the trajectory elsewhere. The stable manifolds of a saddle separate the basins of attraction.`}
    >
      <ResponsiveChart
        aspect={1.6}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggablePoints
            points={[x0]}
            labels={['x₀']}
            colour={tk.fg}
            constrain={inBox([...box[0]], [...box[1]])}
            onChange={(pts) => {
              const q = pts[0]
              if (q !== undefined) setCase({ sx: q[0], sy: q[1] })
            }}
          />
        }
      />
      <ReadoutGroups
        groups={[
          { title: 'fixed points', items: fixedItems },
          {
            title: 'flow',
            items: [
              { label: 'time', value: time(frame) },
              ...(cycle
                ? [
                    {
                      label: 'limit cycle',
                      value: `period ${fmt(cycle.period)}, Floquet multiplier ${fmt(cycle.multiplier)}${cycle.converged ? '' : ' (not converged)'}`,
                    },
                  ]
                : []),
            ],
          },
        ]}
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Transport of a density along a flow (Liouville).

type FlowName = 'spiral' | 'pendulum' | 'saddle' | 'source'

/** A planar flow on columns a, b of a batch of states (tensor ops, so one solve carries every point), with ∇·f. */
type Flow = {
  value: FlowName
  label: string
  v: (a: Value, b: Value) => [Value, Value]
  divergence: (a: Value, b: Value) => Value
}

const FLOWS: Flow[] = [
  {
    value: 'spiral',
    label: 'spiral sink (contracting)',
    v: (a, b) => [sub(mul(-0.3, a), b), sub(a, mul(0.3, b))],
    divergence: (a) => add(zerosLike(a), -0.6),
  },
  {
    value: 'pendulum',
    label: 'pendulum (area-preserving, shearing)',
    v: (a, b) => [b, neg(sin(a))],
    divergence: (a) => zerosLike(a),
  },
  {
    value: 'saddle',
    label: 'saddle (area-preserving, stretching)',
    v: (a, b) => [a, neg(b)],
    divergence: (a) => zerosLike(a),
  },
  {
    value: 'source',
    label: 'nonlinear source (expanding)',
    v: (a, b) => [mul(mul(0.5, a), sub(1, mul(0.25, mul(a, a)))), mul(0.5, b)],
    divergence: (a) => add(mul(0.5, sub(1, mul(0.75, mul(a, a)))), 0.5),
  },
]
const FLOW_OPTIONS = FLOWS.map(({ value, label }) => ({ value, label }))

const N = 61
const LIM = 3
const CENTRE = [1, 0.5]
const SD = 0.4
const T_MAX = 4
const T_FRAMES = 40
const PARTICLES = 120
/** RK4 step of the characteristics. */
const DT = 0.05
const FRAME_TIMES = Array.from({ length: T_FRAMES + 1 }, (_, k) => (T_MAX * k) / T_FRAMES)
const AXIS = Array.from({ length: N }, (_, i) => -LIM + (2 * LIM * i) / (N - 1))
const rho0 = (a: number, b: number) =>
  Math.exp(-((a - CENTRE[0]) ** 2 + (b - CENTRE[1]) ** 2) / (2 * SD * SD)) / (2 * Math.PI * SD * SD)
const BOX: Box = [
  [-LIM, LIM],
  [-LIM, LIM],
]
/** The 1σ and 2σ circles of ρ₀. */
const RINGS = join(
  [1, 2].map((k) => ({
    x: Array.from({ length: 61 }, (_, i) => CENTRE[0] + k * SD * Math.cos((2 * Math.PI * i) / 60)),
    y: Array.from({ length: 61 }, (_, i) => CENTRE[1] + k * SD * Math.sin((2 * Math.PI * i) / 60)),
  })),
)

export function TransportSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ which: 'spiral' as FlowName, particles: true as boolean })
  const { which, particles } = values
  const playback = usePlayback(T_FRAMES + 1, { fps: 60 })
  const frame = playback.frame
  const flow = FLOWS.find((f) => f.value === which) ?? FLOWS[0]!
  // The flow on states [..., 2] and, with a third column L, the characteristic equations: x′ = s f(x), L′ = ∇·f(x).
  const field = useMemo<OdeVectorField>(() => (_t, y) => concat(flow.v(coord(y, 0), coord(y, 1)), -1), [flow])
  const characteristic = useMemo(
    () =>
      (sign: 1 | -1): OdeVectorField =>
      (_t, z) => {
        const [a, b] = [coord(z, 0), coord(z, 1)]
        const [u, v] = flow.v(a, b)
        return concat([mul(sign, u), mul(sign, v), flow.divergence(a, b)], -1)
      },
    [flow],
  )
  // ρ(x, t) at every frame: each grid point's characteristic followed backwards over [0, T_MAX] (RK4, all points in one
  // solve), with ρ = ρ₀(φ₋ₜ(x)) · exp(−∫₀ᵗ ∇·f(φ₋ₛ(x)) ds).
  const density = useMemo(() => {
    const start = AXIS.flatMap((y) => AXIS.map((x) => [x, y, 0]))
    const states = toArray(odeint(characteristic(-1), start, FRAME_TIMES, { method: 'RK4', dt: DT })) as number[][][]
    const frames = states.map((rows) => {
      const rho = rows.map((r) => rho0(r[0] ?? NaN, r[1] ?? NaN) * Math.exp(-(r[2] ?? 0)))
      return AXIS.map((_, i) => rho.slice(i * N, (i + 1) * N))
    })
    const peak = Math.max(...frames.map((g) => Math.max(...g.map((r) => Math.max(...r)))))
    return { frames, peak }
  }, [characteristic])
  // 120 draws from ρ₀ carried forwards, with ∫₀ᵗ ∇·f ds along each.
  const cloud = useMemo(() => {
    const z = (toArray(normal(keyFromPath(0, 'transport'), [PARTICLES, 2])) as number[][]).map(([a = 0, b = 0]) => [
      SD * a + (CENTRE[0] ?? 0),
      SD * b + (CENTRE[1] ?? 0),
      0,
    ])
    const states = toArray(odeint(characteristic(1), z, FRAME_TIMES, { method: 'RK4', dt: DT })) as number[][][]
    return states.map((rows) => ({
      x: rows.map((r) => r[0] ?? NaN),
      y: rows.map((r) => r[1] ?? NaN),
      l: rows.map((r) => r[2] ?? NaN),
    }))
  }, [characteristic])
  // Flow context: streamlines through a grid of seeds, and the path of ρ₀'s centre.
  const context = useMemo(() => {
    const seeds = [-2, 0, 2].flatMap((a) => [-2, 0, 2].map((b) => [a, b]))
    return {
      streamlines: join(seeds.map((seed) => boxedPath(field, seed, 2.5, 101, BOX))),
      centre: curve(streamline(field, CENTRE, { tEnd: T_MAX, points: 81 }).points),
    }
  }, [field])
  const grid = density.frames[frame] ?? []
  const now = cloud[frame] ?? { x: [], y: [], l: [] }
  // Colour by log₁₀ ρ over the two decades below the run's peak, held for the whole run: a contracting flow's peak grows
  // e^{0.6t}, so on a linear scale held to its final peak the starting density would be nearly white.
  const top = Math.log10(density.peak)
  const logGrid = useMemo(
    () => grid.map((r) => r.map((v) => Math.max(top - 2, Math.log10(Math.max(v, 1e-300))))),
    [grid, top],
  )
  const surface = useMemo(
    () => heatmap(logGrid, { x: [-LIM, LIM], y: [-LIM, LIM], ramp: 'blues', range: [top - 2, top], label: 'log₁₀ ρ' }),
    [logGrid, top],
  )
  const cell = (2 * LIM) / (N - 1)
  const mass = grid.flat().reduce((a, b) => a + b, 0) * cell * cell
  const t = (T_MAX * frame) / T_FRAMES
  const finite = now.l.filter(Number.isFinite)
  const time = (k: number) => `t = ${formatNumber((T_MAX * k) / T_FRAMES)}`
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([
            { name: 'streamlines', x: context.streamlines.x, y: context.streamlines.y, colour: tk.tab3, width: 1 },
            { name: 'ρ₀ at 1σ and 2σ', x: RINGS.x, y: RINGS.y, colour: tk.tab2, width: 1 },
            { name: 'path of ρ₀’s centre', x: context.centre.x, y: context.centre.y, colour: tk.tab4 },
          ]),
          ...(particles ? [points([{ name: 'particles', x: now.x, y: now.y, colour: tk.tab7, size: 4 }])] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x', limits: [-LIM, LIM] },
          y: { label: 'y', limits: [-LIM, LIM] },
        },
      ),
    [surface, context, particles, now, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Transport of a density along a flow"
      purpose="A density carried by x′ = f(x) changes along each trajectory at the rate −ρ ∇·f: area-preserving flows only reshape it, contracting ones concentrate it and expanding ones thin it out."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · flow" columns={1}>
            <Select label="flow" value={which} options={FLOW_OPTIONS} onChange={(v) => set({ which: v })} />
          </ControlPanel>
          <ControlPanel title="2 · reveal" columns={1}>
            <Toggle label="particles pushed by the flow" value={particles} onChange={(v) => set({ particles: v })} />
          </ControlPanel>
          <div className="w-full">
            <Player controller={playback} stamp={time} />
          </div>
        </div>
      }
      readouts={[
        { label: 't', value: fmt(t) },
        { label: 'mass on the grid', value: fmt(mass) },
        { label: 'peak density', value: fmt(Math.max(...grid.map((r) => Math.max(...r)))) },
        {
          label: '∫₀ᵗ ∇·f ds along the particles',
          value: finite.length ? `${fmt(Math.min(...finite))} to ${fmt(Math.max(...finite))}` : '–',
        },
      ]}
      caption="ρ(x, t) = ρ₀(φ₋ₜ(x)) · exp(−∫₀ᵗ ∇·f ds), computed by following each grid point backwards along the flow (the method of characteristics); ρ₀ is a Gaussian at (1, 0.5), its 1σ and 2σ circles drawn thin, with streamlines of the flow and the path of ρ₀'s centre. Play the time. The spiral sink contracts areas (∇·f = −0.6), so the density rises as e^{0.6t}; the pendulum and the saddle preserve area (∇·f = 0), so the peak stays put while the blob shears or stretches; the source expands it. Colour is log₁₀ ρ over two decades below the run's peak, held over the whole run, so a stronger colour means a denser blob at any time. The particles are 120 draws from ρ₀ moved forwards by the same flow: they cover the same region as the density. Mass is conserved until the density leaves the grid."
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
