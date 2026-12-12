import {
  bifurcationDiagram,
  cobweb,
  henonMap,
  logisticMap,
  lyapunovExponents,
  orbit,
  standardMap,
  tentMap,
  type IteratedMap,
} from 'omai-engine/dynamics'
import { histogram2d } from 'omai-engine/stats'
import { mul, sin, tensor, toArray, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number) => formatNumber(v)

/** Evenly spaced bin centres over a range. */
const centres = (range: readonly [number, number], n: number) =>
  Array.from({ length: n }, (_, i) => range[0] + ((i + 0.5) * (range[1] - range[0])) / n)

/**
 * Visit counts of points on a grid, for drawing dense orbits as a heatmap, by omai-engine's histogram2d. Returns
 * log(1 + count), rows by y and columns by x, so that rarely visited cells stay visible.
 */
function visits(
  xs: readonly number[],
  ys: readonly number[],
  xr: readonly [number, number],
  yr: readonly [number, number],
  nx: number,
  ny: number,
) {
  const keep = xs.map((x, k) => Number.isFinite(x) && Number.isFinite(ys[k] ?? NaN))
  const h = histogram2d(
    xs.filter((_, k) => keep[k]),
    ys.filter((_, k) => keep[k]),
    { bins: [nx, ny], range: [xr, yr] },
  )
  // counts[i][j] is x bin i, y bin j; a heatmap wants rows by y.
  const counts = toArray(h.counts) as number[][]
  const z = Array.from({ length: ny }, (_, j) => Array.from({ length: nx }, (_, i) => Math.log1p(counts[i]?.[j] ?? 0)))
  return { x: centres(xr, nx), y: centres(yr, ny), z }
}

// ---------------------------------------------------------------------------------------------------------------------
// Bifurcation diagram, cobweb and Lyapunov exponent.

/** r·sin(πx), composed from tensor operations so autodiff gives its derivative for the Lyapunov exponent. */
const sineMap =
  (r: number): IteratedMap =>
  (x: Value) =>
    mul(r, sin(mul(Math.PI, x)))

type Family = { label: string; make: (r: number) => IteratedMap; range: [number, number]; initial: number }
const FAMILIES = {
  logistic: { label: 'logistic r·x(1 − x)', make: logisticMap, range: [2.5, 4], initial: 3.56 },
  sine: { label: 'sine r·sin(πx)', make: sineMap, range: [0.6, 1], initial: 0.87 },
  tent: { label: 'tent μ·min(x, 1 − x)', make: tentMap, range: [1, 2], initial: 1.5 },
} satisfies Record<string, Family>
type FamilyName = keyof typeof FAMILIES
const FAMILY_OPTIONS = (Object.keys(FAMILIES) as FamilyName[]).map((k) => ({ value: k, label: FAMILIES[k].label }))

const NR = 300
const NX = 200
/** Parameters of the Lyapunov curve. */
const NL = 200
/** Iterations the cobweb plays through. */
const COBWEB_N = 200
/** Positions of the r sweep: r moves in steps of a 750th of the family's range. */
const SWEEP = 751

export function BifurcationSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ family: 'logistic' as FamilyName, x0: 0.2 })
  const which = values.family
  const family: Family = FAMILIES[which]
  const x0 = values.x0
  // The sweep player holds r: its frame is the position of r in the family's range, so dragging r seeks it.
  const sweep = usePlayback(SWEEP, { fps: 30 })
  const sweepR = useCallback(
    (k: number) => family.range[0] + ((family.range[1] - family.range[0]) * k) / (SWEEP - 1),
    [family],
  )
  const sweepAt = useCallback(
    (r: number) => Math.round(((r - family.range[0]) / (family.range[1] - family.range[0])) * (SWEEP - 1)),
    [family],
  )
  const r = sweepR(sweep.frame)
  const setR = (v: number) => sweep.seek(Math.min(SWEEP - 1, Math.max(0, sweepAt(v))))
  const cobwebPlayback = usePlayback(COBWEB_N + 1, { fps: 30 })
  const n = cobwebPlayback.frame

  const rs = useMemo(() => centres(family.range, NR), [family])
  const diagram = useMemo(() => {
    const d = bifurcationDiagram(family.make, rs, [0.2345], { transient: 400, keep: 300 })
    return visits(d.parameter, d.x, family.range, [0, 1], NR, NX)
  }, [family, rs])
  const lyap = useMemo(() => {
    const ls = centres(family.range, NL)
    return { x: ls, y: ls.map((p) => lyapunovExponents(family.make(p), [0.2345], { n: 400 })[0] ?? NaN) }
  }, [family])
  const map = useMemo(() => family.make(r), [family, r])
  // The whole cobweb once per map and start; the player reveals its first n iterations.
  const web = useMemo(() => {
    const w = cobweb(map, x0, COBWEB_N)
    return { x: w.map((p) => p[0]), y: w.map((p) => p[1]) }
  }, [map, x0])
  const lambda = useMemo(() => lyapunovExponents(map, [0.2345], { n: 2000 })[0] ?? NaN, [map])
  const late = useMemo(() => toFlat(orbit(map, [x0], { n: 8, transient: 2000 })), [map, x0])
  const graph = useMemo(() => {
    const xs = Array.from({ length: 201 }, (_, i) => i / 200)
    // The maps are elementwise, so one call on all 201 points draws the graph.
    return { x: xs, y: toFlat(map(tensor(xs)) as Tensor) }
  }, [map])
  const shown = Math.min(web.x.length, 2 * n + 1)
  const xn = web.x[shown - 1] ?? x0
  const buildDiagram = useCallback(
    (fig: Figure) =>
      cartesian(
        [heatmap(diagram.z, { x: diagram.x, y: diagram.y, smooth: 'cells', ramp: 'greys', colourBar: false })],
        { figure: fig, x: { label: 'r', limits: family.range }, y: { label: 'x', limits: [0, 1] }, legend: false },
      ),
    [diagram, family],
  )
  const buildLyap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'zero', x: family.range, y: [0, 0], colour: t.muted },
            { name: 'λ(r)', x: lyap.x, y: lyap.y, colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'r', limits: family.range }, y: { label: 'λ', limits: [-2, 1] }, legend: false },
      ),
    [lyap, family, t],
  )
  const buildCobweb = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f', x: graph.x, y: graph.y, colour: t.tab0 },
            { name: 'y = x', x: [0, 1], y: [0, 1], colour: t.muted },
            { name: 'cobweb', x: web.x.slice(0, shown), y: web.y.slice(0, shown), colour: t.tab2, width: 1 },
          ]),
          points([{ name: 'x_n', x: [xn], y: [xn], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x', limits: [0, 1] },
          y: { label: 'f(x)', limits: [0, 1] },
          legend: false,
        },
      ),
    [graph, web, shown, xn, t],
  )
  const rLine = (
    <DraggableLine
      axis="x"
      value={r}
      onChange={setR}
      min={family.range[0]}
      max={family.range[1]}
      step={(family.range[1] - family.range[0]) / (SWEEP - 1)}
      label="r"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bifurcation diagram and cobweb"
      purpose="The long-run orbit of a unimodal map as its parameter grows: period doubling into chaos, with windows of order; the Lyapunov exponent turns positive where the diagram fills in."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · family" columns={3}>
            <Select
              label="map"
              value={which}
              options={FAMILY_OPTIONS}
              onChange={(v) => {
                set({ family: v })
                const f: Family = FAMILIES[v]
                sweep.seek(Math.round(((f.initial - f.range[0]) / (f.range[1] - f.range[0])) * (SWEEP - 1)))
              }}
            />
            <NumberField
              label="parameter r"
              value={r}
              onChange={setR}
              min={family.range[0]}
              max={family.range[1]}
              step={(family.range[1] - family.range[0]) / (SWEEP - 1)}
            />
            <NumberField label="x₀" value={x0} onChange={(v) => set({ x0: v })} min={0} max={1} step={0.001} />
          </ControlPanel>
          <ControlPanel title="2 · sweep r">
            <Player controller={sweep} stamp={(k) => `r = ${sweepR(k).toFixed(3)}`} />
          </ControlPanel>
          <ControlPanel title="3 · cobweb">
            <Player controller={cobwebPlayback} stamp={(k) => `n = ${k}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'Lyapunov exponent λ(r)', value: fmt(lambda) },
        { label: 'x_n', value: `n = ${Math.floor((shown - 1) / 2)}: ${fmt(xn)}` },
        { label: 'late orbit', value: late.map((v) => v.toFixed(3)).join(', ') },
      ]}
      caption="omai-engine's bifurcationDiagram, lyapunovExponents (by forward-mode autodiff), orbit and cobweb, with the visit counts binned by histogram2d. Left: the attractor for each parameter (log visit counts of 300 iterates after 400 discarded), with the Lyapunov exponent below; drag the r line on either (or type r). Play the sweep to move r across the range. Right: the graph of the map, the diagonal and the cobweb from x₀ (drag its line), built one iteration at a time as the iteration plays: the vertical step to the graph is x_{n+1} = f(x_n), and the horizontal step to the diagonal makes that value the next input. For the logistic map λ = ln 2 at r = 4; the tent map has λ = ln μ for every μ > 1, so it is chaotic as soon as it is expanding."
    >
      <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-[1.6fr_1fr]">
        <div className="flex min-w-0 flex-col gap-1">
          <ResponsiveChart aspect={1.6} build={buildDiagram} overlay={rLine} />
          <ResponsiveChart aspect={3.6} build={buildLyap} overlay={rLine} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart
            aspect={1}
            square
            build={buildCobweb}
            overlay={
              <DraggableLine
                axis="x"
                value={x0}
                onChange={(v) => set({ x0: v })}
                min={0}
                max={1}
                step={0.001}
                label="x₀"
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Chaotic maps of the plane.

type PlaneMap = {
  label: string
  param: { label: string; min: number; max: number; initial: number }
  make: (p: number) => IteratedMap
  xr: [number, number]
  yr: [number, number]
  /** Starting points of the orbits drawn. */
  starts: [number, number][]
}

const TAU = 2 * Math.PI
/** Iterates of the first orbit revealed by the player. */
const REVEAL = 1000
const PLANE_MAPS = {
  henon: {
    label: 'Hénon map',
    param: { label: 'a (b = 0.3)', min: 1, max: 1.42, initial: 1.4 },
    make: (a: number) => henonMap(a, 0.3),
    xr: [-1.5, 1.5],
    yr: [-0.45, 0.45],
    starts: [[0.1, 0.1]],
  },
  standard: {
    label: 'standard map',
    param: { label: 'K', min: 0, max: 2.5, initial: 0.97 },
    make: standardMap,
    xr: [0, TAU],
    yr: [0, TAU],
    starts: Array.from({ length: 40 }, (_, k): [number, number] => [Math.PI + 0.01 * k, (TAU * (k + 0.5)) / 40]),
  },
} satisfies Record<string, PlaneMap>
type PlaneName = keyof typeof PLANE_MAPS
const PLANE_OPTIONS = (Object.keys(PLANE_MAPS) as PlaneName[]).map((k) => ({ value: k, label: PLANE_MAPS[k].label }))

/** The points of an orbit as rows, empty when it diverges. */
function orbitRows(
  map: IteratedMap,
  start: readonly number[],
  n: number,
  transient: number,
  torus: boolean,
): number[][] {
  // omai-engine's standardMap is unwrapped; its phase space is the torus, so both coordinates are taken mod 2π.
  const wrap = (v: number) => ((v % TAU) + TAU) % TAU
  try {
    const rows = (toArray(orbit(map, [...start], { n, transient })) as number[][]).filter((p) =>
      p.every(Number.isFinite),
    )
    return torus ? rows.map((p) => p.map(wrap)) : rows
  } catch {
    return []
  }
}

export function PlaneMapSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ map: 'henon' as PlaneName, henon: 1.4, standard: 0.97 })
  const which = values.map
  const pm: PlaneMap = PLANE_MAPS[which]
  const p = values[which]
  const map = useMemo(() => pm.make(p), [pm, p])
  const picture = useMemo(() => {
    const per = Math.floor(30_000 / pm.starts.length)
    const xs: number[] = []
    const ys: number[] = []
    for (const s of pm.starts)
      for (const [a = NaN, b = NaN] of orbitRows(map, s, per, which === 'henon' ? 100 : 0, which === 'standard')) {
        xs.push(a)
        ys.push(b)
      }
    return visits(xs, ys, pm.xr, pm.yr, 220, which === 'henon' ? 120 : 220)
  }, [map, pm, which])
  const spectrum = useMemo(() => {
    try {
      return lyapunovExponents(map, [...(pm.starts[0] ?? [0, 0])], { n: 3000 })
    } catch {
      return [NaN, NaN]
    }
  }, [map, pm])
  // The first orbit from its start, transient included, revealed one iterate at a time.
  const first = useMemo(() => {
    const rows = orbitRows(map, pm.starts[0] ?? [0, 0], REVEAL + 1, 0, which === 'standard')
    return { x: rows.map((q) => q[0] ?? NaN), y: rows.map((q) => q[1] ?? NaN) }
  }, [map, pm])
  const playback = usePlayback(REVEAL + 1, { fps: 60 })
  const k = Math.min(playback.frame, Math.max(0, first.x.length - 1))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(picture.z, {
            x: picture.x,
            y: picture.y,
            smooth: 'cells',
            ramp: 'greys',
            colourBar: false,
            opacity: 0.6,
          }),
          points([
            {
              name: 'first orbit so far',
              x: first.x.slice(0, k + 1),
              y: first.y.slice(0, k + 1),
              colour: t.tab0,
              size: 3,
            },
            { name: 'current iterate', x: [first.x[k] ?? NaN], y: [first.y[k] ?? NaN], colour: t.fg, size: 10 },
          ]),
        ],
        {
          figure: fig,
          x: { label: which === 'henon' ? 'x' : 'θ', limits: pm.xr },
          y: { label: which === 'henon' ? 'y' : 'p', limits: pm.yr },
          legend: false,
        },
      ),
    [picture, first, k, pm, which, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Chaotic maps of the plane"
      purpose="Orbits of the dissipative Hénon map collapse onto a fractal attractor; orbits of the area-preserving standard map keep to invariant curves until K breaks them into a chaotic sea."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · map" columns={2}>
            <Select label="map" value={which} options={PLANE_OPTIONS} onChange={(v) => set({ map: v })} />
            <NumberField
              label={pm.param.label}
              value={p}
              onChange={(v) => set({ [which]: v })}
              min={pm.param.min}
              max={pm.param.max}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · iterate">
            <Player controller={playback} stamp={(i) => `n = ${i}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'Lyapunov spectrum', value: spectrum.map(fmt).join(', ') },
        { label: 'sum (mean ln|det J|)', value: fmt((spectrum[0] ?? NaN) + (spectrum[1] ?? NaN)) },
      ]}
      caption="omai-engine's henonMap, standardMap, orbit and lyapunovExponents, with the visits binned by histogram2d. Log visit counts of 30 000 iterates (one orbit for Hénon; 40 orbits started along θ = π for the standard map). Play the iteration to watch the first orbit land point by point (ink: the current iterate): the Hénon orbit falls onto the attractor within a few steps and then fills it in no visible order, while a standard-map orbit keeps to its own curve or wanders the chaotic sea. The Lyapunov spectrum comes from the QR method along the first orbit: for Hénon the sum is ln 0.3, for the standard map 0; a positive largest exponent means chaos."
    >
      <ResponsiveChart aspect={which === 'henon' ? 720 / 300 : 1} build={build} />
    </FigureFrame>
  )
}
