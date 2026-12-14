import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, type Curve, heatmap, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import palette from '@design/palette.json'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fokkerPlanck } from 'omai-engine/dynamics/pde'
import { brownianMotion } from 'omai-engine/stochastic'
import { ndtri, normalPdf } from 'omai-engine/numerics/special'
import { interp } from 'omai-engine/numerics/interpolate'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { integrate } from '../_shared/ode'

type Field = 'shift' | 'stretch' | 'split' | 'heat'
const S0 = 0.5
const D = 0.5
/** Velocity v(x, t) and its x-derivative. `heat` is the probability flow of the heat equation for a Gaussian start. */
const FIELDS: Record<
  Field,
  {
    label: string
    formula: string
    v: (x: number, t: number, c: number) => number
    dv: (x: number, t: number) => number
  }
> = {
  shift: { label: 'shift', formula: 'v = 1', v: () => 1, dv: () => 0 },
  stretch: { label: 'stretch', formula: 'v = x / 2', v: (x) => 0.5 * x, dv: () => 0.5 },
  split: { label: 'split', formula: 'v = x − x³', v: (x) => x - x ** 3, dv: (x) => 1 - 3 * x * x },
  heat: {
    label: 'heat flow',
    formula: 'v = D (x − c)/(σ₀² + 2Dt)',
    v: (x, t, c) => (D * (x - c)) / (S0 * S0 + 2 * D * t),
    dv: (_x, t) => D / (S0 * S0 + 2 * D * t),
  },
}

const H = 0.01
const PER_FRAME = 2
const FRAMES = 101
const T_GRID = toFlat(linspace(0, (FRAMES - 1) * PER_FRAME * H, FRAMES))
const LO = -4
const HI = 4
const X_GRID = toFlat(linspace(LO, HI, 97))
const WALKERS = 1500
const U = Float64Array.from(toFlat(new Generator(keyFromPath(12, 0)).normal([WALKERS])))
/** Standard Brownian paths W[i, frame] on the frame times, row-major [walker, frame]: dX = dW has D = 1/2. */
const W = Float64Array.from(toFlat(brownianMotion(keyFromPath(12, 1), T_GRID, { paths: WALKERS }).values))
/** Cells of the grid solution of the heat equation: width 0.05, centres from −8 to 8, so the walls stay far away. */
const FP_CELLS = 321
const FP_HALF = 8 + 0.025
const Q = [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95].map((v: number) => item(ndtri(v)))

/**
 * Push a set of starting points (and, when given, their log-densities) through dx/dt = v, d log p/dt = −∂v/∂x with
 * omai-engine's RK4 solver, recording every frame. Returns positions[frame][i] and logDensity[frame][i].
 */
function push(field: Field, c: number, x0: ArrayLike<number>, lp0?: ArrayLike<number>) {
  const { v, dv } = FIELDS[field]
  const n = x0.length
  const rhs = (t: number, s: number[]) => s.map((z, i) => (i < n ? v(z, t, c) : -dv(s[i - n], t)))
  const start = lp0 ? [...Array.from(x0), ...Array.from(lp0)] : Array.from(x0)
  const steps = (FRAMES - 1) * PER_FRAME
  const { xs: path } = integrate(rhs, start, 0, steps * H, steps, Infinity)
  const frames = path.filter((_, k) => k % PER_FRAME === 0)
  return {
    xs: frames.map((s) => Float64Array.from(s.slice(0, n))),
    lps: lp0 ? frames.map((s) => Float64Array.from(s.slice(n))) : [],
  }
}

/**
 * The heat equation ∂p/∂t = D ∂²p/∂x² from N(c, S0²), solved on a fixed grid (the Eulerian view) by omai-engine's
 * Fokker–Planck finite volumes with no drift and σ = 1 (D = 1/2), Crank–Nicolson, one snapshot per frame. Returns the
 * cell centres inside the plotted range and one density per frame.
 */
function heatOnGrid(c: number) {
  const ev = fokkerPlanck(
    { drift: () => 0, sigma: () => 1 },
    (x) => item(normalPdf((x - c) / S0)) / S0,
    [-FP_HALF, FP_HALF],
    FP_CELLS,
    { dt: H, tEnd: (FRAMES - 1) * PER_FRAME * H, theta: 0.5, every: PER_FRAME },
  )
  const flat = toFlat(ev.p)
  const keep = Array.from(ev.x, (x, i) => (x >= LO && x <= HI ? i : -1)).filter((i) => i >= 0)
  return {
    x: keep.map((i) => ev.x[i]),
    ps: ev.t.map((_, k) => keep.map((i) => flat[k * FP_CELLS + i])),
  }
}

/** Linear interpolation (omai-engine's interp) of a density known at increasing points xs onto the grid; zero outside. */
function onGrid(xs: Float64Array, ps: Float64Array, grid: number[]) {
  return toFlat(interp(grid, xs, ps, { left: 0, right: 0 }))
}

/** The largest value shown so far: the density axis only grows, so a drag does not rescale it (aifn's `hold: 'union'`). */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

export function DensityTransport() {
  const tk = useTokens()
  const { values, set } = useParams({ field: 'split' as Field, c: 0.2 })
  const { field, c } = values
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new field opens at t = 0; moving the start keeps the time.
  useEffect(() => {
    pause()
    seek(0)
  }, [field, pause, seek])
  const frame = playback.frame

  const sim = useMemo(() => {
    // Dense starting grid over ±5 standard deviations, so the moved grid still covers the mass.
    const start = toFlat(linspace(c - 5 * S0, c + 5 * S0, 401))
    const lp0 = start.map((x) => Math.log(item(normalPdf((x - c) / S0)) / S0))
    const curve = push(field, c, start, lp0)
    const particles = push(
      field,
      c,
      Float64Array.from(U, (u) => c + S0 * u),
    ).xs
    const tracks = push(
      field,
      c,
      Q.map((q) => c + S0 * q),
    ).xs
    const density = curve.xs.map((xs, f) => onGrid(xs, curve.lps[f].map(Math.exp), X_GRID))
    // Heat flow only: random walkers X = X0 + W_t from the same starts, and the heat equation solved on a grid.
    const walkers =
      field === 'heat' ? T_GRID.map((_, fr) => Float64Array.from(U, (u, i) => c + S0 * u + W[i * FRAMES + fr])) : []
    const grid = field === 'heat' ? heatOnGrid(c) : null
    return { curve, particles, tracks, density, walkers, grid }
  }, [field, c])

  const f = frame
  const xsF = sim.curve.xs[f]
  const psF = useMemo(() => sim.curve.lps[f].map(Math.exp), [sim, f])
  const mass = item(trapezoid(psF, { x: xsF }))

  const curves = useMemo<Curve[]>(() => {
    const gridF = sim.grid?.ps[f]
    return [
      {
        name: 'initial density',
        x: Array.from(sim.curve.xs[0]),
        y: Array.from(sim.curve.lps[0], Math.exp),
        colour: tk.tab1,
        dash: 'dashed',
      },
      { name: 'density from characteristics', x: Array.from(xsF), y: Array.from(psF), colour: tk.tab0 },
      ...(sim.grid && gridF && gridF.length === sim.grid.x.length
        ? [{ name: 'heat equation on a grid', x: sim.grid.x, y: gridF, colour: tk.tab2, dash: 'dotted' as const }]
        : []),
    ]
  }, [sim, f, xsF, psF, tk])
  const top = useHeldTop(Math.max(...Array.from(sim.curve.lps[0], Math.exp), ...psF))

  const tracks = useMemo<Curve[]>(
    () =>
      Q.map((_, k): Curve => ({
        name: 'characteristics',
        x: T_GRID.map((_, fr) => sim.tracks[fr][k]),
        y: T_GRID,
        colour: tk.tab1,
      })),
    [sim, tk],
  )

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(field === 'heat' ? sim.walkers[f] : sim.particles[f], {
            name: field === 'heat' ? 'random walkers (histogram)' : 'particles (histogram)',
            bins: 64,
            range: [LO, HI],
            density: true,
            colour: tk.muted,
          }),
          lines(curves),
        ],
        { figure: fig, x: { label: 'x', limits: [LO, HI] }, y: { label: 'density', limits: [0, top * 1.1] } },
      ),
    [sim, f, field, curves, top, tk],
  )
  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(sim.density, { x: X_GRID, y: T_GRID, ramp: palette.sequential, range: [0, 1.5], label: 'p' }),
          lines([
            ...tracks,
            { name: 'now', x: [LO, HI], y: [T_GRID[frame], T_GRID[frame]], colour: tk.fg, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [LO, HI] },
          y: { label: 't', limits: [T_GRID[0], T_GRID[T_GRID.length - 1]] },
        },
      ),
    [sim, tracks, frame, tk],
  )

  return (
    <FigureFrame
      title="A density carried by a velocity field"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <>
          <Select
            label="velocity field"
            value={field}
            options={(Object.keys(FIELDS) as Field[]).map((k) => ({ value: k, label: FIELDS[k].label }))}
            onChange={(v) => set({ field: v })}
          />
          <NumberField label="start centre c" value={c} onChange={(v) => set({ c: v })} min={-2} max={2} step={0.05} />
          <div className="w-full">
            <Player controller={playback} stamp={(fr) => `$t$ = ${formatNumber(T_GRID[fr])}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'field', value: FIELDS[field].formula },
        { label: 'total mass', value: formatNumber(mass) },
      ]}
      caption="Particles start from $\mathcal{N}(c, 0.5^2)$ and each follows $dx/dt = v(x, t)$. Left: their histogram at time $t$, and the density predicted by the continuity equation, computed by moving each point along its characteristic while its log-density falls at rate $\partial v / \partial x$. Right: the density over $x$ and time, with seven characteristics and the current time as a dashed line. Play to run $t$ from 0 to 2. Heat flow is the deterministic field whose density matches the heat equation: particles spread as if diffusing, but without noise. In heat-flow mode the histogram shows random walkers $dX = dW$ from the same starts instead, and the dotted curve is the heat equation solved on a fixed grid: walkers, grid and characteristics agree. Drag the vertical line to move the start."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.1}
          build={buildDensity}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={c}
              onChange={(v) => set({ c: v })}
              min={-2}
              max={2}
              step={0.05}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildField} />
      </div>
    </FigureFrame>
  )
}
