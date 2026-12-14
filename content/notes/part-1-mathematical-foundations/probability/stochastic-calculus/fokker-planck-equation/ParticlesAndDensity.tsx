import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, type Curve, heatmap, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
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
import palette from '@design/palette.json'
import { gaussPdf, joinPaths } from '../_shared/sde'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fokkerPlanck } from 'omai-engine/dynamics/pde'
import { item, toFlat } from 'omai-engine/tensor'

type Model = 'heat' | 'ou' | 'well'
const DRIFTS: Record<Model, { f: (x: number) => number; label: string; potential: ((x: number) => number) | null }> = {
  heat: { f: () => 0, label: 'none', potential: null },
  ou: { f: (x) => -x, label: 'spring $-x$', potential: (x) => (x * x) / 2 },
  well: { f: (x) => x - x ** 3, label: 'double well $x - x^3$', potential: (x) => x ** 4 / 4 - (x * x) / 2 },
}

const L = 4
const N = 201
const GRID = Array.from({ length: N }, (_, i) => -L + (2 * L * i) / (N - 1))
const DX = GRID[1] - GRID[0]
const T_MAX = 3
const FRAME = 0.025
/** Solver and simulation steps per frame: a step of 0.005. */
const SUB = 5
const FRAMES = Math.round(T_MAX / FRAME)
const PARTICLES = 3000
const START_SD = 0.15
const DENSITY_RANGE: [number, number] = [0, 1.2]
const TIMES = Array.from({ length: FRAMES + 1 }, (_, k) => k * FRAME)
const BINS = 64
const MODELS: { value: Model; label: string }[] = (Object.keys(DRIFTS) as Model[]).map((m) => ({
  value: m,
  label: DRIFTS[m].label,
}))
const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(2))
/** Every second grid point, for the density map under the trajectories. */
const MAP_ROWS = GRID.map((_, i) => i).filter((i) => i % 2 === 0)
const MAP_Y = MAP_ROWS.map((i) => GRID[i])

/**
 * Solve ∂p/∂t = −∂(f p)/∂x + ½σ² ∂²p/∂x² on [−4, 4] with no-flux walls: the engine's Scharfetter–Gummel finite volumes
 * (one cell per grid point) stepped by Crank–Nicolson, SUB steps per frame. Returns one density per frame.
 */
function solveFokkerPlanck(f: (x: number) => number, sigma: number, x0: number): Float64Array[] {
  const evolution = fokkerPlanck(
    { drift: f, sigma: () => sigma },
    (x) => gaussPdf(x, x0, START_SD ** 2),
    [-L - DX / 2, L + DX / 2],
    N,
    { dt: FRAME / SUB, tEnd: T_MAX, theta: 0.5, every: SUB },
  )
  const flat = Float64Array.from(toFlat(evolution.p))
  return Array.from({ length: evolution.t.length }, (_, k) => flat.subarray(k * N, (k + 1) * N))
}

/** Euler–Maruyama particles with reflection at ±4, recorded at every frame. */
function simulateParticles(f: (x: number) => number, sigma: number, x0: number, seed: number): Float64Array[] {
  const rs = new Generator(keyFromPath(0, seed))
  const sub = SUB
  const h = FRAME / sub
  const sq = sigma * Math.sqrt(h)
  let x = Float64Array.from({ length: PARTICLES }, () => x0 + START_SD * item(rs.normal([])))
  const out = [x]
  for (let frame = 0; frame < FRAMES; frame++) {
    const next = Float64Array.from(x)
    for (let i = 0; i < PARTICLES; i++) {
      let xi = next[i]
      for (let s = 0; s < sub; s++) {
        xi += f(xi) * h + sq * item(rs.normal([]))
        if (xi > L) xi = 2 * L - xi
        if (xi < -L) xi = -2 * L - xi
      }
      next[i] = xi
    }
    out.push(next)
    x = next
  }
  return out
}

function moments(xs: ArrayLike<number>, weights?: ArrayLike<number>) {
  let s0 = 0
  let s1 = 0
  let s2 = 0
  for (let i = 0; i < xs.length; i++) {
    const w = weights ? weights[i] : 1
    s0 += w
    s1 += w * xs[i]
    s2 += w * xs[i] * xs[i]
  }
  const m = s1 / s0
  return { mean: m, variance: s2 / s0 - m * m }
}

export function ParticlesAndDensity() {
  const tk = useTokens()
  const { values: state, set } = useParams({ model: 'ou' as Model, sigma: 1, x0: 2.5, count: 20 })

  const { f, potential } = DRIFTS[state.model]
  const pde = useMemo(() => solveFokkerPlanck(f, state.sigma, state.x0), [f, state.sigma, state.x0])
  const particles = useMemo(() => simulateParticles(f, state.sigma, state.x0, 12), [f, state.sigma, state.x0])

  const playback = usePlayback(FRAMES + 1, { fps: 60 })
  const { pause, seek } = playback
  // A new drift opens at t = 0; moving the start or the noise keeps the time.
  useEffect(() => {
    pause()
    seek(0)
  }, [state.model, pause, seek])
  const frame = Math.min(playback.frame, pde.length - 1, particles.length - 1)
  const seekTime = (v: number) => {
    pause()
    seek(Math.round(v / FRAME))
  }
  const densityLayers = useMemo(() => {
    const xs = Array.from(particles[frame])
    const curves: Curve[] = [{ name: 'Fokker–Planck density', x: GRID, y: Array.from(pde[frame]), colour: tk.fg }]
    if (potential) {
      // Stationary density ∝ exp(−2U/σ²).
      const un = GRID.map((x) => Math.exp((-2 * potential(x)) / state.sigma ** 2))
      const z = un.reduce((a, b) => a + b, 0) * DX
      curves.push({ name: 'stationary density', x: GRID, y: un.map((u) => u / z), colour: tk.tab1, dash: 'dashed' })
    }
    return [
      histogram(xs, {
        bins: BINS,
        range: [-L, L],
        weights: xs.map(() => BINS / (xs.length * 2 * L)),
        name: '3,000 particles',
        colour: tk.tab0,
      }),
      lines(curves),
    ]
  }, [particles, pde, frame, potential, state.sigma, tk])

  // The Fokker–Planck density over (t, x), with the first particles' trajectories drawn over it. The particles share one
  // random stream, so raising the count adds trajectories without changing the ones already drawn.
  const densityMap = useMemo(
    () =>
      heatmap(
        MAP_ROWS.map((i) => pde.map((p) => p[i])),
        { x: TIMES, y: MAP_Y, ramp: palette.sequential, range: DENSITY_RANGE, label: 'density $p_t(x)$' },
      ),
    [pde],
  )
  const trajectories = useMemo(
    () =>
      lines([
        {
          name: 'particle trajectories',
          ...joinPaths(
            Array.from({ length: state.count }, (_, i) => ({
              x: TIMES,
              y: particles.map((frameStates) => frameStates[i]),
            })),
          ),
          colour: tk.tab2,
          ...(state.count > 1 ? { width: 1, opacity: 0.45 } : {}),
        },
      ]),
    [particles, state.count, tk],
  )

  const pm = moments(particles[frame])
  const dm = moments(GRID, pde[frame])
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(densityLayers, {
        figure: fig,
        x: { label: '$x$', limits: [-L, L] },
        y: { label: 'density $p_t(x)$', limits: [0, 1.2] },
      }),
    [densityLayers],
  )
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian([densityMap, trajectories], {
        figure: fig,
        x: { label: '$t$', limits: [0, T_MAX] },
        y: { label: '$x$', limits: [-L, L] },
      }),
    [densityMap, trajectories],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Particles and the density they follow"
      caption="Bars: a histogram of 3,000 particles simulated from the SDE $dX = f(X)\,dt + \sigma\,dW$, all released near $x_0$. Line: the density obtained by solving the Fokker–Planck equation numerically from the same start, with no simulation at all. The two agree at every time. With no drift the density spreads as the heat equation dictates; the spring pulls it to a fixed Gaussian; the double well splits it between two wells, and the dashed stationary density $\exp(-2U/\sigma^2)$ is reached slowly when $\sigma$ is small. Below, the numerical density over time and $x$, with the trajectories of some of the particles drawn over it as light lines; the paths field sets how many. Each trajectory is rough, but together they fill the density. Drag the vertical line at $x_0$ to release the particles elsewhere, Play to run $t$ from 0 to 3, or drag the vertical line in the lower panel to move in time."
      controls={
        <>
          <Select label="drift $f(x)$" value={state.model} options={MODELS} onChange={(v) => set({ model: v })} />
          <NumberField
            label="noise $\sigma$"
            value={state.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.4}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="start $x_0$"
            value={state.x0}
            onChange={(v) => set({ x0: v })}
            min={-3}
            max={3}
            step={0.05}
          />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(TIMES[f] ?? 0)}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'particle mean', value: formatNumber(pm.mean) },
        { label: 'PDE mean', value: formatNumber(dm.mean) },
        { label: 'particle variance', value: formatNumber(pm.variance) },
        { label: 'PDE variance', value: formatNumber(dm.variance) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 320}
          narrowAspect={1.4}
          build={buildDensity}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={state.x0}
              onChange={(v) => set({ x0: snap(v, 0.05) })}
              min={-3}
              max={3}
              step={0.05}
              label="$x_0$"
            />
          }
        />
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.6}
          build={buildMap}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={TIMES[frame]}
              onChange={seekTime}
              min={0}
              max={T_MAX}
              step={FRAME}
              label="$t$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
