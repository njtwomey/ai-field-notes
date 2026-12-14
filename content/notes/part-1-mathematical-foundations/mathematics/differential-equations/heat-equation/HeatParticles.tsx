import { useCallback, useMemo, useState } from 'react'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { mean, variance } from 'omai-engine/stats'
import { normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const D = 0.5
const DT = 0.01
const DX = Math.sqrt(2 * D * DT) // 0.1: the step that makes the walk's variance grow like 2Dt
const FRAME = 2 // walk steps per frame of 0.02
const FRAMES = 151
const N = 2000
const S0 = 0.25
const LO = -5
const HI = 5
const XS = toFlat(linspace(LO, HI, 201))
const T_GRID = toFlat(linspace(0, (FRAMES - 1) * FRAME * DT, FRAMES))
const X_GRID = toFlat(linspace(LO, HI, 81))

/** Which bump each particle starts in, its offset within the bump, and its random-walk displacement at every frame. */
const WALK = (() => {
  const rs = new Generator(21)
  const uniform = () => item(rs.uniform([]))
  const normal = () => item(rs.normal([]))
  const side = Uint8Array.from({ length: N }, () => (uniform() < 0.5 ? 0 : 1))
  const offset = Float64Array.from({ length: N }, () => S0 * normal())
  const disp = Array.from({ length: FRAMES }, () => new Float64Array(N))
  const pos = new Float64Array(N)
  for (let f = 1; f < FRAMES; f++) {
    for (let k = 0; k < FRAME; k++) for (let i = 0; i < N; i++) pos[i] += uniform() < 0.5 ? DX : -DX
    disp[f].set(pos)
  }
  return { side, offset, disp }
})()

/** Heat-equation density at time t from two Gaussian bumps: each widens to variance S0² + 2Dt. */
const density = (x: number, t: number, c: [number, number]) => {
  const s = Math.sqrt(S0 * S0 + 2 * D * t)
  return (0.5 * (item(normalPdf((x - c[0]) / s)) + item(normalPdf((x - c[1]) / s)))) / s
}

/** The largest value shown so far: the density axis only grows, so a drag does not rescale it (aifn's `hold: 'union'`). */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

export function HeatParticles() {
  const tk = useTokens()
  const { values, set } = useParams({ tracked: 6, c1: -1.5, c2: 1 })
  const { c1, c2, tracked } = values
  // The walk is fixed, so moving a bump shifts the particles without restarting the playback.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const frame = playback.frame
  const c = useMemo<[number, number]>(() => [c1, c2], [c1, c2])
  const t = T_GRID[frame]

  const start = useMemo(() => Float64Array.from({ length: N }, (_, i) => c[WALK.side[i]] + WALK.offset[i]), [c])
  const positions = useMemo(() => Float64Array.from(start, (x0, i) => x0 + WALK.disp[frame][i]), [start, frame])
  const stats = useMemo(() => ({ mean: mean(positions), variance: variance(positions) }), [positions])

  const initial = useMemo(() => XS.map((x) => density(x, 0, c)), [c])
  const now = useMemo(() => XS.map((x) => density(x, t, c)), [c, t])
  const curves = useMemo<Curve[]>(
    () => [
      { name: 'initial density', x: XS, y: initial, colour: tk.tab1, dash: 'dashed' },
      { name: 'heat equation u(x, t)', x: XS, y: now, colour: tk.tab0 },
    ],
    [initial, now, tk],
  )
  const top = useHeldTop(Math.max(...initial, ...now))

  const field = useMemo(() => T_GRID.map((tt) => X_GRID.map((x) => density(x, tt, c))), [c])
  const paths = useMemo<Curve[]>(() => {
    const many = tracked > 1
    return Array.from({ length: tracked }, (_, k): Curve => {
      // 97 is coprime to N, so walkers are distinct, and adding walkers keeps the ones already drawn.
      const i = (k * 97) % N
      return {
        name: many ? 'random walkers' : 'random walker',
        x: T_GRID.map((_, f) => start[i] + WALK.disp[f][i]),
        y: T_GRID,
        colour: tk.tab1,
        ...(many ? { width: 1, opacity: 0.6 } : {}),
      }
    })
  }, [start, tracked, tk])

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(positions, {
            name: 'particles (histogram)',
            bins: 50,
            range: [LO, HI],
            density: true,
            colour: tk.muted,
          }),
          lines(curves),
        ],
        { figure: fig, x: { label: 'x', limits: [LO, HI] }, y: { label: 'density', limits: [0, top * 1.1] } },
      ),
    [positions, curves, top, tk],
  )
  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(field, { x: X_GRID, y: T_GRID, ramp: palette.sequential, label: 'u' }),
          lines([...paths, { name: 'now', x: [LO, HI], y: [t, t], colour: tk.fg, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [LO, HI] },
          y: { label: 't', limits: [T_GRID[0], T_GRID[T_GRID.length - 1]] },
        },
      ),
    [field, paths, t, tk],
  )
  // Mixture variance: within-bump variance plus the spread of the two centres.
  const predicted = S0 * S0 + 2 * D * t + ((c[0] - c[1]) / 2) ** 2

  return (
    <FigureFrame
      title="Random walkers and the heat equation"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <>
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(T_GRID[f])}`} />
          </div>
          <NumberField label="paths" value={tracked} onChange={(v) => set({ tracked: v })} min={1} max={50} integer />
          <NumberField
            label="bump 1 centre"
            value={c1}
            onChange={(v) => set({ c1: v })}
            min={-3.5}
            max={3.5}
            step={0.05}
          />
          <NumberField
            label="bump 2 centre"
            value={c2}
            onChange={(v) => set({ c2: v })}
            min={-3.5}
            max={3.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'particle mean', value: formatNumber(stats.mean) },
        { label: 'particle variance', value: formatNumber(stats.variance) },
        { label: 'predicted variance', value: formatNumber(predicted) },
      ]}
      caption="2000 particles start in two bumps and take steps of $\pm 0.1$ every 0.01 time units. Left: their histogram at time $t$ against the heat-equation solution with $D = \tfrac12$, the two bumps each widened to variance $0.25^2 + t$. Right: the solution $u(x, t)$ over time as a heat map, with the paths of some walkers as light lines and the current time as a dashed line; the paths field sets how many. Play to watch the particles and the solution spread together. Drag the two vertical lines to move the starting bumps."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.1}
          build={buildDensity}
          overlay={
            <>
              <DraggableLine
                colour={tk.tab2}
                axis="x"
                value={c1}
                onChange={(v) => set({ c1: v })}
                min={-3.5}
                max={3.5}
                step={0.05}
              />
              <DraggableLine
                colour={tk.tab2}
                axis="x"
                value={c2}
                onChange={(v) => set({ c2: v })}
                min={-3.5}
                max={3.5}
                step={0.05}
              />
            </>
          }
        />
        <ResponsiveChart aspect={1.1} build={buildField} />
      </div>
    </FigureFrame>
  )
}
