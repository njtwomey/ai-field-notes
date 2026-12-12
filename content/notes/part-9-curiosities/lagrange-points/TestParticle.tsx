import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useKeptPlayback } from '../_shared/figure'
import { lagrangePoints, linspace, potentialGrid, runParticle } from './restricted'

const XS = linspace(-1.5, 1.5, 201)
const YS = linspace(-1.5, 1.5, 201)
const FRAMES = 1200

/** Which necks of the zero-velocity curve are open for Jacobi constant C, given 2Ω at L1, L2, L3 and L4. */
function regime(c: number, [c1, c2, c3, c4]: number[]): string {
  if (c >= c1) return 'closed at L1: confined near one mass, or outside both'
  if (c >= c2) return 'open at L1 only: can pass between the masses'
  if (c >= c3) return 'open at L1 and L2: forbidden crescent through L4, L3 and L5'
  if (c > c4) return 'open at L3 too: forbidden only round L4 and L5'
  return 'no forbidden region'
}

export function TestParticle() {
  const tk = useTokens()
  const { values, set } = useParams({ mu: 0.001, x0: 0, y0: 1, vx0: 0, vy0: 0, tEnd: 600, rtol: 1e-10 })
  const { mu, x0, y0, vx0, vy0, tEnd, rtol } = values

  const lagrange = useMemo(() => lagrangePoints(mu), [mu])
  // The run follows the inputs once they have rested for 200 ms (a drag of the start runs it at the end).
  const inputs = useMemo(() => ({ mu, x0, y0, vx0, vy0, tEnd, rtol }), [mu, x0, y0, vx0, vy0, tEnd, rtol])
  const settled = useSettled(inputs)
  const stale = settled !== inputs
  const run = useMemo(
    () => runParticle(settled.mu, [settled.x0, settled.y0, settled.vx0, settled.vy0], settled.tEnd, settled.rtol),
    [settled],
  )
  const c = run.jacobi
  const cl = lagrange.slice(0, 4).map((p) => p.C)

  const grid = useMemo(() => potentialGrid(mu, XS, YS, c + 1), [mu, c])
  // The forbidden region 2Ω < C, drawn as a muted mask; allowed cells are left empty.
  const forbidden = useMemo(() => grid.map((row) => row.map((v) => (v < c ? 1 : NaN))), [grid, c])

  // Frames at even times; the trail keeps a step once the particle has moved 0.004 since the last kept one.
  const view = useMemo(() => {
    const last = run.time[run.time.length - 1]
    const frames: number[] = []
    let i = 0
    for (let k = 0; k < FRAMES; k++) {
      const t = (last * k) / (FRAMES - 1)
      while (i + 1 < run.time.length && run.time[i + 1] <= t) i++
      frames.push(i)
    }
    const kept = [0]
    for (let j = 1; j < run.time.length; j++) {
      const r = kept[kept.length - 1]
      if (Math.hypot(run.x[j] - run.x[r], run.y[j] - run.y[r]) > 0.004) kept.push(j)
    }
    return { frames, kept }
  }, [run])

  const playback = useKeptPlayback(FRAMES)
  const frame = playback.frame
  const step = view.frames[Math.min(frame, FRAMES - 1)]
  const tx: number[] = []
  const ty: number[] = []
  for (const j of view.kept) {
    if (j > step) break
    tx.push(run.x[j])
    ty.push(run.y[j])
  }
  tx.push(run.x[step])
  ty.push(run.y[step])

  const mask = useMemo(
    () =>
      heatmap(forbidden, {
        x: XS,
        y: YS,
        smooth: 'cells',
        ramp: [tk.muted, tk.muted],
        range: [0, 1],
        colourBar: false,
        opacity: 0.18,
        label: 'forbidden',
      }),
    [forbidden, tk.muted],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          mask,
          contours(grid, { x: XS, y: YS, levels: [c], colour: tk.fg, labels: false }),
          points([
            {
              name: 'masses',
              x: [-settled.mu, 1 - settled.mu],
              y: [0, 0],
              labels: ['m₁', 'm₂'],
              size: 12,
              colour: tk.muted,
            },
            {
              name: 'Lagrange points',
              x: lagrange.map((p) => p.x),
              y: lagrange.map((p) => p.y),
              labels: lagrange.map((p) => p.name),
              size: 6,
              colour: tk.muted,
            },
          ]),
          lines([{ name: 'particle', x: tx, y: ty, colour: tk.tab0, width: 1, opacity: stale ? 0.3 : 1 }]),
          points([{ name: 'particle', x: [run.x[step]], y: [run.y[step]], colour: tk.tab0, size: 10 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x (rotating frame)', limits: [-1.5, 1.5] },
          y: { label: 'y', limits: [-1.5, 1.5] },
        },
      ),
    [mask, grid, c, settled.mu, lagrange, tx, ty, run, step, stale, tk],
  )

  return (
    <FigureFrame
      title="A test particle near the Lagrange points"
      width="fill"
      height="auto"
      playback={playback}
      caption={`A massless particle in the rotating frame of two masses with ratio μ (separation 1, G = 1, one orbit of the masses every 2π). Drag the start point; the start velocity is in the rotating frame. The particle is integrated by Dormand–Prince with the Coriolis terms. Shaded: the forbidden region 2Ω < C, bounded by the zero-velocity curve of the particle's Jacobi constant C, which the particle can touch only at rest. Started at rest at (0, 1), 30° from L4, it librates on a tadpole round L4. Started at rest at L3, (−1, 0), it traces a horseshoe that wraps round L4, L3 and L5 and turns back short of m₂.${run.failure ? ` The run ${run.failure}.` : ''}`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="mass ratio μ"
              value={mu}
              onChange={(v) => set({ mu: v })}
              min={0.0001}
              max={0.05}
              step={0.0001}
            />
            <NumberField
              label="start velocity ẋ (rotating frame)"
              value={vx0}
              onChange={(v) => set({ vx0: v })}
              min={-0.5}
              max={0.5}
              ladder={[-0.01, 0, 0.01]}
              slider={false}
            />
            <NumberField
              label="start velocity ẏ (rotating frame)"
              value={vy0}
              onChange={(v) => set({ vy0: v })}
              min={-0.5}
              max={0.5}
              ladder={[-0.01, 0, 0.01]}
              slider={false}
            />
            <NumberField
              label="end time t (2π per orbit of the masses)"
              value={tEnd}
              onChange={(v) => set({ tEnd: v })}
              min={10}
              max={5000}
              ladder={[100, 600, 2000]}
              slider={false}
            />
            <NumberField
              label="relative tolerance"
              value={rtol}
              onChange={(v) => set({ rtol: v })}
              min={1e-13}
              max={1e-4}
              log
              ladder={[1e-6, 1e-8, 1e-10]}
              slider={false}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player
              controller={playback}
              stamp={(k) => `t = ${formatNumber(run.time[view.frames[Math.min(k, FRAMES - 1)]])}`}
            />
          </div>
        </div>
      }
      readouts={[
        { label: 'Jacobi constant C', value: c.toFixed(6) },
        { label: '2Ω at L1, L2, L3, L4', value: cl.map((v) => v.toFixed(4)).join(', ') },
        { label: 'zero-velocity curve', value: regime(c, cl) },
        { label: 'largest drift |C(t) − C(0)|', value: run.jacobiDrift.toExponential(1) },
        { label: 'time t', value: formatNumber(run.time[step]) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[x0, y0]]}
              constrain={chain(onGrid(0.001), inBox([-1.5, 1.5], [-1.5, 1.5]))}
              onChange={(pts) => pts[0] && set({ x0: pts[0][0], y0: pts[0][1] })}
              colour={tk.tab0}
              labels={['start']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
