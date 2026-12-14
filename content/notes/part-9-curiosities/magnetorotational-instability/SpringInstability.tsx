import { useCallback, useMemo } from 'react'
import { solveIvp } from 'omai-engine/dynamics/ode'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useKeptPlayback } from '../_shared/figure'
import { MAX_GROWTH, growthRate, initialPair, measuredRate, pairRhs, separation } from './springs'

// Units: Ω = 1, so one orbit takes 2π; lengths in units of the initial separation δ.
const DELTA = 1
const FRAMES = 200
const K_MAX = 4
const K_GRID = Array.from({ length: 401 }, (_, i) => (K_MAX * i) / 400)
const RATE_CURVE = K_GRID.map((k) => growthRate(k))

export function SpringInstability() {
  const tk = useTokens()
  const { values, set } = useParams({ k: 0.5, orbits: 4, stepSize: 0.01 })
  const { k, orbits, stepSize } = values
  const playback = useKeptPlayback(FRAMES + 1)
  const frame = playback.frame

  // One RK4 run of the two masses in Hill's frame, recorded at every step.
  const run = useMemo(() => {
    const tEnd = 2 * Math.PI * orbits
    const steps = Math.ceil(tEnd / stepSize) + 2
    const sol = solveIvp(pairRhs(k), [0, tEnd], initialPair(DELTA), { method: 'RK4', dt: stepSize, maxSteps: steps })
    const rows = sol.ys.map((y) => toFlat(y))
    const time = [...sol.t]
    const sep = rows.map(separation)
    return { rows, time, sep, tEnd, rate: measuredRate(time, sep) }
  }, [k, orbits, stepSize])

  const theory = growthRate(k)
  const last = run.rows.length - 1
  const at = Math.round((frame / FRAMES) * last)
  const now = run.rows[at]

  // Trails up to the current step, thinned to at most about 600 points per mass.
  const trails = useMemo(() => {
    const stride = Math.max(1, Math.ceil(at / 600))
    const idx: number[] = []
    for (let i = 0; i < at; i += stride) idx.push(i)
    idx.push(at)
    const pick = (c: number) => idx.map((i) => run.rows[i][c])
    return { x1: pick(0), y1: pick(1), x2: pick(2), y2: pick(3) }
  }, [run, at])
  // A square window around the origin that holds both paths so far.
  const extent = useMemo(() => {
    let m = DELTA / 2
    for (const a of [trails.x1, trails.y1, trails.x2, trails.y2]) for (const v of a) m = Math.max(m, Math.abs(v))
    return 1.15 * m
  }, [trails])

  // The theoretical slope e^{st}, drawn through the separation at the end of the run.
  const reference = useMemo(() => {
    if (!(theory > 0)) return null
    const end = run.sep[last]
    const ts = [run.time[0], run.tEnd]
    return { x: ts, y: ts.map((t) => end * Math.exp(theory * (t - run.tEnd))) }
  }, [run, theory, last])

  // δℓ / R₀ = ẏ + 2Ωx: each mass's angular momentum relative to a circular orbit at R₀ (Hill's approximation).
  const momentum = (x: number, v: number) => v + 2 * x
  const inner = momentum(now[0], now[5]) - momentum(run.rows[0][0], run.rows[0][5])
  const outer = momentum(now[2], now[7]) - momentum(run.rows[0][2], run.rows[0][7])

  const buildOrbit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'inner mass path', x: trails.x1, y: trails.y1, colour: tk.tab0, width: 1 },
            { name: 'outer mass path', x: trails.x2, y: trails.y2, colour: tk.tab1, width: 1 },
            { name: 'spring', x: [now[0], now[2]], y: [now[1], now[3]], colour: tk.muted, width: 1 },
          ]),
          points([
            { name: 'inner mass', x: [now[0]], y: [now[1]], colour: tk.tab0 },
            { name: 'outer mass', x: [now[2]], y: [now[3]], colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'radial $x / \\delta$', limits: [-extent, extent] },
          y: { label: 'azimuthal $y / \\delta$', limits: [-extent, extent] },
        },
      ),
    [trails, now, extent, tk],
  )
  const buildSeparation = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [{ name: 'separation', x: run.time, y: run.sep, colour: tk.tab2 }]
      if (reference) {
        curves.push({
          name: '$e^{st}$, dispersion relation',
          x: reference.x,
          y: reference.y,
          colour: tk.muted,
          dash: 'dashed',
        })
      }
      return cartesian([lines(curves), points([{ name: 'now', x: [run.time[at]], y: [run.sep[at]], colour: tk.fg }])], {
        figure: fig,
        x: { label: 'time $\\Omega t$', limits: [0, run.tEnd] },
        y: { label: 'separation $/ \\delta$', scale: 'log' },
      })
    },
    [run, reference, at, tk],
  )
  const buildRate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'dispersion relation', x: K_GRID, y: RATE_CURVE, colour: tk.tab2 },
            { name: '$k = 3\\Omega^2$, edge of instability', x: [3, 3], y: [0, 0.8], colour: tk.muted, dash: 'dashed' },
          ]),
          points([
            { name: 'maximum', x: [MAX_GROWTH.k], y: [MAX_GROWTH.rate], colour: tk.muted },
            { name: 'measured', x: [k], y: [Math.max(0, run.rate)], colour: tk.fg },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'spring constant $k / \\Omega^2$', limits: [0, K_MAX] },
          y: { label: 'growth rate $s / \\Omega$', limits: [0, 0.8] },
        },
      ),
    [k, run.rate, tk],
  )

  return (
    <FigureFrame
      readouts={[
        { label: 'dispersion relation $s / \\Omega$', value: theory.toFixed(4), group: 'growth rate' },
        { label: 'measured from the run', value: run.rate.toFixed(4), group: 'growth rate' },
        {
          label: 'growth factor per orbit, $e^{2\\pi s/\\Omega}$',
          value: Math.exp(2 * Math.PI * theory).toPrecision(3),
          group: 'growth rate',
        },
        { label: '$\\Omega t$', value: run.time[at].toFixed(2), group: 'now' },
        { label: 'separation $/ \\delta$', value: run.sep[at].toPrecision(3), group: 'now' },
        { label: '$\\delta\\ell$ inner mass $/ (R_0\\Omega\\delta)$', value: inner.toPrecision(3), group: 'now' },
        { label: '$\\delta\\ell$ outer mass $/ (R_0\\Omega\\delta)$', value: outer.toPrecision(3), group: 'now' },
      ]}
      title="Two masses on a spring in orbit"
      purpose="In a Keplerian disc a weak spring between two masses on neighbouring orbits drives them apart exponentially: the spring moves angular momentum from the inner mass to the outer one."
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="orbits to integrate"
              value={orbits}
              onChange={(v) => set({ orbits: v })}
              min={1}
              max={12}
              integer
              ladder={[2, 4, 6, 8]}
            />
            <NumberField
              label="RK4 step $\Omega h$"
              value={stepSize}
              onChange={(v) => set({ stepSize: v })}
              min={0.002}
              max={0.2}
              ladder={[0.005, 0.01, 0.02, 0.05]}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player
              controller={playback}
              stamp={(i) => `$\\Omega t$ = ${run.time[Math.round((i / FRAMES) * last)].toFixed(2)}`}
            />
          </div>
        </div>
      }
      caption="Left: the two masses in the frame rotating at $\Omega$, $x$ outward and $y$ along the orbit, with their paths so far and the spring between them; the axes rescale to follow the masses. Top right: the separation on a log axis, with the dispersion relation's $e^{st}$ dashed through the final point; a straight line means exponential growth. Bottom right: the growth rate from the dispersion relation against $k$, with the rate measured from the run as a point and the maximum $(3/4)\Omega$ at $k = (15/16)\Omega^2$ marked. Drag the vertical $k$ line to change the spring. The inner mass loses angular momentum and the outer mass gains the same amount."
    >
      <div className="flex flex-col gap-3">
        <div className="grid items-start gap-3 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" square build={buildOrbit} />
          <div className="flex min-w-0 flex-col gap-2">
            <ResponsiveChart aspect={2} build={buildSeparation} />
            <ResponsiveChart
              aspect={2}
              build={buildRate}
              overlay={
                <DraggableLine
                  colour={tk.tab3}
                  axis="x"
                  value={k}
                  onChange={(v) => set({ k: v })}
                  min={0}
                  max={K_MAX}
                  step={0.01}
                  label="$k$"
                />
              }
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
