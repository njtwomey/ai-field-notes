import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { interp } from 'omai-engine/numerics/interpolate'
import { brentq } from 'omai-engine/numerics/roots'
import { item } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'

const G = 9.81
/** Segments per curve for the time integral; the substitution below makes this accurate to about 1e-6 s. */
const STEPS = 600
/** Real seconds per simulated second when playing: a descent of 0.6 s plays over about 2.4 s. */
const SLOW = 4

type Vec = [number, number]
/**
 * A curve from the origin, y measured downwards, as pos(τ) for τ in [0, 1]. Near τ = 0 the time integrand
 * ds / √(2gy) is singular; sampling τ = w^m on a uniform w grid with the right m removes the singularity, so a plain
 * midpoint rule is accurate.
 */
type Curve = { name: string; slot: number; pos: (tau: number) => Vec; m: number }
type Trace = { points: Vec[]; times: number[]; total: number }

function trace(c: Curve): Trace {
  const points: Vec[] = [c.pos(0)]
  const times = [0]
  for (let k = 0; k < STEPS; k++) {
    const next = c.pos(((k + 1) / STEPS) ** c.m)
    const mid = c.pos(((k + 0.5) / STEPS) ** c.m)
    const prev = points[k]
    // Time on a segment is its length over the speed at its midpoint, v = √(2gy) from conservation of energy.
    const dt = Math.hypot(next[0] - prev[0], next[1] - prev[1]) / Math.sqrt(2 * G * Math.max(mid[1], 1e-12))
    points.push(next)
    times.push(times[k] + dt)
  }
  return { points, times, total: times[STEPS] }
}

/** Where the bead is at time t: interpolated along the trace (omai-engine's interp), parked at the end on arrival. */
function beadAt(tr: Trace, t: number): Vec {
  if (t >= tr.total) return tr.points[STEPS]
  return [0, 1].map((k) =>
    item(
      interp(
        t,
        tr.times,
        tr.points.map((p) => p[k]),
      ),
    ),
  ) as Vec
}

/** The cycloid through (L, H): solve (θ − sin θ)/(1 − cos θ) = L/H for θ by Brent's method, then r = H/(1 − cos θ). */
function cycloidFit(L: number, H: number): { theta: number; r: number } {
  const ratio = (t: number) => (t - Math.sin(t)) / (1 - Math.cos(t))
  const theta = brentq((t) => ratio(t) - L / H, 1e-6, 2 * Math.PI - 1e-6).root
  return { theta, r: H / (1 - Math.cos(theta)) }
}

/** The site palette's colour of categorical slot k, from the theme tokens. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** A race of frictionless beads from rest at the origin to (L, H) along four curves; the cycloid always wins. */
export function BeadRace() {
  const [end, setEnd] = useState<Vec>([1, 0.5])
  const { values, set } = useParams({ t: 0, p: 0.5 })
  const [playing, setPlaying] = useState(false)
  const tokens = useTokens()
  const [L, H] = end

  const r = useMemo(() => {
    const { theta, r } = cycloidFit(L, H)
    // The circle through both ends that leaves the origin vertically: centre (R, 0), R = (L² + H²)/2L.
    const R = (L * L + H * H) / (2 * L)
    const phi = Math.atan2(H / R, (R - L) / R)
    const pw = values.p
    const curves: Curve[] = [
      { name: 'straight line', slot: 0, pos: (s) => [L * s, H * s], m: 2 },
      { name: 'circular arc', slot: 1, pos: (s) => [R - R * Math.cos(phi * s), R * Math.sin(phi * s)], m: 2 },
      {
        name: `power curve, $p$ = ${pw.toFixed(2)}`,
        slot: 2,
        pos: (s) => [L * s, H * s ** pw],
        m: pw <= 1 ? 2 / pw : 2 / (2 - pw),
      },
      // Along the cycloid the integrand is exactly √(r/g), so no substitution is needed.
      {
        name: 'cycloid',
        slot: 3,
        pos: (s) => [r * (theta * s - Math.sin(theta * s)), r * (1 - Math.cos(theta * s))],
        m: 1,
      },
    ]
    const traces = curves.map(trace)
    const depth = Math.max(...traces.flatMap((tr) => tr.points.map((q) => q[1])))
    return { curves, traces, theta, radius: r, depth, cycloidTime: theta * Math.sqrt(r / G) }
  }, [L, H, values.p])

  const longest = Math.max(...r.traces.map((tr) => tr.total))

  // Play at 1/SLOW speed from the current time until every bead has arrived.
  const setTime = useRef((v: number) => set({ t: v }))
  setTime.current = (v: number) => set({ t: v })
  useEffect(() => {
    if (!playing) return
    let frame = 0
    const start = performance.now()
    const from = values.t >= longest ? 0 : values.t
    const tick = (now: number) => {
      const next = from + (now - start) / 1000 / SLOW
      setTime.current(Math.min(next, longest))
      if (next < longest) frame = requestAnimationFrame(tick)
      else setPlaying(false)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
    // Restart only when play is pressed or the race changes; the time itself is driven by the loop.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, longest])

  // Plot with y pointing up, so the curves descend on the page.
  const t = values.t
  const pad = 0.05
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r.curves.map((c, i) => ({
              name: c.name,
              x: r.traces[i].points.map((q) => q[0]),
              y: r.traces[i].points.map((q) => -q[1]),
              colour: slotColour(tokens, c.slot),
            })),
          ),
          points(
            r.curves.map((c, i) => {
              const [bx, by] = beadAt(r.traces[i], t)
              return { name: c.name, x: [bx], y: [-by], colour: slotColour(tokens, c.slot), size: 9 }
            }),
          ),
          points([{ x: [L], y: [-H], symbol: 'none', labels: ['end'], labelPosition: 'right', labelOffset: [6, 0] }]),
        ],
        {
          figure: fig,
          x: { label: '$x$ (m)', limits: [-pad, L + pad] },
          y: { label: 'height (m)', limits: [-(r.depth + pad), pad] },
          aspect: 'equal',
        },
      ),
    [r, t, L, H, tokens],
  )

  const fmt = (s: number) => `${s.toFixed(3)} s`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The race to the bottom"
      caption="Four frictionless beads start from rest at the origin and slide to the same end point: along the straight line, a circular arc that leaves vertically, a power curve $y = H(x/L)^p$, and the cycloid. The cycloid is always fastest. It drops steeply at first, so its bead builds speed early, and that beats the shorter but shallower paths. Press Play (quarter speed) or step the clock with the arrows; drag the end point or change $p$."
      controls={
        <>
          <NumberField
            label="time $t$ (s)"
            value={t}
            onChange={(v) => set({ t: v })}
            min={0}
            max={2.5}
            step={0.01}
            format={(v) => `${v.toFixed(2)} s`}
          />
          <NumberField
            label="power-curve exponent $p$"
            value={values.p}
            onChange={(v) => set({ p: v })}
            min={0.3}
            max={1.5}
            step={0.05}
          />
          <Button variant="outline" size="sm" onClick={() => setPlaying((v) => !v)}>
            {playing ? 'Pause' : 'Play'}
          </Button>
        </>
      }
      readouts={[
        ...r.curves.map((c, i) => ({ label: c.name, value: fmt(r.traces[i].total) })),
        { label: 'cycloid $\\theta_{\\text{end}} \\sqrt{r/g}$', value: fmt(r.cycloidTime) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          aspect={1.4}
          build={build}
          overlay={
            <DraggablePoints
              points={[[L, -H]]}
              labels={['end']}
              colour={tokens.fg}
              onChange={(pts) => {
                const [x, y] = pts[0] ?? [L, -H]
                const nx = Math.min(2, Math.max(0.3, x))
                setEnd([nx, Math.min(1.2, Math.max(0.2, nx / 4, -y))])
                setPlaying(false)
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
