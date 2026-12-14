import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { formatNumber } from 'omai-render/theme'
import { useKeptPlayback } from '../_shared/figure'
import { meanFromEccentric, newtonIterates, stepsToConverge } from './anomalies'

const fmt = (v: number) => formatNumber(v)
const TAU = 2 * Math.PI
/** Errors below this are drawn at it: a log axis cannot show zero. */
const FLOOR = 1e-16
/** Iteration counts are capped here on the sweep over M. */
const CAP = 100
const GRID = 600
const STARTS = [
  { key: 'M', label: '$E_0 = M$', slot: 0, start: (M: number) => M },
  { key: 'pi', label: '$E_0 = \\pi$', slot: 1, start: () => Math.PI },
] as const

const clampM = (v: number) => Math.min(TAU, Math.max(0, v))

export function NewtonOnKepler() {
  const tk = useTokens()
  const { values, set } = useParams({ e: 0.99, M: 0.1 })
  const { e, M } = values
  const slotColour = (slot: number) => (slot === 0 ? tk.tab0 : tk.tab1)

  const runs = useMemo(
    () =>
      STARTS.map((s) => {
        const E = newtonIterates(e, M, s.start(M))
        return { ...s, E, converged: stepsToConverge(e, M, s.start(M), CAP) }
      }),
    [e, M],
  )
  // The converged root, from the run that converged (E₀ = π always does for e < 1).
  const root = runs[1].E[runs[1].E.length - 1]
  const count = Math.max(...runs.map((r) => r.E.length))
  const playback = useKeptPlayback(count)
  const k = playback.frame

  const curve = useMemo(() => {
    const x = Array.from({ length: 801 }, (_, i) => -Math.PI + (4 * Math.PI * i) / 800)
    return { x, y: x.map((E) => meanFromEccentric(e, E)) }
  }, [e])

  const sweep = useMemo(() => {
    const Ms = Array.from({ length: GRID }, (_, i) => (TAU * (i + 0.5)) / GRID)
    return {
      M: Ms,
      counts: STARTS.map((s) => Ms.map((m) => Math.max(1, stepsToConverge(e, m, s.start(m), CAP)))),
    }
  }, [e])

  const shown = runs.map((r) => {
    const upto = Math.min(k, r.E.length - 1)
    const segments: { from: [number, number]; to: [number, number] }[] = []
    for (let i = 0; i < upto; i++) {
      const g = meanFromEccentric(e, r.E[i])
      segments.push({ from: [r.E[i], M], to: [r.E[i], g] })
      segments.push({ from: [r.E[i], g], to: [r.E[i + 1], M] })
    }
    const errors = r.E.slice(0, upto + 1).map((E) => Math.max(FLOOR, Math.abs(E - root)))
    return { ...r, upto, segments, errors }
  })

  const setM = (v: number) => set({ M: clampM(Number((Math.round(v / 0.001) * 0.001).toFixed(3))) })

  const buildNewton = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$E - e \\sin E$', x: curve.x, y: curve.y, colour: tk.fg },
            ...shown.map((r) => ({
              name: r.label,
              x: r.segments.flatMap((s) => [s.from[0], s.to[0], NaN]),
              y: r.segments.flatMap((s) => [s.from[1], s.to[1], NaN]),
              colour: slotColour(r.slot),
              width: 1.5,
            })),
          ]),
          points([
            ...shown.map((r) => ({
              name: r.label,
              x: r.E.slice(0, r.upto + 1),
              y: r.E.slice(0, r.upto + 1).map(() => M),
              colour: slotColour(r.slot),
              size: 6,
            })),
            { name: 'root $E^*$', x: [root], y: [M], colour: tk.fg, size: 9 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'eccentric anomaly $E$', limits: [-Math.PI, 3 * Math.PI] },
          y: { label: '$E - e \\sin E$', limits: [-Math.PI - 1, 3 * Math.PI + 1] },
        },
      ),
    [curve, shown, M, root, tk],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            shown.map((r) => ({
              name: r.label,
              x: r.errors.map((_, i) => i),
              y: r.errors,
              colour: slotColour(r.slot),
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          x: {
            label: 'Newton step $k$',
            limits: [0, Math.max(10, count - 1)],
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: '$|E_k - E^*|$', scale: 'log', limits: [FLOOR, 1e4] },
        },
      ),
    [shown, count, tk],
  )
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(STARTS.map((s, i) => ({ name: s.label, x: sweep.M, y: sweep.counts[i], colour: slotColour(s.slot) })))],
        {
          figure: fig,
          x: { label: 'mean anomaly $M$', limits: [0, TAU] },
          y: { label: 'steps to converge', scale: 'log', limits: [1, CAP] },
        },
      ),
    [sweep, tk],
  )

  return (
    <FigureFrame
      readouts={[
        ...shown
          .map((r) => ({
            title: r.label,
            items: [
              { label: '$E_k$', value: fmt(r.E[r.upto]) },
              { label: '$|E_k - E^*|$', value: fmt(Math.abs(r.E[r.upto] - root)) },
              { label: 'steps to converge', value: r.converged >= CAP ? `more than ${CAP}` : r.converged },
            ],
          }))
          .flatMap((g) => g.items.map((r) => ({ ...r, group: g.title }))),
        { label: '$E^*$ (radians)', value: fmt(root), group: 'root' },
      ]}
      title="Newton's method on Kepler's equation"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <NumberField
            label="eccentricity $e$"
            value={e}
            onChange={(v) => set({ e: v })}
            min={0}
            max={0.99}
            step={0.001}
          />
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">Newton step</span>
            <Player controller={playback} stamp={(i) => `$k$ = ${i}`} />
          </div>
        </div>
      }
      caption="Left: the curve $y = E - e \sin E$ and the level $y = M$ (drag the green line to change $M$). Each Newton step runs up the vertical to the curve, then down its tangent to the level, from the start $E_0 = M$ and from $E_0 = \pi$. Play to take the steps one at a time. Middle: the error of each iterate on a log scale; once close, the number of correct digits doubles every step. Right: the number of steps for every $M$ at this eccentricity, capped at 100 (drag the green vertical line to choose $M$). At high eccentricity the curve is nearly flat near $E = 0$, so the first tangent from $E_0 = M$ overshoots by many radians and the iterates wander before they settle; from $E_0 = \pi$ the iterates fall monotonically onto the root."
    >
      <div className="flex flex-col gap-3">
        <div className="grid items-start gap-3 lg:grid-cols-[1.3fr_1fr_1fr]">
          <ResponsiveChart
            className="min-w-0"
            aspect={1.05}
            narrowAspect={1.05}
            build={buildNewton}
            overlay={
              <DraggableLine colour={tk.tab2} axis="y" value={M} onChange={setM} min={0} max={TAU} label="$M$" />
            }
          />
          <ResponsiveChart className="min-w-0" aspect={0.8} build={buildErrors} />
          <ResponsiveChart
            className="min-w-0"
            aspect={0.8}
            build={buildSweep}
            overlay={
              <DraggableLine colour={tk.tab2} axis="x" value={M} onChange={setM} min={0} max={TAU} label="$M$" />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
