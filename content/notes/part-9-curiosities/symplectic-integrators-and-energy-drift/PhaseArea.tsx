import { useCallback, useMemo } from 'react'
import { cartesian, lines, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useKeptPlayback } from '../_shared/figure'
import { flowSet, polygonArea, type AreaMethod } from './physics'

const RADIUS = 0.3
const POINTS = 800
const METHODS: { method: AreaMethod; name: string; slot: number }[] = [
  { method: 'rk4', name: 'RK4', slot: 0 },
  { method: 'leapfrog', name: 'leapfrog', slot: 1 },
  { method: 'euler', name: 'explicit Euler', slot: 2 },
]
/** Energy levels of the pendulum drawn behind the sets: H = p²/2 − cos q. */
const LEVELS = [-0.5, 0, 0.5, 1, 1.5, 2.5]

/** The level set H = c as curves over q ∈ [−π, π]: the upper and lower branches p = ±√(2(c + cos q)). */
function levelCurve(c: number) {
  const q = Array.from({ length: 241 }, (_, i) => -Math.PI + (2 * Math.PI * i) / 240)
  const branch = (sign: number) => q.map((v) => (c + Math.cos(v) >= 0 ? sign * Math.sqrt(2 * (c + Math.cos(v))) : NaN))
  return { x: [...q, NaN, ...q], y: [...branch(1), NaN, ...branch(-1)] }
}

export function PhaseArea() {
  const tk = useTokens()
  const { values, set } = useParams({ q0: 0, p0: 1.2, h: 0.3, steps: 20 })
  const { q0, p0, h, steps } = values
  const slotColour = (slot: number) => [tk.tab0, tk.tab1, tk.tab2][slot] ?? tk.fg

  const runs = useMemo(() => {
    const starts = Array.from({ length: POINTS }, (_, j) => {
      const a = (2 * Math.PI * j) / POINTS
      return [q0 + RADIUS * Math.cos(a), p0 + RADIUS * Math.sin(a)] as const
    })
    return METHODS.map((m) => ({ ...m, sets: flowSet(m.method, starts, h, steps) }))
  }, [q0, p0, h, steps])
  const playback = useKeptPlayback(steps + 1)
  const k = playback.frame
  const levels = useMemo(() => {
    const curves = LEVELS.map(levelCurve)
    return { x: curves.flatMap((l) => [...l.x, NaN]), y: curves.flatMap((l) => [...l.y, NaN]) }
  }, [])
  const area0 = Math.PI * RADIUS * RADIUS
  const current = runs.map((r) => ({ ...r, set: r.sets[Math.min(k, r.sets.length - 1)] }))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'energy levels', x: levels.x, y: levels.y, colour: tk.muted, width: 0.5 }]),
          polygons(
            current.map((r) => ({
              name: r.name,
              points: r.set.map((s) => [s[0], s[1]] as const),
              colour: slotColour(r.slot),
              opacity: 0.25,
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'angle q', limits: [-Math.PI, Math.PI] },
          y: { label: 'momentum p', limits: [-2.6, 2.6] },
        },
      ),
    [levels, current, tk],
  )

  return (
    <FigureFrame
      title="Phase-space area under three integrators"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="step size h"
              value={h}
              onChange={(v) => set({ h: v })}
              min={0.001}
              max={1}
              ladder={[0.1, 0.2, 0.3, 0.5]}
              slider={false}
            />
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={200}
              integer
              ladder={[10, 20, 50, 100]}
              slider={false}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">step</span>
            <Player controller={playback} stamp={(i) => `step ${i}, t = ${formatNumber(i * h)}`} />
          </div>
        </div>
      }
      readouts={current.map((r) => ({
        label: `area / initial area, ${r.name}`,
        value: (polygonArea(r.set) / area0).toFixed(4),
      }))}
      caption="A disc of 800 starting states of the pendulum H = p²/2 − cos q, each moved by the same integrator with step h. Drag the disc's centre to start elsewhere; play to take the steps. The grey curves are levels of the exact energy. Explicit Euler stretches the set's area by about 1 + h² cos q per step, so the set grows where cos q > 0. Leapfrog keeps the area exactly; the set shears into a thin arc but its area stays that of the disc. RK4 changes the area by a tiny amount per step, because it is not symplectic. The readouts compute each area from the polygon through the 800 points, which loses a little when the arc becomes very thin."
    >
      <ResponsiveChart
        aspect={1.2}
        build={build}
        overlay={
          <DraggablePoints
            points={[[q0, p0]]}
            constrain={inBox([-2.5, 2.5], [-2, 2])}
            onChange={(pts) => pts[0] && set({ q0: pts[0][0], p0: pts[0][1] })}
            colour={tk.fg}
            labels={['centre']}
          />
        }
      />
    </FigureFrame>
  )
}
