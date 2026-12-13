import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { averageMerge, taskArithmetic, tiesMerge } from '../_shared/model-merging'

/** The worked example's three task vectors over four parameters (the base is 0, so each model equals its τ). */
const BASE = [0, 0, 0, 0]
const TASKS = [
  [0.8, -0.1, 0.4, 0.05],
  [0.3, 0.6, -0.5, 0.1],
  [-0.2, 0.5, 0.2, -0.7],
]
const NAMES = ['$\\tau_A$', '$\\tau_B$', '$\\tau_C$']
const D = BASE.length
/** The plain rules, which do not depend on the trim: the average and the sum (task arithmetic with λ = 1). */
const MEAN = averageMerge(TASKS)
const SUM = taskArithmetic(BASE, TASKS, 1)
const WIDTH = 0.2
const GAP = 0.25
const X_LIMITS: [number, number] = [0.4, D + 0.6]
const Y_LIMITS: [number, number] = [-1, 1.3]
const sign = (v: number) => (v > 0 ? '+' : v < 0 ? '−' : '0')

/** A bar from 0 to `value` centred on `x`, as a polygon (bars may be negative); `name` puts it in the legend. */
function bar(
  x: number,
  value: number,
  colour: string,
  opacity: number,
  style: 'outline' | 'fill',
  name?: string,
): Polygon {
  const h = WIDTH / 2
  const shape: Polygon = {
    points: [
      [x - h, 0],
      [x + h, 0],
      [x + h, value],
      [x - h, value],
    ],
    colour,
    opacity,
    edges: style === 'outline',
    dash: 'dashed',
  }
  return name ? { ...shape, name } : shape
}

/** The three steps of TIES merging on the worked example, beside the plain average and sum of the task vectors. */
export function TiesSteps() {
  const t = useTokens()
  const { values, set } = useParams({ kept: 2 })
  const kept = Math.round(values.kept)
  const trace = useMemo(() => tiesMerge(BASE, TASKS, { kept, lambda: 1 }), [kept])

  const buildTasks = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab2]
      const shapes: Polygon[] = []
      trace.taskVectors.forEach((tau, k) => {
        const colour = colours[k] ?? t.fg
        let named = false
        tau.forEach((v, i) => {
          const x = i + 1 + (k - 1) * GAP
          shapes.push(bar(x, v, colour, 0.06, 'outline'))
          const survived = trace.trimmed[k]?.[i] ?? 0
          if (survived === 0) return
          shapes.push(bar(x, survived, colour, 0.75, 'fill', named ? undefined : NAMES[k]))
          named = true
        })
      })
      return cartesian(
        [
          lines([{ x: X_LIMITS, y: [0, 0], colour: t.muted, width: 1 }]),
          polygons(shapes),
          points([
            {
              x: trace.elected.map((_, i) => i + 1),
              y: trace.elected.map(() => 1.15),
              labels: trace.elected.map((s) => `elected ${sign(s)}`),
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'parameter', limits: X_LIMITS },
          y: { label: 'task vector entry', limits: Y_LIMITS },
        },
      )
    },
    [trace, t],
  )

  const buildMerged = useCallback(
    (fig: Figure) => {
      const series = [
        { name: 'average of the $\\tau$', values: MEAN, colour: t.tab3 },
        { name: 'sum of the $\\tau$', values: SUM, colour: t.tab4 },
        { name: 'TIES', values: trace.merged, colour: t.fg },
      ]
      const shapes = series.flatMap((s, k) =>
        s.values.map((v, i) => bar(i + 1 + (k - 1) * GAP, v, s.colour, 0.75, 'fill', i === 0 ? s.name : undefined)),
      )
      return cartesian([lines([{ x: X_LIMITS, y: [0, 0], colour: t.muted, width: 1 }]), polygons(shapes)], {
        figure: fig,
        x: { label: 'parameter', limits: X_LIMITS },
        y: { label: 'merged task vector entry', limits: Y_LIMITS },
      })
    },
    [trace, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="TIES merging step by step"
      caption={`The worked example's task vectors $\\tau_A$, $\\tau_B$ and $\\tau_C$ over four parameters. Left: each task vector (dashed outline) and the part of it that survives the trim (filled): its ${kept} largest-magnitude ${kept === 1 ? 'entry' : 'entries'}. The label above each parameter is the elected sign, the sign of the sum of the surviving entries. Right: the merged task vector by three rules. The average of the task vectors shrinks a change made by one task to a third of its size. The sum keeps such a change at full size, but opposing changes cancel in it. TIES averages only the surviving entries that agree with the elected sign, so each kept change enters at full size and opposing ones are dropped. Set how many entries each task vector keeps; at 4 nothing is trimmed and only the sign election acts.`}
      controls={
        <NumberField
          label="entries kept per task vector"
          value={kept}
          onChange={(v) => set({ kept: v })}
          min={1}
          max={D}
          step={1}
          integer
          ladder={[1, 2, 4]}
        />
      }
      readouts={[
        { label: 'elected signs', value: trace.elected.map(sign).join(' ') },
        { label: 'parameters with a sign conflict after the trim', value: trace.conflicts },
        { label: 'TIES merged task vector', value: trace.merged.map((v) => formatNumber(v)).join(', ') },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 300} build={buildTasks} />
        <ResponsiveChart aspect={360 / 300} build={buildMerged} />
      </div>
    </FigureFrame>
  )
}
