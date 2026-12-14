import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { combine, descend, mgdaDirection, type Rule, taskLosses, type TwoTasks } from '../_shared/gradient-surgery'

type Vec2 = [number, number]
const G = 3
const B = 3
const STEPS = 100
const keepG = chain(onGrid(0.05), inBox([-G, G], [-G, G]))
const keepB = chain(onGrid(0.05), inBox([-B, B], [-B, B]))
const RULES: { rule: Rule; label: string }[] = [
  { rule: 'sum', label: 'sum' },
  { rule: 'pcgrad', label: 'PCGrad' },
  { rule: 'mgda', label: 'MGDA' },
]
const dot = (a: readonly number[], b: readonly number[]) => (a[0] ?? 0) * (b[0] ?? 0) + (a[1] ?? 0) * (b[1] ?? 0)

/**
 * Left: two task gradients with draggable tips and the update directions of summing, PCGrad and MGDA. Right: gradient
 * descent by each rule on two quadratic tasks with draggable optima and start, task 1 scaled by s.
 */
export function GradientSurgery() {
  const t = useTokens()
  const colour: Record<Rule, string> = { sum: t.tab3, pcgrad: t.tab2, mgda: t.fg }
  const { values, set } = useParams({ scale: 10 })
  const { scale } = values
  const [grads, setGrads] = useState<Vec2[]>([
    [2, 0],
    [-1, 1],
  ])
  const [spots, setSpots] = useState<Vec2[]>([
    [-1.5, 0.5],
    [1.5, -0.5],
    [0.5, 2.5],
  ])

  const g1 = grads[0] ?? [0, 0]
  const g2 = grads[1] ?? [0, 0]
  const dirs = useMemo(() => RULES.map(({ rule }) => combine(rule, [g1, g2])), [g1, g2])
  const lambda = useMemo(() => mgdaDirection([g1, g2]).weights, [g1, g2])
  const cos = dot(g1, g2) / (Math.hypot(...g1) * Math.hypot(...g2))

  const buildGrads = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          vectorField(
            [
              { from: [0, 0], to: g1, magnitude: 1 },
              { from: [0, 0], to: g2, magnitude: 1 },
            ],
            { colour: t.tab0, head: 9, width: 2 },
          ),
          ...RULES.map(({ rule }, i) =>
            vectorField([{ from: [0, 0], to: [dirs[i]?.[0] ?? 0, dirs[i]?.[1] ?? 0], magnitude: 1 }], {
              colour: colour[rule],
              head: 9,
              width: 2,
            }),
          ),
          lines(
            RULES.map(({ rule, label }) => ({ name: label, x: [0, 0], y: [0, 0], colour: colour[rule], width: 2 })),
          ),
          points([
            {
              x: [g1[0], g2[0], ...dirs.map((d) => d[0] ?? 0)],
              y: [g1[1], g2[1], ...dirs.map((d) => d[1] ?? 0)],
              labels: ['$\\mathbf{g}_1$', '$\\mathbf{g}_2$', ...RULES.map((r) => r.label)],
              symbol: 'none',
              labelOffset: [6, -10],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\theta_1$ component', limits: [-G, G] },
          y: { label: '$\\theta_2$ component', limits: [-G, G] },
        },
      ),
    [g1, g2, dirs, t, colour],
  )

  const c1 = spots[0] ?? [0, 0]
  const c2 = spots[1] ?? [0, 0]
  const start = spots[2] ?? [0, 0]
  const tasks: TwoTasks = useMemo(() => ({ c1, c2, scale }), [c1, c2, scale])
  const rate = 0.9 / (scale + 1)
  const paths = useMemo(() => RULES.map(({ rule }) => descend(rule, tasks, start, rate, STEPS)), [tasks, start, rate])

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Pareto set', x: [c1[0], c2[0]], y: [c1[1], c2[1]], colour: t.muted, width: 4, opacity: 0.6 },
            ...RULES.map(({ rule, label }, i) => ({
              name: label,
              x: (paths[i] ?? []).map((p) => p[0]),
              y: (paths[i] ?? []).map((p) => p[1]),
              colour: colour[rule],
              width: 2,
            })),
          ]),
          points([
            { name: 'task optima', x: [c1[0], c2[0]], y: [c1[1], c2[1]], colour: t.tab0, size: 9 },
            {
              x: [c1[0], c2[0], start[0]],
              y: [c1[1], c2[1], start[1]],
              labels: [`task 1 ($\\times ${scale}$)`, 'task 2', 'start'],
              symbol: 'none',
              labelOffset: [8, -10],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\theta_1$', limits: [-B, B] },
          y: { label: '$\\theta_2$', limits: [-B, B] },
        },
      ),
    [paths, c1, c2, start, scale, t, colour],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Summing, projecting and min-norm combining of two task gradients"
      caption={`Left: drag the tips of the task gradients $\\mathbf{g}_1$ and $\\mathbf{g}_2$ (blue). The sum (amber) can point against one task when they conflict. PCGrad (green) projects each gradient off the other where their inner product is negative, so neither task's loss rises to first order. MGDA (ink, doubled so that equal weights give the sum) is the shortest vector in the segment between them; it has the same positive inner product with both. Right: ${STEPS} steps of gradient descent by each rule, in the same colours, on $L_1 = \\tfrac{1}{2} s \\lVert \\boldsymbol{\\theta} - \\mathbf{c}_1 \\rVert^2$ and $L_2 = \\tfrac{1}{2} \\lVert \\boldsymbol{\\theta} - \\mathbf{c}_2 \\rVert^2$, step size $0.9/(s + 1)$. Drag the two optima and the start. The grey segment is the Pareto set. Raise the scale $s$: the sum and PCGrad end near task 1, MGDA near task 2.`}
      controls={
        <NumberField
          label="scale $s$ of task 1"
          value={scale}
          onChange={(v) => set({ scale: v })}
          min={0.1}
          max={100}
          step={0.1}
          ladder={[1, 10, 100]}
        />
      }
      readouts={[
        { label: 'cos(g₁, g₂)', value: Number.isFinite(cos) ? formatNumber(cos) : 'undefined' },
        ...RULES.map(({ label }, i) => ({
          label: `g₁·d, g₂·d for ${label}`,
          value: `${formatNumber(dot(g1, dirs[i] ?? []))}, ${formatNumber(dot(g2, dirs[i] ?? []))}`,
        })),
        { label: 'MGDA weights', value: lambda.map((w) => formatNumber(w)).join(', ') },
        ...RULES.map(({ label }, i) => {
          const end = paths[i]?.[STEPS] ?? start
          const [l1, l2] = taskLosses(tasks, end)
          return { label: `final L₁, L₂ for ${label}`, value: `${formatNumber(l1)}, ${formatNumber(l2)}` }
        }),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildGrads}
          overlay={
            <DraggablePoints
              points={grads}
              onChange={(p) => setGrads(p.slice(0, 2) as Vec2[])}
              constrain={keepG}
              colour={t.tab0}
              labels={['tip of g₁', 'tip of g₂']}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPaths}
          overlay={
            <DraggablePoints
              points={spots}
              onChange={(p) => setSpots(p.slice(0, 3) as Vec2[])}
              constrain={keepB}
              colour={t.tab1}
              labels={['optimum of task 1', 'optimum of task 2', 'starting point']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
