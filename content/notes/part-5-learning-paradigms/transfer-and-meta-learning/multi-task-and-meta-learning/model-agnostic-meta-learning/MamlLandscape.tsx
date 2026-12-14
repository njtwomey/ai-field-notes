import { useCallback, useMemo, useState } from 'react'
import { cartesian, contours, lines, points, vectorField } from 'omai-render/charts'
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
import { adaptedLossAt, fixedPoint, metaGradients, type QuadTask, taskWeight } from '../_shared/quadratic-tasks'

type Vec2 = [number, number]

const R = 3
const N = 61
const CURVATURES = [1.6, 0.4, 0.9] as const
const GRID = Array.from({ length: N }, (_, i) => -R + (2 * R * i) / (N - 1))
const keep = chain(onGrid(0.05), inBox([-R, R], [-R, R]))
/** Arrows show the descent direction −g at this many units of length per unit of gradient. */
const ARROW = 0.35

/**
 * Three quadratic tasks with draggable optima and fixed curvatures, the loss after k inner steps as contours, and the
 * fixed points of pooled training, MAML, first-order MAML and Reptile. The meta-gradients at the dragged θ come from
 * nested engine `grad` (quadratic-tasks.ts).
 */
export function MamlLandscape() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 0.5, k: 1 })
  const { alpha, k } = values
  const [pts, setPts] = useState<Vec2[]>([
    [2, 1],
    [-2, 0.5],
    [0, -2],
    [0.5, 1.5],
  ])
  const tasks: QuadTask[] = useMemo(() => CURVATURES.map((a, i) => ({ c: pts[i] ?? [0, 0], a })), [pts])
  const theta = pts[3] ?? [0, 0]

  const field = useMemo(() => {
    const z = GRID.map((y) => GRID.map((x) => adaptedLossAt(tasks, [x, y], alpha, k)))
    const flat = z.flat().sort((a, b) => a - b)
    const levels = [0.02, 0.06, 0.12, 0.2, 0.3, 0.45, 0.65, 0.85].map(
      (q) => flat[Math.min(flat.length - 1, Math.floor(q * flat.length))] ?? 0,
    )
    return { z, levels }
  }, [tasks, alpha, k])

  const fixed = useMemo(
    () => ({
      pooled: fixedPoint('pooled', tasks, alpha, k),
      maml: fixedPoint('maml', tasks, alpha, k),
      fomaml: fixedPoint('fomaml', tasks, alpha, k),
      reptile: fixedPoint('reptile', tasks, alpha, k),
    }),
    [tasks, alpha, k],
  )
  const g = useMemo(() => metaGradients(tasks, theta, alpha, k), [tasks, theta, alpha, k])

  const build = useCallback(
    (fig: Figure) => {
      const arrow = (v: Vec2) => ({
        from: theta,
        to: [theta[0] - ARROW * v[0], theta[1] - ARROW * v[1]] as Vec2,
        magnitude: 1,
      })
      return cartesian(
        [
          contours(field.z, { x: GRID, y: GRID, levels: field.levels, colour: t.muted, labels: false }),
          lines(
            tasks.map((task, i) => ({
              ...(i === 0 ? { name: 'inner steps from $\\boldsymbol{\\theta}$' } : {}),
              x: pathOf(task, theta, alpha, k).map((p) => p[0]),
              y: pathOf(task, theta, alpha, k).map((p) => p[1]),
              colour: t.tab0,
              width: 1,
              dash: 'dashed' as const,
            })),
          ),
          vectorField([arrow(g.pooled)], { colour: t.tab1, head: 9, width: 2 }),
          vectorField([arrow(g.fomaml)], { colour: t.tab2, head: 9, width: 2 }),
          vectorField([arrow(g.maml)], { colour: t.fg, head: 9, width: 2 }),
          points([
            {
              name: 'task optima',
              x: tasks.map((s) => s.c[0]),
              y: tasks.map((s) => s.c[1]),
              colour: t.tab0,
              size: 9,
            },
            { name: 'pooled fixed point', x: [fixed.pooled[0]], y: [fixed.pooled[1]], colour: t.tab1, symbol: 'rect' },
            {
              name: 'first-order MAML fixed point',
              x: [fixed.fomaml[0]],
              y: [fixed.fomaml[1]],
              colour: t.tab2,
              symbol: 'triangle',
            },
            {
              name: `Reptile fixed point (${k} step${k === 1 ? '' : 's'})`,
              x: [fixed.reptile[0]],
              y: [fixed.reptile[1]],
              colour: t.tab3,
              symbol: 'cross',
            },
            {
              name: 'MAML fixed point',
              x: [fixed.maml[0]],
              y: [fixed.maml[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
            {
              x: [...tasks.map((s) => s.c[0]), theta[0]],
              y: [...tasks.map((s) => s.c[1]), theta[1]],
              labels: [...tasks.map((s) => `$a = ${s.a}$`), '$\\boldsymbol{\\theta}$'],
              symbol: 'none',
              labelOffset: [8, -10],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\theta_1$', limits: [-R, R] },
          y: { label: '$\\theta_2$', limits: [-R, R] },
        },
      )
    },
    [field, tasks, theta, alpha, k, g, fixed, t],
  )

  const weights = tasks.map((s) => taskWeight('maml', s, alpha, k))
  const totalW = weights.reduce((a, b) => a + b, 0)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where MAML puts the initialisation"
      caption="Three tasks with loss $\tfrac{1}{2} a \lVert \boldsymbol{\theta} - \mathbf{c} \rVert^2$ and curvatures $a = 1.6$, 0.4 and 0.9. The grey contours show the summed loss after $k$ gradient steps of size $\alpha$ from $\boldsymbol{\theta}$, the quantity MAML minimises. Drag the task optima and the initialisation $\boldsymbol{\theta}$ (pink handles). Arrows from $\boldsymbol{\theta}$ point downhill along the pooled gradient (orange), the first-order MAML direction (green) and the exact MAML meta-gradient (ink); dashed blue lines are the $k$ inner steps on each task. Each method's fixed point is a weighted mean of the task optima: pooled (orange square), first-order MAML (green triangle), Reptile (amber cross) and MAML (ink diamond). MAML gives little weight to a task that the inner steps already solve ($\alpha a$ near 1), so it sits near the flat task, where adaptation is slow."
      controls={
        <>
          <NumberField
            label="inner step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.05}
            max={1.2}
            step={0.05}
          />
          <NumberField
            label="inner steps $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'loss at θ before adapting', value: formatNumber(adaptedLossAt(tasks, theta, alpha, 0)) },
        {
          label: `loss at θ after ${k} step${k === 1 ? '' : 's'}`,
          value: formatNumber(adaptedLossAt(tasks, theta, alpha, k)),
        },
        {
          label: 'after adapting, from pooled / MAML point',
          value: `${formatNumber(adaptedLossAt(tasks, fixed.pooled, alpha, k))} / ${formatNumber(adaptedLossAt(tasks, fixed.maml, alpha, k))}`,
        },
        {
          label: 'MAML task weights',
          value: weights.map((w) => formatNumber(totalW > 0 ? w / totalW : NaN)).join(', '),
        },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={pts}
              onChange={(p) => setPts(p.slice(0, 4) as Vec2[])}
              constrain={keep}
              colour={t.tab4}
              labels={['optimum of task 1', 'optimum of task 2', 'optimum of task 3', 'initialisation θ']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

/** The k inner steps from θ on one task, θ, φ⁽¹⁾, …, φ⁽ᵏ⁾ (closed form: the error shrinks by 1 − αa per step). */
function pathOf(task: QuadTask, theta: Vec2, alpha: number, k: number): Vec2[] {
  const out: Vec2[] = [theta]
  const b = 1 - alpha * task.a
  for (let s = 1; s <= k; s++) {
    const f = b ** s
    out.push([task.c[0] + f * (theta[0] - task.c[0]), task.c[1] + f * (theta[1] - task.c[1])])
  }
  return out
}
