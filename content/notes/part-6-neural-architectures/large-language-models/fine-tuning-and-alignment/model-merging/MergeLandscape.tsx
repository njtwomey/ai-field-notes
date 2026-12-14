import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points, vectorField, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import {
  barrier,
  curvatureAlong,
  curvatureWeighted,
  lossAlong,
  lossGrids,
  swap,
  taskLoss,
  type Curvature,
  type Point,
  type Task,
} from '../_shared/merge-landscape'

/** The plotted square, θ₁ and θ₂ from −BOX to BOX. */
const BOX = 4
const AXIS = Array.from({ length: 81 }, (_, i) => -BOX + (2 * BOX * i) / 80)
/** Curvature across and along each bowl's flat direction. */
const STIFF = 3
const FLAT = 0.1
const ROUND: Curvature = [
  [1, 0],
  [0, 1],
]
/** The total loss at which the heatmap saturates. */
const CEILING = 6
const STEP = 0.1
const snap = (v: number) => Number((Math.round(Math.max(-BOX, Math.min(BOX, v)) / STEP) * STEP).toFixed(1))
const keepIn = inBox([-BOX, BOX], [-BOX, BOX])

type Path = 'interpolate' | 'arithmetic'
const PATHS: { value: Path; label: string }[] = [
  { value: 'interpolate', label: 'interpolate $\\theta_A$ to $\\theta_B$' },
  { value: 'arithmetic', label: 'task arithmetic $\\theta_0 + \\lambda(\\tau_A + \\tau_B)$' },
]
/** The coefficient's range on each path: s in [0, 1]; λ in [0, 1.5]. */
const SPAN: Record<Path, readonly [number, number]> = { interpolate: [0, 1], arithmetic: [0, 1.5] }
const COEFFICIENTS: Record<Path, number[]> = {
  interpolate: Array.from({ length: 101 }, (_, k) => k / 100),
  arithmetic: Array.from({ length: 151 }, (_, k) => k / 100),
}

/** The mirror image of a curvature under the swap of θ₁ and θ₂. */
const swapCurvature = (h: Curvature): Curvature => [
  [h[1][1], h[1][0]],
  [h[0][1], h[0][0]],
]

/**
 * Two fine-tuned solutions on a two-parameter loss landscape, and what merging them by weight arithmetic gives on
 * each task.
 */
export function MergeLandscape() {
  const t = useTokens()
  const { values, set } = useParams({
    base: [1, -3] as Point,
    tunedA: [2.8, -2.5] as Point,
    tunedB: [1.3, -1.4] as Point,
    path: 'arithmetic' as Path,
    s: 0.5,
    lambda: 1,
    swapped: false as boolean,
    round: false as boolean,
  })
  const { base, tunedA, path, swapped, round } = values
  // B's run as stored: in the mirror basin when its two hidden units come out in swapped order.
  const tunedB = useMemo(() => (swapped ? swap(values.tunedB) : values.tunedB), [swapped, values.tunedB])
  const coefficient = path === 'interpolate' ? values.s : values.lambda

  // Each task is stiff across the other's task vector and flat along it (or round), set by the unswapped runs.
  const unswappedB = values.tunedB
  const tasks = useMemo((): Task[] => {
    const tauA: Point = [tunedA[0] - base[0], tunedA[1] - base[1]]
    const tauB: Point = [unswappedB[0] - base[0], unswappedB[1] - base[1]]
    return [
      { centre: tunedA, curvature: round ? ROUND : curvatureAlong(tauB, STIFF, FLAT) },
      { centre: unswappedB, curvature: round ? ROUND : curvatureAlong(tauA, STIFF, FLAT) },
    ]
  }, [round, tunedA, unswappedB, base])

  const grids = useMemo(() => lossGrids(tasks, AXIS), [tasks])

  // The path through weight space and each task's loss along it.
  const along = useMemo(() => {
    const from: Point = path === 'interpolate' ? tunedA : base
    const direction: Point =
      path === 'interpolate'
        ? [tunedB[0] - tunedA[0], tunedB[1] - tunedA[1]]
        : [tunedA[0] + tunedB[0] - 2 * base[0], tunedA[1] + tunedB[1] - 2 * base[1]]
    return lossAlong(from, direction, COEFFICIENTS[path], tasks)
  }, [path, tunedA, tunedB, base, tasks])
  const total = along.perTask[0]?.map((v, k) => v + (along.perTask[1]?.[k] ?? 0)) ?? []
  const interpolation = useMemo(() => {
    const run = lossAlong(tunedA, [tunedB[0] - tunedA[0], tunedB[1] - tunedA[1]], COEFFICIENTS.interpolate, tasks)
    return run.perTask[0]?.map((v, k) => v + (run.perTask[1]?.[k] ?? 0)) ?? []
  }, [tunedA, tunedB, tasks])

  const merged: Point =
    path === 'interpolate'
      ? [tunedA[0] + coefficient * (tunedB[0] - tunedA[0]), tunedA[1] + coefficient * (tunedB[1] - tunedA[1])]
      : [
          base[0] + coefficient * (tunedA[0] + tunedB[0] - 2 * base[0]),
          base[1] + coefficient * (tunedA[1] + tunedB[1] - 2 * base[1]),
        ]
  const fisher = curvatureWeighted([
    tasks[0] as Task,
    swapped ? { centre: tunedB, curvature: swapCurvature((tasks[1] as Task).curvature) } : (tasks[1] as Task),
  ])
  const lossesAt = (p: Point) => tasks.map((task) => taskLoss(p, task))
  const [mergedA = 0, mergedB = 0] = lossesAt(merged)
  const [fisherA = 0, fisherB = 0] = lossesAt(fisher)
  const [endA = 0] = lossesAt(tunedB)
  const [, endB = 0] = lossesAt(tunedA)

  const buildPlane = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        heatmap(
          grids.total.map((row) => row.map((v) => Math.min(v, CEILING))),
          { x: AXIS, y: AXIS, ramp: palette.sequential, range: [0, CEILING], label: '$L_A + L_B$', opacity: 0.55 },
        ),
        contours(grids.perTask[0] ?? [], { x: AXIS, y: AXIS, levels: [0.25, 1], colour: t.tab0, labels: false }),
        contours(grids.perTask[1] ?? [], { x: AXIS, y: AXIS, levels: [0.25, 1], colour: t.tab1, labels: false }),
        lines([
          {
            name: '$\\theta_1 = \\theta_2$ (swap symmetry)',
            x: [-BOX, BOX],
            y: [-BOX, BOX],
            colour: t.muted,
            dash: 'dashed',
            width: 1,
          },
          {
            name:
              path === 'interpolate'
                ? 'path $\\theta_A$ to $\\theta_B$'
                : 'path $\\theta_0 + \\lambda(\\tau_A + \\tau_B)$',
            x: along.points.map((p) => p[0]),
            y: along.points.map((p) => p[1]),
            colour: t.fg,
            width: 1.5,
            dash: 'dotted',
          },
        ]),
        vectorField([{ from: base, to: tunedA, magnitude: 1 }], { colour: t.tab0, head: 9, width: 2 }),
        vectorField([{ from: base, to: tunedB, magnitude: 1 }], { colour: t.tab1, head: 9, width: 2 }),
        points([
          { name: 'curvature-weighted merge', x: [fisher[0]], y: [fisher[1]], colour: t.tab2, size: 9 },
          {
            name:
              path === 'interpolate'
                ? `merge at $s$ = ${formatNumber(coefficient)}`
                : `merge at $\\lambda$ = ${formatNumber(coefficient)}`,
            x: [merged[0]],
            y: [merged[1]],
            colour: t.fg,
            symbol: 'diamond',
            size: 11,
          },
          {
            x: [base[0], tunedA[0], tunedB[0]],
            y: [base[1], tunedA[1], tunedB[1]],
            labels: ['$\\theta_0$', '$\\theta_A$', swapped ? '$\\theta_B$ (swapped)' : '$\\theta_B$'],
            labelOffset: [10, -12],
            symbol: 'none',
          },
        ]),
      ]
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: '$\\theta_1$', limits: [-BOX, BOX] },
        y: { label: '$\\theta_2$', limits: [-BOX, BOX] },
      })
    },
    [grids, along, base, tunedA, tunedB, swapped, fisher, merged, path, coefficient, t],
  )

  const top = fitRange([0, ...total])[1]
  const buildPath = useCallback(
    (fig: Figure) => {
      const xs = COEFFICIENTS[path]
      const at = Math.round(coefficient * 100)
      return cartesian(
        [
          lines([
            { name: 'task A loss $L_A$', x: xs, y: along.perTask[0] ?? [], colour: t.tab0, width: 2 },
            { name: 'task B loss $L_B$', x: xs, y: along.perTask[1] ?? [], colour: t.tab1, width: 2 },
            { name: 'sum $L_A + L_B$', x: xs, y: total, colour: t.fg, width: 1.5, dash: 'dashed' },
          ]),
          points([
            {
              x: [xs[at] ?? coefficient, xs[at] ?? coefficient],
              y: [along.perTask[0]?.[at] ?? Number.NaN, along.perTask[1]?.[at] ?? Number.NaN],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: path === 'interpolate' ? 'interpolation weight $s$' : 'scale $\\lambda$', limits: SPAN[path] },
          y: { label: 'loss', limits: [0, top] },
        },
      )
    },
    [path, coefficient, along, total, top, t],
  )

  const setCoefficient = (v: number) => {
    const [lo, hi] = SPAN[path]
    const c = Number(Math.max(lo, Math.min(hi, Math.round(v * 100) / 100)).toFixed(2))
    set(path === 'interpolate' ? { s: c } : { lambda: c })
  }
  const moveB = (p: Point) => set({ tunedB: swapped ? swap(p) : p })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Merging two fine-tuned models on a two-parameter landscape"
      caption={`Left: two tasks' losses over a model with two weights, $\\theta_1$ and $\\theta_2$, after fine-tuning from the pretrained point $\\theta_0$. Each task's loss is a bowl around its fine-tuned solution (contours at 0.25 and 1: task A blue, task B orange), and the shading is their sum, saturating at ${CEILING}. The model gives the same function when its two hidden units are swapped, so every bowl has a mirror image across the dashed line $\\theta_1 = \\theta_2$. The arrows are the task vectors $\\tau_A$ and $\\tau_B$; the ink diamond is the merged model on the chosen path, and the green dot minimises the sum of the two bowls (the curvature-weighted merge). Drag $\\theta_0$, $\\theta_A$ and $\\theta_B$. Right: each task's loss along the path; drag the vertical line to move the merge. With the default bowls each task is flat along the other's task vector, so the sum ($\\lambda = 1$) keeps both losses below 0.2, while the average ($\\lambda = \\tfrac{1}{2}$) costs task A 1.06 and task B 0.82. With round bowls the average is best, at 0.43 on each task, and the sum overshoots, to 1.3 and 1.7. Swapping B's hidden units moves its solution to the mirror basin without changing its loss on either task. Every merge then lands on high ground: from $\\theta_A$ to $\\theta_B$ the summed loss rises about 16 above the straight line between its end values.`}
      controls={
        <div className="flex w-full flex-wrap gap-3">
          <Choice label="path" value={path} options={PATHS} onChange={(v) => set({ path: v })} />
          <NumberField
            label={path === 'interpolate' ? 'weight $s$' : 'scale $\\lambda$'}
            value={coefficient}
            onChange={setCoefficient}
            min={SPAN[path][0]}
            max={SPAN[path][1]}
            step={0.01}
            ladder={path === 'interpolate' ? [0, 0.5, 1] : [0.5, 1]}
          />
          <Toggle label="B's hidden units swapped" value={swapped} onChange={(v) => set({ swapped: v })} />
          <Toggle label="round bowls (equal curvature)" value={round} onChange={(v) => set({ round: v })} />
        </div>
      }
      readouts={[
        { label: 'merged model: $L_A, L_B$', value: `${formatNumber(mergedA)}, ${formatNumber(mergedB)}` },
        { label: 'curvature-weighted: $L_A, L_B$', value: `${formatNumber(fisherA)}, ${formatNumber(fisherB)}` },
        {
          label: '$\\theta_A$ on task B; $\\theta_B$ on task A',
          value: `${formatNumber(endB)}; ${formatNumber(endA)}`,
        },
        {
          label: 'barrier of $L_A + L_B$ from $\\theta_A$ to $\\theta_B$',
          value: formatNumber(barrier(interpolation)),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPlane}
          overlay={
            <>
              <DraggablePoints
                points={[base]}
                constrain={keepIn}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ base: [snap(p[0]), snap(p[1])] })
                }}
                colour={t.tab3}
                labels={['pretrained θ₀']}
              />
              <DraggablePoints
                points={[tunedA]}
                constrain={keepIn}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ tunedA: [snap(p[0]), snap(p[1])] })
                }}
                colour={t.tab0}
                labels={['fine-tuned θ_A']}
              />
              <DraggablePoints
                points={[tunedB]}
                constrain={keepIn}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) moveB([snap(p[0]), snap(p[1])])
                }}
                colour={t.tab1}
                labels={['fine-tuned θ_B']}
              />
            </>
          }
        />
        <ResponsiveChart
          square
          build={buildPath}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={coefficient}
              onChange={setCoefficient}
              min={SPAN[path][0]}
              max={SPAN[path][1]}
              step={0.01}
              label={
                path === 'interpolate'
                  ? `weight $s$ = ${formatNumber(coefficient)}`
                  : `scale $\\lambda$ = ${formatNumber(coefficient)}`
              }
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
