import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath, normal } from 'omai-engine/random'
import { add, toArray } from 'omai-engine/tensor'
import { exactPaths, MIXTURE_2D } from '../_shared/exact-flows'

const BOX = 3.5
const keep = inBox([-BOX, BOX], [-BOX, BOX])
const DATA = toArray(MIXTURE_2D.sample(keyFromPath(0, 102), 400).x) as number[][]
const NOISE = toArray(normal(keyFromPath(0, 101), [300, 2])) as number[][]
const xs = (pts: number[][]) => pts.map((p) => p[0] ?? 0)
const ys = (pts: number[][]) => pts.map((p) => p[1] ?? 0)

/** The instantaneous and the average velocity of the exact straight-path flow to a three-mode mixture. */
export function AverageVelocity() {
  const t = useTokens()
  const { values, set } = useParams({ r: 0, t: 1 })
  const [start, setStart] = useState<[number, number]>([-1.5, 1.5])
  const r = Math.min(Math.max(values.r, 0), 0.95)
  const end = Math.min(Math.max(values.t, r + 0.05), 1)

  // The trajectory, the Euler step, the average-velocity step and the two half steps from the dragged point.
  const geometry = useMemo(() => {
    const x = [start]
    const path = exactPaths(MIXTURE_2D, x, r, end, 48).map((row) => row[0] ?? [0, 0])
    const v = (toArray(MIXTURE_2D.velocity(x, r)) as number[][])[0] ?? [0, 0]
    const u = (toArray(MIXTURE_2D.averageVelocity(x, r, end, { steps: 48 })) as number[][])[0] ?? [0, 0]
    const h = end - r
    const euler = [start[0] + h * (v[0] ?? 0), start[1] + h * (v[1] ?? 0)]
    const jump = [start[0] + h * (u[0] ?? 0), start[1] + h * (u[1] ?? 0)]
    const mid = path[24] ?? jump
    return {
      path,
      v,
      u,
      euler,
      jump,
      mid,
      miss: Math.hypot((euler[0] ?? 0) - (jump[0] ?? 0), (euler[1] ?? 0) - (jump[1] ?? 0)),
    }
  }, [start, r, end])

  // Noise moved to time r by the exact flow (the marginal at r), then carried to t by one step of each kind.
  const clouds = useMemo(() => {
    const from = r === 0 ? NOISE : (toArray(add(NOISE, MIXTURE_2D.flowMap(NOISE, 0, r, { steps: 24 }))) as number[][])
    const h = end - r
    const v = toArray(MIXTURE_2D.velocity(from, r)) as number[][]
    const u = toArray(MIXTURE_2D.averageVelocity(from, r, end, { steps: 24 })) as number[][]
    return {
      euler: from.map((p, i) => [(p[0] ?? 0) + h * (v[i]?.[0] ?? 0), (p[1] ?? 0) + h * (v[i]?.[1] ?? 0)]),
      jump: from.map((p, i) => [(p[0] ?? 0) + h * (u[i]?.[0] ?? 0), (p[1] ?? 0) + h * (u[i]?.[1] ?? 0)]),
    }
  }, [r, end])

  const buildPoint = useCallback(
    (fig: Figure) => {
      const { path, euler, jump, mid } = geometry
      const arrows: Curve[] = [
        { name: 'trajectory', x: xs(path), y: ys(path), colour: t.tab0, width: 2.5 },
        {
          name: 'Euler step with $v$',
          x: [start[0], euler[0] ?? 0],
          y: [start[1], euler[1] ?? 0],
          colour: t.tab1,
          width: 2,
          dash: 'dashed',
        },
        {
          name: 'one step with $u$',
          x: [start[0], jump[0] ?? 0],
          y: [start[1], jump[1] ?? 0],
          colour: t.tab2,
          width: 2,
        },
        {
          name: 'two half steps',
          x: [start[0], mid[0] ?? 0, jump[0] ?? 0],
          y: [start[1], mid[1] ?? 0, jump[1] ?? 0],
          colour: t.tab2,
          width: 1,
          dash: 'dotted',
        },
      ]
      return cartesian(
        [
          points([{ name: 'data', x: xs(DATA), y: ys(DATA), colour: t.muted, size: 3 }]),
          lines(arrows),
          points([
            {
              name: 'ends',
              x: [euler[0] ?? 0, jump[0] ?? 0],
              y: [euler[1] ?? 0, jump[1] ?? 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'One step from the amber point',
          aspect: 'equal',
          legend: false,
          x: { label: 'coordinate 1', limits: [-BOX, BOX] },
          y: { label: 'coordinate 2', limits: [-BOX, BOX] },
        },
      )
    },
    [geometry, start, t],
  )

  const buildClouds = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: xs(DATA), y: ys(DATA), colour: t.muted, size: 3 }]),
          points([
            { name: 'one Euler step with $v$', x: xs(clouds.euler), y: ys(clouds.euler), colour: t.tab1, size: 4 },
          ]),
          points([{ name: 'one step with $u$', x: xs(clouds.jump), y: ys(clouds.jump), colour: t.tab2, size: 4 }]),
        ],
        {
          figure: fig,
          title: 'One step for 300 noise points',
          aspect: 'equal',
          x: { label: 'coordinate 1', limits: [-BOX, BOX] },
          y: { label: 'coordinate 2', limits: [-BOX, BOX] },
        },
      ),
    [clouds, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Instantaneous and average velocity"
      controls={
        <>
          <NumberField
            label="Start time $r$"
            value={values.r}
            onChange={(v) => set({ r: v })}
            min={0}
            max={0.95}
            step={0.05}
            ladder={[0, 0.25, 0.5, 0.75]}
          />
          <NumberField
            label="End time $t$"
            value={values.t}
            onChange={(v) => set({ t: v })}
            min={0.05}
            max={1}
            step={0.05}
            ladder={[0.25, 0.5, 0.75, 1]}
          />
        </>
      }
      readouts={[
        { label: '$|v(x, r)|$', value: formatNumber(Math.hypot(geometry.v[0] ?? 0, geometry.v[1] ?? 0)) },
        { label: '$|u(x, r, t)|$', value: formatNumber(Math.hypot(geometry.u[0] ?? 0, geometry.u[1] ?? 0)) },
        { label: 'gap between the two endpoints', value: formatNumber(geometry.miss) },
      ]}
      caption="The exact straight-path flow from Gaussian noise ($t = 0$) to a three-mode mixture ($t = 1$, grey). Left: the trajectory (blue) from the amber point at time $r$ to time $t$. A step of length $t - r$ with the instantaneous velocity $v$ (orange, dashed) follows the tangent and misses the trajectory's end. A step with the average velocity $u = (x_t - x_r)/(t - r)$ (green) lands on it by definition, and so do two half steps with the average velocities of the two halves (dotted), the self-consistency a shortcut model is trained on. Drag the amber point; set $r$ and $t$ in the fields. Right: one step of each kind for 300 noise points. With $v$ every point moves towards the data mean; with $u$ the points land on the data. A mean-flow or shortcut network learns $u$, so its one-step samples look like the green cloud."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPoint}
          overlay={
            <DraggablePoints
              points={[start]}
              onChange={([p]) => p && setStart([p[0], p[1]])}
              constrain={keep}
              colour={t.tab3}
              labels={['start of the step at time r']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildClouds} />
      </div>
    </FigureFrame>
  )
}
