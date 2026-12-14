import { useCallback, useMemo, useState } from 'react'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const GRID = toFlat(linspace(0, 1, 201))
const START: [number, number][] = [
  [0.7, 0.2],
  [0.35, 0.65],
  [0.15, 0.55],
]
type Contexts = 'uniform' | 'low' | 'high'
const CONTEXTS: { value: Contexts; label: string }[] = [
  { value: 'uniform', label: 'uniform' },
  { value: 'low', label: 'mostly low $x$' },
  { value: 'high', label: 'mostly high $x$' },
]
/** Context densities on [0, 1]: uniform, Beta(1, 3) and Beta(3, 1). */
const DENSITY: Record<Contexts, (x: number) => number> = {
  uniform: () => 1,
  low: (x) => 3 * (1 - x) ** 2,
  high: (x) => 3 * x * x,
}

/**
 * Three arms whose mean reward is linear in a scalar context x; their ends are draggable. The upper envelope is the
 * best policy; the value lost by any single arm is what a context-free bandit gives up.
 */
export function ContextValue() {
  const [ends, setEnds] = useState(START)
  const tk = useTokens()
  const { values: state, set } = useParams({ contexts: 'uniform' as Contexts })

  const mu = (a: number, x: number) => ends[a][0] + (ends[a][1] - ends[a][0]) * x
  const weights = useMemo(() => GRID.map(DENSITY[state.contexts]), [state.contexts])
  const total = weights.reduce((acc, w) => acc + w, 0)
  const expect = (f: (x: number) => number) => GRID.reduce((acc, x, i) => acc + weights[i] * f(x), 0) / total
  const armValues = ends.map((_, a) => expect((x) => mu(a, x)))
  const bestArm = armValues.indexOf(Math.max(...armValues))
  const envelope = (x: number) => Math.max(...ends.map((_, a) => mu(a, x)))
  const policyValue = expect(envelope)

  const build = useCallback(
    (fig: Figure) => {
      const slots = [tk.tab0, tk.tab1, tk.tab2]
      const peak = Math.max(...weights)
      return cartesian(
        [
          lines([
            {
              name: 'context density (scaled)',
              x: GRID,
              y: weights.map((w) => (0.15 * w) / peak),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              area: true,
            },
            ...ends.map((e, a) => ({
              name: `arm ${a + 1}${a === bestArm ? ' (best single arm)' : ''}`,
              x: [0, 1],
              y: [e[0], e[1]],
              colour: slots[a],
              width: 2,
            })),
            {
              name: 'best policy $\\pi^*(x)$',
              x: GRID,
              y: GRID.map((x) => Math.max(...ends.map((e) => e[0] + (e[1] - e[0]) * x))),
              colour: tk.fg,
              width: 2,
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'context $x$', limits: [-0.05, 1.05] },
          y: { label: 'expected reward $\\mu(x, a)$', limits: [0, 1] },
        },
      )
    },
    [ends, weights, bestArm, tk],
  )
  // The six end points, arm a's at indices 2a (x = 0) and 2a + 1 (x = 1); each moves only vertically.
  const handlePoints: Point2[] = ends.flatMap((e): Point2[] => [
    [0, e[0]],
    [1, e[1]],
  ])
  const snap = (y: number) => Math.min(1, Math.max(0, Math.round(y * 100) / 100))
  const onDrag = (pts: Point2[]) => {
    const i = pts.findIndex((p, j) => p !== handlePoints[j])
    const p = pts[i]
    if (i < 0 || !p) return
    const a = Math.floor(i / 2)
    const side = i % 2
    setEnds((prev) =>
      prev.map((q, b): [number, number] => (b === a ? (side === 0 ? [snap(p[1]), q[1]] : [q[0], snap(p[1])]) : q)),
    )
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What the context is worth"
      caption="Three arms whose expected reward depends on a context $x$ in $[0, 1]$, for example a user's position on some scale. Drag the end points of each line. The dashed upper envelope is the best policy $\pi^*(x)$, which picks the best arm for each context. A bandit that ignores $x$ can at best learn the single arm with the highest average, and loses the difference between the policy's value and that arm's average in every round, however long it runs. When one arm is best for every $x$, the context is worthless."
      controls={
        <Choice
          label="context distribution"
          value={state.contexts}
          options={CONTEXTS}
          onChange={(v) => set({ contexts: v })}
        />
      }
      readouts={[
        ...armValues.map((v, a) => ({ label: `E[μ(x, ${a + 1})]`, value: formatNumber(v) })),
        { label: 'best single arm, max E[μ]', value: formatNumber(armValues[bestArm]) },
        { label: 'best policy, E[max μ]', value: formatNumber(policyValue) },
        { label: 'lost per round without context', value: formatNumber(policyValue - armValues[bestArm]) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggablePoints
            points={handlePoints}
            onChange={onDrag}
            constrainEach={(i) => chain(alongAxis('y', i % 2), inBox([0, 1], [0, 1]))}
            colour={(i) => [tk.tab0, tk.tab1, tk.tab2][Math.floor(i / 2)] ?? tk.fg}
            labels={handlePoints.map((_, i) => `arm ${Math.floor(i / 2) + 1}`)}
          />
        }
      />
    </FigureFrame>
  )
}
