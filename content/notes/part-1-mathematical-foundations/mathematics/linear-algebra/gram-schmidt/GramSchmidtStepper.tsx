import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const R = 4
const STEPS = 3
const keep = chain(onGrid(0.1), inBox([-R, R], [-R, R]))
const fmt = (v: Vec) => `(${formatNumber(v[0])}, ${formatNumber(v[1])})`

const STAGES = [
  'Start: two independent vectors $v_1$ and $v_2$.',
  'Step 1: $q_1 = v_1 / \\|v_1\\|$.',
  'Step 2: subtract the projection $(q_1^\\top v_2)\\, q_1$ from $v_2$, leaving $w_2$.',
  'Step 3: $q_2 = w_2 / \\|w_2\\|$.',
]

/** Gram–Schmidt on two vectors in the plane, one step at a time. */
export function GramSchmidtStepper() {
  const { values: state, set } = useParams({ v1x: 3, v1y: 1, v2x: 1.5, v2y: 2.5 })
  const tk = useTokens()
  const v1: Vec = useMemo(() => [state.v1x, state.v1y], [state.v1x, state.v1y])
  const v2: Vec = useMemo(() => [state.v2x, state.v2y], [state.v2x, state.v2y])
  const playback = usePlayback(STEPS + 1, { fps: 1 })
  const step = playback.frame

  const r = useMemo(() => {
    const n1 = Math.hypot(...v1)
    const q1: Vec = n1 > 0 ? [v1[0] / n1, v1[1] / n1] : [1, 0]
    const r12 = q1[0] * v2[0] + q1[1] * v2[1]
    const proj: Vec = [r12 * q1[0], r12 * q1[1]]
    const w2: Vec = [v2[0] - proj[0], v2[1] - proj[1]]
    const r22 = Math.hypot(...w2)
    const q2: Vec = r22 > 1e-9 ? [w2[0] / r22, w2[1] / r22] : [0, 0]
    return { n1, q1, r12, proj, w2, r22, q2 }
  }, [v1, v2])

  const build = useCallback(
    (fig: Figure) => {
      // The inputs are thin muted segments from the origin; the arrows are the orthonormal outputs.
      const curves: Curve[] = [
        { name: 'input v₁', x: [0, v1[0]], y: [0, v1[1]], colour: tk.muted },
        { name: 'input v₂', x: [0, v2[0]], y: [0, v2[1]], colour: tk.muted },
      ]
      const tips: Vec[] = []
      if (step >= 1) tips.push(r.q1)
      if (step >= 2) {
        curves.push(
          { name: 'projection (q₁ᵀv₂) q₁', x: [0, r.proj[0]], y: [0, r.proj[1]], colour: tk.tab1 },
          {
            name: 'w₂ = v₂ − projection',
            x: [r.proj[0], v2[0]],
            y: [r.proj[1], v2[1]],
            colour: tk.tab2,
            dash: 'dashed',
          },
        )
      }
      if (step >= 3) tips.push(r.q2)
      return cartesian(
        [
          lines(curves),
          vectorField(
            tips.map((to) => ({ from: [0, 0] as Vec, to, magnitude: 1 })),
            { colour: tk.fg, head: 10, width: 2 },
          ),
          points([
            { x: [v1[0], v2[0]], y: [v1[1], v2[1]], labels: ['v₁', 'v₂'], symbol: 'none', labelOffset: [6, -10] },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      )
    },
    [r, step, v1, v2, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gram–Schmidt, one step at a time"
      playback={playback}
      caption={`${STAGES[step]} Drag the ends of $v_1$ and $v_2$ to change the inputs at any step. The arrows are the orthonormal basis $q_1, q_2$. Make $v_2$ nearly parallel to $v_1$ and $w_2$ becomes tiny: dividing by its length is where rounding errors grow.`}
      controls={<Player controller={playback} stamp={(f) => `step ${f}`} />}
      readouts={[
        { label: 'r₁₁ = ‖v₁‖', value: formatNumber(r.n1) },
        { label: 'r₁₂ = q₁ᵀv₂', value: step >= 2 ? formatNumber(r.r12) : '·' },
        { label: 'r₂₂ = ‖w₂‖', value: step >= 3 ? formatNumber(r.r22) : '·' },
        { label: 'q₁', value: step >= 1 ? fmt(r.q1) : '·' },
        { label: 'q₂', value: step >= 3 ? fmt(r.q2) : '·' },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[v1, v2]}
              onChange={([a, b]) => set({ v1x: a[0], v1y: a[1], v2x: b[0], v2y: b[1] })}
              constrain={keep}
              colour={tk.tab0}
              labels={['v₁', 'v₂']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
