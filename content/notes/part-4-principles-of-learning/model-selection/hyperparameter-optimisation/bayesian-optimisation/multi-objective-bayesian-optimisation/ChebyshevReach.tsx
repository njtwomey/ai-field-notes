import { useCallback } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { augmentedChebyshev, chebyshev, type VectorObjective } from 'omai-engine/optim'
import { asTensor, item, type TensorLike } from 'omai-engine/tensor'

/** The two outer points of the worked example's front: (validation error, latency in ms). */
const P1 = [0.1, 80] as const
const P3 = [0.25, 20] as const
const NAMES = ['p₁', 'p₂′', 'p₃']
const X_MAX = 0.35
const Y_MAX = 120
const MIDDLE = chain(onGrid(0.005, 1), inBox([0.11, 0.24], [21, 79]))
const AIM = chain(onGrid(0.005, 1), inBox([0.01, X_MAX], [1, Y_MAX]))

const argmin = (v: readonly number[]) => v.reduce((best, x, i) => (x < v[best] ? i : best), 0)

/** The outcome itself as the vector objective, so a scalarisation can be read at each outcome. */
const identity: VectorObjective = (y) => asTensor(y as TensorLike)
/** ParEGO's weight vectors for two objectives: (l, 10 − l)/10 for l = 0, …, 10. */
const LATTICE = Array.from({ length: 11 }, (_, l) => [l / 10, (10 - l) / 10])

/**
 * Three mutually non-dominated outcomes, the middle one movable. Weights λ ∝ (1/a₁, 1/a₂) aim along the ray from the
 * origin through a: the augmented Chebyshev scalarisation picks the point its L-shaped level set meets first, the
 * weighted sum the point its straight level set meets first. A middle point above the chord p₁p₃ is reachable only
 * by the first.
 */
export function ChebyshevReach() {
  const t = useTokens()
  const { values, set } = useParams({ m1: 0.2, m2: 55, a1: 0.24, a2: 66 })
  const { m1, m2, a1, a2 } = values
  const pts = [P1, [m1, m2] as const, P3]

  // Weights proportional to 1/a, normalised to sum to 1.
  const raw = [1 / a1, 1 / a2]
  const weights = raw.map((w) => w / (raw[0] + raw[1]))
  const cheb = pts.map((p) => item(augmentedChebyshev(identity, weights, 0, 0.05)([...p])))
  const maxTerm = pts.map((p) => item(chebyshev(identity, weights)([...p])))
  const sums = pts.map(([y1, y2]) => weights[0] * y1 + weights[1] * y2)
  const chebWinner = argmin(cheb)
  const sumWinner = argmin(sums)

  // ParEGO's 11 weight vectors on the objectives normalised by the ideal and nadir points of the three outcomes.
  const lattice = (() => {
    const ideal = [Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1]))]
    const nadir = [Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1]))]
    const range = [nadir[0] - ideal[0], nadir[1] - ideal[1]]
    const wins = { cheb: [0, 0, 0], sum: [0, 0, 0] }
    // Each objective rescaled to [0, 1] between the ideal and nadir points, as ParEGO does.
    const scaled = pts.map((p) => [(p[0] - ideal[0]) / range[0], (p[1] - ideal[1]) / range[1]])
    for (const w of LATTICE) {
      wins.cheb[argmin(scaled.map((p) => item(augmentedChebyshev(identity, w, 0, 0.05)(p))))]++
      wins.sum[argmin(pts.map((p) => w[0] * ((p[0] - ideal[0]) / range[0]) + w[1] * ((p[1] - ideal[1]) / range[1])))]++
    }
    return wins
  })()
  const tally = (counts: number[]) => counts.map((c, i) => `${NAMES[i]} ${c}`).join(', ')

  // Level sets through each winner: the corner of max(λ₁y₁, λ₂y₂) = s sits on the aim ray at (s/λ₁, s/λ₂).
  const s = maxTerm[chebWinner]
  const corner = [s / weights[0], s / weights[1]] as const
  const total = sums[sumWinner]
  const rayEnd: [number, number] = (X_MAX * a2) / a1 <= Y_MAX ? [X_MAX, (X_MAX * a2) / a1] : [(Y_MAX * a1) / a2, Y_MAX]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'chord p₁p₃',
              x: [P1[0], P3[0]],
              y: [P1[1], P3[1]],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'aim ray', x: [0, rayEnd[0]], y: [0, rayEnd[1]], colour: t.fg, width: 1, dash: 'dashed' },
            {
              name: 'Chebyshev level set',
              x: [corner[0], corner[0], X_MAX],
              y: [Y_MAX, corner[1], corner[1]],
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'weighted-sum level set',
              x: [total / weights[0], 0],
              y: [0, total / weights[1]],
              colour: t.tab1,
              width: 2,
            },
          ]),
          points([
            {
              name: 'outcomes',
              x: pts.map((p) => p[0]),
              y: pts.map((p) => p[1]),
              labels: NAMES,
              labelColour: t.fg,
              colour: t.tab2,
              size: 10,
            },
            { x: [a1], y: [a2], labels: ['a'], labelColour: t.fg, labelOffset: [8, -10], symbol: 'none' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'validation error f₁', limits: [0, X_MAX] },
          y: { label: 'latency f₂ (ms)', limits: [0, Y_MAX] },
        },
      ),
    [rayEnd, corner, total, weights, pts, a1, a2, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A Chebyshev scalarisation reaches a point no weighted sum can"
      caption="Three non-dominated outcomes (green), error against latency. Drag the aim point $a$ (amber square): the weights are $\lambda \propto (1/a_1, 1/a_2)$, so the aim sets a direction from the origin (ink dashed ray). The augmented Chebyshev scalarisation $\max(\lambda_1 y_1, \lambda_2 y_2) + 0.05(\lambda_1 y_1 + \lambda_2 y_2)$ has L-shaped level sets with their corner on the ray (blue), and it picks the first point the L meets. The weighted sum $\lambda_1 y_1 + \lambda_2 y_2$ has straight level sets (orange) and picks the first point a straight line meets. With $p_2' = (0.20, 55)$ above the chord from $p_1$ to $p_3$ (grey), aiming at $p_2'$ makes the Chebyshev function pick it, and no aim makes the weighted sum pick it. Drag $p_2'$ below the chord and the weighted sum can reach it too. The last two readouts run ParEGO's 11 evenly spaced weight vectors on the objectives rescaled to $[0, 1]$: with $p_2'$ at its starting place, the Chebyshev function picks it for 2 of them and the weighted sum for none."
      readouts={[
        { label: 'weights λ', value: `(${formatNumber(weights[0])}, ${formatNumber(weights[1])})` },
        { label: 'Chebyshev picks', value: NAMES[chebWinner] },
        { label: 'weighted sum picks', value: NAMES[sumWinner] },
        { label: 'Chebyshev scores of p₁, p₂′, p₃', value: cheb.map((v) => formatNumber(v)).join(', ') },
        { label: "ParEGO's 11 weights, Chebyshev picks", value: tally(lattice.cheb) },
        { label: "ParEGO's 11 weights, weighted sum picks", value: tally(lattice.sum) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 420}
        narrowAspect={1}
        build={build}
        overlay={
          <>
            <DraggablePoints
              points={[[m1, m2]]}
              constrain={MIDDLE}
              colour={t.tab2}
              labels={['p₂′']}
              onChange={(p) => p[0] && set({ m1: p[0][0], m2: p[0][1] })}
            />
            <DraggablePoints
              points={[[a1, a2]]}
              constrain={AIM}
              shape="square"
              colour={t.tab3}
              labels={['a']}
              onChange={(p) => p[0] && set({ a1: p[0][0], a2: p[0][1] })}
            />
          </>
        }
      />
    </FigureFrame>
  )
}
