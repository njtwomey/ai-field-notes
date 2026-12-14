import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { cholesky } from 'omai-engine/numerics/linalg'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'

type Vec2 = [number, number]

const RANGE: [number, number] = [-3, 3]
const ANGLES = toFlat(linspace(0, 2 * Math.PI, 97))

/** The set {z : (z − c)ᵀ Σ⁻¹ (z − c) = k²} for Σ = [[a, b], [b, d]], via its Cholesky factor. */
function ellipse(c: readonly [number, number], a: number, b: number, d: number, k: number) {
  const L = toArray(
    cholesky([
      [a, b],
      [b, d],
    ]),
  ) as number[][]
  const [l11, l21, l22] = [L[0][0], L[1][0], L[1][1]]
  return {
    x: ANGLES.map((t) => c[0] + k * l11 * Math.cos(t)),
    y: ANGLES.map((t) => c[1] + k * (l21 * Math.cos(t) + l22 * Math.sin(t))),
  }
}

/**
 * Mean-field variational inference for a correlated Gaussian target N(0, Σ) with unit variances and correlation ρ.
 * Coordinate ascent updates one factor mean at a time; each factor's variance is 1 − ρ², the conditional variance.
 */
export function MeanFieldGaussian() {
  const tk = useTokens()
  const { values: state, set } = useParams({ rho: 0.8, sweeps: 3 })
  const [start, setStart] = useState<Vec2>([2.2, -1.6])
  const r = state.rho
  const v = 1 - r * r

  // Half-steps of coordinate ascent: m₁ ← ρ m₂, then m₂ ← ρ m₁ (the optimal factor means for this target).
  const path = useMemo(() => {
    const pts: Vec2[] = [start]
    let [m1, m2] = start
    for (let i = 0; i < state.sweeps; i++) {
      m1 = r * m2
      pts.push([m1, m2])
      m2 = r * m1
      pts.push([m1, m2])
    }
    return pts
  }, [start, state.sweeps, r])
  const current = path[path.length - 1]
  // KL(q ‖ p) for q = N(m, (1 − ρ²) I) and p = N(0, Σ): the mean term plus −½ log(1 − ρ²).
  const precisionQuadratic = (current[0] ** 2 - 2 * r * current[0] * current[1] + current[1] ** 2) / v
  const kl = 0.5 * precisionQuadratic - 0.5 * Math.log(v)

  const build = useCallback(
    (fig: Figure) => {
      const target = [1, 2].map((k) => ({
        name: 'target p',
        ...ellipse([0, 0], 1, r, 1, k),
        colour: tk.tab0,
        dash: k === 2 ? ('dashed' as const) : ('solid' as const),
      }))
      return cartesian(
        [
          lines([
            ...target,
            {
              name: 'forward-KL fit (matches marginals)',
              ...ellipse([0, 0], 1, 0, 1, 1),
              colour: tk.tab2,
              dash: 'dashed',
            },
            { name: 'mean-field q (reverse KL)', ...ellipse(current, v, 0, v, 1), colour: tk.tab1, width: 2 },
            {
              name: 'coordinate ascent path',
              x: path.map((p) => p[0]),
              y: path.map((p) => p[1]),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
          points([
            {
              x: [start[0]],
              y: [start[1]],
              labels: ['start'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'z₁', limits: RANGE },
          y: { label: 'z₂', limits: RANGE },
        },
      )
    },
    [r, v, current, path, start, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mean-field fit to a correlated Gaussian"
      caption="Blue: the target's one- and two-standard-deviation contours. Orange: the factorised $q$, one standard deviation, after the chosen number of coordinate-ascent sweeps from the start point, which can be dragged; the grey path alternates between updating $q_1$ and $q_2$. Each factor has variance $1 - \rho^2$, the target's conditional variance, so $q$ is too narrow along the correlated direction. The dashed green circle is the factorised fit that minimises the forward KL instead: it matches the marginal variances of 1 and is too wide across it."
      controls={
        <>
          <NumberField
            label="correlation ρ"
            value={state.rho}
            onChange={(x) => set({ rho: x })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="sweeps"
            value={state.sweeps}
            onChange={(x) => set({ sweeps: x })}
            min={0}
            max={12}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'factor variance 1 − ρ²', value: formatNumber(v) },
        { label: 'true marginal variance', value: '1' },
        { label: 'mean of q', value: `(${formatNumber(current[0])}, ${formatNumber(current[1])})` },
        { label: 'KL(q ‖ p)', value: formatNumber(kl) },
        { label: 'KL at convergence, −½ log(1 − ρ²)', value: formatNumber(-0.5 * Math.log(v)) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[start]}
              labels={['start']}
              colour={tk.tab3}
              constrain={inBox([-2.8, 2.8], [-2.8, 2.8])}
              onChange={(p) => {
                const q = p[0]
                if (q) setStart([q[0], q[1]])
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
