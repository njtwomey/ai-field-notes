import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { boundary, contour, penalty, quadratic, solve, type Vec } from './geometry'

const RANGE: [number, number] = [-2.5, 2.5]
const clamp = (v: number) => Math.min(Math.max(v, RANGE[0] + 0.1), RANGE[1] - 0.1)

const line = (name: string, pts: Vec[], extra: Partial<Curve> = {}): Curve => ({
  name,
  x: pts.map((p) => p[0]),
  y: pts.map((p) => p[1]),
  ...extra,
})

type Shape = 'l1' | 'l2'
const SHAPES: { value: Shape; label: string }[] = [
  { value: 'l1', label: 'lasso $\\ell_1$' },
  { value: 'l2', label: 'ridge $\\ell_2$' },
]

/**
 * Where least-squares contours first touch a penalty ball, for two coefficients. In `compare` mode the ball is the
 * lasso diamond or the ridge disc; in `elastic` mode an l1-ratio slider morphs the elastic-net ball between them.
 */
export function PenaltyGeometry({ mode }: { mode: 'compare' | 'elastic' }) {
  const t = useTokens()
  const [centre, setCentre] = useState<Vec>([2.2, 1.0])
  const { values: state, set } = useParams({ correlation: 0.7, ratio: 0.5, shape: 'l1' as Shape })
  const r = mode === 'elastic' ? state.ratio : state.shape === 'l1' ? 1 : 0
  const rho = state.correlation

  const result = useMemo(() => {
    const { w, inside } = solve(centre, rho, r)
    const q = quadratic(w, centre, rho)
    const curves: Curve[] = []
    const muted = { colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' as const }
    if (mode === 'elastic') {
      curves.push(line('$\\ell_1$ diamond', boundary(1, 8), muted))
      curves.push(line('$\\ell_2$ disc', boundary(0, 240), muted))
    }
    curves.push(
      line(
        mode === 'elastic' ? 'elastic-net ball' : r === 1 ? '$\\ell_1$ ball (lasso)' : '$\\ell_2$ ball (ridge)',
        boundary(r),
        {
          colour: t.tab0,
        },
      ),
    )
    if (!inside) {
      curves.push(line('contour touching the ball', contour(centre, rho, q), { colour: t.tab1 }))
      curves.push(line('wider contour', contour(centre, rho, q * 2.25), { colour: t.tab1, dash: 'dashed' }))
    }
    const zero = !inside && (w[0] === 0 || w[1] === 0)
    return { w, inside, curves, zero }
  }, [centre, rho, r, mode, t])

  const { w } = result
  const l1 = Math.abs(w[0]) + Math.abs(w[1])
  const l2sq = w[0] * w[0] + w[1] * w[1]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(result.curves),
          points([{ name: 'solution', x: [w[0]], y: [w[1]], colour: t.fg, symbol: 'diamond', size: 12 }]),
          points([
            {
              x: [centre[0]],
              y: [centre[1]],
              symbol: 'none',
              labels: ['OLS'],
              labelOffset: [8, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$w_1$', limits: RANGE }, y: { label: '$w_2$', limits: RANGE } },
      ),
    [result, w, centre, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={mode === 'elastic' ? 'The elastic-net ball' : 'Why the lasso sets coefficients to zero'}
      caption={
        mode === 'elastic'
          ? 'The blue ball $r\\lVert \\mathbf{w} \\rVert_1 + (1 - r)\\lVert \\mathbf{w} \\rVert_2^2 \\le 1$ for two standardised features with correlation $\\rho$. At $r = 1$ it is the lasso diamond and at $r = 0$ the ridge disc (both dashed grey); in between it keeps corners on the axes but its edges curve outwards. The ink diamond is the solution. Drag the OLS point along the direction $w_1 = -w_2$, the direction in which it is least certain when the features are correlated. The lasso solution runs along the diamond’s edge into a corner and drops a feature; the elastic-net solution moves far less and keeps weight on both.'
          : 'The round handle labelled OLS is the least-squares solution; the orange ellipses around it are contours of the squared error, stretched when the features are correlated. The penalised solution (ink diamond) is the point where the smallest contour touches the blue ball of allowed coefficients. The $\\ell_1$ ball is a diamond with corners on the axes, and a whole region of OLS positions first touches it at a corner, where one coefficient is exactly zero. The $\\ell_2$ disc has no corners, so its contact point almost never lies on an axis.'
      }
      controls={
        <>
          <NumberField
            label="feature correlation $\rho$"
            value={state.correlation}
            onChange={(v) => set({ correlation: v })}
            min={-0.9}
            max={0.9}
            step={0.05}
          />
          {mode === 'elastic' && (
            <NumberField
              label="$\ell_1$ ratio $r$"
              value={state.ratio}
              onChange={(v) => set({ ratio: v })}
              min={0}
              max={1}
              step={0.05}
            />
          )}
          {mode !== 'elastic' && (
            <Choice label="penalty" value={state.shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          )}
        </>
      }
      readouts={[
        { label: 'solution w', value: `(${formatNumber(w[0])}, ${formatNumber(w[1])})` },
        { label: '‖w‖₁', value: formatNumber(l1) },
        { label: '‖w‖₂²', value: formatNumber(l2sq) },
        { label: 'penalty r‖w‖₁ + (1 − r)‖w‖₂²', value: formatNumber(penalty(w, r)) },
        {
          label: 'zero coefficient',
          value: result.inside ? 'no (OLS inside the ball)' : result.zero ? (w[0] === 0 ? 'w₁ = 0' : 'w₂ = 0') : 'none',
        },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[centre]}
              labels={['OLS']}
              colour={t.tab2}
              constrain={inBox([RANGE[0] + 0.1, RANGE[1] - 0.1], [RANGE[0] + 0.1, RANGE[1] - 0.1])}
              onChange={(p) => {
                const q = p[0]
                if (q) setCentre([clamp(q[0]), clamp(q[1])])
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
