import { type ReactNode, useCallback, useMemo } from 'react'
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

const SPAN = 4
const LAMBDA = Array.from({ length: 161 }, (_, i) => -SPAN + (2 * SPAN * i) / 160)
const TRACE = Array.from({ length: 161 }, (_, i) => -SPAN + (2 * SPAN * i) / 160)
const keep = chain(onGrid(0.05), inBox([-SPAN, SPAN], [-SPAN, SPAN]))

/** A panel with its title above it. */
function PanelTitle({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="min-w-0 space-y-1">
      <div className="text-center text-xs text-muted-foreground">{title}</div>
      {children}
    </div>
  )
}

/**
 * A 2 × 2 matrix's characteristic polynomial is λ² − tλ + d, fixed by the trace t and determinant d alone. Dragging
 * (t, d) across the parabola d = t²/4 turns two real eigenvalues into a complex-conjugate pair.
 */
export function TraceDeterminant() {
  const { values: state, set } = useParams({ t: 1, d: -2 })
  const tk = useTokens()
  const { t, d } = state

  const disc = t * t - 4 * d
  const roots = disc >= 0 ? [(t - Math.sqrt(disc)) / 2, (t + Math.sqrt(disc)) / 2] : []
  const eig =
    disc >= 0
      ? roots.map((r) => formatNumber(r)).join(', ')
      : `${formatNumber(t / 2)} ± ${formatNumber(Math.sqrt(-disc) / 2)}i`

  const parabola = useMemo(() => TRACE.map((x) => (x * x) / 4), [])
  const poly = useMemo(() => LAMBDA.map((l) => l * l - t * l + d), [t, d])
  const zero = useMemo(() => LAMBDA.map(() => 0), [])

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'd = t²/4 (repeated eigenvalue)', x: TRACE, y: parabola, colour: tk.fg }]),
          points([
            {
              x: [t],
              y: [d],
              labels: [`(t, d) = (${formatNumber(t)}, ${formatNumber(d)})`],
              symbol: 'none',
              labelOffset: [6, -10],
            },
          ]),
        ],
        {
          figure: fig,
          legend: true,
          x: { label: 'trace t', limits: [-SPAN, SPAN] },
          y: { label: 'determinant d', limits: [-SPAN, SPAN] },
        },
      ),
    [parabola, t, d, tk],
  )
  const buildPoly = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '__zero', x: LAMBDA, y: zero, colour: tk.muted, dash: 'dashed', width: 1 },
            { name: 'p(λ)', x: LAMBDA, y: poly, colour: tk.fg },
          ]),
          // An empty point set is skipped, so no marker is left over when the roots are complex.
          ...(roots.length > 0 ? [points([{ name: 'eigenvalues', x: roots, y: [0, 0], colour: tk.fg, size: 9 }])] : []),
        ],
        {
          figure: fig,
          legend: true,
          x: { label: 'λ', limits: [-SPAN, SPAN] },
          y: { label: 'p(λ) = λ² − tλ + d', limits: [-6, 10] },
        },
      ),
    [poly, zero, roots, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Eigenvalues from the trace and determinant"
      caption="Every $2 \times 2$ matrix with trace $t$ and determinant $d$ has the characteristic polynomial $p(\lambda) = \lambda^2 - t\lambda + d$, so its eigenvalues depend on $(t, d)$ alone. Left: drag the point in the trace–determinant plane. Below the parabola $d = t^2/4$ the discriminant $t^2 - 4d$ is positive and there are two real eigenvalues; on it they coincide; above it they form a complex-conjugate pair with real part $t/2$. Right: the polynomial, with its real roots marked. Moving $d$ shifts the parabola $p$ up and down; once it clears the axis, the real roots are gone. The companion matrix in the readouts is one matrix with this polynomial."
      readouts={[
        { label: 'eigenvalues', value: eig },
        { label: 'discriminant t² − 4d', value: formatNumber(disc) },
        { label: 'companion matrix', value: `[[0, ${formatNumber(-d)}], [1, ${formatNumber(t)}]]` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <PanelTitle title="trace–determinant plane">
          <ResponsiveChart
            aspect={1.15}
            build={buildPlane}
            overlay={
              <DraggablePoints
                points={[[t, d]]}
                onChange={([p]) => set({ t: p[0], d: p[1] })}
                constrain={keep}
                colour={tk.tab0}
                labels={['(t, d)']}
              />
            }
          />
        </PanelTitle>
        <PanelTitle title="characteristic polynomial">
          <ResponsiveChart aspect={1.15} build={buildPoly} />
        </PanelTitle>
      </div>
    </FigureFrame>
  )
}
