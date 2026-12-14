import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { solverAccuracy } from '../_shared/leastSquares'

const MAX_DEGREE = 16
/** Double-precision unit roundoff. */
const EPS = 2 ** -52

/**
 * Rounding error of three least-squares solvers on exact polynomial fits of rising degree: the normal equations lose
 * accuracy as cond(X)², QR and the SVD as cond(X).
 */
export function SolverAccuracy() {
  const t = useTokens()
  const { values, set } = useParams({ n: 50, degree: 10, centred: false as boolean })
  const rows = useMemo(
    () => solverAccuracy(values.n, MAX_DEGREE, values.centred ? -1 : 0, 1),
    [values.n, values.centred],
  )
  const row = rows[values.degree - 1]

  const build = useCallback(
    (fig: Figure) => {
      const k = rows.map((r) => r.degree)
      const logCond = rows.map((r) => Math.log10(r.condition))
      return cartesian(
        [
          lines([
            { name: 'normal equations', x: k, y: rows.map((r) => r.error.normal), colour: t.tab0 },
            { name: 'QR', x: k, y: rows.map((r) => r.error.qr), colour: t.tab1 },
            { name: 'SVD', x: k, y: rows.map((r) => r.error.svd), colour: t.tab2, dash: 'dashed' },
            {
              name: '$\\varepsilon \\, \\mathrm{cond}(X)$',
              x: k,
              y: logCond.map((c) => c + Math.log10(EPS)),
              colour: t.muted,
              width: 1,
              dash: 'dotted',
            },
            {
              name: '$\\varepsilon \\, \\mathrm{cond}(X)^2$',
              x: k,
              y: logCond.map((c) => 2 * c + Math.log10(EPS)),
              colour: t.muted,
              width: 1,
              dash: 'dashed',
            },
          ]),
          points([
            {
              x: [row.degree, row.degree, row.degree],
              y: [row.error.normal, row.error.qr, row.error.svd],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'polynomial degree $k$', limits: [1, MAX_DEGREE] },
          y: { label: '$\\log_{10}$ coefficient error', limits: [-17, 2] },
        },
      )
    },
    [rows, row, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Normal equations against QR and the SVD"
      caption={`Each solver fits $y = 1 + t + \\dots + t^k$ exactly at ${values.n} equally spaced points, so every true coefficient is 1 and any error is rounding. The monomial columns $1, t, \\dots, t^k$ grow more alike as $k$ rises, and the condition number of $X$ grows about fivefold per degree on $[0, 1]$. Forming $X^\\top X$ squares it: the normal-equations error (blue) tracks $\\varepsilon \\, \\mathrm{cond}(X)^2$ (dashed grey) and reaches 100% near $k = 12$, while QR (orange) and the SVD (dashed green) track $\\varepsilon \\, \\mathrm{cond}(X)$ (dotted grey) and keep seven digits there. Drag the vertical line to read one degree; ink diamonds mark the three errors there. Centring the inputs on $[-1, 1]$ makes the columns less alike and delays the collapse.`}
      controls={
        <>
          <NumberField
            label="samples $n$"
            integer
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={MAX_DEGREE + 2}
            max={400}
            step={1}
            ladder={[20, 50, 100, 200, 400]}
          />
          <NumberField
            label="degree $k$"
            integer
            value={values.degree}
            onChange={(v) => set({ degree: v })}
            min={1}
            max={MAX_DEGREE}
            step={1}
          />
          <Toggle label="centre inputs on $[-1, 1]$" value={values.centred} onChange={(v) => set({ centred: v })} />
        </>
      }
      readouts={[
        { label: 'cond(X)', value: formatNumber(row.condition) },
        { label: 'cond(XᵀX) = cond(X)²', value: formatNumber(row.condition ** 2) },
        { label: 'error, normal equations', value: formatNumber(10 ** row.error.normal) },
        { label: 'error, QR', value: formatNumber(10 ** row.error.qr) },
        { label: 'error, SVD', value: formatNumber(10 ** row.error.svd) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={values.degree}
            onChange={(x) => set({ degree: Math.min(MAX_DEGREE, Math.max(1, Math.round(x))) })}
            min={1}
            max={MAX_DEGREE}
            label="$k$"
          />
        }
      />
    </FigureFrame>
  )
}
