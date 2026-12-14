import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  crossProduct,
  designMatrix,
  differencePenalty,
  penalisedFit,
  times,
  uniformKnots,
} from '../_shared/core-smoothing'
import { polyfit } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Order = '1' | '2' | '3'
const ORDER_OPTIONS = [
  { value: '1' as const, label: '$d = 1$' },
  { value: '2' as const, label: '$d = 2$' },
  { value: '3' as const, label: '$d = 3$' },
]
const N = 100
const GRID = toFlat(linspace(0, 1, 201))
const truth = (x: number) => Math.sin(2 * Math.PI * x) + 2 * x * x

export function PSplineExplorer() {
  const { values, set } = useParams({ p: 20, order: '2' as Order, logLambda: 0, seed: 4 })
  const tk = useTokens()
  const d = Number(values.order)

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const x = Array.from({ length: N }, () => item(r.uniform([])))
    return { x, y: x.map((xi) => truth(xi) + 0.25 * item(r.normal([]))) }
  }, [values.seed])
  // K = p − 3 equal spans on [0, 1], knots continued beyond both ends so that every B-spline has the same shape.
  const t = useMemo(() => uniformKnots(values.p - 3, 0, 1), [values.p])
  const B = useMemo(() => designMatrix(data.x, t), [data, t])
  const BtB = useMemo(() => crossProduct(B), [B])
  const gridB = useMemo(() => designMatrix(GRID, t), [t])
  const P = useMemo(() => differencePenalty(values.p, d), [values.p, d])
  const fit = useMemo(
    () => penalisedFit(B, BtB, data.y, P, 10 ** values.logLambda),
    [B, BtB, data, P, values.logLambda],
  )
  // Least-squares polynomial of degree d − 1 (power basis, lowest coefficient first).
  const poly = useMemo(() => Array.from(toFlat(polyfit(data.x, data.y, d - 1))), [data, d])

  const curve = times(gridB, fit.coef)
  const polyCurve = GRID.map((x) => poly.reduce((acc, c, j) => acc + c * x ** j, 0))
  const gap = Math.max(...curve.map((v, i) => Math.abs(v - polyCurve[i])))
  const fitted = times(B, fit.coef)
  const moment = (k: number) => data.x.reduce((acc, x, i) => acc + x ** k * (fitted[i] - data.y[i]), 0)
  // Each coefficient sits at its B-spline's peak, the middle interior knot.
  const centres = fit.coef.map((_, k) => t[k + 2])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: tk.muted }]),
          lines([
            {
              name: `least-squares polynomial of degree ${d - 1}`,
              x: GRID,
              y: polyCurve,
              colour: tk.tab1,
              dash: 'dashed',
            },
            { name: 'P-spline fit', x: GRID, y: curve, colour: tk.tab0 },
          ]),
          points([
            { name: 'coefficients $\\beta_k$', x: centres, y: fit.coef, colour: tk.fg, symbol: 'diamond', size: 16 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [-0.25, 1.25] }, y: { label: '$y$', limits: [-1.5, 3.5] } },
      ),
    [data, d, polyCurve, curve, centres, fit, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A P-spline and its polynomial limit"
      caption="One hundred points from $\sin(2\pi x) + 2x^2$ plus noise, fitted with $p$ cubic B-splines on equally spaced knots and a $d$-th order difference penalty on their coefficients (ink diamonds, placed at each B-spline's peak). As $\lambda$ grows the coefficients are forced onto a polynomial of degree $d - 1$ in $k$, and the fit tends to the dashed least-squares polynomial of degree $d - 1$. The sums $\sum x^k(\hat{y} - y)$ are zero for every $k$ below $d$, whatever $\lambda$ and $p$."
      controls={
        <>
          <NumberField
            label="basis functions $p$"
            value={values.p}
            onChange={(v) => set({ p: v })}
            min={8}
            max={40}
            step={1}
            integer
          />
          <Choice
            label="difference order"
            value={values.order}
            options={ORDER_OPTIONS}
            onChange={(v) => set({ order: v })}
          />
          <NumberField
            label="$\log_{10} \lambda$"
            value={values.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-4}
            max={8}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'edf', value: formatNumber(fit.edf) },
        { label: 'max |fit − polynomial|', value: formatNumber(gap) },
        {
          label: '$\\sum x^k(\\hat{y} - y)$, $k$ = 0, 1, 2',
          value: [0, 1, 2].map((k) => formatNumber(Math.abs(moment(k)) < 1e-6 ? 0 : moment(k))).join(', '),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
