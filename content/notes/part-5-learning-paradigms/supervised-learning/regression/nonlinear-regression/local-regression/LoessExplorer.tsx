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
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { localFit, loessFit, type Degree } from '../_shared/loess'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 80
const GRID = toFlat(linspace(0, 1, 101))
const truth = (x: number) => Math.sin(2 * Math.PI * x)
const OUTLIERS = [9, 30, 55]
type DegreeKey = '0' | '1' | '2'
const DEGREES: { value: DegreeKey; label: string }[] = [
  { value: '0', label: 'constant' },
  { value: '1', label: 'linear' },
  { value: '2', label: 'quadratic' },
]

export function LoessExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({
    x0: 0.05,
    span: 0.3,
    degree: '1' as DegreeKey,
    outliers: true as boolean,
    robustOn: false as boolean,
  })
  const d = Number(state.degree) as Degree

  const data = useMemo(() => {
    const r = new Generator(12)
    const x = Array.from({ length: N }, () => item(r.uniform([]))).sort((a, b) => a - b)
    const y = x.map((xi, i) => truth(xi) + 0.3 * item(r.normal([])) + (state.outliers && OUTLIERS.includes(i) ? 3 : 0))
    return { x, y }
  }, [state.outliers])

  const fit = useMemo(
    () => loessFit(data.x, data.y, GRID, state.span, d, state.robustOn ? 2 : 0),
    [data, state.span, d, state.robustOn],
  )

  const local = localFit(state.x0, data.x, data.y, fit.robust, state.span, d)
  const lx = toFlat(linspace(Math.max(0, state.x0 - local.h), Math.min(1, state.x0 + local.h), 31))
  const ly = lx.map((g) => local.coef.reduce((s, c, k) => s + c * (g - state.x0) ** k, 0))
  // The window holds the points with a positive tricube weight and the farthest neighbour, at distance h.
  const inWindow = data.x.map((xi) => Math.abs(xi - state.x0) <= local.h)
  const setX0 = (v: number) => set({ x0: Number((Math.round(Math.min(1, Math.max(0, v)) / 0.005) * 0.005).toFixed(3)) })

  const build = useCallback(
    (fig: Figure) => {
      const pick = (inside: boolean) => data.x.flatMap((_, i) => (inWindow[i] === inside ? [i] : []))
      const outside = pick(false)
      const inside = pick(true)
      return cartesian(
        [
          points([
            ...(outside.length
              ? [
                  {
                    name: 'outside the window',
                    x: outside.map((i) => data.x[i]),
                    y: outside.map((i) => data.y[i]),
                    colour: t.tab0,
                  },
                ]
              : []),
            ...(inside.length
              ? [
                  {
                    name: 'inside the window',
                    x: inside.map((i) => data.x[i]),
                    y: inside.map((i) => data.y[i]),
                    colour: t.tab1,
                    symbol: 'rect',
                  },
                ]
              : []),
          ]),
          lines([
            {
              name: 'true curve',
              x: GRID,
              y: GRID.map(truth),
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'LOESS', x: GRID, y: fit.curve, colour: t.tab2 },
            { name: 'local fit at $x_0$', x: lx, y: ly, colour: t.tab3 },
          ]),
          points([
            { name: 'estimate at $x_0$', x: [state.x0], y: [local.value], colour: t.fg, symbol: 'diamond', size: 12 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-2, 4.5] } },
      )
    },
    [data, inWindow, fit, lx, ly, state.x0, local.value, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Local regression"
      caption="Drag the vertical line to move the target point $x_0$. The points inside the window (orange squares) get tricube weights, and a weighted polynomial fitted to them (amber) gives the estimate at $x_0$ (the ink diamond). Sweeping $x_0$ traces the LOESS curve (green). Near the edges a local constant is pulled towards the interior; a local line is not. Three points are shifted up by 3; robustness iterations downweight them."
      controls={
        <>
          <NumberField label="$x_0$" value={state.x0} onChange={(v) => set({ x0: v })} min={0} max={1} step={0.005} />
          <NumberField
            label="span $\alpha$"
            value={state.span}
            onChange={(v) => set({ span: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <Choice
            label="local polynomial"
            value={state.degree}
            options={DEGREES}
            onChange={(v) => set({ degree: v })}
            width="auto"
          />
          <Toggle label="outliers" value={state.outliers} onChange={(v) => set({ outliers: v })} />
          <Toggle label="robustness iterations" value={state.robustOn} onChange={(v) => set({ robustOn: v })} />
        </>
      }
      readouts={[
        { label: 'points in window', value: String(inWindow.filter(Boolean).length) },
        { label: 'half-width h(x₀)', value: formatNumber(local.h) },
        { label: 'effective df', value: formatNumber(fit.edf) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab4}
            axis="x"
            value={state.x0}
            onChange={setX0}
            min={0}
            max={1}
            step={0.005}
            label="x₀"
          />
        }
      />
    </FigureFrame>
  )
}
