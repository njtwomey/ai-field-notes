import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const P = toFlat(linspace(0.01, 1, 200))
const VIEW = [
  { value: 'loss', label: 'loss' },
  { value: 'weight', label: 'gradient weight' },
] as const
type View = (typeof VIEW)[number]['value']

const gce = (p: number, q: number) => (1 - p ** q) / q
const snap = (v: number) => Number((Math.round(Math.min(1, Math.max(0.01, v)) / 0.01) * 0.01).toFixed(2))

/**
 * Cross-entropy, MAE and generalised cross-entropy as functions of the probability p assigned to the given label, and
 * the weight each puts on −∇p relative to cross-entropy's 1/p.
 */
export function LossShapes() {
  const t = useTokens()
  const { values, set } = useParams({ view: 'loss' as View, q: 0.7, p: 0.05 })
  const { view, q, p } = values

  const series = useMemo(() => {
    const f =
      view === 'loss'
        ? { ce: (x: number) => -Math.log(x), mae: (x: number) => 2 * (1 - x), gce: (x: number) => gce(x, q) }
        : { ce: (x: number) => 1 / x, mae: () => 2, gce: (x: number) => x ** (q - 1) }
    return [
      { name: 'cross-entropy', x: P, y: P.map(f.ce), colour: t.tab0 },
      { name: 'MAE', x: P, y: P.map(f.mae), colour: t.tab1 },
      { name: `GCE, $q$ = ${formatNumber(q)}`, x: P, y: P.map(f.gce), colour: t.tab2 },
    ]
  }, [view, q, t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series)], {
        figure: fig,
        x: { label: 'probability of the observed label, $p$', limits: [0, 1] },
        y: { label: view === 'loss' ? 'loss' : 'weight on −∇p', limits: [0, view === 'loss' ? 5 : 25] },
      }),
    [series, view],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How much a doubtful label pulls"
      purpose="Compare how cross-entropy, mean absolute error and generalised cross-entropy weight an example whose observed label the model doubts."
      caption="The horizontal axis is the probability $p$ the model gives to the observed label. A mislabelled example that the model fits well under its true class has small $p$. Cross-entropy's loss and gradient weight $1/p$ grow without bound there, so such examples dominate training. MAE weights every example equally and generalised cross-entropy (GCE) weights by $p^{q-1}$, between the two. Drag the vertical line to read off values at one $p$."
      controls={
        <>
          <Choice label="show" value={view} options={VIEW} onChange={(v) => set({ view: v })} />
          <NumberField
            label="GCE exponent $q$"
            value={q}
            onChange={(v) => set({ q: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="$p$ for readout"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.01}
            max={1}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'cross-entropy', value: formatNumber(view === 'loss' ? -Math.log(p) : 1 / p) },
        { label: 'MAE', value: formatNumber(view === 'loss' ? 2 * (1 - p) : 2) },
        { label: 'GCE', value: formatNumber(view === 'loss' ? gce(p, q) : p ** (q - 1)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={p}
            onChange={(v) => set({ p: snap(v) })}
            min={0.01}
            max={1}
            step={0.01}
            label="p"
          />
        }
      />
    </FigureFrame>
  )
}
