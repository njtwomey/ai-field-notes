import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grid, TAU } from '../_shared/geometry'

type Mode = 'product' | 'sum'
const T = grid(0, 2 * TAU, 1201)
const MODES = [
  { value: 'product' as const, label: 'product sin(mt) sin(nt)' },
  { value: 'sum' as const, label: 'sum sin(mt) + sin(nt)' },
]

/**
 * Product-to-sum and sum-to-product. A product of two sinusoids is a sum of two cosines at the difference and sum
 * frequencies; a sum of two sinusoids is a fast oscillation inside a slow envelope (beats).
 */
export function ProductToSum() {
  const { values, set } = useParams<{ mode: Mode; m: number; n: number }>({ mode: 'product', m: 4, n: 3 })
  const { mode, m, n } = values
  const tokens = useTokens()

  const curves = useMemo(() => {
    if (mode === 'product') {
      return {
        main: T.map((t) => Math.sin(m * t) * Math.sin(n * t)),
        a: T.map((t) => 0.5 * Math.cos((m - n) * t)),
        b: T.map((t) => -0.5 * Math.cos((m + n) * t)),
      }
    }
    return {
      main: T.map((t) => Math.sin(m * t) + Math.sin(n * t)),
      a: T.map((t) => 2 * Math.cos(((m - n) * t) / 2)),
      b: T.map((t) => -2 * Math.cos(((m - n) * t) / 2)),
    }
  }, [mode, m, n])

  const product = mode === 'product'
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: product ? '½ cos((m − n)t)' : 'envelope', x: T, y: curves.a, colour: tokens.tab0, dash: 'dashed' },
            {
              name: product ? '−½ cos((m + n)t)' : 'envelope',
              x: T,
              y: curves.b,
              colour: product ? tokens.tab1 : tokens.tab0,
              dash: 'dashed',
            },
            { name: product ? 'sin(mt) sin(nt)' : 'sin(mt) + sin(nt)', x: T, y: curves.main, colour: tokens.fg },
          ]),
        ],
        {
          figure: fig,
          x: { label: 't', limits: [0, 2 * TAU] },
          y: { label: 'y', limits: product ? [-1.1, 1.1] : [-2.2, 2.2] },
        },
      ),
    [curves, product, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Products and sums of sinusoids"
      caption={
        product
          ? 'The ink curve is $\\sin(mt)\\sin(nt)$. The dashed curves are $\\frac{1}{2}\\cos((m - n)t)$ and $-\\frac{1}{2}\\cos((m + n)t)$; at every $t$ they add up to the ink curve. Multiplying two sinusoids creates the difference and sum frequencies and removes the originals, which is how a radio mixer shifts a signal in frequency. With $m = n$ the slow term is the constant $\\frac{1}{2}$, the average of $\\sin^2(mt)$.'
          : 'The ink curve is $\\sin(mt) + \\sin(nt)$. It equals $2\\sin((m + n)t/2)\\cos((m - n)t/2)$: a fast oscillation at the mean frequency inside the slow envelope $\\pm 2\\cos((m - n)t/2)$ (dashed). Two close frequencies produce beats, swells that repeat every $2\\pi/|m - n|$ in $t$. With $m = n$ the envelope is flat.'
      }
      controls={
        <>
          <Select width="auto" label="identity" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField label="frequency m" value={m} onChange={(v) => set({ m: v })} min={0.5} max={12} step={0.5} />
          <NumberField label="frequency n" value={n} onChange={(v) => set({ n: v })} min={0.5} max={12} step={0.5} />
        </>
      }
      readouts={
        product
          ? [
              { label: 'difference frequency |m − n|', value: formatNumber(Math.abs(m - n)) },
              { label: 'sum frequency m + n', value: formatNumber(m + n) },
            ]
          : [
              { label: 'carrier frequency (m + n)/2', value: formatNumber((m + n) / 2) },
              { label: 'beat period 2π/|m − n|', value: m === n ? 'none' : formatNumber(TAU / Math.abs(m - n)) },
            ]
      }
    >
      <ResponsiveChart aspect={1.8} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
