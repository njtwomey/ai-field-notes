import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtr, normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Two unit-variance normal groups whose means differ by d, with three readings of the same d. */
export function Overlap() {
  const tk = useTokens()
  const { values: state, set } = useParams({ d: 0.5 })

  const { curves, xs, top } = useMemo(() => {
    const xs = toFlat(linspace(-4, 4 + state.d, 300))
    const control = xs.map((x) => item(normalPdf(x)))
    const treated = xs.map((x) => item(normalPdf(x - state.d)))
    const shared = xs.map((_, i) => Math.min(control[i], treated[i]))
    return {
      curves: [
        { name: 'control', x: xs, y: control, colour: tk.tab0 },
        { name: 'treatment', x: xs, y: treated, colour: tk.tab1 },
        { name: 'overlap', x: xs, y: shared, colour: tk.tab2, area: 0.25 },
      ],
      xs,
      top: Math.max(...control),
    }
  }, [state.d, tk])

  const xRange = useHeldRange(niceRange(padRange(extentOf(xs) ?? [-4, 4], 0.02)))
  const yRange = useHeldRange(niceRange([0, top * 1.04]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'outcome (control standard deviations)', limits: xRange },
        y: { label: 'density', limits: yRange },
      }),
    [curves, xRange, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One effect size, three readings"
      caption="Two groups with equal standard deviations whose means differ by d standard deviations. The shaded area is the overlap of the two distributions. Cohen's U₃ is the share of the treatment group above the control mean. The probability of superiority is the chance that a random treated unit exceeds a random control unit."
      controls={
        <NumberField label="Cohen's d" value={state.d} onChange={(v) => set({ d: v })} min={0} max={3} step={0.05} />
      }
      readouts={[
        { label: 'overlap 2Φ(−d/2)', value: `${formatNumber(100 * 2 * item(ndtr(-state.d / 2)))}%` },
        { label: 'U₃ = Φ(d)', value: `${formatNumber(100 * item(ndtr(state.d)))}%` },
        { label: 'P(treated > control) = Φ(d/√2)', value: formatNumber(item(ndtr(state.d / Math.SQRT2))) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
