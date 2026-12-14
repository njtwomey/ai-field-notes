import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const T = toFlat(linspace(-0.5, 1.5, 2001))
/** Square wave of period 1: +1 on (0, ½), −1 on (½, 1). */
const square = (t: number) => {
  const u = t - Math.floor(t)
  return u < 0.5 ? 1 : -1
}
const SQUARE = T.map(square)
/** Partial Fourier sum with odd harmonics up to K: (4/π) Σ sin(2π k t)/k. */
const partial = (t: number, K: number) => {
  let s = 0
  for (let k = 1; k <= K; k += 2) s += Math.sin(2 * Math.PI * k * t) / k
  return (4 / Math.PI) * s
}

/**
 * Partial Fourier sums of a square wave. The error narrows toward the jumps as harmonics are added, but the overshoot
 * next to each jump stays near 9% of the jump: the Gibbs phenomenon.
 */
export function GibbsPartialSums() {
  const tk = useTokens()
  const { values, set } = useParams({ harmonics: 7 })

  const r = useMemo(() => {
    const y = T.map((t) => partial(t, values.harmonics))
    // The peak just after the jump at t = 0 sits near t = 1/(2K); search the first quarter period.
    const peak = Math.max(...T.filter((t) => t > 0 && t < 0.25).map((t) => partial(t, values.harmonics)))
    return { y, peak }
  }, [values.harmonics])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'square wave', x: T, y: SQUARE, colour: tk.tab0 },
            { name: `sum to harmonic ${values.harmonics}`, x: T, y: r.y, colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 't (periods)', limits: [-0.5, 1.5] }, y: { label: 'x(t)', limits: [-1.4, 1.4] } },
      ),
    [r, values.harmonics, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Gibbs phenomenon"
      caption="Partial Fourier sums of a square wave with odd harmonics up to $K$. Adding harmonics squeezes the ripple toward the jumps, but the first peak beside each jump never shrinks: it tends to 1.179, an overshoot of about 9% of the jump from $-1$ to $+1$. The sums converge at every point away from the jumps, but not uniformly."
      controls={
        <NumberField
          label="highest harmonic K"
          value={values.harmonics}
          onChange={(v) => set({ harmonics: v })}
          min={1}
          max={101}
          step={2}
          integer
          format={(v) => String(v)}
        />
      }
      readouts={[
        { label: 'terms', value: (values.harmonics + 1) / 2 },
        { label: 'peak value', value: formatNumber(r.peak) },
        { label: 'overshoot, % of jump', value: `${formatNumber((100 * (r.peak - 1)) / 2)}%` },
        { label: 'limit (2/π) Si(π)', value: '1.1790' },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
