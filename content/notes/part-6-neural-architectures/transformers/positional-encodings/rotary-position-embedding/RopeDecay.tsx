import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'

const MAX_DISTANCE = 2000
const DISTANCES = Array.from({ length: 401 }, (_, i) => (i * MAX_DISTANCE) / 400)

/**
 * For each distance r: the mean of |S_j| over j = 1..d/2, with S_j = Σ_{i<j} exp(i r θ_i) (Su et al.'s decay bound),
 * normalised to 1 at r = 0, and the score of a query with itself, Σ_i cos(r θ_i), divided by d/2.
 */
function curves(d: number, base: number) {
  const half = d / 2
  const theta = Array.from({ length: half }, (_, i) => base ** ((-2 * i) / d))
  const bound: number[] = []
  const self: number[] = []
  for (const r of DISTANCES) {
    let re = 0
    let im = 0
    let sumAbs = 0
    for (const t of theta) {
      re += Math.cos(r * t)
      im += Math.sin(r * t)
      sumAbs += Math.hypot(re, im)
    }
    // Normalised so the bound is 1 at distance 0, where |S_j| = j and the mean is (d/2 + 1) / 2.
    bound.push(sumAbs / half / ((half + 1) / 2))
    self.push(re / half)
  }
  return { bound, self, wavelength: 2 * Math.PI * base ** ((d - 2) / d) }
}

/** Long-term decay of RoPE: how the bound and the self-score fall with distance, for a chosen base and head width. */
export function RopeDecay() {
  const tk = useTokens()
  const { values, set } = useParams({ logBase: 4, d: 128 })
  const base = 10 ** values.logBase
  const r = useMemo(() => curves(values.d, base), [values.d, base])
  // Distances run 0..max: the range is their extent, not a padded range rounded out to a whole tick on each side.
  const xRange = useHeldRange(fitRange(DISTANCES, [0, 1], 0, { nice: false }))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'decay bound (normalised)', x: DISTANCES, y: r.bound, colour: tk.tab0 },
            { name: 'score of $q$ with itself, divided by $d/2$', x: DISTANCES, y: r.self, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'distance $m - n$', limits: xRange },
          y: { label: 'relative size', limits: [-0.2, 1] },
        },
      ),
    [r, xRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Long-term decay of rotary scores"
      caption="The decay bound is the mean over $j$ of the modulus of $S_j$ from Su et al.'s argument, normalised to 1 at distance 0; it bounds how large a rotary score can be at each distance. The second curve is the rotated score of a query with an identical key at distance $m - n$, when every pair contributes equally. Both fall with distance, with ripples. A larger base slows every rotation, so the fall is slower and reaches further."
      controls={
        <>
          <NumberField
            label="base"
            value={base}
            onChange={(v) => set({ logBase: Math.round(Math.log10(v) * 10) / 10 })}
            min={100}
            max={10 ** 6.5}
            log
            format={(v) => Math.round(v).toLocaleString()}
          />
          <NumberField
            label="head width $d$"
            value={values.d}
            onChange={(v) => set({ d: v })}
            min={16}
            max={256}
            step={16}
            integer
          />
        </>
      }
      readouts={[{ label: 'longest wavelength (tokens)', value: formatNumber(Math.round(r.wavelength)) }]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
