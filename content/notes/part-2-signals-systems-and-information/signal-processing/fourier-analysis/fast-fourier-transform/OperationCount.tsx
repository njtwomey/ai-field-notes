import { useCallback, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const EXPONENTS = Array.from({ length: 21 }, (_, i) => i + 2)
const DIRECT = EXPONENTS.map((e) => 2 * e)
const FAST = EXPONENTS.map((e) => e - 1 + Math.log2(e))

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Complex multiplications for a length-N DFT: N² computed directly, (N/2) log₂ N with a radix-2 FFT. */
export function OperationCount() {
  const tk = useTokens()
  const { values, set } = useParams({ p: 10 })
  const n = 2 ** values.p
  const direct = n * n
  const fast = (n / 2) * values.p

  const yRange = useHeld([...DIRECT, ...FAST])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'direct DFT: N²', x: EXPONENTS, y: DIRECT, colour: tk.tab0 },
            { name: 'radix-2 FFT: (N/2) log₂ N', x: EXPONENTS, y: FAST, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'log₂ N', limits: [2, 22] },
          y: { label: 'log₂ (multiplications)', limits: yRange },
        },
      ),
    [yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How much the FFT saves"
      caption="Complex multiplications for a length-$N$ transform, on a $\log_2$ scale on both axes. The direct DFT grows as $N^2$, the radix-2 FFT as $(N/2) \log_2 N$. The gap is the speed-up, and it widens without bound. Drag $N$ or use the slider."
      controls={
        <NumberField
          label="log₂ N"
          value={values.p}
          onChange={(v) => set({ p: v })}
          min={2}
          max={22}
          step={1}
          integer
          format={(v) => String(v)}
        />
      }
      readouts={[
        { label: 'N', value: n.toLocaleString() },
        { label: 'direct', value: direct.toExponential(2) },
        { label: 'FFT', value: fast.toExponential(2) },
        { label: 'speed-up', value: `${formatNumber(direct / fast)}×` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab2}
            axis="x"
            value={values.p}
            onChange={(v) => set({ p: Math.round(v) })}
            min={2}
            max={22}
            step={1}
            label="N"
          />
        }
      />
    </FigureFrame>
  )
}
