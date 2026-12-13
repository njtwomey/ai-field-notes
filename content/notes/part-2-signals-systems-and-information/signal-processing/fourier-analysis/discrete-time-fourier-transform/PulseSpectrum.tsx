import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const OMEGA = toFlat(linspace(-3 * Math.PI, 3 * Math.PI, 1801))
const OMEGA_PI = OMEGA.map((w) => w / Math.PI)

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * The DTFT of a length-L rectangular pulse, |sin(ωL/2) / sin(ω/2)|, over three periods. It repeats every 2π, and its
 * main lobe narrows as the pulse lengthens.
 */
export function PulseSpectrum() {
  const tk = useTokens()
  const { values, set } = useParams({ length: 8 })

  const magnitude = useMemo(() => {
    const L = values.length
    return OMEGA.map((w) => {
      const s = Math.sin(w / 2)
      // At multiples of 2π the ratio tends to L.
      return Math.abs(s) < 1e-9 ? L : Math.abs(Math.sin((w * L) / 2) / s)
    })
  }, [values.length])

  const yRange = useHeld([0, ...magnitude])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$|X(e^{i\\omega})|$', x: OMEGA_PI, y: magnitude, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: '$\\omega / \\pi$', limits: [-3, 3] },
        y: { label: 'magnitude', limits: yRange },
      }),
    [magnitude, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The DTFT of a pulse"
      caption="A rectangular pulse of $L$ ones has DTFT magnitude $|\sin(\omega L/2) / \sin(\omega/2)|$, the Dirichlet kernel. The pattern repeats every $2\pi$, because $e^{i\omega n}$ does. The peak height equals $L$, and the first nulls sit at $\omega = \pm 2\pi/L$: a longer pulse gives a narrower spectrum."
      controls={
        <NumberField
          label="pulse length $L$"
          value={values.length}
          onChange={(v) => set({ length: v })}
          min={1}
          max={32}
          step={1}
          integer
          format={(v) => String(v)}
        />
      }
      readouts={[
        { label: 'peak $|X(e^{i0})| = L$', value: values.length },
        { label: 'first null at $\\omega/\\pi$', value: formatNumber(2 / values.length) },
      ]}
    >
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
