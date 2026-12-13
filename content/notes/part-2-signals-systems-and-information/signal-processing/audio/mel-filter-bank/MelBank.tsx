import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { melFilterBank, type MelNorm } from '../_shared/audio'

const FS = 16000
const NFFT = 512
const NORMS: { value: MelNorm; label: string }[] = [
  { value: 'htk', label: 'HTK (peak 1)' },
  { value: 'slaney', label: 'Slaney (unit area)' },
]

/** Palette slot k of the site's categorical colours. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Triangular filters with edges equally spaced in mel, in the HTK (peak 1) or Slaney (unit area) normalisation. */
export function MelBank() {
  const tk = useTokens()
  const { values, set } = useParams({ count: 20, fMax: 8000, norm: 'htk' as MelNorm })

  const r = useMemo(
    () => melFilterBank(values.count, NFFT, FS, 0, values.fMax, values.norm),
    [values.count, values.fMax, values.norm],
  )
  const yRange = useHeld([0, ...r.filters.flat()])

  const build = useCallback(
    (fig: Figure) => {
      // Draw every filter muted, and a few highlighted ones in colour so their shapes read clearly.
      const highlight = [0, Math.floor(values.count / 2), values.count - 1]
      const muted: Curve[] = []
      const coloured: Curve[] = []
      r.filters.forEach((w, m) => {
        const slot = highlight.indexOf(m)
        if (slot >= 0) coloured.push({ name: `filter ${m + 1}`, x: r.bins, y: w, colour: slotColour(tk, slot) })
        else muted.push({ name: 'other filters', x: r.bins, y: w, colour: tk.muted, width: 1, opacity: 0.7 })
      })
      return cartesian([lines([...muted, ...coloured])], {
        figure: fig,
        x: { label: 'frequency (Hz)', limits: [0, FS / 2] },
        y: { label: 'weight', limits: yRange },
      })
    },
    [r, values.count, yRange, tk],
  )

  const centre = (m: number) => r.edges[m + 1]
  const width = (m: number) => r.edges[m + 2] - r.edges[m]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A mel filter bank"
      caption="Triangular filters at 16 kHz with a 512-point FFT, edges equally spaced in mel between 0 Hz and the top frequency. Each filter rises from the previous filter's centre to its own and falls to the next one's, so neighbours overlap by half. Low filters are narrow and closely spaced; high ones wide. HTK normalisation gives every filter a peak of 1, so wide filters collect more energy; Slaney normalisation scales each to unit area, so every filter has equal weight for white noise. With many filters, the lowest ones may cover fewer than one FFT bin."
      controls={
        <>
          <NumberField
            label="number of filters"
            value={values.count}
            onChange={(v) => set({ count: v })}
            min={4}
            max={80}
            step={1}
            integer
          />
          <NumberField
            label="top frequency (Hz)"
            value={values.fMax}
            onChange={(v) => set({ fMax: v })}
            min={2000}
            max={8000}
            step={250}
            integer
          />
          <Select
            width="auto"
            label="normalisation"
            value={values.norm}
            options={NORMS}
            onChange={(v) => set({ norm: v })}
          />
        </>
      }
      readouts={[
        { label: 'first centre', value: `${formatNumber(centre(0))} Hz` },
        { label: 'first width', value: `${formatNumber(width(0))} Hz` },
        { label: 'last centre', value: `${formatNumber(centre(values.count - 1))} Hz` },
        { label: 'last width', value: `${formatNumber(width(values.count - 1))} Hz` },
        { label: 'FFT bin spacing', value: `${formatNumber(FS / NFFT)} Hz` },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
