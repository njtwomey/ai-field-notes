import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { countZeroCrossings, emd, whiteNoise, type StopRule } from '../_shared/emd'
import { magnitudeSpectrum } from '../_shared/tf'

const N = 1024
const IMFS = 6
const BINS = 36
// Log₂ frequency from 2⁻⁹ to 2⁻¹ cycles per sample.
const LOG_LO = -9
const LOG_HI = -1

type RuleName = 'fixed' | 'pyemd'
const RULES: Record<RuleName, StopRule> = { fixed: { kind: 'fixed', sifts: 10 }, pyemd: { kind: 'pyemd' } }

const RULE_OPTIONS: { value: RuleName; label: string }[] = [
  { value: 'fixed', label: '10 sifts' },
  { value: 'pyemd', label: 'PyEMD default' },
]

/** The palette colour of slot k. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** The whole decades that cover the positive values. */
function decades(v: readonly number[]): Range {
  const [lo, hi] = extentOf(v.filter((x) => x > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

/** A range that only grows: the union of every range it has been given. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * EMD of white noise, averaged over realisations: the IMFs' spectra are copies of one band-pass shape, each shifted
 * down by an octave, and their zero-crossing counts halve from one IMF to the next.
 */
export function NoiseFilterBank() {
  const tokens = useTokens()
  const { values, set } = useParams({ realisations: 20, ruleName: 'fixed' as RuleName })

  const r = useMemo(() => {
    const psd = Array.from({ length: IMFS }, () => new Array<number>(BINS).fill(0))
    const counts = Array.from({ length: IMFS }, () => new Array<number>(BINS).fill(0))
    const zeros = new Array<number>(IMFS).fill(0)
    const seen = new Array<number>(IMFS).fill(0)
    for (const w of whiteNoise(values.realisations, N, 11)) {
      const d = emd(w, { rule: RULES[values.ruleName], maxImfs: IMFS })
      d.imfs.forEach((c, j) => {
        zeros[j] += countZeroCrossings(c)
        seen[j]++
        const mag = magnitudeSpectrum(c)
        for (let k = 1; k < mag.length; k++) {
          const b = Math.floor(((Math.log2(k / N) - LOG_LO) / (LOG_HI - LOG_LO)) * BINS)
          if (b < 0 || b >= BINS) continue
          psd[j][b] += (mag[k] * mag[k]) / N
          counts[j][b]++
        }
      })
    }
    // Only bins that hold at least one DFT frequency; the lowest octaves have fewer DFT bins than plot bins.
    const used = counts[0].flatMap((c, b) => (c > 0 ? [b] : []))
    const x = used.map((b) => LOG_LO + ((b + 0.5) * (LOG_HI - LOG_LO)) / BINS)
    const series = psd.map((row, j) => ({
      name: `IMF ${j + 1}`,
      x,
      y: used.map((b) => Math.max(row[b] / Math.max(counts[j][b], 1), 1e-4)),
      slot: j,
    }))
    const meanZeros = zeros.map((z, j) => z / Math.max(seen[j], 1))
    return { series, meanZeros }
  }, [values.realisations, values.ruleName])

  const ratios = r.meanZeros.slice(0, -1).map((z, j) => z / r.meanZeros[j + 1])
  const powerRange = useHeldRange(decades(r.series.flatMap((s) => s.y)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(r.series.map(({ slot, ...s }) => ({ ...s, colour: slotColour(tokens, slot) })))], {
        figure: fig,
        x: { label: 'log₂ frequency (cycles/sample)', limits: [LOG_LO, LOG_HI] },
        y: { label: 'power', scale: 'log', limits: powerRange },
      }),
    [r, powerRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EMD of white noise is a dyadic filter bank"
      caption="Average power spectra of the first six IMFs of white Gaussian noise (1,024 samples), on a log-frequency axis. Each IMF after the first is a band-pass filter of the same shape as the one before, one octave lower. The readout gives the mean number of zero crossings of each IMF and the ratio between neighbours, which stays close to 2. The first IMF is a high-pass filter, since nothing lies above it."
      controls={
        <>
          <NumberField
            label="noise realisations"
            value={values.realisations}
            onChange={(v) => set({ realisations: v })}
            min={5}
            max={60}
            step={5}
            integer
          />
          <Choice
            label="stopping rule"
            value={values.ruleName}
            onChange={(v) => set({ ruleName: v })}
            options={RULE_OPTIONS}
          />
        </>
      }
      readouts={[
        { label: 'mean zero crossings', value: r.meanZeros.map((z) => z.toFixed(0)).join(', ') },
        { label: 'ratios', value: ratios.map((q) => q.toFixed(2)).join(', ') },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
