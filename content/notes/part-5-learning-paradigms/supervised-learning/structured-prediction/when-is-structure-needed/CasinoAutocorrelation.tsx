import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { autocorrelation } from 'omai-engine/sampling'
import { toFlat } from 'omai-engine/tensor'

const LAGS = Array.from({ length: 30 }, (_, i) => i + 1)
const ROLLS = 20000
const FACES = [1, 2, 3, 4, 5, 6]

/** An axis range that only grows (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Auto-correlation of the faces rolled in the occasionally dishonest casino: exact, from the two-state switching model,
 * against the sample auto-correlation of one simulated run. It decays geometrically at rate 1 − 2pₛ.
 */
export function CasinoAutocorrelation() {
  const t = useTokens()
  const { values, set } = useParams({ switchP: 0.05, loadedP: 0.5, face: 1 })
  const { switchP, loadedP, face } = values

  const r = useMemo(() => {
    const loaded = FACES.map((f) => (f === face ? loadedP : (1 - loadedP) / 5))
    const meanF = 3.5
    const meanL = FACES.reduce((s, f, i) => s + f * loaded[i], 0)
    const varF = 35 / 12
    const varL = FACES.reduce((s, f, i) => s + f * f * loaded[i], 0) - meanL * meanL
    // Faces are conditionally independent given the dice, so only the switching of the mean correlates them.
    const between = (meanF - meanL) ** 2 / 4
    const ratio = between / ((varF + varL) / 2 + between)
    const decay = 1 - 2 * switchP
    const exact = LAGS.map((n) => ratio * decay ** n)

    // One simulated run of the casino, for the sample auto-correlation.
    const g = new Generator(3)
    const switches = toFlat(g.uniform([ROLLS]))
    const draws = toFlat(g.uniform([ROLLS]))
    const cumulative = loaded.map((_, i) => loaded.slice(0, i + 1).reduce((a, b) => a + b, 0))
    const rolls: number[] = []
    let isLoaded = false
    for (let i = 0; i < ROLLS; i++) {
      if (i > 0 && switches[i] < switchP) isLoaded = !isLoaded
      const u = draws[i]
      rolls.push(isLoaded ? (FACES[cumulative.findIndex((c) => u < c)] ?? 6) : 1 + Math.floor(6 * u))
    }
    const acf = toFlat(autocorrelation(rolls))
    const sample = LAGS.map((n) => acf[n])
    const forgotten = LAGS.find((n) => exact[n - 1] < 0.01)
    return { exact, sample, decay, forgotten }
  }, [switchP, loadedP, face])

  const yRange = useHeldRange(niceRange(padRange(extentOf([...r.exact, ...r.sample]) ?? [0, 1], 0.04)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'exact', x: LAGS, y: r.exact, colour: t.tab0, width: 2 }]),
          points([{ name: 'one simulated run', x: LAGS, y: r.sample, colour: t.tab1 }]),
        ],
        { figure: fig, x: { label: 'lag n', limits: [1, 30] }, y: { label: 'auto-correlation', limits: yRange } },
      ),
    [r, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How fast the casino forgets"
      caption="The auto-correlation of the rolled faces at lag n, for a casino that switches between a fair die and one loaded towards a chosen face. The faces are independent given which die is in use, so all of their correlation comes from the die persisting: it is a fixed fraction of the die's own correlation (1 − 2pₛ)ⁿ. Rare switching gives slow decay and long-range dependence; frequent switching gives almost none. A loaded face near the middle, 3 or 4, barely changes the mean face, so the linear correlation is small even when the die persists."
      controls={
        <>
          <NumberField
            label="switching probability pₛ"
            value={switchP}
            onChange={(v) => set({ switchP: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="probability of the loaded face"
            value={loadedP}
            onChange={(v) => set({ loadedP: v })}
            min={0.17}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="loaded face"
            value={face}
            onChange={(v) => set({ face: v })}
            min={1}
            max={6}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'lag-1 correlation', value: formatNumber(r.exact[0]) },
        { label: 'decay per lag 1 − 2pₛ', value: formatNumber(r.decay) },
        { label: 'first lag below 0.01', value: r.forgotten ?? '> 30' },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
