import { useCallback, useMemo } from 'react'
import { cartesian, lines, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { populationStabilityIndex } from 'omai-engine/learn'
import { chdtrc, kolmogorov } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ecdf } from 'omai-engine/stats'
import { abs, argmax, item, linspace, sub, toFlat } from 'omai-engine/tensor'
import { plotAspect } from '../../../_shared/figure-helpers'

const BINS = 10
const GRID = Array.from(toFlat(linspace(-4, 4, 161)))

export function DriftTests() {
  const t = useTokens()
  const { values, set } = useParams({ shift: 0.1, scale: 1, n: 1000, seed: 1 })

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, values.seed))
    const ref = toFlat(g.normal([values.n]))
    const cur = toFlat(g.normal([values.n], values.shift, values.scale))
    const F = ecdf(ref)
    const G = ecdf(cur)
    // Two-sample KS statistic: largest gap between the empirical cdfs, checked at every sample point.
    const pooled = [...ref, ...cur]
    const at = pooled[item(argmax(abs(sub(F.evaluate(pooled), G.evaluate(pooled)))))]
    const [fAt, gAt] = [item(F.evaluate([at])), item(G.evaluate([at]))]
    const d = Math.abs(fAt - gAt)
    const ne = (values.n * values.n) / (values.n + values.n)
    // Asymptotic Kolmogorov tail P(K > sqrt(ne) D).
    const pKs = item(kolmogorov(Math.sqrt(ne) * d))
    // PSI on the reference sample's deciles, so each expected share is 1/10; empty bins count as half a value.
    const psi = populationStabilityIndex(ref, cur, { nBins: BINS, eps: 0.5 / values.n }).psi
    const pPsi = item(chdtrc(BINS - 1, psi / (2 / values.n)))
    const refCdf = Array.from(toFlat(F.evaluate(GRID)))
    const curCdf = Array.from(toFlat(G.evaluate(GRID)))
    return { d, pKs, psi, pPsi, refCdf, curCdf, at, fAt, gAt }
  }, [values.shift, values.scale, values.n, values.seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'reference', x: GRID, y: r.refCdf, colour: t.tab0 },
            { name: 'current', x: GRID, y: r.curCdf, colour: t.tab1 },
          ]),
          vectorField([{ from: [r.at, r.fAt], to: [r.at, r.gAt], magnitude: 1 }], { colour: t.fg, width: 2, head: 10 }),
        ],
        {
          figure: fig,
          x: { label: 'feature value', limits: [-4, 4] },
          y: { label: 'empirical cdf', limits: [0, 1] },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two-sample tests on one feature"
      purpose="Shift and rescale the current window and compare the Kolmogorov–Smirnov test with the population stability index as the window grows."
      controls={
        <>
          <NumberField
            label="mean shift μ"
            value={values.shift}
            onChange={(v) => set({ shift: v })}
            min={-1}
            max={1}
            step={0.01}
          />
          <NumberField
            label="scale σ"
            value={values.scale}
            onChange={(v) => set({ scale: v })}
            min={0.5}
            max={2}
            step={0.01}
          />
          <NumberField
            label="window size n (each)"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={5000}
            step={50}
            integer
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'KS D', value: formatNumber(r.d) },
        { label: 'KS p-value', value: formatNumber(r.pKs) },
        { label: 'PSI (10 bins)', value: formatNumber(r.psi) },
        { label: 'PSI χ² p-value', value: formatNumber(r.pPsi) },
      ]}
      caption="Empirical cdfs of a reference window drawn from N(0, 1) and a current window drawn from N(μ, σ²). The KS statistic D is the largest vertical gap, marked by the arrow. With large windows, both tests flag shifts too small to matter, while the PSI rule of thumb of 0.1 stays silent; with small windows, a real shift can pass unnoticed."
    >
      <ResponsiveChart aspect={plotAspect(300)} narrowAspect={1.6} build={build} />
    </FigureFrame>
  )
}
