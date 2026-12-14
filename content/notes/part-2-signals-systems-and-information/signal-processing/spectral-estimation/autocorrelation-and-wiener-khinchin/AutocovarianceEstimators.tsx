import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arProcess, autocovariance } from '../_shared/spectra'

/**
 * Biased and unbiased autocovariance estimates of an AR(1) process against the true r[m] = a^{|m|}/(1 − a²). The
 * unbiased estimator is right on average but its variance explodes at lags near N.
 */
export function AutocovarianceEstimators() {
  const tk = useTokens()
  const { values, set } = useParams({ a: 0.8, n: 200, seed: 1 })
  const { a, n, seed } = values
  const maxLag = n - 1

  const r = useMemo(() => {
    const x = arProcess([a], n, seed)
    const biased = autocovariance(x, maxLag)
    const unbiased = biased.map((v, m) => (v * n) / (n - m))
    const truth = biased.map((_, m) => a ** m / (1 - a * a))
    return { lags: biased.map((_, m) => m), biased, unbiased, truth }
  }, [a, n, seed, maxLag])

  const r0 = 1 / (1 - a * a)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unbiased (divide by $N - m$)', x: r.lags, y: r.unbiased, colour: tk.tab2 },
            { name: 'biased (divide by $N$)', x: r.lags, y: r.biased, colour: tk.tab0 },
            { name: 'true $r[m]$', x: r.lags, y: r.truth, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'lag $m$', limits: [0, maxLag] },
          y: { label: 'autocovariance', limits: [-2 * r0, 2 * r0] },
        },
      ),
    [r, maxLag, r0, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Biased against unbiased autocovariance"
      caption="Sample autocovariances of $N$ samples of an AR(1) process $x[n] = a\,x[n-1] + e[n]$, with the true $r[m] = a^m / (1 - a^2)$ dashed. The unbiased estimator divides each lag's sum by the $N - m$ terms in it; at large lags it averages only a handful of products and swings wildly. The biased estimator divides by $N$, shrinking large lags towards zero; it is positive semidefinite and its transform is the periodogram."
      controls={
        <>
          <NumberField
            label="AR coefficient $a$"
            value={a}
            onChange={(v) => set({ a: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="samples $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={1000}
            step={50}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'true $r[0] = 1/(1 - a^2)$', value: formatNumber(r0) },
        { label: 'true $S(0) = 1/(1 - a)^2$', value: formatNumber(1 / (1 - a) ** 2) },
        { label: 'true $S(\\pi) = 1/(1 + a)^2$', value: formatNumber(1 / (1 + a) ** 2) },
      ]}
    >
      <ResponsiveChart aspect={2.4} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
