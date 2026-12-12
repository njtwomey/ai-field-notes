import { useCallback, useMemo } from 'react'
import { band, cartesian, histogram, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { armaProcess, seasonalSeries } from 'omai-engine/datasets'
import { ndtri } from 'omai-engine/numerics/special'
import { keyFromPath } from 'omai-engine/random'
import { periodogram, rollingMeanStd } from 'omai-engine/signal'
import { brownianMotion } from 'omai-engine/stochastic'
import { item, std, toFlat } from 'omai-engine/tensor'
import { acf as sampleAcf } from 'omai-engine/timeseries'

const N = 240
const MAX_LAG = 36
const PANEL = 210
/** Panel aspects: the page width (720 px) and a narrow column (about 350 px) over the panel height. */
const WIDE = 720 / PANEL
const NARROW = 350 / PANEL

const KINDS = [
  { value: 'seasonal', label: 'season of period 12 with a trend' },
  { value: 'persistent', label: 'AR(1), φ = 0.9' },
  { value: 'alternating', label: 'AR(1), φ = −0.6' },
  { value: 'walk', label: 'random walk' },
  { value: 'noise', label: 'white noise' },
] as const
type Kind = (typeof KINDS)[number]['value']

const STEPS = Array.from({ length: N }, (_, i) => i)
// The white-noise band z / √n at the 95% level.
const Z95 = item(ndtri(0.975))

const GENERATE: Record<Kind, (seed: string) => number[]> = {
  seasonal: (seed) =>
    toFlat(
      generate(seasonalSeries, {
        knobs: { n: N, period: 12, harmonics: 1, amplitude: 1.5, trend: 0.01, noise: 0.6, phi: 0 },
        key: keyFromPath(0, seed),
      }).data.values,
    ),
  persistent: (seed) => toFlat(armaProcess(keyFromPath(0, seed), { n: N, ar: [0.9] }).data.values),
  alternating: (seed) => toFlat(armaProcess(keyFromPath(0, seed), { n: N, ar: [-0.6] }).data.values),
  // A Gaussian random walk from 0 with unit steps: Brownian motion read at the whole time steps.
  walk: (seed) => toFlat(brownianMotion(keyFromPath(0, seed), STEPS).values),
  noise: (seed) => toFlat(armaProcess(keyFromPath(0, seed), { n: N, ar: [0] }).data.values),
}

/** One series and three families of features computed from it: rolling statistics, autocorrelations and a spectrum. */
export function SeriesFeatures() {
  const { values, set } = useParams({ kind: 'seasonal' as Kind, window: 12, seed: 1 })
  const { kind, window, seed } = values
  const view = useMemo(() => {
    const y = GENERATE[kind](`series-features/${kind}/${seed}`)
    const t = y.map((_, i) => i)
    // Trailing statistics: the value at t summarises y[t - m + 1 .. t], so it uses no future values.
    const rolling = rollingMeanStd(y, window)
    const m = [...Array<number>(window - 1).fill(NaN), ...rolling.mean]
    const s = [...Array<number>(window - 1).fill(NaN), ...rolling.std]
    const rho = Array.from(sampleAcf(y, MAX_LAG).acf)
    const spectrum = periodogram(y)
    const f = toFlat(spectrum.frequencies).slice(1)
    const power = toFlat(spectrum.values).slice(1)
    const peak = f[power.indexOf(Math.max(...power))]
    return {
      t,
      y,
      m,
      lower: m.map((v, i) => v - s[i]),
      upper: m.map((v, i) => v + s[i]),
      lags: rho.map((_, k) => k),
      rho,
      band: Z95 / Math.sqrt(y.length),
      f,
      power,
      peak,
      sd: item(std(y)),
    }
  }, [kind, window, seed])
  const t = useTokens()
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'rolling mean ± sd',
              x: view.t,
              lower: view.lower,
              upper: view.upper,
              colour: t.tab1,
              opacity: 0.2,
            },
          ]),
          lines([
            { name: 'series', x: view.t, y: view.y, colour: t.tab0, width: 1 },
            { name: 'rolling mean', x: view.t, y: view.m, colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'series and rolling statistics',
          x: { label: 'time t', limits: [0, N] },
          y: { label: 'y' },
        },
      ),
    [view, t],
  )
  const buildAcf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(view.lags, {
            name: 'autocorrelation',
            bins: view.lags.flatMap((k) => [k - 0.3, k + 0.3]),
            weights: view.rho,
            colour: t.tab2,
            opacity: 1,
          }),
          referenceLines({ y: [view.band, -view.band] }, { colour: t.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          title: 'autocorrelation',
          x: { label: 'lag k', limits: [-0.5, MAX_LAG + 0.5] },
          y: { label: 'autocorrelation', limits: [-1, 1] },
        },
      ),
    [view, t],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'power', x: view.f, y: view.power, colour: t.tab3 }])], {
        figure: fig,
        title: 'periodogram',
        x: { label: 'frequency (cycles per step)', limits: [0, 0.5] },
        y: { label: 'power' },
      }),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Features of a series"
      caption="Top: the series with its trailing rolling mean and a band of one rolling standard deviation over the last m steps. Bottom left: the sample autocorrelation at lags 0 to 36, with the band outside which a lag's autocorrelation is significant for white noise. Bottom right: the periodogram. A season shows as a peak in the autocorrelation at its period and a spike in the spectrum at its frequency; a persistent series has slowly decaying autocorrelations and power at low frequencies; an alternating series has autocorrelations that change sign and power at high frequencies; white noise has neither. The readouts are the kind of numbers a feature vector holds."
      controls={
        <>
          <Select label="series" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="rolling window m"
            value={window}
            onChange={(v) => set({ window: v })}
            min={2}
            max={60}
            integer
            ladder={[6, 12, 24]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'lag-1 autocorrelation', value: formatNumber(view.rho[1]) },
        { label: 'dominant period', value: `${formatNumber(1 / view.peak)} steps` },
        { label: 'standard deviation', value: formatNumber(view.sd) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={WIDE} narrowAspect={NARROW} build={buildSeries} />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={WIDE} narrowAspect={NARROW} build={buildAcf} />
          <ResponsiveChart className="min-w-0" aspect={WIDE} narrowAspect={NARROW} build={buildSpectrum} />
        </div>
      </div>
    </FigureFrame>
  )
}
