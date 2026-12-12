import { useCallback, useMemo } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { Generator, keyFromPath } from 'omai-engine/random'
import { tensor, toFlat } from 'omai-engine/tensor'

const N = 120
const TRAIN = 84
const PERIOD = 12
const SERIES = [
  { name: 'large store', level: 1000, amplitude: 200, trend: 4, noise: 40 },
  { name: 'medium store', level: 120, amplitude: 30, trend: -0.3, noise: 8 },
  { name: 'small store', level: 12, amplitude: 4, trend: 0.15, noise: 1.5 },
] as const
const MODES = [
  { value: 'raw', label: 'raw values' },
  { value: 'global', label: 'global: one mean and scale for all series' },
  { value: 'series', label: 'per series: each series by its own training values' },
  { value: 'window', label: 'per window: each window by its own values' },
] as const
type Mode = (typeof MODES)[number]['value']

const column = (values: number[]) => tensor(values.map((v) => [v]))

/** Fit a standard scaler on `fit` and apply it to `apply`. */
function scaled(fit: number[], apply: number[]) {
  return toFlat(
    standardScaler()
      .fit({ x: column(fit) })
      .transform(column(apply)),
  )
}

/**
 * Monthly sales y_t = level + trend · t + amplitude · sin(2πt / 12) + noise · z_t, with z_t standard normal draws seeded
 * by the seed and the store.
 */
function sales(seed: number, k: number): number[] {
  const { level, amplitude, trend, noise } = SERIES[k]
  const z = toFlat(new Generator(keyFromPath(0, 'normalise', seed, k)).normal([N]))
  return z.map((e, t) => level + trend * t + amplitude * Math.sin((2 * Math.PI * t) / PERIOD) + noise * e)
}

/** Three series of very different size, put on one scale in four ways. */
export function NormaliseSeries() {
  const { values, set } = useParams({ mode: 'raw' as Mode, window: 24, seed: 1 })
  const { mode, window, seed } = values
  const raw = useMemo(() => SERIES.map((_, k) => sales(seed, k)), [seed])
  const view = useMemo(() => {
    const t = Array.from({ length: N }, (_, i) => i)
    const transform: Record<Mode, () => number[][]> = {
      raw: () => raw,
      global: () => {
        const pooled = raw.flatMap((y) => y.slice(0, TRAIN))
        return raw.map((y) => scaled(pooled, y))
      },
      series: () => raw.map((y) => scaled(y.slice(0, TRAIN), y)),
      window: () =>
        raw.map((y) => {
          const out: number[] = []
          for (let start = 0; start < N; start += window) {
            const piece = y.slice(start, start + window)
            out.push(...scaled(piece, piece))
          }
          return out
        }),
    }
    const ys = transform[mode]()
    // How far the test stretch leaves the range the training stretch occupied, per series.
    const beyond = ys.map((y) => {
      const train = y.slice(0, TRAIN)
      const [lo, hi] = [Math.min(...train), Math.max(...train)]
      return y.slice(TRAIN).filter((v) => v < lo || v > hi).length / (N - TRAIN)
    })
    return { t, ys, beyond }
  }, [raw, mode, window])
  const tk = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const slots = [tk.tab0, tk.tab1, tk.tab2]
      return cartesian(
        [
          lines(SERIES.map((s, k) => ({ name: s.name, x: view.t, y: view.ys[k], colour: slots[k] }))),
          referenceLines({ x: [{ value: TRAIN, label: 'training | test' }] }, { colour: tk.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: 'month t', limits: [0, N] },
          y: { label: mode === 'raw' ? 'sales' : 'normalised value' },
        },
      )
    },
    [view, mode, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Putting series of different sizes on one scale"
      caption={`Monthly sales of three stores that differ in size by a factor of about a hundred, each with a yearly season and its own trend. The first ${TRAIN} months are the training stretch and the rest the test stretch. Raw, the small stores are flat lines at the bottom. A global standardisation uses one mean and scale for all three and leaves them as different as before. Per-series standardisation, fitted on each series' training stretch, puts all three on one scale; the two stores whose trend keeps rising then leave their training range in the test stretch. Per-window standardisation rescales every window by its own mean and standard deviation, so each window starts from the same scale and level whatever the trend has done; the level and scale it removes must be restored to the forecasts.`}
      controls={
        <>
          <Select label="normalisation" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField
            label="window length L (per window)"
            value={window}
            onChange={(v) => set({ window: v })}
            min={4}
            max={60}
            integer
            ladder={[12, 24, 48]}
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
      readouts={SERIES.map((s, k) => ({
        label: `${s.name}: test months outside the training range`,
        value: `${Math.round(100 * view.beyond[k])}%`,
      }))}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
