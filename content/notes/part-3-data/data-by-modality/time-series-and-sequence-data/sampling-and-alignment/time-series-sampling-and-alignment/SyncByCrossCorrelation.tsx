import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { armaProcess } from 'omai-engine/datasets'
import { Generator, keyFromPath } from 'omai-engine/random'
import { lfilter } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { ccf } from 'omai-engine/timeseries'

const N = 400
const SHOWN = 120
const MAX_LAG = 30
const PANEL = 200
/** Panel aspects: the page width (720 px) and a narrow column (about 350 px) over the panel height. */
const WIDE = 720 / PANEL
const NARROW = 350 / PANEL
/** The AR(2) coefficients (2r cos 2πf, −r²) of a conjugate pole pair at radius r = 0.95 and f = 0.05 cycles per sample. */
const RADIUS = 0.95
const FREQUENCY = 0.05
const AR = [2 * RADIUS * Math.cos(2 * Math.PI * FREQUENCY), -RADIUS * RADIUS]

/**
 * Sensor A records an AR(2) process x with unit innovations; sensor B records y = [¼, ½, ¼] ∗ x delayed by `delay`
 * samples, plus white noise of sd `noise`. The first delay + 2 samples are dropped so that the filter has a full history.
 */
function coupledPair(seed: number, delay: number, noise: number): { a: number[]; b: number[] } {
  const g = new Generator(keyFromPath(0, 'sync', seed))
  const x = toFlat(armaProcess(g.nextKey(), { ar: AR, n: N + delay + 2 }).data.values)
  const hx = toFlat(lfilter([...Array<number>(delay).fill(0), 0.25, 0.5, 0.25], [1], x))
  const v = toFlat(g.normal([N]))
  const skip = delay + 2
  return { a: x.slice(skip), b: v.map((z, i) => hx[i + skip] + noise * z) }
}

/** Two sensors that record the same process with an unknown delay; the cross-correlation finds it. */
export function SyncByCrossCorrelation() {
  const { values, set } = useParams({ delay: 8, noise: 2, seed: 1 })
  const { delay, noise, seed } = values
  const view = useMemo(() => {
    const { a, b } = coupledPair(seed, delay, noise)
    // r(k) = corr(a_t, b_(t+k)) for k = -MAX_LAG..MAX_LAG: ccf gives lags 0..MAX_LAG of one series against the other.
    const r = [
      ...Array.from(ccf(a, b, MAX_LAG, false))
        .slice(1)
        .reverse(),
      ...ccf(b, a, MAX_LAG, false),
    ]
    const k = r.map((_, i) => i - MAX_LAG)
    const best = k[r.indexOf(Math.max(...r))]
    const ts = Array.from({ length: SHOWN }, (_, i) => i)
    // The second stream moved back by the estimated lag, so its sample t + lag sits at t.
    const aligned = ts.map((t) => (t + best >= 0 && t + best < b.length ? b[t + best] : NaN))
    return { ts, a: a.slice(0, SHOWN), b: b.slice(0, SHOWN), aligned, k, r, best, peak: Math.max(...r) }
  }, [delay, noise, seed])
  const tk = useTokens()
  const buildRaw = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'sensor A', x: view.ts, y: view.a, colour: tk.tab0 },
            { name: 'sensor B', x: view.ts, y: view.b, colour: tk.tab1 },
          ]),
        ],
        { figure: fig, title: 'raw streams', x: { label: 'sample t', limits: [0, SHOWN - 1] }, y: { label: 'value' } },
      ),
    [view, tk],
  )
  const buildCcf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(view.k, {
            name: 'r(k)',
            bins: view.k.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: view.r,
            colour: tk.tab2,
            opacity: 1,
          }),
          referenceLines(
            { x: [{ value: view.best, label: `k = ${view.best}` }] },
            { colour: tk.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          title: 'cross-correlation',
          x: { label: 'lag k (samples)', limits: [-MAX_LAG - 1, MAX_LAG + 1] },
          y: { label: 'r(k)', limits: [-1, 1] },
        },
      ),
    [view, tk],
  )
  const buildAligned = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'sensor A', x: view.ts, y: view.a, colour: tk.tab0 },
            { name: 'sensor B, moved back', x: view.ts, y: view.aligned, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'after alignment',
          x: { label: 'sample t', limits: [0, SHOWN - 1] },
          y: { label: 'value' },
        },
      ),
    [view, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Aligning two streams by cross-correlation"
      caption="Sensor A records a process; sensor B records a smoothed copy of it some samples later, with its own noise. Top: the raw streams, offset in time. Bottom left: their cross-correlation r(k) at each lag k; the peak is the lag at which B best matches A. The smoothing filter adds one sample of delay, so the peak sits at the true delay plus one. Bottom right: B moved back by the estimated lag, on top of A. The signal itself has a standard deviation of about 6. While the noise is no larger than that, the peak stays at the right lag and only its height falls; at several times that size the peak flattens and the estimate wanders."
      controls={
        <>
          <NumberField
            label="true delay (samples)"
            value={delay}
            onChange={(v) => set({ delay: v })}
            min={0}
            max={25}
            integer
            slider={false}
          />
          <NumberField
            label="noise sd of the second sensor"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={40}
            step={0.5}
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
        { label: 'estimated lag', value: `${view.best} samples` },
        { label: 'peak correlation', value: view.peak.toFixed(2) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={WIDE} narrowAspect={NARROW} build={buildRaw} />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={WIDE} narrowAspect={NARROW} build={buildCcf} />
          <ResponsiveChart className="min-w-0" aspect={WIDE} narrowAspect={NARROW} build={buildAligned} />
        </div>
      </div>
    </FigureFrame>
  )
}
