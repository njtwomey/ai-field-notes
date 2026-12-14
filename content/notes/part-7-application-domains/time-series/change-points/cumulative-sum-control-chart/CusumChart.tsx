import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { averageRunLength } from './arl'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { cusumAlgorithm } from 'omai-engine/timeseries'
import { iterate } from 'omai-engine/trace'

const T = 300
const TIMES = Array.from({ length: T }, (_, t) => t + 1)

const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(2))

/** A stream whose mean shifts from 0 to δ, and the one-sided CUSUM statistic tuned to that shift. */
export function CusumChart() {
  const t = useTokens()
  const { values, set } = useParams({ shiftAt: 150, delta: 1, h: 4, seed: 3 })
  const { shiftAt, delta, h, seed } = values
  // Seed 3 shows a clean detection 5 steps after the shift; seed 2 shows a false alarm before it.

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    const x = TIMES.map((s) => (s >= shiftAt ? delta : 0) + item(g.normal([])))
    // Log-likelihood ratio of N(δ, 1) against N(0, 1) is δ(x − δ/2); dividing by δ gives increments x − k, k = δ/2.
    // The engine's upper CUSUM sum with target 0, σ = 1 and allowance k, never reset: Sₙ = max(0, Sₙ₋₁ + xₙ − k).
    const k = delta / 2
    const run = cusumAlgorithm(x, {
      target: 0,
      sigma: 1,
      allowance: k,
      threshold: Number.POSITIVE_INFINITY,
      resetOnAlarm: false,
    })
    const s = Array.from(iterate(run, { maxSteps: T }), (step) => step.state.high).slice(1)
    return { x, s, k }
  }, [shiftAt, delta, seed])

  const alarm = r.s.findIndex((v) => v > h)
  const alarmAt = alarm === -1 ? null : alarm + 1
  const outcome =
    alarmAt === null ? 'no alarm' : alarmAt < shiftAt ? `false alarm at ${alarmAt}` : `alarm at ${alarmAt}`
  const arl0 = averageRunLength(0, r.k, h)
  const arl1 = averageRunLength(delta, r.k, h)
  // The threshold is a level on the statistic's axis, so it is dragged directly.
  // The axis holds the whole statistic: never reset, it climbs at about δ/2 per step after the shift, and a range
  // cut 40 steps after the alarm sent the last third of the series off the top.
  const top = Math.max(h * 1.4, ...r.s) * 1.05

  const yRange = useHeldRange(niceRange(padRange(extentOf([...r.x, 0, delta]) ?? [-1, 1], 0.04)))
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'observations', x: TIMES, y: r.x, colour: t.muted, size: 4 }]),
          lines([
            {
              name: 'true mean',
              x: [1, shiftAt, shiftAt, T],
              y: [0, 0, delta, delta],
              colour: t.tab0,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: '$n$', limits: [1, T] }, y: { label: '$x_n$', limits: yRange } },
      ),
    [r, t, shiftAt, delta, yRange],
  )
  const buildCusum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'CUSUM statistic $S_n$', x: TIMES, y: r.s, colour: t.tab1, width: 2 }]),
          ...(alarmAt === null
            ? []
            : [points([{ name: 'alarm', x: [alarmAt], y: [r.s[alarmAt - 1]], colour: t.fg, size: 9 }])]),
        ],
        { figure: fig, x: { label: '$n$', limits: [1, T] }, y: { label: '$S_n$', limits: [0, Math.ceil(top)] } },
      ),
    [r, t, alarmAt, top],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="CUSUM on a mean shift"
      caption="Top: a stream whose mean jumps from 0 to $\delta$ at the dashed step. Bottom: the one-sided CUSUM statistic $S_n = \max(0, S_{n-1} + x_n - \delta/2)$. Before the shift it hovers near zero, pulled down by the $-\delta/2$ drift; after it, it climbs at about $\delta/2$ per step. Drag the threshold $h$: a lower $h$ detects the shift sooner but raises false alarms before it, as the average run lengths in the readout show."
      controls={
        <>
          <NumberField
            label="shift time"
            value={shiftAt}
            onChange={(v) => set({ shiftAt: v })}
            min={30}
            max={270}
            step={1}
            integer
          />
          <NumberField
            label="shift size $\delta$ (in $\sigma$)"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0.25}
            max={3}
            step={0.05}
          />
          <NumberField label="threshold $h$" value={h} onChange={(v) => set({ h: v })} min={0.5} max={15} step={0.1} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={40} step={1} integer />
        </>
      }
      readouts={[
        { label: 'outcome', value: outcome },
        {
          label: 'detection delay',
          value: alarmAt !== null && alarmAt >= shiftAt ? `${alarmAt - shiftAt} steps` : '—',
        },
        { label: 'ARL before the shift (in control)', value: formatNumber(arl0) },
        { label: 'ARL after the shift', value: formatNumber(arl1) },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildData} />
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.6}
          build={buildCusum}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="y"
              value={h}
              onChange={(v) => set({ h: snap(Math.min(15, Math.max(0.5, v)), 0.1) })}
              min={0.5}
              max={15}
              step={0.1}
              label="h"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
