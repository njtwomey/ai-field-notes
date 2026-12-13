import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MOTIF, milletRun, type Pooling, T } from '../_shared/millet'

const X_RANGE: [number, number] = [0, T - 1]
const TIME = Array.from({ length: T }, (_, i) => i)

const POOLINGS: { value: Pooling; label: string }[] = [
  { value: 'instance', label: 'Instance' },
  { value: 'attention', label: 'Attention' },
  { value: 'additive', label: 'Additive' },
  { value: 'conjunctive', label: 'Conjunctive' },
]

/**
 * A hand-built two-feature "backbone" and the four MILLET pooling heads applied to it. Nothing is trained: the weights
 * are fixed so that the mechanics of each pooling, and the kind of interpretation it returns, can be compared.
 */
export function MilletPooling() {
  const t = useTokens()
  const { values, set } = useParams({
    pooling: 'conjunctive' as Pooling,
    amplitude: 1.5,
    noise: 0.4,
    pos: 60,
    seed: 3,
    motif: true as boolean,
    distractor: true as boolean,
  })
  const { pooling, amplitude, noise, pos, seed, motif, distractor } = values

  const r = useMemo(
    () => milletRun({ pos, amplitude, noise, seed, motif, distractor }),
    [pos, amplitude, noise, seed, motif, distractor],
  )

  const buildSeries = useCallback(
    (fig: Figure) => {
      const motifIdx = Array.from({ length: MOTIF }, (_, u) => pos + u)
      const burstIdx = Array.from({ length: MOTIF }, (_, u) => r.d + u)
      return cartesian(
        [
          lines([
            { name: 'time series', x: TIME, y: r.x, colour: t.tab0 },
            ...(motif ? [{ name: 'motif', x: motifIdx, y: motifIdx.map((i) => r.x[i]), colour: t.tab1 }] : []),
            ...(distractor
              ? [{ name: 'noise burst', x: burstIdx, y: burstIdx.map((i) => r.x[i]), colour: t.tab2 }]
              : []),
          ]),
        ],
        { figure: fig, x: { label: 'time point', limits: X_RANGE }, y: { label: 'value' } },
      )
    },
    [t, r, pos, motif, distractor],
  )

  const buildScore = useCallback(
    (fig: Figure) => {
      const score = r.series[pooling]
      const name = pooling === 'attention' ? 'attention weight' : 'motif-class score'
      return cartesian(
        [
          lines([
            { name, x: TIME, y: score, colour: t.tab0, area: true },
            { name: 'zero', x: [0, T - 1], y: [0, 0], colour: t.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time point', limits: X_RANGE },
          y: { label: pooling === 'attention' ? 'attention $a_t$' : 'interpretation' },
        },
      )
    },
    [t, r, pooling],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What each MILLET pooling returns as an interpretation"
      controls={
        <>
          <Select label="pooling" value={pooling} options={POOLINGS} onChange={(v) => set({ pooling: v })} />
          <NumberField
            label="motif amplitude"
            value={amplitude}
            onChange={(v) => set({ amplitude: v })}
            min={0.4}
            max={3}
            step={0.1}
          />
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
          <NumberField
            label="motif start"
            value={pos}
            onChange={(v) => set({ pos: v })}
            min={0}
            max={T - MOTIF}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
          <Toggle label="inject motif" value={motif} onChange={(v) => set({ motif: v })} />
          <Toggle label="noise burst" value={distractor} onChange={(v) => set({ distractor: v })} />
        </>
      }
      caption="A series of 240 time points with a 24-point motif (two cycles of a period-12 wave) and, optionally, a burst of noise of similar energy. Drag the motif along the series. A fixed, untrained 'backbone' gives two features per time point: the amplitude of the motif's frequency in a 12-point window, and the window's standard deviation. The classifier head scores the motif class from the first feature; the attention head reads the second, so it fires on anything unusual. Instance returns the classifier's score at every time point, support above zero and refutation below; Additive and Conjunctive return that score weighted by attention, so quiet stretches drop to zero; Attention returns a class-agnostic weight, which also lights up the noise burst. NDCG@24 scores each interpretation's ranking against the true motif positions, as in the MILLET WebTraffic evaluation. The weights are hand-set, so the figure shows mechanics, not the paper's results."
      readouts={POOLINGS.map((o) => ({
        label: `NDCG@24 ${o.label}`,
        value: motif ? formatNumber(r.scores[o.value]) : '–',
      }))}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 220}
          build={buildSeries}
          overlay={
            motif ? (
              <DraggableLine
                axis="x"
                value={pos + MOTIF / 2}
                onChange={(v) => set({ pos: Math.min(T - MOTIF, Math.max(0, Math.round(v - MOTIF / 2))) })}
                min={MOTIF / 2}
                max={T - MOTIF / 2}
                step={1}
                label="motif"
                colour={t.tab1}
              />
            ) : undefined
          }
        />
        <ResponsiveChart aspect={720 / 200} build={buildScore} />
      </div>
    </FigureFrame>
  )
}
