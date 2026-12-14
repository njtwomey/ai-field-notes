import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { REGIME_PERIODS } from '../_shared/regimes'
import type { NeighbourhoodInput, NeighbourhoodResult } from '../_shared/neighbourhood.stage'

/** The anchor step of the neighbourhood drawn on the series. */
const ANCHOR = 300
const SHOWN = 600

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Window embeddings learned by contrasting temporal neighbours on a series that switches between three oscillators:
 * the held-out series with the neighbourhood of one window, and the windows in two dimensions, learned against raw.
 */
export function TemporalNeighbours() {
  const t = useTokens()
  const { values, set } = useParams({ neighbourhood: 16, meanDuration: 100, noise: 0.6, steps: 300, seed: 1 })
  const { neighbourhood, meanDuration, noise, steps, seed } = values
  const colours = [t.tab0, t.tab1, t.tab2]

  const stages = useMemo(() => {
    const input: NeighbourhoodInput = { neighbourhood, meanDuration, noise, steps, seed }
    return [
      contentStage<undefined, NeighbourhoodResult>({
        name: 'training the window encoder',
        module: 'text-and-sequence-representations/_shared/neighbourhood',
        fn: 'neighbourhoodContrast',
        input: () => input,
      }),
    ]
  }, [neighbourhood, meanDuration, noise, steps, seed])
  const job = useJob<NeighbourhoodResult>({ stages, inputs: [neighbourhood, meanDuration, noise, steps, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const buildSeries = useCallback(
    (fig: Figure) => {
      if (!result) return cartesian([], { figure: fig })
      const xs = result.series.map((_, i) => i)
      const lo = Math.max(0, ANCHOR - neighbourhood)
      const hi = Math.min(SHOWN - 1, ANCHOR + neighbourhood)
      return cartesian(
        [
          band([{ x: [lo, hi], lower: [-3, -3], upper: [3, 3], colour: t.muted, opacity: 0.15 }]),
          lines(
            REGIME_PERIODS.map((p, r) => ({
              name: `period ${p}`,
              x: xs,
              // Each regime's stretches, joined across a switch by one shared step so the line stays continuous.
              y: result.series.map((v, i) => (result.regimes[i] === r || result.regimes[i - 1] === r ? v : Number.NaN)),
              colour: colours[r],
              width: 1.5,
              opacity: stale ? 0.4 : 1,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'held-out series; shaded: the windows that count as neighbours of the window at step 300',
          x: { label: 'step', limits: [0, SHOWN - 1] },
          y: { label: 'value', limits: [-3, 3] },
        },
      )
    },
    [result, neighbourhood, t, colours, stale],
  )

  const plane = useCallback(
    (which: 'learnedPlane' | 'rawPlane', title: string) => (fig: Figure) => {
      if (!result) return cartesian([], { figure: fig, aspect: 'equal' })
      const z = result[which]
      const sets = REGIME_PERIODS.flatMap((p, r) => {
        const idx = result.windowRegime.map((x, i) => (x === r ? i : -1)).filter((i) => i >= 0)
        if (idx.length === 0) return []
        return [
          {
            name: `period ${p}`,
            x: idx.map((i) => z[i]?.[0] ?? 0),
            y: idx.map((i) => z[i]?.[1] ?? 0),
            colour: colours[r],
            size: 5,
            opacity: stale ? 0.3 : 0.7,
          },
        ]
      })
      return cartesian([points(sets)], {
        figure: fig,
        title,
        aspect: 'equal',
        x: { label: 'PC 1' },
        y: { label: 'PC 2' },
      })
    },
    [result, colours, stale],
  )
  const buildLearned = useMemo(() => plane('learnedPlane', 'learned window embeddings'), [plane])
  const buildRaw = useMemo(() => plane('rawPlane', 'raw windows of 24 steps'), [plane])

  const a = result?.accuracy
  const f = (x: number | undefined) => (x === undefined ? '—' : formatNumber(x, { digits: 2 }))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Neighbours in time as positive pairs"
      caption={`A series of 6,000 steps switches between sine waves of period 8, 11 and 15 steps (blue, orange, green), each with a fresh random phase at every switch, regimes lasting ${meanDuration} steps on average, plus Gaussian noise of standard deviation ${noise}. Every regime has the same mean and variance. A two-layer encoder maps each window of 24 steps to 8 numbers. It is trained for ${steps} Adam steps on InfoNCE: a window and another starting at most ${neighbourhood} steps away form a positive pair, and the other windows of the batch of 64, drawn at random times, are its negatives. No regime labels are used. Below, every fourth window of a held-out series in its first two principal components, coloured by regime: learned embeddings on the left, the raw windows on the right. Drag the edge of the shaded neighbourhood or set the field.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="neighbourhood (steps)"
            value={neighbourhood}
            onChange={(v) => set({ neighbourhood: v })}
            min={1}
            max={6000}
            integer
            ladder={[2, 16, 128, 512, 4000]}
          />
          <NumberField
            label="mean regime length"
            value={meanDuration}
            onChange={(v) => set({ meanDuration: v })}
            min={10}
            max={1000}
            integer
            ladder={[30, 100, 300]}
          />
          <NumberField
            label="noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={2}
            step={0.1}
            ladder={[0.3, 0.6, 1]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={0}
            max={3000}
            integer
            ladder={[0, 100, 300, 1000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'regime probe, learned', value: f(a?.learned) },
        { label: 'untrained encoder', value: f(a?.untrained) },
        { label: 'raw windows', value: f(a?.raw) },
        { label: 'window mean and spread', value: f(a?.meanStd) },
        { label: 'commonest regime', value: f(a?.majority) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 220}
        build={buildSeries}
        overlay={
          neighbourhood < SHOWN - ANCHOR ? (
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={ANCHOR + neighbourhood}
              onChange={(x) => set({ neighbourhood: Math.max(1, Math.round(x) - ANCHOR) })}
              min={ANCHOR + 1}
              max={SHOWN - 1}
              step={1}
              label="neighbourhood edge"
            />
          ) : null
        }
      />
      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildLearned} />
        <ResponsiveChart className="min-w-0" square build={buildRaw} />
      </div>
    </FigureFrame>
  )
}
