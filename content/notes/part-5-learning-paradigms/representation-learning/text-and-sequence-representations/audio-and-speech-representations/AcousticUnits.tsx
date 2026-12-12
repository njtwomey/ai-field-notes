import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { PHONES, SILENCE } from '../_shared/speech'
import type { FeatureKind, UnitsInput, UnitsResult } from '../_shared/units.stage'

const FEATURES: { value: FeatureKind; label: string }[] = [
  { value: 'logmel', label: 'log-mel spectrum (40 numbers)' },
  { value: 'mfcc', label: 'MFCC (13 numbers)' },
  { value: 'mfcc-cmn', label: 'MFCC minus the utterance mean' },
]

/** Phone names as drawn: silence as an underscore. */
const phoneName = (p: number) => (p === SILENCE ? '_' : (PHONES[p] ?? '?'))

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Discrete units from k-means on frames of synthetic speech, HuBERT's first-iteration targets: a held-out utterance's
 * log-mel spectrogram with its true phones and the phones read from its units, and p(phone | unit) for every unit.
 */
export function AcousticUnits() {
  const t = useTokens()
  const { values, set } = useParams({
    clusters: 25,
    features: 'mfcc' as FeatureKind,
    variation: 0.15,
    noise: 0.05,
    seed: 1,
  })
  const { clusters, features, variation, noise, seed } = values

  const stages = useMemo(() => {
    const input: UnitsInput = { clusters, features, variation, noise, seed }
    return [
      contentStage<undefined, UnitsResult>({
        name: 'clustering frames',
        module: 'text-and-sequence-representations/_shared/units',
        fn: 'discreteUnits',
        input: () => input,
      }),
    ]
  }, [clusters, features, variation, noise, seed])
  const job = useJob<UnitsResult>({ stages, inputs: [clusters, features, variation, noise, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const buildSpectrogram = useCallback(
    (fig: Figure) => {
      if (!result) return cartesian([], { figure: fig })
      const { db, truth, decoded } = result.example
      const frames = db[0]?.length ?? 0
      const mid = (s: { start: number; end: number }) => (s.start + s.end - 1) / 2
      // Frames whose unit reads as another phone than the true one.
      const truthAt = Array.from({ length: frames }, (_, j) => truth.find((s) => j >= s.start && j < s.end)?.phone)
      const wrong = decoded.flatMap((s) =>
        Array.from({ length: s.end - s.start }, (_, i) => s.start + i).filter((j) => truthAt[j] !== s.phone),
      )
      const long = decoded.filter((s) => s.end - s.start >= 3)
      return cartesian(
        [
          heatmap(db, {
            x: [0, frames - 1],
            y: [0, db.length - 1],
            ramp: palette.sequential,
            label: 'power (dB)',
            opacity: stale ? 0.5 : 1,
          }),
          points([
            {
              name: 'true phones',
              x: truth.map(mid),
              y: truth.map(() => 43.5),
              labels: truth.map((s) => phoneName(s.phone)),
              labelPosition: 'inside',
              labelColour: t.fg,
              symbol: 'none',
            },
            ...(long.length > 0
              ? [
                  {
                    name: 'phones read from the units',
                    x: long.map(mid),
                    y: long.map(() => -4.5),
                    labels: long.map((s) => phoneName(s.phone)),
                    labelPosition: 'inside' as const,
                    labelColour: t.fg,
                    symbol: 'none',
                  },
                ]
              : []),
            ...(wrong.length > 0
              ? [
                  {
                    name: 'frames read wrongly',
                    x: wrong,
                    y: wrong.map(() => -1.5),
                    colour: t.tab7,
                    size: 4,
                    symbol: 'rect',
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'held-out utterance: true phones above, phones read from its units below',
          x: { label: 'frame (10 ms)', limits: [-0.5, frames - 0.5] },
          y: { label: 'mel band', limits: [-6.5, 45.5] },
        },
      )
    },
    [result, t, stale],
  )

  const buildTable = useCallback(
    (fig: Figure) => {
      if (!result || result.unitPhone.length === 0) return cartesian([], { figure: fig })
      const k = result.unitPhone.length
      // Heatmap rows run bottom-up: put the first phone at the top.
      const rows = [...result.phoneGivenUnit].reverse()
      const rowOf = (p: number) => PHONES.length - 1 - p
      return cartesian(
        [
          heatmap(rows, {
            x: [0, k - 1],
            y: [0, PHONES.length - 1],
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'p(phone | unit)',
            opacity: stale ? 0.5 : 1,
            cellText: (v, row, col) =>
              `unit ${col + 1}, phone ${phoneName(PHONES.length - 1 - row)}: ${formatNumber(v, { digits: 2 })}`,
          }),
          points([
            {
              name: 'phones',
              x: PHONES.map(() => -1.2),
              y: PHONES.map((_, p) => rowOf(p)),
              labels: PHONES.map((_, p) => phoneName(p)),
              labelPosition: 'inside',
              labelColour: t.fg,
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'how each unit splits over the phones (units sorted by their likeliest phone)',
          x: { label: 'unit', limits: [-2, k - 0.5] },
          y: { label: 'phone', limits: [-0.5, PHONES.length - 0.5] },
        },
      )
    },
    [result, t, stale],
  )

  const s = result?.scores
  const f = (x: number | undefined) => (x === undefined ? '—' : formatNumber(x, { digits: 2 }))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Units from clustered frames"
      caption={`Synthetic speech at 8 kHz: eight speakers each say six training and three held-out utterances of twelve phones, drawn from five vowels (a, e, i, o, u: harmonics of the speaker's pitch shaped by three formants), a hiss (s) and silence (_). Speaker variation ${variation} spreads each speaker's formants by up to ${Math.round(100 * variation)}%, pitch by up to ${Math.round(200 * variation)}% and loudness by up to ${formatNumber(30 * variation, { digits: 1 })} dB around a central voice; background noise ${noise}. Every 10 ms frame becomes the chosen features, k-means with ${clusters} centres is fitted on the training frames, and every held-out frame gets the number of its nearest centre, its unit. Top: one held-out utterance's log-mel spectrogram, with the true phones above it, the phones read from its units (each unit read as its likeliest phone; runs of at least 3 frames labelled) below it, and red marks on frames read wrongly. Bottom: the share of each unit's held-out frames that belong to each phone.${stale ? ' (Clustering.)' : ''}${job.phase === 'error' ? ` (Clustering failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="units (k-means centres)"
            value={clusters}
            onChange={(v) => set({ clusters: v })}
            min={2}
            max={200}
            integer
            ladder={[7, 25, 50, 100]}
          />
          <Select label="features" value={features} options={FEATURES} onChange={(v) => set({ features: v })} />
          <NumberField
            label="speaker variation"
            value={variation}
            onChange={(v) => set({ variation: v })}
            min={0}
            max={0.3}
            step={0.05}
            ladder={[0, 0.15, 0.3]}
          />
          <NumberField
            label="background noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0.05, 0.3, 1]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'phone purity', value: f(s?.phonePurity) },
        { label: 'cluster purity', value: f(s?.clusterPurity) },
        { label: 'phone-normalised mutual information', value: f(s?.pnmi) },
        { label: 'speaker information in the units', value: f(s?.speakerInformation) },
      ]}
    >
      <ResponsiveChart aspect={720 / 260} build={buildSpectrogram} />
      <div className="mt-4">
        <ResponsiveChart aspect={720 / 220} build={buildTable} />
      </div>
    </FigureFrame>
  )
}
