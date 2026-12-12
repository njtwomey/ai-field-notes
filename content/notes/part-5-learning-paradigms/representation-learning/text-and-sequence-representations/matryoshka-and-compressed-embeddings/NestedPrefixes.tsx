import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { Curve, MatryoshkaInput, MatryoshkaResult } from '../_shared/matryoshka.stage'

const KEPT = [1, 2, 4, 8, 16, 32]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Recall at 1 against bytes per stored vector for an ordinary and a Matryoshka bi-encoder cut to their first m
 * coordinates, and for the Matryoshka vectors stored as 8-bit integers and as sign bits.
 */
export function NestedPrefixes() {
  const t = useTokens()
  const { values, set } = useParams({ kept: 8, steps: 800, seed: 1 })
  const { kept, steps, seed } = values

  const stages = useMemo(() => {
    const input: MatryoshkaInput = { steps, seed }
    return [
      contentStage<undefined, MatryoshkaResult>({
        name: 'training both encoders',
        module: 'text-and-sequence-representations/_shared/matryoshka',
        fn: 'matryoshkaStudy',
        input: () => input,
      }),
    ]
  }, [steps, seed])
  const job = useJob<MatryoshkaResult>({ stages, inputs: [steps, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const k = KEPT.indexOf(kept)

  const build = useCallback(
    (fig: Figure) => {
      if (!result) return cartesian([], { figure: fig })
      const opacity = stale ? 0.4 : 1
      const series: { name: string; c: Curve; colour: string; dash?: number[] }[] = [
        { name: 'ordinary, float32', c: result.ordinary, colour: t.tab0 },
        { name: 'Matryoshka, float32', c: result.matryoshka, colour: t.tab1 },
        { name: 'Matryoshka, int8', c: result.int8, colour: t.tab2 },
        { name: 'Matryoshka, 1 bit', c: result.binary, colour: t.tab3 },
        { name: '1 bit, top 40 rescored', c: result.binaryRescored, colour: t.tab3, dash: [5, 4] },
      ]
      return cartesian(
        [
          lines(
            series.map((s) => ({
              name: s.name,
              x: s.c.bytes,
              y: s.c.recall1,
              colour: s.colour,
              width: 2,
              opacity,
              ...(s.dash ? { dash: s.dash } : {}),
            })),
          ),
          points(series.map((s) => ({ x: s.c.bytes, y: s.c.recall1, colour: s.colour, size: 5, opacity }))),
          ...(k >= 0
            ? [
                points([
                  {
                    name: `${kept} dimension${kept === 1 ? '' : 's'} kept`,
                    x: series.map((s) => s.c.bytes[k] ?? 0),
                    y: series.map((s) => s.c.recall1[k] ?? 0),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 11,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'bytes per stored vector', scale: 'log' },
          y: { label: 'recall at 1 on 300 held-out queries', limits: { kind: 'auto', includeZero: true } },
        },
      )
    },
    [result, t, stale, k, kept],
  )

  const at = (c: Curve | undefined) => (c && k >= 0 ? formatNumber(c.recall1[k] ?? NaN, { digits: 2 }) : '—')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fewer dimensions, fewer bits"
      caption={`Two copies of a 32-dimensional bag-of-words bi-encoder trained for ${steps} Adam steps on the paraphrase corpus of the text embedding models note (30% shared spellings, batch 32, temperature 0.05), from the same seed and batches. The ordinary encoder (blue) minimises InfoNCE on its full vectors. The Matryoshka encoder (orange) minimises the mean of InfoNCE on its first 2, 4, 8, 16 and 32 coordinates. Each curve keeps the first 1, 2, 4, 8, 16 or 32 coordinates and ranks 300 held-out passages per query. Green stores the Matryoshka passages as 8-bit integers with one scale per dimension; yellow keeps one sign bit per coordinate and ranks by Hamming distance; dashed yellow reranks the 40 best by the dot product of the float query with the passages' signs, which needs no float passages. The x axis counts bytes per vector on a log scale. Diamonds mark the chosen number of kept dimensions.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice label="dimensions kept" value={kept} options={KEPT} onChange={(v) => set({ kept: v })} />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={3000}
            integer
            ladder={[300, 800, 1500]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'ordinary, float32', value: at(result?.ordinary) },
        { label: 'Matryoshka, float32', value: at(result?.matryoshka) },
        { label: 'Matryoshka, int8', value: at(result?.int8) },
        { label: 'Matryoshka, 1 bit', value: at(result?.binary) },
        { label: '1 bit, rescored', value: at(result?.binaryRescored) },
        {
          label: 'bytes: float32 / int8 / 1 bit',
          value: `${4 * kept} / ${kept} / ${formatNumber(kept / 8, { digits: 3 })}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
