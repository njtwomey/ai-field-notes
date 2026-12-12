import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { BiEncoderInput, BiEncoderResult } from '../_shared/bi-encoder.stage'

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A bag-of-words bi-encoder trained contrastively on query-passage pairs whose wording differs, against BM25 and the
 * reciprocal rank fusion of both: recall at 1 on held-out pairs as training proceeds.
 */
export function DenseVersusLexical() {
  const t = useTokens()
  const { values, set } = useParams({ shared: 0.3, batch: 32, temperature: 0.05, steps: 300, seed: 1 })
  const { shared, batch, temperature, steps, seed } = values

  const stages = useMemo(() => {
    const input: BiEncoderInput = { shared, batch, temperature, steps, seed }
    return [
      contentStage<undefined, BiEncoderResult>({
        name: 'training the bi-encoder',
        module: 'text-and-sequence-representations/_shared/bi-encoder',
        fn: 'trainBiEncoder',
        input: () => input,
      }),
    ]
  }, [shared, batch, temperature, steps, seed])
  const job = useJob<BiEncoderResult>({ stages, inputs: [shared, batch, temperature, steps, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const last = result?.checkpoints.at(-1)

  const build = useCallback(
    (fig: Figure) => {
      const cps = result?.checkpoints ?? []
      const xs = cps.map((c) => c.step)
      const end = Math.max(1, xs.at(-1) ?? 1)
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: 'dense bi-encoder', x: xs, y: cps.map((c) => c.dense.recall1), colour: t.tab0, width: 2, opacity },
            { name: 'fused with BM25', x: xs, y: cps.map((c) => c.hybrid.recall1), colour: t.tab1, width: 2, opacity },
            {
              name: 'BM25',
              x: result ? [0, end] : [],
              y: result ? [result.bm25.recall1, result.bm25.recall1] : [],
              colour: t.muted,
              width: 2,
              dash: [5, 4],
              opacity,
            },
          ]),
          ...(cps.length > 0
            ? [points([{ x: xs, y: cps.map((c) => c.dense.recall1), colour: t.tab0, size: 5, opacity }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, end] },
          y: { label: 'recall at 1 on 300 held-out queries', limits: [0, 1] },
        },
      )
    },
    [result, t, stale],
  )

  const pct = (x: number | undefined) => (x === undefined ? '—' : formatNumber(x, { digits: 2 }))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning to match paraphrases"
      caption={`Passages of six concepts from one of 8 topics, each query naming three of its passage's concepts. A concept has one spelling in passages and another in queries, except a fraction ${formatNumber(shared, { digits: 2 })} of concepts spelt the same in both. BM25 (grey, dashed) can only match the shared spellings. The bi-encoder averages learned 32-dimensional word vectors and applies one linear layer to queries and passages alike; it is trained by Adam on InfoNCE with in-batch negatives (batch ${batch}, temperature ${temperature}) over 1,500 training pairs and learns which spellings name the same concept. Orange fuses the bi-encoder's ranking with BM25's by reciprocal rank fusion. All three rank the 300 passages of held-out pairs for each held-out query.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="shared spellings"
            value={shared}
            onChange={(v) => set({ shared: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.3, 0.6, 1]}
          />
          <NumberField
            label="batch size"
            value={batch}
            onChange={(v) => set({ batch: v })}
            min={2}
            max={128}
            integer
            ladder={[8, 32, 64, 128]}
          />
          <NumberField
            label="temperature"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.005}
            max={2}
            log
            ladder={[0.01, 0.05, 0.2, 1]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={0}
            max={2000}
            integer
            ladder={[100, 300, 800]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'recall@1 bi-encoder', value: pct(last?.dense.recall1) },
        { label: 'recall@1 BM25', value: pct(result?.bm25.recall1) },
        { label: 'recall@1 fused', value: pct(last?.hybrid.recall1) },
        { label: 'recall@10 bi-encoder', value: pct(last?.dense.recall10) },
        { label: 'MRR bi-encoder / BM25', value: `${pct(last?.dense.mrr)} / ${pct(result?.bm25.mrr)}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
