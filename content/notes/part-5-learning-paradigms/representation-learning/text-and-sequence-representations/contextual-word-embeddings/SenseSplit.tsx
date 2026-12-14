import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { SENSE_TOPICS } from '../_shared/corpora'
import type { ContextualInput, ContextualResult } from '../_shared/contextual.stage'

const WORDS = [...new Set(SENSE_TOPICS.map((t) => t.ambiguous))]
const SENSE_NAMES = (word: string) => SENSE_TOPICS.filter((t) => t.ambiguous === word).map((t) => t.name)

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A tiny masked language model on sentences where "bank" and "bat" each have two senses: the vectors of one word at
 * one layer, and per layer the sense probe, self-similarity and the anisotropy baseline.
 */
export function SenseSplit() {
  const t = useTokens()
  const { values, set } = useParams({
    word: 'bank',
    shown: 2,
    layers: 2,
    dimension: 16,
    contextWords: 2,
    steps: 300,
    seed: 1,
  })
  const { word, layers, dimension, contextWords, steps, seed } = values
  const shown = Math.min(values.shown, layers)

  const stages = useMemo(() => {
    const input: ContextualInput = { layers, dimension, steps, contextWords, seed }
    return [
      contentStage<undefined, ContextualResult>({
        name: 'training the masked language model',
        module: 'text-and-sequence-representations/_shared/contextual',
        fn: 'contextualEmbeddings',
        input: () => input,
      }),
    ]
  }, [layers, dimension, steps, contextWords, seed])
  const job = useJob<ContextualResult>({ stages, inputs: [layers, dimension, steps, contextWords, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const w = result ? result.words.indexOf(word) : -1
  const perLayer = w >= 0 && result ? result.perWord[w] : undefined
  const at = perLayer?.[Math.min(shown, perLayer.length - 1)]
  const senses = w >= 0 && result ? (result.senses[w] ?? []) : []
  const names = SENSE_NAMES(word)

  const buildPlane = useCallback(
    (fig: Figure) => {
      if (!at) return cartesian([], { figure: fig, aspect: 'equal' })
      const colours = [t.tab0, t.tab1]
      const sets = [0, 1].flatMap((s) => {
        const idx = senses.map((x, i) => (x === s ? i : -1)).filter((i) => i >= 0)
        if (idx.length === 0) return []
        return [
          {
            name: `${word} (${names[s]})`,
            x: idx.map((i) => at.plane[i]?.[0] ?? 0),
            y: idx.map((i) => at.plane[i]?.[1] ?? 0),
            colour: colours[s],
            size: 7,
            opacity: stale ? 0.35 : 0.75,
          },
        ]
      })
      const flat = shown === 0
      return cartesian([points(sets)], {
        figure: fig,
        title: flat
          ? `layer 0: every "${word}" has the same static vector`
          : `"${word}" in ${senses.length} held-out sentences, layer ${shown}`,
        aspect: 'equal',
        x: { label: 'PC 1', ...(flat ? { limits: [-1, 1] as [number, number] } : {}) },
        y: { label: 'PC 2', ...(flat ? { limits: [-1, 1] as [number, number] } : {}) },
      })
    },
    [at, senses, names, word, shown, t, stale],
  )

  const buildLayers = useCallback(
    (fig: Figure) => {
      const xs = perLayer ? perLayer.map((_, l) => l) : []
      const series = perLayer
        ? [
            { name: 'sense probe accuracy', x: xs, y: perLayer.map((r) => r.senseAccuracy), colour: t.tab2 },
            { name: 'self-similarity', x: xs, y: perLayer.map((r) => r.selfSimilarity), colour: t.tab3 },
            { name: 'two random words', x: xs, y: result?.anisotropy ?? [], colour: t.muted, dash: [4, 4] },
          ]
        : []
      return cartesian(
        [
          lines(series.map((s) => ({ ...s, width: 2, opacity: stale ? 0.4 : 1 }))),
          ...(perLayer
            ? [
                points(
                  series
                    .slice(0, 2)
                    .map((s) => ({ x: s.x, y: s.y, colour: s.colour, size: 7, opacity: stale ? 0.4 : 1 })),
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          title: `"${word}" layer by layer`,
          x: { label: 'layer (0 = static embedding)', limits: [-0.2, layers + 0.2] },
          y: { label: 'accuracy or mean cosine', limits: [0, 1.05] },
        },
      )
    },
    [perLayer, result, word, layers, t, stale],
  )

  const lossFirst = result?.losses[0]
  const lossLast = result?.losses.at(-1)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One word, two senses, many vectors"
      caption={`Six-word sentences drawn from four topics: "bank" appears in the river and money topics, "bat" in the animal and sport topics, each sentence holding ${contextWords} topic word${contextWords === 1 ? '' : 's'} and function words for the rest. A ${layers}-layer transformer encoder (width ${dimension}, two heads, no position embeddings, so layer 0 is the static word vector) is trained for ${steps} Adam steps to predict one masked word per sentence. Left: the word's vectors in 400 held-out sentences at the chosen layer, in their first two principal components, coloured by the sense the sentence's topic gives it. Right, per layer: the leave-one-out accuracy of a nearest-centroid probe for the sense (at layer 0 the best guess of the commoner sense), the mean cosine between the word's own vectors (self-similarity) and between two random words' vectors (the anisotropy baseline). Drag the vertical line or set the layer field to change the layer on the left.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Select label="word" value={word} options={WORDS} onChange={(v) => set({ word: v })} />
          <NumberField
            label="layer shown"
            value={shown}
            onChange={(v) => set({ shown: v })}
            min={0}
            max={layers}
            integer
          />
          <NumberField
            label="encoder layers"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={4}
            integer
            ladder={[1, 2, 3, 4]}
          />
          <NumberField
            label="width"
            value={dimension}
            onChange={(v) => set({ dimension: v })}
            min={4}
            max={32}
            integer
            ladder={[8, 16, 32]}
          />
          <NumberField
            label="topic words per sentence"
            value={contextWords}
            onChange={(v) => set({ contextWords: v })}
            min={1}
            max={5}
            integer
            ladder={[1, 2, 3, 5]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={0}
            max={1500}
            integer
            ladder={[0, 50, 300, 600]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'sense probe accuracy', value: at ? formatNumber(at.senseAccuracy, { digits: 2 }) : '—' },
        { label: 'self-similarity', value: at ? formatNumber(at.selfSimilarity, { digits: 2 }) : '—' },
        {
          label: 'two random words',
          value: result
            ? formatNumber(result.anisotropy[Math.min(shown, result.anisotropy.length - 1)] ?? NaN, { digits: 2 })
            : '—',
        },
        { label: 'variance explained by one vector', value: at ? formatNumber(at.explainedByOne, { digits: 2 }) : '—' },
        {
          label: 'masked-word loss',
          value:
            lossFirst !== undefined && lossLast !== undefined
              ? `${formatNumber(lossFirst, { digits: 2 })} → ${formatNumber(lossLast, { digits: 2 })}`
              : 'untrained',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildLayers}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={shown}
              onChange={(x) => set({ shown: Math.max(0, Math.min(layers, Math.round(x))) })}
              min={0}
              max={layers}
              step={1}
              label="layer shown"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
