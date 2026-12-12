import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram as histogramLayer, type Layer } from 'omai-render/charts'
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
import { Generator, keyFromPath } from 'omai-engine/random'
import { histogram } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import type { Scoring, ScoringInput } from './score-filtering.stage'

/** Pairs the scorer is trained on (seen combinations only), and pairs in the crawled pool it scores. */
const TRAIN_N = 1500
const POOL_N = 400
const DATA = { heldOut: 2 }
const EDGES = Array.from({ length: 41 }, (_, i) => -1 + i / 20)

const pct = (v: number) => (Number.isFinite(v) ? `${Math.round(100 * v)}%` : '—')

/** The caption, with the pool and training sizes filled in. */
const CAPTION = `A pool of ${POOL_N} image–caption pairs of coloured shapes, in which a chosen share of captions has been swapped for another pair's caption. A small two-tower model trained contrastively on ${TRAIN_N} correct pairs scores every pair by the cosine similarity of its image and caption embeddings. The scorer never saw two shape–colour combinations (red triangles and blue squares), which make up about a twelfth of the pool. Drag the dashed line to set the threshold: pairs to its right are kept. Most wrong captions score low, but a wrong caption that happens to describe a similar shape scores high. Correct pairs of the unseen combinations score lower than other correct pairs, so a strict threshold removes them first. The scorer trains in the background; the readouts update when it finishes.`

/**
 * A tiny CLIP scores a pool of image–caption pairs, some of whose captions belong to another image. Filtering keeps
 * the pairs whose cosine similarity clears a threshold. The scorer was trained on seen shape–colour combinations only,
 * so correct pairs of unseen combinations score lower and are the first correct pairs a strict threshold drops.
 */
export function ScoreFiltering() {
  const tk = useTokens()
  const { values, set } = useParams({ wrong: 0.3, steps: 600, seed: 1 })
  const { wrong, steps, seed } = values
  // The threshold has a natural place on the score axis, so it is dragged there.
  const [threshold, setThreshold] = useState(0.3)

  const stages = useMemo(
    () => [
      contentStage<undefined, Scoring>({
        name: 'training the scorer',
        module: 'paired-data-curation/score-filtering',
        fn: 'scorePool',
        input: (): ScoringInput => ({ steps, seed, trainN: TRAIN_N, poolN: POOL_N, heldOut: DATA.heldOut }),
      }),
    ],
    [steps, seed],
  )
  const job = useJob<Scoring>({ stages, inputs: [steps, seed] })
  // Only the run of the current settings is drawn: while a new run trains, the figure waits for it.
  const scoring = job.phase === 'done' ? job.result : undefined
  const trainedTo = scoring?.trainedTo ?? 0

  // Every pool pair's score under the matching caption and under a caption drawn from another pair.
  const scores = useMemo(() => {
    if (!scoring) return null
    const mix = `paired-data-curation/mix/${seed}`
    const other = toFlat(new Generator(keyFromPath(0, mix, 'caption')).permutation(POOL_N))
    const draw = new Generator(keyFromPath(0, mix, 'wrong')).uniform([POOL_N]).data
    return { s: scoring.s, other, draw, unseen: scoring.unseen }
  }, [scoring, seed])

  const groups = useMemo(() => {
    const seen: number[] = []
    const unseen: number[] = []
    const mismatched: number[] = []
    if (!scores) return { seen, unseen, mismatched }
    for (let i = 0; i < POOL_N; i++) {
      // A pair is given a wrong caption when its draw falls below the chosen share (and the other caption is not its own).
      if (scores.draw[i] < wrong && scores.other[i] !== i) mismatched.push(scores.s[i * POOL_N + scores.other[i]])
      else (scores.unseen[i] ? unseen : seen).push(scores.s[i * POOL_N + i])
    }
    return { seen, unseen, mismatched }
  }, [scores, wrong])

  const kept = (v: number[]) => v.filter((x) => x >= threshold).length
  const total = groups.seen.length + groups.unseen.length + groups.mismatched.length
  const keptAll = kept(groups.seen) + kept(groups.unseen) + kept(groups.mismatched)
  const wrongAfter = keptAll > 0 ? kept(groups.mismatched) / keptAll : NaN

  // The tallest bar of the three histograms sets the vertical range.
  const top = Math.max(
    10,
    ...[groups.seen, groups.unseen, groups.mismatched].map((v) =>
      v.length ? Math.max(...toFlat(histogram(v, { bins: EDGES }).counts)) : 0,
    ),
  )
  const yTop = Math.ceil(top * 1.1)

  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      const hist = (v: number[], name: string, colour: string) => {
        // An empty histogram has nothing to draw.
        if (v.length > 0) layers.push(histogramLayer(v, { bins: EDGES, name, colour, opacity: 0.45 }))
      }
      hist(groups.seen, 'correct pair, seen combination', tk.tab0)
      hist(groups.unseen, 'correct pair, unseen combination', tk.tab2)
      hist(groups.mismatched, 'wrong caption', tk.tab1)
      return cartesian(layers, {
        figure: fig,
        x: { label: 'cosine similarity of image and caption', limits: [-1, 1] },
        y: { label: 'pairs', limits: [0, yTop] },
      })
    },
    [groups, yTop, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Filtering pairs by an image–caption similarity score"
      caption={CAPTION}
      controls={
        <>
          <NumberField
            label="share of pairs with a wrong caption"
            value={wrong}
            onChange={(v) => set({ wrong: v })}
            min={0}
            max={0.6}
            step={0.05}
          />
          <NumberField
            label="scorer training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={3000}
            integer
            ladder={[200, 600, 1500]}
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
        {
          label: 'scorer',
          value:
            job.phase === 'error'
              ? `failed: ${String(job.error)}`
              : scoring
                ? `trained ${trainedTo} of ${steps} steps`
                : 'training…',
        },
        { label: 'pairs kept', value: total ? `${keptAll} of ${total}` : '—' },
        {
          label: 'wrong captions, before → after',
          value: `${pct(groups.mismatched.length / Math.max(1, total))} → ${pct(wrongAfter)}`,
        },
        {
          label: 'correct pairs kept: seen, unseen combinations',
          value: `${pct(kept(groups.seen) / Math.max(1, groups.seen.length))}, ${pct(kept(groups.unseen) / Math.max(1, groups.unseen.length))}`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={threshold}
            onChange={(t) => setThreshold(Math.max(-0.95, Math.min(0.95, Math.round(t * 100) / 100)))}
            min={-0.95}
            max={0.95}
            step={0.01}
            label={`threshold ${formatNumber(threshold)}`}
          />
        }
      />
    </FigureFrame>
  )
}
