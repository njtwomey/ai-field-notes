import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { barBins } from '../../../_shared/axis-helpers'
import { ARTICLES, QUESTIONS, type QuestionKind, recallAt, runRetrieval } from '../_shared/retrieval-study'

/** Chunk sizes swept, in words. */
const SIZES = Array.from({ length: 15 }, (_, i) => 8 + 4 * i)
const KINDS: readonly QuestionKind[] = ['lexical', 'paraphrase', 'identifier']
const RETRIEVERS = ['bm25', 'dense', 'fused'] as const
const RETRIEVER_NAMES = { bm25: 'BM25', dense: 'dense (toy encoder)', fused: 'reciprocal rank fusion' } as const

/**
 * Recall at k of BM25, a toy dense encoder and their reciprocal rank fusion over twenty help-centre articles, against the
 * chunk size, with the recall per kind of question at a chosen size.
 */
export function RetrievalRecall() {
  const t = useTokens()
  const { values, set } = useParams({ size: 48, overlap: 16, k: 3 })
  const { overlap, k } = values
  const size = Math.min(SIZES.at(-1) ?? 64, Math.max(SIZES[0] ?? 8, values.size))
  const colours = useMemo(() => ({ bm25: t.tab0, dense: t.tab1, fused: t.tab2 }), [t])

  // Overlap is capped at half the chunk, so the smallest chunks do not multiply without end.
  const capped = (s: number): number => Math.min(overlap, Math.floor(s / 2))
  const sweep = useMemo(
    () =>
      SIZES.map((s) => {
        const run = runRetrieval(s, Math.min(overlap, Math.floor(s / 2)))
        return Object.fromEntries(RETRIEVERS.map((r) => [r, recallAt(run, run[r], k)])) as Record<
          (typeof RETRIEVERS)[number],
          number
        >
      }),
    [overlap, k],
  )
  const run = useMemo(() => runRetrieval(size, Math.min(overlap, Math.floor(size / 2))), [size, overlap])
  const byKind = useMemo(() => RETRIEVERS.map((r) => KINDS.map((kind) => recallAt(run, run[r], k, [kind]))), [run, k])

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            RETRIEVERS.map((r) => ({
              name: RETRIEVER_NAMES[r],
              x: SIZES,
              y: sweep.map((row) => row[r]),
              colour: colours[r],
              width: 2,
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          title: `recall at ${k} over the twelve questions`,
          x: { label: 'chunk size (words)', limits: [6, 66] },
          y: { label: `recall at ${k}`, limits: [0, 1.02] },
        },
      ),
    [sweep, k, colours],
  )

  const buildKinds = useCallback(
    (fig: Figure) =>
      cartesian(
        RETRIEVERS.map((r, j) => {
          const xs = KINDS.map((_, g) => g + (j - 1) * 0.27)
          return histogram(xs, {
            ...barBins(xs, byKind[j] ?? [], 0.12),
            name: RETRIEVER_NAMES[r],
            colour: colours[r],
            opacity: 1,
          })
        }),
        {
          figure: fig,
          title: `by kind of question, chunks of ${size} words`,
          x: {
            label: 'kind of question (four each)',
            limits: [-0.5, KINDS.length - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (KINDS[v] ?? '') : ''),
          },
          y: { label: `recall at ${k}`, limits: [0, 1.02] },
        },
      ),
    [byKind, size, k, colours],
  )

  const at = sweep[SIZES.indexOf(size)]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Chunk size, retriever and recall"
      caption={`${ARTICLES.length} help-centre articles of a fictional bike-share scheme are cut into chunks of a fixed number of words, with neighbouring chunks sharing the overlap (capped at half a chunk). ${QUESTIONS.length} questions are asked: four share words with their answer, four paraphrase it and four name an identifier such as an error code. A question counts as found when a chunk holding its whole answer is among the k best. BM25 ranks the chunks that share a stemmed word with the question; the dense encoder is a stand-in for a trained one: words map to meaning classes (bicycle and bike agree) and every code or number to one class, embedded by latent semantic analysis of the articles. Reciprocal rank fusion adds 1/(60 + rank) from both rankings. Chunks shorter than an answer cannot hold it, so recall starts near zero; overlap lets shorter chunks hold an answer that a boundary would cut. Drag the vertical line to choose the chunk size shown on the right.`}
      controls={
        <>
          <NumberField
            label="overlap (words)"
            value={overlap}
            onChange={(v) => set({ overlap: Math.min(32, Math.max(0, Math.round(v))) })}
            min={0}
            max={32}
            step={1}
            integer
          />
          <NumberField
            label="chunks passed to the model, k"
            value={k}
            onChange={(v) => set({ k: Math.min(10, Math.max(1, Math.round(v))) })}
            min={1}
            max={10}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'chunk size', value: `${size} words, overlap ${capped(size)}` },
        { label: 'chunks in the index', value: String(run.chunks.length) },
        ...RETRIEVERS.map((r) => ({
          label: `recall at ${k}, ${RETRIEVER_NAMES[r]}`,
          value: formatNumber(at?.[r] ?? Number.NaN, { digits: 2 }),
        })),
        { label: 'words passed to the model', value: String(k * size) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={432 / 280}
          narrowAspect={1.3}
          build={buildSweep}
          overlay={
            <DraggableLine
              axis="x"
              value={size}
              min={SIZES[0] ?? 8}
              max={SIZES.at(-1) ?? 64}
              step={4}
              label="chunk size"
              onChange={(v) => set({ size: Math.round(v / 4) * 4 })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={288 / 280} narrowAspect={1.3} build={buildKinds} />
      </div>
    </FigureFrame>
  )
}
