import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { clusterBaseline, pairSimilarities, promptStudy, TOPIC_NAMES, topicCorpus } from '../_shared/llmTopics'

const BINS = Array.from({ length: 41 }, (_, i) => -0.4 + i * 0.035)
const snap = (v: number) => Number((Math.round(v / 0.01) * 0.01).toFixed(2))

/**
 * The prompt-based pipeline run several times on one corpus with known topics, each run reading a different random
 * sample in a different order, beside HDBSCAN on the same embeddings. Cosine similarity stands in for the model's
 * judgement of whether a document fits an existing topic.
 */
export function PromptTopicRuns() {
  const t = useTokens()
  const { values, set } = useParams({
    newTopic: 0.5,
    merge: 0.6,
    sample: 40,
    minCount: 2,
    runs: 12,
    spread: 0.15,
    seed: 1,
  })

  const corpus = useMemo(() => topicCorpus(values.seed, values.spread), [values.seed, values.spread])
  const sims = useMemo(() => pairSimilarities(corpus), [corpus])
  const baseline = useMemo(() => clusterBaseline(corpus, 5), [corpus])
  const study = useMemo(
    () =>
      promptStudy(
        corpus,
        { sample: values.sample, newTopic: values.newTopic, merge: values.merge, minCount: values.minCount },
        values.seed,
        values.runs,
      ),
    [corpus, values.sample, values.newTopic, values.merge, values.minCount, values.seed, values.runs],
  )

  const runX = useMemo(() => study.runs.map((_, r) => r + 1), [study])
  const kept = study.runs.map((r) => r.kept)
  const generated = study.runs.map((r) => r.generated)
  const nmi = study.runs.map((r) => r.nmi)
  const recovered = study.runs.map((r) => r.recovered)
  const mean = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(xs.length, 1)
  const topTopics = Math.max(8, ...generated) + 1
  const span: [number, number] = [0.5, values.runs + 0.5]

  const buildSims = useCallback(
    (fig: Figure) => {
      const between = histogram(sims.between, {
        bins: BINS,
        density: true,
        name: 'pairs from different topics',
        colour: t.tab1,
        opacity: 0.6,
      })
      const within = histogram(sims.within, {
        bins: BINS,
        density: true,
        name: 'pairs from the same topic',
        colour: t.tab0,
        opacity: 0.6,
      })
      const top = Math.max(between.extent.y?.[1] ?? 1, within.extent.y?.[1] ?? 1)
      // The two threshold names, on the outer side of their lines so that close thresholds do not overprint.
      const lowFirst = values.newTopic <= values.merge
      const names = [
        { x: values.newTopic, label: 'new-topic threshold', side: lowFirst ? 'left' : 'right' },
        { x: values.merge, label: 'merge threshold', side: lowFirst ? 'right' : 'left' },
      ] as const
      return cartesian(
        [
          between,
          within,
          points(
            names.map((n) => ({
              x: [n.x],
              y: [top * 1.1],
              labels: [n.label],
              labelPosition: n.side,
              labelColour: t.fg,
              symbol: 'none',
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'cosine similarity of two documents', limits: [-0.4, 1] },
          y: { label: 'density', limits: [0, top * 1.25] },
        },
      )
    },
    [sims, values.newTopic, values.merge, t],
  )

  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true topics', x: span, y: [TOPIC_NAMES.length, TOPIC_NAMES.length], colour: t.muted, width: 1 },
            { name: 'HDBSCAN', x: span, y: [baseline.topics, baseline.topics], colour: t.tab2 },
          ]),
          points([
            { name: 'generated', x: runX, y: generated, colour: t.muted, symbol: 'circle' },
            { name: 'kept after refinement', x: runX, y: kept, colour: t.tab0, symbol: 'diamond' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'run', limits: span },
          y: { label: 'topics', limits: [0, topTopics] },
        },
      ),
    [runX, generated, kept, baseline, span, topTopics, t],
  )

  const buildNmi = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'HDBSCAN', x: span, y: [baseline.nmi, baseline.nmi], colour: t.tab2 }]),
          points([{ name: 'prompt pipeline', x: runX, y: nmi, colour: t.tab0, symbol: 'diamond' }]),
        ],
        {
          figure: fig,
          x: { label: 'run', limits: span },
          y: { label: 'NMI with the true topics', limits: [0, 1] },
        },
      ),
    [runX, nmi, baseline, span, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Generate, merge, assign: how the topic list depends on the reading order"
      caption={`A corpus of ${corpus.x.length} document embeddings with five known topics (football, tennis, interest rates, storms, beekeeping; tennis lies close to football and beekeeping has only 8 documents). Top: the cosine similarity of every pair of documents, for pairs from the same topic (blue) and from different topics (orange). The prompt pipeline is simulated with cosine similarity in place of the language model's judgement: a sampled document starts a new topic when it is less similar than the new-topic threshold to every topic so far, topics whose descriptions are more similar than the merge threshold are merged, topics with too few sample documents are dropped, and every document goes to its most similar topic. Bottom: each run reads a different random sample in a different order; the left panel shows the topics each run generates (grey) and keeps after refinement (blue diamonds) against the true count (grey line) and HDBSCAN's (green), and the right panel each run's NMI with the true topics against HDBSCAN's. The figure shows the control flow and its order dependence, not the quality of real labels. Drag the two vertical lines to move the thresholds.`}
      controls={
        <>
          <NumberField
            label="new-topic threshold"
            value={values.newTopic}
            onChange={(v) => set({ newTopic: v })}
            min={-0.2}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="merge threshold"
            value={values.merge}
            onChange={(v) => set({ merge: v })}
            min={0}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="sample size"
            value={values.sample}
            onChange={(v) => set({ sample: v })}
            min={5}
            max={corpus.x.length}
            step={1}
            integer
            ladder={[20, 40, 108]}
          />
          <NumberField
            label="drop topics with fewer than"
            value={values.minCount}
            onChange={(v) => set({ minCount: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="runs"
            value={values.runs}
            onChange={(v) => set({ runs: v })}
            min={2}
            max={40}
            step={1}
            integer
            ladder={[5, 12, 40]}
          />
          <NumberField
            label="spread within a topic"
            value={values.spread}
            onChange={(v) => set({ spread: v })}
            min={0.05}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'topics kept, fewest to most', value: `${Math.min(...kept)} to ${Math.max(...kept)}` },
        { label: 'true topics recovered, mean', value: `${formatNumber(mean(recovered))} of ${TOPIC_NAMES.length}` },
        { label: 'NMI with truth, mean', value: formatNumber(mean(nmi)) },
        { label: 'NMI between runs, mean', value: formatNumber(study.agreement) },
        { label: 'HDBSCAN topics, NMI', value: `${baseline.topics}, ${formatNumber(baseline.nmi)}` },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.4}
          build={buildSims}
          overlay={
            <>
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={values.newTopic}
                onChange={(v) => set({ newTopic: snap(v) })}
                min={-0.2}
                max={0.95}
                step={0.01}
              />
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={values.merge}
                onChange={(v) => set({ merge: snap(v) })}
                min={0}
                max={0.99}
                step={0.01}
              />
            </>
          }
        />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={1.4} build={buildCounts} />
          <ResponsiveChart aspect={1.4} build={buildNmi} />
        </div>
      </div>
    </FigureFrame>
  )
}
