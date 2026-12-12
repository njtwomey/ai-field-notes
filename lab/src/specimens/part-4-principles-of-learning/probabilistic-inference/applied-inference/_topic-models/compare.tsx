/**
 * Showcase: topic models compared on a seeded corpus of short sentences about five subjects, joined into documents of
 * one subject each. One method (LDA by variational EM, pLSA as KL-divergence NMF, NMF, LSA, labelled LDA) is fitted on
 * omai-engine in the worker (topic-study.ts, topic.worker.ts), recording the topics' top words, the documents' topic
 * proportions, the log-likelihood per token and the NPMI coherence of the topics.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, type Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import {
  CORPUS_TOPICS,
  corpusOf,
  TOPIC_METHODS,
  type TopicCheckpoint,
  type TopicInput,
  type TopicMethod,
  type TopicRun,
} from './topic-study'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const DEFAULTS = {
  sentences: 600,
  perDocument: 4,
  method: 'lda' as TopicMethod,
  topics: 5,
  alpha: 0.5,
  beta: 0.05,
  steps: 60,
  seed: 1,
}

/** The value, once it has stopped changing for `ms`: fitting starts when a control settles. */
function useSettled<T>(value: T, ms = 300): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** The checkpoint whose step is nearest `step`. */
function nearest(shots: readonly { step: number }[], step: number): number {
  let best = 0
  shots.forEach((c, i) => {
    if (Math.abs(c.step - step) < Math.abs(shots[best].step - step)) best = i
  })
  return best
}

/** Horizontal rules across the topic columns at the given row boundaries, as one line series with gaps. */
const rules = (ys: readonly number[], K: number) => ({
  x: ys.flatMap(() => [-0.5, K - 0.5, Number.NaN]),
  y: ys.flatMap((y) => [y, y, Number.NaN]),
})

export function TopicModelComparison() {
  const tk = useTokens()
  const { values: v, set } = useParams(DEFAULTS)
  const input = useMemo<TopicInput>(
    () => ({
      method: v.method,
      topics: v.topics,
      steps: v.steps,
      alpha: v.alpha,
      beta: v.beta,
      sentences: v.sentences,
      perDocument: v.perDocument,
      seed: v.seed,
    }),
    [v.method, v.topics, v.steps, v.alpha, v.beta, v.sentences, v.perDocument, v.seed],
  )
  const settled = useSettled(input)
  const stages = useMemo(
    () => [
      workerStage<unknown, TopicRun>({
        name: 'fitting the topic model',
        createWorker: () => new Worker(new URL('./topic.worker.ts', import.meta.url), { type: 'module' }),
        input: (): TopicInput => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<TopicRun>({ stages, inputs: [settled] })
  const [held, setHeld] = useState<TopicRun | undefined>(undefined)
  const fresh = job.phase === 'done' ? job.result : undefined
  if (fresh !== undefined && fresh !== held) setHeld(fresh)
  const run = fresh ?? held
  const stale = job.phase === 'running' || settled !== input
  const opacity = stale ? 0.5 : 1
  const shown = run?.input ?? input
  const corpus = useMemo(() => corpusOf(shown.sentences, shown.perDocument), [shown.sentences, shown.perDocument])
  const shots = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const K = shot?.topics ?? shown.topics
  const D = corpus.documents.length
  const V = corpus.words.length
  const [picked, setPicked] = useState(0)
  const doc = Math.min(picked, D - 1)
  const docTop = shot ? shot.docTopic[doc].reduce((b, x, k, row) => (x > row[b] ? k : b), 0) : null
  const h = run?.history
  const hi = h && shot ? h.step.indexOf(shot.step) : -1
  const lsa = shown.method === 'lsa'
  const lastStep = Math.max(1, run?.steps ?? shown.steps)
  const runKey = JSON.stringify(shown)
  const llRange = useHeldRange(extentOf(h ? h.logLikelihood.filter(Number.isFinite) : []) ?? [-5, -3], runKey)
  const empty = !run ? 'fitting…' : undefined
  const name = TOPIC_METHODS.find((m) => m.method === shown.method)?.name ?? shown.method

  // Lines between the documents of different subjects (the documents come grouped by subject).
  const bounds = useMemo(() => {
    const out: number[] = []
    for (let d = 1; d < D; d++) if (corpus.labels[d] !== corpus.labels[d - 1]) out.push(d - 0.5)
    return out
  }, [corpus, D])

  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(shot
            ? [
                heatmap(shot.docTopic, {
                  x: Array.from({ length: K }, (_, k) => k),
                  y: Array.from({ length: D }, (_, d) => d),
                  smooth: 'cells' as const,
                  ramp: lsa ? 'rdbu' : 'blues',
                  ...(lsa ? { centre: 0 } : {}),
                  label: lsa ? 'coordinate' : 'θ',
                  opacity,
                }),
              ]
            : []),
          lines([
            { name: 'subjects', ...rules(bounds, K), colour: tk.fg, width: 1 },
            { name: `document ${doc}`, ...rules([doc - 0.5, doc + 0.5], K), colour: tk.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: empty ?? 'document–topic weights',
          x: { label: 'topic', limits: [-0.5, K - 0.5], ticks: { interval: 1 } },
          y: { label: 'document (grouped by subject)', limits: [-0.5, D - 0.5] },
        },
      ),
    [shot, K, D, lsa, bounds, doc, empty, opacity, tk],
  )
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            h && !lsa
              ? [{ name: 'log-likelihood per token', x: h.step, y: h.logLikelihood, colour: tk.tab0, opacity }]
              : [],
          ),
          points(
            h && hi >= 0 && Number.isFinite(h.logLikelihood[hi])
              ? [{ name: 'checkpoint', x: [h.step[hi]], y: [h.logLikelihood[hi]], colour: tk.fg, size: 8 }]
              : [],
          ),
        ],
        {
          figure: fig,
          title: empty ?? (lsa ? 'fit (not defined for LSA)' : 'fit'),
          x: { label: 'step', limits: [0, lastStep] },
          y: { label: 'log-likelihood per token', limits: llRange },
        },
      ),
    [h, hi, lsa, lastStep, llRange, empty, opacity, tk],
  )
  const buildCoherence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            h
              ? [
                  {
                    name: 'mean NPMI',
                    x: h.step,
                    y: h.coherence,
                    colour: tk.tab1,
                    markers: h.step.length === 1,
                    opacity,
                  },
                ]
              : [],
          ),
          points(
            h && hi >= 0 ? [{ name: 'checkpoint', x: [h.step[hi]], y: [h.coherence[hi]], colour: tk.fg, size: 8 }] : [],
          ),
        ],
        {
          figure: fig,
          title: empty ?? 'coherence',
          x: { label: 'step', limits: [0, lastStep] },
          y: { label: 'mean NPMI coherence', limits: [-1, 1] },
        },
      ),
    [h, hi, lastStep, empty, opacity, tk],
  )
  const stepMarker = shot ? (
    <DraggableLine
      axis="x"
      value={shot.step}
      onChange={(s) => {
        pause()
        seek(nearest(shots, s))
      }}
      min={0}
      max={lastStep}
      label={`step ${shot.step}`}
    />
  ) : undefined
  const docMarker = (
    <DraggableLine
      axis="y"
      value={doc}
      onChange={(d) => setPicked(Math.max(0, Math.min(D - 1, Math.round(d))))}
      min={0}
      max={D - 1}
      step={1}
      label={`document ${doc}`}
    />
  )
  const usesPriors = v.method === 'lda' || v.method === 'labelled-lda'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Topic models compared"
      purpose="Each method factors the documents' word counts into topics: LDA and pLSA as mixtures of word distributions, NMF and LSA as matrix factorisations, labelled LDA with the topics fixed by the labels. Coherent topics put words that co-occur together."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · corpus" columns={2}>
            <NumberField
              label="sentences"
              value={v.sentences}
              onChange={(c) => set({ sentences: c })}
              min={50}
              max={3000}
              integer
              ladder={[300, 600, 1500]}
            />
            <NumberField
              label="sentences per document"
              value={v.perDocument}
              onChange={(c) => set({ perDocument: c })}
              min={1}
              max={20}
              integer
              ladder={[1, 4, 8]}
            />
          </ControlPanel>
          <ControlPanel title="2 · model" columns={4}>
            <Select
              label="method"
              value={v.method}
              options={TOPIC_METHODS.map((m) => ({ value: m.method, label: m.name }))}
              onChange={(c) => set({ method: c })}
            />
            {v.method !== 'labelled-lda' && (
              <NumberField
                label="topics K"
                value={v.topics}
                onChange={(c) => set({ topics: c })}
                min={2}
                max={12}
                integer
                ladder={[3, 5, 8]}
              />
            )}
            {usesPriors && (
              <NumberField
                label="α"
                value={v.alpha}
                onChange={(c) => set({ alpha: c })}
                min={0.001}
                max={10}
                log
                ladder={[0.1, 0.5, 1]}
              />
            )}
            {usesPriors && (
              <NumberField
                label="β"
                value={v.beta}
                onChange={(c) => set({ beta: c })}
                min={0.001}
                max={10}
                log
                ladder={[0.01, 0.05, 0.2]}
              />
            )}
          </ControlPanel>
          <ControlPanel title="3 · fitting" columns={2}>
            <NumberField
              label="steps (EM or NMF updates)"
              value={v.steps}
              onChange={(c) => set({ steps: c })}
              min={1}
              max={1000}
              integer
              ladder={[20, 60, 150]}
            />
            <NumberField label="seed" value={v.seed} onChange={(c) => set({ seed: c })} min={0} max={9999} integer />
          </ControlPanel>
          <Player controller={playback} stamp={(i) => `checkpoint: step ${shots[i]?.step ?? 0}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'step', value: shot ? shot.step : '—' },
        { label: 'log-likelihood per token', value: h && hi >= 0 ? f3(h.logLikelihood[hi]) : '—' },
        { label: 'mean NPMI', value: h && hi >= 0 ? f3(h.coherence[hi]) : '—' },
        { label: 'topics', value: shot ? shot.topics : '—' },
        { label: 'documents / vocabulary', value: `${D} / ${V}` },
        { label: 'document', value: doc },
        { label: 'subject', value: CORPUS_TOPICS[corpus.labels[doc]] ?? '—' },
        { label: 'dominant topic', value: docTop === null ? '—' : `topic ${docTop}` },
        {
          label: 'words',
          value: corpus.documents[doc]
            .slice(0, 16)
            .map((w) => corpus.words[w])
            .join(' '),
        },
      ]}
      caption={
        <>
          omai-engine fits {name} to {D} documents of {shown.perDocument} sentences each (subjects:{' '}
          {CORPUS_TOPICS.join(', ')}; determiners and prepositions removed; counts by <code>countVectorize</code>). The
          table lists each topic&apos;s top words at the checkpoint with its NPMI coherence (<code>topicCoherence</code>
          , c_npmi over windows of 10 words). Left: every document&apos;s topic proportions (LSA: signed coordinates),
          documents grouped by subject between the lines; drag the horizontal marker to pick a document. Middle: the
          log-likelihood per token (not defined for LSA); right: the mean coherence against the step; drag the step
          marker or play the checkpoints from step 0. LSA and labelled LDA (one label per document, so each topic is its
          subject&apos;s smoothed word frequencies) are fitted in one shot.
        </>
      }
    >
      <TopWordsTable shot={shot} words={corpus.words} highlight={docTop} empty={empty} />
      <div className="grid w-full gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={0.9} build={buildField} overlay={docMarker} />
        <ResponsiveChart aspect={0.9} build={buildFit} overlay={stepMarker} />
        <ResponsiveChart aspect={0.9} build={buildCoherence} overlay={stepMarker} />
      </div>
    </FigureFrame>
  )
}

/** Each topic's top words with its coherence, the picked document's dominant topic highlighted. */
function TopWordsTable({
  shot,
  words,
  highlight,
  empty,
}: {
  shot: TopicCheckpoint | undefined
  words: readonly string[]
  highlight: number | null
  empty: string | undefined
}) {
  if (!shot) return <div className="px-2 py-3 text-sm text-muted-foreground">{empty}</div>
  return (
    <table className="my-2 w-full text-sm">
      <thead>
        <tr className="text-left text-muted-foreground">
          <th className="w-20 py-1 font-normal">topic</th>
          <th className="py-1 font-normal">top words</th>
          <th className="w-24 py-1 text-right font-normal">NPMI</th>
        </tr>
      </thead>
      <tbody>
        {shot.top.map((ws, k) => (
          <tr key={k} className={k === highlight ? 'bg-muted font-medium' : ''}>
            <td className="py-0.5">topic {k}</td>
            <td className="py-0.5">{ws.map((w) => words[w]).join(' · ')}</td>
            <td className="py-0.5 text-right tabular-nums">{f3(shot.coherence[k])}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
