/**
 * "Topics that drift": a dynamic topic model (MAP variational EM, composed in ./dtm from omai-engine's `ldaAlgorithm`,
 * `ldaBound`, L-BFGS and autodiff) fitted in a worker to omai-engine's `driftingTopics` corpus, whose planted topics
 * move their natural parameters by a Gaussian random walk between time slices. The table shows each fitted topic's top
 * words in every slice; the rasters put one fitted topic's word distribution over time beside the planted topic it
 * matches.
 */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import { dtmCorpus, PLANTED, type DtmInput, type DtmRun } from './dtm'

const SHOWN_WORDS = 12
const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(4))) : '—'
const button = 'rounded border border-current px-2 py-0.5 text-xs font-semibold disabled:opacity-50'

const createWorker = () => new Worker(new URL('./dtm.worker.ts', import.meta.url), { type: 'module' })

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end gap-3">
      <span className="text-muted-foreground text-xs font-medium">{label}</span>
      {children}
    </div>
  )
}

/** The Train button, a progress bar and a status line (aifn TrainControls). */
function TrainBar({
  running,
  progress,
  text,
  onTrain,
  colour,
}: {
  running: boolean
  progress: number
  text: string
  onTrain: () => void
  colour: string
}) {
  return (
    <div className="flex items-center gap-3 text-xs">
      <button type="button" className={button} disabled={running} onClick={onTrain}>
        {running ? 'training…' : 'Train'}
      </button>
      <div className="h-1.5 w-48 rounded bg-current/10">
        <div className="h-1.5 rounded" style={{ width: `${Math.round(100 * progress)}%`, background: colour }} />
      </div>
      <span className="opacity-70">{text}</span>
    </div>
  )
}

/** The fit in the worker, started by the Train button; the last finished run stays while a new one runs. */
function useTrained() {
  const [requested, setRequested] = useState<DtmInput | null>(null)
  const stages = useMemo(
    () => [workerStage<undefined, DtmRun>({ name: 'dynamic topic model', createWorker, input: () => requested })],
    [requested],
  )
  const job = useJob<DtmRun>({ stages, inputs: [requested], active: requested !== null })
  const [held, setHeld] = useState<{ job: DtmInput; result: DtmRun } | null>(null)
  if (job.phase === 'done' && job.result !== undefined && requested && held?.result !== job.result)
    setHeld({ job: requested, result: job.result })
  const running = requested !== null && job.phase !== 'done' && job.phase !== 'error'
  return { request: setRequested, running, progress: job.progress, held, error: job.phase === 'error' }
}

/** Mean total variation, over slices, between fitted topic j (row-major [T, K, V]) and planted topic b. */
function meanTv(topicWord: Float64Array, truth: number[][][], j: number, b: number, T: number, K: number, V: number) {
  let tv = 0
  for (let t = 0; t < T; t++)
    for (let w = 0; w < V; w++) tv += Math.abs((topicWord[(t * K + j) * V + w] ?? 0) - (truth[t]?.[b]?.[w] ?? 0)) / 2
  return tv / T
}

/** A planted topic's most used words (largest peak probability over slices), ordered by the slice where each peaks. */
function wordsOf(truth: number[][][], b: number, V: number): number[] {
  const peak = Array.from({ length: V }, (_, w) => {
    let best = 0
    let at = 0
    truth.forEach((slice, t) => {
      const p = slice[b]?.[w] ?? 0
      if (p > best) {
        best = p
        at = t
      }
    })
    return { w, best, at }
  })
  return peak
    .sort((a, c) => c.best - a.best)
    .slice(0, SHOWN_WORDS)
    .sort((a, c) => a.at - c.at || c.best - a.best)
    .map((p) => p.w)
}

const DEFAULTS = {
  slices: 6,
  perSlice: 30,
  drift: 0.5,
  topics: 4,
  variance: 0.5,
  alpha: 0.1,
  steps: 30,
  seed: 1,
  topic: 0,
}

export function DynamicTopicFigure() {
  const t = useTokens()
  const { values: v, set } = useParams(DEFAULTS)
  const trained = useTrained()
  const run = trained.held?.result
  const shown = trained.held?.job ?? { ...DEFAULTS, ...v }
  const corpus = useMemo(
    () => dtmCorpus({ slices: shown.slices, perSlice: shown.perSlice, drift: shown.drift }),
    [shown.slices, shown.perSlice, shown.drift],
  )
  const shots = run?.checkpoints ?? []
  const pb = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(pb.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const { T, K, V } = run?.shape ?? { T: shown.slices, K: shown.topics, V: corpus.vocabulary.length }
  const k = Math.min(v.topic, K - 1)
  const phi = useCallback(
    (tt: number, j: number, w: number) => shot?.topicWord[(tt * K + j) * V + w] ?? 0,
    [shot, K, V],
  )

  // The planted topic each fitted topic is closest to (mean total variation over the slices).
  const match = useMemo(() => {
    if (!shot) return [] as number[]
    return Array.from({ length: K }, (_, j) => {
      const tv = Array.from({ length: PLANTED }, (_, b) => meanTv(shot.topicWord, corpus.truth, j, b, T, K, V))
      return tv.indexOf(Math.min(...tv))
    })
  }, [shot, corpus, T, K, V])
  const planted = match[k] ?? 0
  const words = useMemo(() => wordsOf(corpus.truth, planted, V), [corpus, planted, V])
  const slices = useMemo(() => Array.from({ length: T }, (_, i) => i), [T])
  const rows = useMemo(() => words.map((_, i) => i), [words])
  const fitted = useMemo(
    () => (shot ? words.map((w) => slices.map((tt) => phi(tt, k, w))) : null),
    [shot, words, slices, phi, k],
  )
  const plantedZ = useMemo(
    () => words.map((w) => slices.map((tt) => corpus.truth[tt]?.[planted]?.[w] ?? 0)),
    [words, slices, corpus, planted],
  )
  const top = Math.max(1e-9, ...plantedZ.flat(), ...(fitted?.flat() ?? []))
  const tv = shot ? meanTv(shot.topicWord, corpus.truth, k, planted, T, K, V) : Number.NaN

  const h = run?.history
  const objectiveRange = useMemo(() => {
    const e = h ? extentOf(h.objective) : undefined
    return e ? padRange(e, 0.05) : undefined
  }, [h])
  const empty = trained.held === null ? (trained.running ? 'fitting…' : 'press Train to start') : undefined
  const raster = useCallback(
    (z: number[][] | null, title: string) => (fig: Figure) =>
      cartesian(
        z
          ? [
              heatmap(z, {
                x: slices,
                y: rows,
                smooth: 'cells',
                ramp: 'blues',
                range: [0, top],
                label: 'φ',
                cellText: (value, r, c) => `${corpus.vocabulary[words[r] ?? 0] ?? ''}, slice ${c}: ${fmt(value)}`,
              }),
            ]
          : [],
        {
          figure: fig,
          title,
          x: { label: 'time slice', limits: [-0.5, T - 0.5], ticks: { interval: 1 } },
          y: {
            label: 'word',
            limits: [-0.5, words.length - 0.5],
            ticks: { interval: 1 },
            format: (y: number) => corpus.vocabulary[words[Math.round(y)] ?? -1] ?? '',
          },
        },
      ),
    [slices, rows, top, corpus, words, T],
  )
  const buildFitted = useMemo(() => raster(fitted, empty ?? `fitted topic ${k}`), [raster, fitted, empty, k])
  const buildPlanted = useMemo(() => raster(plantedZ, `planted topic ${planted}`), [raster, plantedZ, planted])
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        h
          ? [
              lines([{ name: 'bound + topic prior', x: h.step, y: h.objective, colour: slot(t, 0) }]),
              points([
                {
                  name: 'this step',
                  x: [shot?.step ?? 0],
                  y: [h.objective[index] ?? Number.NaN],
                  colour: t.fg,
                  size: 8,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: empty ?? 'objective',
          x: { label: 'EM step', limits: [0, Math.max(1, run?.steps ?? shown.steps)] },
          y: { label: 'bound + topic prior', ...(objectiveRange ? { limits: objectiveRange } : {}) },
          legend: false,
        },
      ),
    [h, t, shot, index, empty, run, shown.steps, objectiveRange],
  )
  const marker = shot ? (
    <DraggableLine
      axis="x"
      value={shot.step}
      onChange={(s: number) => seek(Math.max(0, Math.min(shots.length - 1, Math.round(s))))}
      label={`step ${shot.step}`}
      colour={t.fg}
    />
  ) : undefined

  const readouts: ReadoutItem[] = [
    { label: 'step', value: shot ? shot.step : '—' },
    { label: 'bound + topic prior', value: h ? fmt(h.objective[index]) : '—' },
    { label: 'bound per token', value: h ? fmt(h.bound[index]) : '—' },
    { label: 'documents / vocabulary', value: `${corpus.documents.length} / ${V}` },
    { label: `topic ${k}: matched planted topic`, value: shot ? planted : '—' },
    { label: `topic ${k}: mean total variation`, value: fmt(tv) },
  ]
  const onTrain = () =>
    trained.request({
      slices: v.slices,
      perSlice: v.perSlice,
      drift: v.drift,
      topics: v.topics,
      variance: v.variance,
      alpha: v.alpha,
      steps: v.steps,
      seed: v.seed,
    })
  const done = run ? Math.round(trained.running ? trained.progress * (v.steps + 1) : run.steps) : 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Topics that drift"
      purpose="A dynamic topic model lets each topic's word distribution change between time slices: the topic's natural parameters follow a Gaussian random walk, so a topic keeps its identity while its words change, where a static model would split it into an old topic and a new one."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Row label="1 · corpus">
            <NumberField label="time slices" value={v.slices} onChange={(slices) => set({ slices })} min={2} max={12} integer ladder={[4, 6, 10]} />
            <NumberField
              label="documents per slice"
              value={v.perSlice}
              onChange={(perSlice) => set({ perSlice })}
              min={5}
              max={200}
              integer
              ladder={[15, 30, 60]}
              slider={false}
            />
            <NumberField
              label="planted random-walk step"
              value={v.drift}
              onChange={(drift) => set({ drift })}
              min={0}
              max={3}
              step={0.1}
              ladder={[0.2, 0.5, 1]}
            />
          </Row>
          <Row label="2 · model">
            <NumberField label="topics K" value={v.topics} onChange={(topics) => set({ topics })} min={2} max={8} integer ladder={[3, 4, 6]} />
            <NumberField
              label="drift variance σ²"
              value={v.variance}
              onChange={(variance) => set({ variance })}
              min={0.001}
              max={100}
              ladder={[0.01, 0.5, 5]}
              slider={false}
            />
            <NumberField
              label="α"
              value={v.alpha}
              onChange={(alpha) => set({ alpha })}
              min={0.001}
              max={10}
              ladder={[0.05, 0.1, 0.5]}
              slider={false}
            />
          </Row>
          <Row label="3 · fitting">
            <NumberField
              label="EM steps"
              value={v.steps}
              onChange={(steps) => set({ steps })}
              min={1}
              max={200}
              integer
              ladder={[10, 30, 60]}
              slider={false}
            />
            <NumberField label="seed" value={v.seed} onChange={(seed) => set({ seed })} min={0} max={9999} integer slider={false} />
            <TrainBar
              running={trained.running}
              progress={trained.running ? trained.progress : run ? 1 : 0}
              text={trained.error ? 'the fit failed' : `${done} / ${trained.held?.job.steps ?? v.steps} steps`}
              onTrain={onTrain}
              colour={slot(t, 0)}
            />
          </Row>
          <Row label="4 · topic shown">
            <NumberField label="topic" value={v.topic} onChange={(topic) => set({ topic })} min={0} max={7} integer />
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `checkpoint · step ${shots[f]?.step ?? 0}`} />
          </div>
        </div>
      }
      readouts={readouts}
      caption={`omai-engine's driftingTopics corpus draws ${shown.perSlice} documents in each of ${shown.slices} time slices from ${PLANTED} planted topics over 48 words, whose natural parameters take a Gaussian random-walk step (scale ${shown.drift}) between slices, so each topic's favourite words change over time. The fit (./dtm, MAP variational EM) starts every slice from one static LDA's topics (ldaAlgorithm, batch variational Bayes), then alternates the variational E-step of every slice's documents against that slice's topics with the most probable chain of each topic's natural parameters given the expected counts and the random walk of variance σ² (L-BFGS on omai autodiff). The table gives each fitted topic's top three words in every slice, with the planted topic it is closest to. Below, the topic shown (choose it with the field) against that planted topic, on the planted topic's twelve most used words ordered by the slice where each peaks: the bright band climbs as the topic's usage moves. A small σ² ties the slices together (the topic cannot follow the drift); a large one lets each slice fit on its own. Right: the objective (the evidence lower bound plus the log prior of the topic chains) rises step by step, up to the E-step's tolerance; drag the step marker or play the checkpoints from step 0, where the topics are the static LDA's.`}
    >
      <div className="flex w-full flex-col gap-3" style={{ opacity: trained.running && run ? 0.6 : 1 }}>
        {shot ? (
          <div className="w-full overflow-x-auto">
            <table className="my-2 w-full text-sm">
              <thead>
                <tr className="text-muted-foreground text-left">
                  <th className="w-28 py-1 font-normal">topic</th>
                  {slices.map((tt) => (
                    <th key={tt} className="py-1 font-normal">
                      slice {tt}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Array.from({ length: K }, (_, j) => (
                  <tr key={j} className={j === k ? 'bg-muted font-medium' : ''}>
                    <td className="py-0.5">
                      {j} · planted {match[j]}
                    </td>
                    {slices.map((tt) => (
                      <td key={tt} className="py-0.5">
                        {Array.from({ length: V }, (_, w) => w)
                          .sort((a, b) => phi(tt, j, b) - phi(tt, j, a))
                          .slice(0, 3)
                          .map((w) => corpus.vocabulary[w])
                          .join(' · ')}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-muted-foreground px-2 py-3 text-sm">{empty ?? 'fitting…'}</div>
        )}
        <div className="grid w-full grid-cols-1 gap-3 lg:grid-cols-3">
          <ResponsiveChart aspect={1} build={buildFitted} />
          <ResponsiveChart aspect={1} build={buildPlanted} />
          <ResponsiveChart aspect={1} build={buildObjective} overlay={marker} />
        </div>
      </div>
    </FigureFrame>
  )
}
