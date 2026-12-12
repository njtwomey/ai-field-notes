/**
 * Showcase: hyphenation by four methods on omai-engine's Moby sample (hyphenationWords, one word in five held out):
 * Liang's published TeX patterns (hyphenate), a window MLP and a BiLSTM tagger trained in a worker (./tagger.ts), and
 * the CRF page's linear-chain CRF (./crf.worker.ts). Scores count every gap of the held-out words; a typed word shows
 * every method's hyphens, Liang's matching in the classic layout, and the networks' probabilities and saliency.
 */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { fbetaScore, precisionRecallCurve } from 'omai-engine/metrics'
import type { HyphenationPatterns, PatternMatch } from 'omai-engine/text'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { gapScores, type CrfRunResult } from './crf-run'
import { createCrfWorker, crfHyphens, DEFAULT_CRF, reviveCrf, type CrfSettings } from './crf-tasks'
import {
  type RnnParams,
  type TaggerRun,
  type WindowParams,
  RADIUS,
  reviveRnn,
  reviveWindow,
  rnnProbabilities,
  saliency,
  windowProbabilities,
} from './tagger'
import {
  createTaggerWorker,
  hyphenationData,
  liangHyphens,
  liangPatterns,
  type HyphenationData,
  type TaggerSettings,
} from './tasks'

const LONGEST = 15
const pct = (v: number) => (Number.isFinite(v) ? `${(100 * v).toFixed(1)}%` : '—')
const LIANG_SLOT = 0
const WINDOW_SLOT = 1
const RNN_SLOT = 2
const CRF_SLOT = 3
const EXAMPLES = ['hyphenation', 'computer', 'information', 'probability', 'beautiful', 'understanding', 'monkey']

/** Held-out scores of a method: precision, recall, F₀.₅ and F₁ over every gap, with wrong and missed hyphens. */
export interface HyphenScores {
  readonly precision: number
  readonly recall: number
  readonly fHalf: number
  readonly f1: number
  readonly fp: number
  readonly fn: number
}

/** Scores of predicted hyphens (letters a hyphen follows) against the dictionary tags of the same words. */
function hyphenScores(truth: readonly (readonly number[])[], hyphens: readonly (readonly number[])[]): HyphenScores {
  const predicted = truth.map((t, w) => {
    const on = new Set(hyphens[w] ?? [])
    return t.map((_, i) => (on.has(i) ? 1 : 0))
  })
  const s = gapScores(truth, predicted)
  const yt: number[] = []
  const yp: number[] = []
  let fp = 0
  let fn = 0
  truth.forEach((t, w) => {
    for (let i = 0; i + 1 < t.length; i++) {
      const a = t[i] ?? 0
      const b = predicted[w]?.[i] ?? 0
      yt.push(a)
      yp.push(b)
      if (b === 1 && a === 0) fp++
      if (b === 0 && a === 1) fn++
    }
  })
  const f1 = fbetaScore(yt, yp, { beta: 1, zeroDivision: 0 }).estimate.value
  return { ...s, f1, fp, fn }
}

/** Hyphens where the probability of each gap reaches the threshold. */
const cut = (p: readonly number[], threshold: number) => p.flatMap((v, i) => (v >= threshold ? [i] : []))

/** A word with hyphens inserted after the given letters. */
const markHyphens = (word: string, hyphens: readonly number[]) =>
  [...word].map((c, i) => (hyphens.includes(i) && i < word.length - 1 ? c + '-' : c)).join('')

// ── Small views ──────────────────────────────────────────────────────────────────────────────────────────────────────

/** A word with its hyphens marked against the dictionary: right (green), wrong (red), missed (a muted dot). */
export function Marked({
  word,
  hyphens,
  truth,
}: {
  word: string
  hyphens: readonly number[]
  truth: readonly number[] | null
}) {
  const on = new Set(hyphens)
  const want = new Set(truth ?? [])
  return (
    <span className="font-mono text-base tracking-wide">
      {[...word].map((c, i) => {
        const last = i === word.length - 1
        let mark: ReactNode = null
        if (!last && on.has(i))
          mark = (
            <span
              className={
                truth === null
                  ? 'text-foreground'
                  : want.has(i)
                    ? 'text-success'
                    : 'rounded-sm bg-destructive/15 text-destructive'
              }
            >
              -
            </span>
          )
        else if (!last && want.has(i)) mark = <span className="text-muted-foreground/60">·</span>
        return (
          <span key={i}>
            {c}
            {mark}
          </span>
        )
      })}
    </span>
  )
}

/** Liang's matching after the first `step` start positions of ".word.": the matches so far and the gap values. */
function liangStateAt(word: string, matches: readonly PatternMatch[], patterns: HyphenationPatterns, step: number) {
  const dotted = ['.', ...word, '.']
  const shown = matches.filter((m) => m.at < step)
  const slots = new Array<number>(dotted.length + 1).fill(0)
  const placed = shown.map((m) => {
    const offset = patterns.patterns.get(m.pattern)?.offset ?? 0
    const digits = m.values.map((v, k) => ({ gap: m.at + offset + k, v }))
    for (const d of digits) if (d.v > (slots[d.gap] ?? 0)) slots[d.gap] = d.v
    return { ...m, digits, fresh: m.at === step - 1 }
  })
  return { dotted, placed, slots }
}

/**
 * The classic layout of Liang's matching (Liang 1983; the TeXbook, appendix H): the dotted word, each pattern that
 * matched on its own line under the letters it covers with its digits in the gaps, and the gap values (the largest
 * digit per gap) at the bottom. Odd values inside the margins are hyphens. Patterns from the current start are shaded.
 */
function LiangLayout({ state, hyphens }: { state: ReturnType<typeof liangStateAt>; hyphens: readonly number[] }) {
  const chars = state.dotted
  const cols = 2 * chars.length + 1
  const hyphenSlots = new Set(hyphens.map((i) => i + 2))
  // Every cell is placed explicitly (row and column): auto-placement would wrap a digit left of a letter onto a new row.
  const cell = (key: string, row: number, col: number, content: ReactNode, className = '') => (
    <span key={key} style={{ gridRow: row, gridColumn: col + 1 }} className={'text-center leading-5 ' + className}>
      {content}
    </span>
  )
  const last = state.placed.length + 2
  return (
    <div className="max-h-80 overflow-auto rounded border border-border p-2">
      <div
        className="grid w-max gap-x-0 font-mono text-sm"
        style={{ gridTemplateColumns: `repeat(${cols}, minmax(0.75rem, auto))` }}
      >
        {chars.map((c, j) => cell(`w${j}`, 1, 2 * j + 1, c, 'font-semibold'))}
        {state.placed.map((m, r) => {
          const tone = m.fresh ? 'bg-muted text-foreground' : 'text-muted-foreground'
          return [
            ...[...m.pattern].map((c, j) => cell(`m${r}c${j}`, r + 2, 2 * (m.at + j) + 1, c, tone)),
            ...m.digits.map((d, j) =>
              d.v > 0
                ? cell(`m${r}d${j}`, r + 2, 2 * d.gap, d.v, 'text-xs ' + (d.v % 2 === 1 ? 'text-primary ' : '') + tone)
                : null,
            ),
          ]
        })}
        {chars.map((c, k) => cell(`fc${k}`, last, 2 * k + 1, c, 'border-t border-border font-semibold'))}
        {state.slots.map((v, k) =>
          k >= 2 && k <= chars.length - 2
            ? cell(
                `fs${k}`,
                last,
                2 * k,
                hyphenSlots.has(k) ? '-' : v,
                'border-t border-border text-xs ' +
                  (hyphenSlots.has(k)
                    ? 'font-bold text-success'
                    : v % 2 === 1
                      ? 'text-primary'
                      : 'text-muted-foreground'),
              )
            : cell(`fs${k}`, last, 2 * k, '', 'border-t border-border'),
        )}
      </div>
    </div>
  )
}

export function ScoreTable({
  rows,
}: {
  rows: { name: string; slot: number; scores: HyphenScores | null; note?: string }[]
}) {
  const t = useTokens()
  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="text-left text-xs text-muted-foreground">
          <th className="py-1 pr-3 font-medium">held-out words</th>
          <th className="py-1 pr-3 font-medium">precision</th>
          <th className="py-1 pr-3 font-medium">recall</th>
          <th className="py-1 pr-3 font-medium">F₀.₅</th>
          <th className="py-1 pr-3 font-medium">F₁</th>
          <th className="py-1 pr-3 font-medium">wrong hyphens</th>
          <th className="py-1 font-medium">missed</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.name} className="border-t border-border">
            <td className="py-0.5 pr-3">
              <span className="mr-1.5 inline-block size-2 rounded-full" style={{ background: slot(t, r.slot) }} />
              {r.name}
              {r.note && <span className="ml-1 text-xs text-muted-foreground">{r.note}</span>}
            </td>
            <td className="py-0.5 pr-3 font-semibold">{r.scores ? pct(r.scores.precision) : '—'}</td>
            <td className="py-0.5 pr-3">{r.scores ? pct(r.scores.recall) : '—'}</td>
            <td className="py-0.5 pr-3 font-semibold">{r.scores ? pct(r.scores.fHalf) : '—'}</td>
            <td className="py-0.5 pr-3">{r.scores ? pct(r.scores.f1) : '—'}</td>
            <td className="py-0.5 pr-3">{r.scores ? r.scores.fp : '—'}</td>
            <td className="py-0.5">{r.scores ? r.scores.fn : '—'}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

/** A run made on demand in a worker: `train` snapshots the settings; `shown` is the last finished run. */
function useTrainedRun<S, R>(settings: S, createWorker: () => Worker, name: string) {
  const [trained, setTrained] = useState<S | null>(null)
  const job = useJob<R>({
    inputs: [trained],
    active: trained !== null,
    stages: [workerStage<unknown, R>({ name, createWorker, input: () => trained })],
  })
  const [shown, setShown] = useState<{ settings: S; result: R } | null>(null)
  if (trained !== null && job.result !== undefined && shown?.result !== job.result)
    setShown({ settings: trained, result: job.result })
  return {
    running: job.phase === 'running',
    progress: job.progress,
    error: job.error,
    shown,
    stale: shown !== null && JSON.stringify(shown.settings) !== JSON.stringify(settings),
    train: () => setTrained({ ...settings }),
    stop: () => setTrained(null),
  }
}
type TrainedRun = ReturnType<typeof useTrainedRun>

function TrainBar({ run, label = 'Train', status }: { run: TrainedRun; label?: string; status: string }) {
  return (
    <div className="flex w-full flex-wrap items-center gap-3 text-xs">
      <button
        type="button"
        className="rounded-md border border-input px-3 py-1 font-medium hover:bg-muted"
        onClick={run.running ? run.stop : run.train}
      >
        {run.running ? 'Stop' : label}
      </button>
      {run.running && <progress className="h-1.5 w-32" value={run.progress} max={1} />}
      <span className="text-muted-foreground">
        {run.error ? String(run.error) : status}
        {run.stale && !run.running ? ` · settings changed: press ${label} to rerun` : ''}
      </span>
    </div>
  )
}

/** Vertical bars as rectangles centred on xs. */
const vbars = (xs: readonly number[], ys: readonly number[], width: number, colour: string, name: string) =>
  polygons(
    ys.map((y, k) => {
      const x = xs[k] ?? 0
      const corners: [number, number][] = [
        [x - width / 2, 0],
        [x + width / 2, 0],
        [x + width / 2, y],
        [x - width / 2, y],
      ]
      return { name, colour, opacity: 1, edges: false, points: corners }
    }),
  )

// ── The page ─────────────────────────────────────────────────────────────────────────────────────────────────────────

export function HyphenationShowcase() {
  const data = useMemo(() => hyphenationData(), [])
  const patterns = useMemo(() => liangPatterns(), [])
  const testLabels = useMemo(() => data.testTags.flatMap((t) => t.slice(0, -1)), [data])
  const liangScores = useMemo(
    () =>
      hyphenScores(
        data.testTags,
        data.testWords.map((w) => liangHyphens(patterns, w).hyphens),
      ),
    [data, patterns],
  )

  // The neural taggers, both trained side by side in the worker.
  const { values, set } = useParams({ steps: 600, seed: 0, threshold: 0.5 })
  const taggerSettings: TaggerSettings = { steps: values.steps, seed: values.seed }
  const tagger = useTrainedRun<TaggerSettings, TaggerRun>(taggerSettings, createTaggerWorker, 'training')
  const taggerRun = tagger.shown?.result ?? null
  const shots = useMemo(() => taggerRun?.checkpoints ?? [], [taggerRun])
  const playback = usePlayback(Math.max(1, shots.length), { fps: 3 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [taggerRun, pause, seek])
  const shotIndex = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[shotIndex]
  const threshold = values.threshold
  const setThreshold = (v: number) => set({ threshold: Math.round(100 * Math.max(0.05, Math.min(0.95, v))) / 100 })
  const windowParams = useMemo(() => (shot ? reviveWindow(shot.window) : null), [shot])
  const rnnParams = useMemo(() => (shot ? reviveRnn(shot.rnn) : null), [shot])

  // Held-out probabilities of the checkpoint, split back into words.
  const byWord = useCallback(
    (flat: readonly number[]) => {
      let at = 0
      return data.testWords.map((w) => {
        const k = Math.max(0, w.length - 1)
        const out = flat.slice(at, at + k)
        at += k
        return out
      })
    },
    [data],
  )
  const windowScores = useMemo(
    () =>
      shot
        ? hyphenScores(
            data.testTags,
            byWord(shot.windowTest).map((p) => cut(p, threshold)),
          )
        : null,
    [shot, data, byWord, threshold],
  )
  const rnnScores = useMemo(
    () =>
      shot
        ? hyphenScores(
            data.testTags,
            byWord(shot.rnnTest).map((p) => cut(p, threshold)),
          )
        : null,
    [shot, data, byWord, threshold],
  )

  // The linear-chain CRF (classic CRF++ templates, L-BFGS), the fourth method; its own page varies the settings.
  const crfRun = useTrainedRun<CrfSettings, CrfRunResult>(DEFAULT_CRF, createCrfWorker, 'training the CRF')
  const crfShown = crfRun.shown
  const crfModel = useMemo(() => (crfShown ? reviveCrf(crfShown.settings, crfShown.result.params) : null), [crfShown])
  const crfScores = useMemo(
    () =>
      crfModel
        ? hyphenScores(
            data.testTags,
            data.testWords.map((w) => crfHyphens(crfModel, w)),
          )
        : null,
    [crfModel, data],
  )

  const scoreRows = [
    { name: "Liang's patterns", slot: LIANG_SLOT, scores: liangScores, note: '(TeX hyph-en-us)' },
    {
      name: 'window MLP',
      slot: WINDOW_SLOT,
      scores: windowScores,
      note: shot ? `(step ${shot.step}, threshold ${threshold.toFixed(2)})` : '(press Train)',
    },
    {
      name: 'BiLSTM',
      slot: RNN_SLOT,
      scores: rnnScores,
      note: shot ? `(step ${shot.step}, threshold ${threshold.toFixed(2)})` : '(press Train)',
    },
    {
      name: 'linear-chain CRF',
      slot: CRF_SLOT,
      scores: crfScores,
      note: crfShown ? `(Viterbi, iteration ${crfShown.result.iterations})` : '(press Train in row 4)',
    },
  ]

  return (
    <>
      <TaggerFigure
        steps={values.steps}
        seed={values.seed}
        set={set}
        tagger={tagger}
        run={taggerRun}
        shotIndex={shotIndex}
        playback={playback}
        threshold={threshold}
        setThreshold={setThreshold}
        testLabels={testLabels}
        scoreRows={scoreRows}
        crf={crfRun}
        crfIterations={crfShown?.result.iterations ?? null}
      />
      <WordFigure
        data={data}
        patterns={patterns}
        windowParams={windowParams}
        rnnParams={rnnParams}
        step={shot?.step ?? null}
        threshold={threshold}
        setThreshold={setThreshold}
        crfHyphensOf={crfModel ? (w: string) => crfHyphens(crfModel, w) : null}
        crfIterations={crfShown?.result.iterations ?? null}
      />
    </>
  )
}

// ── Figure 1: neural taggers ─────────────────────────────────────────────────────────────────────────────────────────

function TaggerFigure({
  steps,
  seed,
  set,
  tagger,
  run,
  shotIndex,
  playback,
  threshold,
  setThreshold,
  testLabels,
  scoreRows,
  crf,
  crfIterations,
}: {
  steps: number
  seed: number
  set: (patch: { steps?: number; seed?: number }) => void
  tagger: TrainedRun
  run: TaggerRun | null
  shotIndex: number
  playback: ReturnType<typeof usePlayback>
  threshold: number
  setThreshold: (t: number) => void
  testLabels: readonly number[]
  scoreRows: { name: string; slot: number; scores: HyphenScores | null; note?: string }[]
  crf: TrainedRun
  crfIterations: number | null
}) {
  const t = useTokens()
  const shots = useMemo(() => run?.checkpoints ?? [], [run])
  const shot = shots[shotIndex]
  const losses = useMemo(() => {
    if (!run) return null
    const n = run.windowLosses.length
    const stride = Math.max(1, Math.floor(n / 300))
    const x: number[] = []
    const w: number[] = []
    const r: number[] = []
    for (let i = 0; i < n; i += stride) {
      x.push(i + 1)
      w.push(run.windowLosses[i] ?? Number.NaN)
      r.push(run.rnnLosses[i] ?? Number.NaN)
    }
    return { x, w, r }
  }, [run])
  // Precision and recall against the threshold, and the precision–recall curve, at the checkpoint shown.
  const sweeps = useMemo(() => {
    if (!shot) return null
    const of = (p: readonly number[]) => {
      const c = precisionRecallCurve([...testLabels], [...p])
      const th = Array.from(toFlat(c.thresholds), Number)
      const P = Array.from(toFlat(c.precision), Number)
      const R = Array.from(toFlat(c.recall), Number)
      // Thin to about 300 points, keeping the order (thresholds increase).
      const stride = Math.max(1, Math.floor(th.length / 300))
      const keep = th.map((_, i) => i).filter((i) => i % stride === 0)
      return { t: keep.map((i) => th[i] ?? 0), P: keep.map((i) => P[i] ?? 0), R: keep.map((i) => R[i] ?? 0) }
    }
    return { window: of(shot.windowTest), rnn: of(shot.rnnTest) }
  }, [shot, testLabels])
  const [ws, rs] = [scoreRows[1]?.scores ?? null, scoreRows[2]?.scores ?? null]
  const others = scoreRows.filter((r) => r.slot === CRF_SLOT || r.slot === LIANG_SLOT)
  const { pause, seek } = playback

  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        losses
          ? [
              lines([
                { name: 'window MLP', x: losses.x, y: losses.w, colour: slot(t, WINDOW_SLOT), width: 1 },
                { name: 'BiLSTM', x: losses.x, y: losses.r, colour: slot(t, RNN_SLOT), width: 1 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'training loss',
          x: { label: 'step', limits: [0, Math.max(1, run?.steps ?? steps)] },
          y: {
            label: 'loss (nats per letter)',
            limits: [0, Math.max(0.1, ...(losses?.w ?? []), ...(losses?.r ?? []).filter(Number.isFinite)) * 1.05],
          },
        },
      ),
    [losses, t, run, steps],
  )
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        sweeps
          ? [
              lines([
                { name: 'window precision', x: sweeps.window.t, y: sweeps.window.P, colour: slot(t, WINDOW_SLOT) },
                {
                  name: 'window recall',
                  x: sweeps.window.t,
                  y: sweeps.window.R,
                  colour: slot(t, WINDOW_SLOT),
                  dash: 'dashed',
                },
                { name: 'BiLSTM precision', x: sweeps.rnn.t, y: sweeps.rnn.P, colour: slot(t, RNN_SLOT) },
                { name: 'BiLSTM recall', x: sweeps.rnn.t, y: sweeps.rnn.R, colour: slot(t, RNN_SLOT), dash: 'dashed' },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'precision and recall against the threshold',
          x: { label: 'threshold on P(hyphen)', limits: [0, 1] },
          y: { label: 'precision / recall', limits: [0, 1] },
        },
      ),
    [sweeps, t],
  )
  const buildPr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(sweeps
            ? [
                lines([
                  { name: 'window MLP', x: sweeps.window.R, y: sweeps.window.P, colour: slot(t, WINDOW_SLOT) },
                  { name: 'BiLSTM', x: sweeps.rnn.R, y: sweeps.rnn.P, colour: slot(t, RNN_SLOT) },
                ]),
              ]
            : []),
          points(
            [
              ...(ws ? [{ name: 'window MLP at the threshold', s: ws, k: WINDOW_SLOT }] : []),
              ...(rs ? [{ name: 'BiLSTM at the threshold', s: rs, k: RNN_SLOT }] : []),
              ...others.flatMap((o) => (o.scores ? [{ name: o.name, s: o.scores, k: o.slot }] : [])),
            ].map((p) => ({ name: p.name, x: [p.s.recall], y: [p.s.precision], colour: slot(t, p.k), size: 10 })),
          ),
        ],
        {
          figure: fig,
          title: 'precision–recall on held-out words',
          x: { label: 'recall', limits: [0, 1] },
          y: { label: 'precision', limits: [0, 1] },
        },
      ),
    [sweeps, ws, rs, others, t],
  )
  const done = Math.round((tagger.progress ?? 0) * steps)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Neural taggers: a window MLP and a BiLSTM"
      purpose="Two networks learn P(hyphen after this letter) from the same training words: a NETtalk-style MLP that sees seven letters, and a bidirectional LSTM that reads the whole word. A threshold turns probabilities into hyphens; raising it trades recall for precision."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="Adam steps (each model)"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={5000}
              step={1}
              integer
              ladder={[200, 400, 600, 900]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
            <NumberField
              label="hyphen if P ≥"
              value={threshold}
              onChange={setThreshold}
              min={0.05}
              max={0.95}
              step={0.01}
            />
          </div>
          <TrainBar
            run={tagger}
            status={tagger.running ? `${done} / ${steps} steps` : run ? `${run.steps} steps trained` : 'not trained'}
          />
          {shots.length > 0 && <Player controller={playback} stamp={(k) => `step ${shots[k]?.step ?? 0}`} />}
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">
              4 · a linear-chain CRF (classic CRF++ templates, L-BFGS, -c 1)
            </span>
            <TrainBar
              run={crf}
              status={
                crf.running
                  ? `${Math.round((crf.progress ?? 0) * DEFAULT_CRF.maxIterations)} / ${DEFAULT_CRF.maxIterations} iterations`
                  : crfIterations !== null
                    ? `${crfIterations} iterations`
                    : 'not trained'
              }
            />
          </div>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'window MLP precision', value: ws ? pct(ws.precision) : '—' },
        { label: 'recall', value: ws ? pct(ws.recall) : '—' },
        { label: 'F₀.₅', value: ws ? pct(ws.fHalf) : '—' },
        { label: 'BiLSTM precision', value: rs ? pct(rs.precision) : '—' },
        { label: 'recall', value: rs ? pct(rs.recall) : '—' },
        { label: 'F₀.₅', value: rs ? pct(rs.fHalf) : '—' },
      ]}
      caption="Both models are composed from omai-engine modules (Embedding, mlp with Tanh, a bidirectional LSTM, Linear) and trained in the worker, one Adam step of each per step: the window MLP (7 letters × 8-dimensional embeddings → 32 tanh units → 1 logit; 256 windows a step) and a bidirectional LSTM (12-dimensional embeddings, 24 units each way; 32 words of one length a step) over .word., both by binary cross-entropy on the dictionary labels. Scores count every gap of the held-out words. A wrong hyphen is worse than a missed one in typesetting, so precision and F₀.₅ (precision weighted four times as heavily as recall) lead the table. Drag the threshold line on the middle chart, or the step line on the loss chart, or play the checkpoints. On the precision–recall chart, the dots are each model at the threshold, Liang's published patterns and the CRF. The default run (600 steps) takes about a minute in the worker. Row 4 trains a fourth method, the CRF page's linear-chain CRF over CRF++ templates (letters −2 … +3 around the gap, n-grams across it, the vowel/consonant pattern) by L-BFGS; its hyphens are its Viterbi path, so it is one point on the precision–recall chart."
    >
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <ResponsiveChart
          aspect={1.1}
          build={buildLoss}
          overlay={
            shot && shots.length > 1 ? (
              <DraggableLine
                axis="x"
                value={shot.step}
                onChange={(s) => {
                  let best = 0
                  shots.forEach((c, i) => {
                    if (Math.abs(c.step - s) < Math.abs((shots[best]?.step ?? 0) - s)) best = i
                  })
                  pause()
                  seek(best)
                }}
                min={0}
                max={run?.steps ?? steps}
                step={1}
                label={`step ${shot.step}`}
              />
            ) : undefined
          }
        />
        <ResponsiveChart
          aspect={1.1}
          build={buildSweep}
          overlay={
            <DraggableLine
              axis="x"
              value={threshold}
              onChange={setThreshold}
              min={0.05}
              max={0.95}
              step={0.01}
              label={`threshold ${threshold.toFixed(2)}`}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildPr} />
      </div>
      <div className="mt-2 overflow-x-auto">
        <ScoreTable rows={scoreRows} />
      </div>
    </FigureFrame>
  )
}

// ── Figure 2: any word ───────────────────────────────────────────────────────────────────────────────────────────────

function WordFigure({
  data,
  patterns,
  windowParams,
  rnnParams,
  step,
  threshold,
  setThreshold,
  crfHyphensOf,
  crfIterations,
}: {
  data: HyphenationData
  patterns: HyphenationPatterns
  windowParams: WindowParams | null
  rnnParams: RnnParams | null
  step: number | null
  threshold: number
  setThreshold: (t: number) => void
  crfHyphensOf: ((word: string) => number[]) | null
  crfIterations: number | null
}) {
  const t = useTokens()
  const [typed, setTyped] = useState('hyphenation')
  const word = useMemo(
    () =>
      typed
        .toLowerCase()
        .replace(/[^a-z]/g, '')
        .slice(0, LONGEST),
    [typed],
  )
  const valid = word.length >= 2
  const truth = valid ? (data.truth.get(word) ?? null) : null
  const split = !truth ? 'not in the list' : data.testSet.has(word) ? 'a held-out word' : 'a training word'

  // Liang's matching, step by step through the start positions of .word. (opening fully matched).
  const liang = useMemo(() => (valid ? liangHyphens(patterns, word) : null), [patterns, word, valid])
  const starts = valid ? word.length + 2 : 1
  const playback = usePlayback(starts, { fps: 2 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(starts - 1)
  }, [word, starts, pause, seek])
  const at = Math.min(playback.frame, starts - 1)
  const liangState = useMemo(
    () => (liang ? liangStateAt(word, liang.matches, patterns, at) : null),
    [liang, word, patterns, at],
  )
  const liangNow = useMemo(() => {
    if (!liangState) return null
    // Odd gap values inside the margins (leftMin = rightMin = 1) are hyphens; the exceptions override at the end.
    const n = word.length
    return liangState.slots.flatMap((v, g) => (v % 2 === 1 && g - 2 >= 0 && g - 2 <= n - 2 ? [g - 2] : []))
  }, [liangState, word])

  const probs = useMemo(() => {
    if (!valid || !windowParams || !rnnParams) return null
    return {
      window: windowProbabilities(windowParams, [word])[0] ?? [],
      rnn: rnnProbabilities(rnnParams, [word])[0] ?? [],
    }
  }, [valid, word, windowParams, rnnParams])

  // Saliency for one gap: by default the gap the BiLSTM is surest of.
  const [gap, setGap] = useState<{ word: string; gap: number } | null>(null)
  const n = word.length
  const surest = probs && probs.rnn.length > 0 ? probs.rnn.indexOf(Math.max(...probs.rnn)) : 0
  const focus = gap && gap.word === word ? Math.min(gap.gap, n - 2) : surest
  const sal = useMemo(
    () => (probs && windowParams && rnnParams ? saliency(windowParams, rnnParams, word, focus) : null),
    [probs, windowParams, rnnParams, word, focus],
  )
  const gapLabels = Array.from({ length: Math.max(0, n - 1) }, (_, i) => `${word[i]}|${word[i + 1]}`)

  const methods: { name: string; slot: number; hyphens: readonly number[] | null; note: string }[] = [
    { name: "Liang's patterns", slot: LIANG_SLOT, hyphens: liang?.hyphens ?? null, note: 'TeX hyph-en-us' },
    {
      name: 'window MLP',
      slot: WINDOW_SLOT,
      hyphens: probs ? cut(probs.window, threshold) : null,
      note: probs ? `step ${step}, P ≥ ${threshold.toFixed(2)}` : 'train the taggers above',
    },
    {
      name: 'BiLSTM',
      slot: RNN_SLOT,
      hyphens: probs ? cut(probs.rnn, threshold) : null,
      note: probs ? `step ${step}, P ≥ ${threshold.toFixed(2)}` : 'train the taggers above',
    },
    {
      name: 'linear-chain CRF',
      slot: CRF_SLOT,
      hyphens: crfHyphensOf && valid ? crfHyphensOf(word) : null,
      note: crfIterations !== null ? `Viterbi, iteration ${crfIterations}` : 'train the CRF above (row 4)',
    },
  ]

  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(probs
            ? [
                vbars(
                  gapLabels.map((_, i) => i - 0.18),
                  probs.window,
                  0.34,
                  slot(t, WINDOW_SLOT),
                  'window MLP',
                ),
                vbars(
                  gapLabels.map((_, i) => i + 0.18),
                  probs.rnn,
                  0.34,
                  slot(t, RNN_SLOT),
                  'BiLSTM',
                ),
              ]
            : []),
          ...(truth && truth.length > 0
            ? [
                points([
                  {
                    name: 'dictionary point',
                    x: [...truth],
                    y: truth.map(() => 0.98),
                    colour: t.fg,
                    size: 7,
                    symbol: 'diamond',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'P(hyphen) per gap',
          x: {
            label: 'gap',
            limits: [-0.5, Math.max(0.5, gapLabels.length - 0.5)],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (gapLabels[v] ?? '') : ''),
          },
          y: { label: 'P(hyphen)', limits: [0, 1] },
        },
      ),
    [probs, gapLabels, truth, t],
  )
  const buildSaliency = useCallback(
    (fig: Figure) => {
      if (!sal) return cartesian([], { figure: fig })
      const all = [...sal.rnn, ...sal.window].filter(Number.isFinite).map(Math.abs)
      const m = Math.max(1e-6, ...all)
      return cartesian(
        [
          heatmap([sal.rnn, sal.window], {
            x: [...word].map((_, j) => j),
            y: [0, 1],
            smooth: 'cells',
            ramp: 'rdbu',
            centre: 0,
            range: [-m, m],
            label: 'Δ logit',
          }),
        ],
        {
          figure: fig,
          title: `which letters decide the gap ${gapLabels[focus] ?? ''}`,
          x: {
            label: 'letter',
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? `${v} ${word[v] ?? ''}` : ''),
          },
          y: {
            ticks: { interval: 1 },
            format: (v: number) => (v === 0 ? 'BiLSTM' : v === 1 ? 'MLP' : ''),
          },
        },
      )
    },
    [sal, word, gapLabels, focus],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Type any word"
      purpose="Each method's hyphenation of a word you type, side by side with the dictionary's when the word is listed; the patterns that fire at every gap, in the classic layout; and each network's probability and which letters it relied on."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <input
              aria-label="word"
              value={typed}
              onChange={(e) => setTyped(e.target.value)}
              className="h-8 max-w-48 rounded-md border border-input bg-transparent px-2 font-mono"
            />
            {EXAMPLES.map((w) => (
              <button
                key={w}
                type="button"
                className="rounded-md border border-input px-2 py-0.5 text-xs hover:bg-muted"
                onClick={() => setTyped(w)}
              >
                {w}
              </button>
            ))}
            <button
              type="button"
              className="rounded-md border border-input px-2 py-0.5 text-xs hover:bg-muted"
              onClick={() => setTyped(data.testWords[(word.length * 37 + 11) % data.testWords.length] ?? 'hyphenation')}
            >
              a held-out word
            </button>
          </div>
          {valid && (
            <Player
              controller={playback}
              stamp={(k) => (k === 0 ? 'nothing matched' : `patterns from “${liangState?.dotted[k - 1] ?? ''}” (${k})`)}
            />
          )}
          <NumberField
            label="hyphen if P ≥"
            value={threshold}
            onChange={setThreshold}
            min={0.05}
            max={0.95}
            step={0.01}
          />
        </div>
      }
      playback={playback}
      readouts={
        valid
          ? [
              { label: 'word', value: `${word} (${split})` },
              { label: 'dictionary', value: truth ? markHyphens(word, truth) : '—' },
              ...(liangNow ? [{ label: 'Liang at this start', value: markHyphens(word, liangNow) }] : []),
            ]
          : []
      }
      caption='Hyphens are marked against the Moby dictionary when the word is listed: green where the dictionary agrees, red where it does not, and a dot where the dictionary has a point the method missed. Dictionary points are not the only acceptable ones: Moby splits by syllable ("man-y", "a-bout"), where a typesetter would not break, and some "wrong" hyphens are defensible breaks. Liang&apos;s layout lists every pattern of TeX&apos;s published US English set (omai hyphenationPatternsEnUs, matched by hyphenate) that matched .word. under the letters it covers, its digits in the gaps (odd in the primary colour); the bottom row is the largest digit per gap, with odd ones hyphenated. The player steps through the start positions of the matching, opening fully matched; the patterns starting at the current position are shaded. The bars are each network&apos;s P(hyphen) per gap at the checkpoint shown above, the line the threshold (drag it). The saliency chart shows, for the gap picked below the bars, how much the logit drops when each letter is replaced by padding (occlusion): the window MLP sees only three letters each side.'
    >
      {!valid ? (
        <div className="py-6 text-center text-sm text-muted-foreground">Type a word of at least two letters a–z.</div>
      ) : (
        <div className="flex flex-col gap-3">
          <table className="w-full text-sm">
            <tbody>
              <tr className="border-b border-border">
                <td className="py-1 pr-3 text-muted-foreground">dictionary (Moby)</td>
                <td className="py-1 pr-3">
                  {truth ? (
                    <Marked word={word} hyphens={truth} truth={null} />
                  ) : (
                    <span className="text-muted-foreground">{word} is not listed</span>
                  )}
                </td>
                <td className="py-1 text-xs text-muted-foreground">{split}</td>
              </tr>
              {methods.map((m) => (
                <tr key={m.name} className="border-b border-border">
                  <td className="py-1 pr-3">
                    <span className="mr-1.5 inline-block size-2 rounded-full" style={{ background: slot(t, m.slot) }} />
                    {m.name}
                  </td>
                  <td className="py-1 pr-3">
                    {m.hyphens ? (
                      <Marked word={word} hyphens={m.hyphens} truth={truth} />
                    ) : (
                      <span className="text-muted-foreground">—</span>
                    )}
                  </td>
                  <td className="py-1 text-xs text-muted-foreground">{m.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="grid gap-3 lg:grid-cols-2">
            <div>
              <div className="mb-1 text-xs text-muted-foreground">
                Liang&apos;s patterns that matched, and the gap values
              </div>
              {liangState && liangNow ? <LiangLayout state={liangState} hyphens={liangNow} /> : null}
            </div>
            <div className="flex flex-col gap-1">
              <ResponsiveChart
                aspect={720 / 260}
                build={buildBars}
                overlay={
                  probs ? (
                    <DraggableLine
                      axis="y"
                      value={threshold}
                      onChange={setThreshold}
                      min={0.05}
                      max={0.95}
                      step={0.01}
                      label={`threshold ${threshold.toFixed(2)}`}
                    />
                  ) : undefined
                }
              />
              {probs && (
                <>
                  <div className="flex flex-wrap items-center gap-1 text-xs">
                    <span className="text-muted-foreground">saliency for gap</span>
                    {gapLabels.map((g, i) => (
                      <button
                        key={i}
                        type="button"
                        aria-label={`gap ${g}`}
                        onClick={() => setGap({ word, gap: i })}
                        className={
                          'rounded border px-1 font-mono ' +
                          (i === focus ? 'border-foreground bg-muted' : 'border-border')
                        }
                      >
                        {g}
                      </button>
                    ))}
                  </div>
                  <ResponsiveChart aspect={720 / 180} build={buildSaliency} />
                  <span className="text-xs text-muted-foreground">
                    the window MLP sees {RADIUS} letters each side; blank cells lie outside its window
                  </span>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </FigureFrame>
  )
}
