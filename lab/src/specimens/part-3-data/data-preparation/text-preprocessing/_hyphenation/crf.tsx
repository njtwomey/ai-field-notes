/**
 * The hyphenation CRF on omai-engine: hyphenation as tagging (each letter gets B, a hyphen follows, or O) over the Moby
 * sample of `hyphenationWords`, a linear-chain `crf` over CRF++ templates (`crfppExtractor` on
 * `hyphenationTables`) trained by L-BFGS or OWL-QN in a worker (./crf.worker.ts), compared with Liang's algorithm on
 * the TeX en-US patterns (`hyphenate`, `hyphenationPatternsEnUs`).
 */
import { useCallback, useMemo, useState, type ReactNode } from 'react'
import { hyphenationPatternsEnUs, hyphenationTables } from 'omai-engine/datasets'
import { crf, crfppExtractor, type CrfFitted, type CrfSequence } from 'omai-engine/pgm'
import { hyphenate } from 'omai-engine/text'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import {
  gapScores,
  HYPHENATION_TEMPLATES,
  hyphenationSplit,
  hyphensOf,
  type CrfRunInput,
  type CrfRunResult,
  type GapScores,
} from './crf-run'

type Decision = 'viterbi' | 'posterior'
const DECISIONS: { value: Decision; label: string }[] = [
  { value: 'viterbi', label: 'Viterbi (MAP sequence)' },
  { value: 'posterior', label: 'marginal (posterior)' },
]
const DECISION_NAME: Record<Decision, string> = { viterbi: 'Viterbi', posterior: 'posterior' }
type Optimiser = 'lbfgs' | 'owlqn'
const OPTIMISERS: { value: Optimiser; label: string }[] = [
  { value: 'lbfgs', label: 'L-BFGS (L2)' },
  { value: 'owlqn', label: 'OWL-QN (L1 + L2)' },
]
const PRESETS = Object.keys(HYPHENATION_TEMPLATES).map((value) => ({ value, label: value }))
const LIANG_SLOT = 0
const CRF_SLOT = 3
const LONGEST = 15
const EXAMPLES = ['hyphenation', 'computer', 'information', 'probability', 'beautiful', 'understanding', 'monkey']

const pct = (v: number) => (Number.isFinite(v) ? `${(100 * v).toFixed(1)}%` : '—')
const createWorker = () => new Worker(new URL('./crf.worker.ts', import.meta.url), { type: 'module' })

type Model = CrfFitted<CrfSequence>
type Split = ReturnType<typeof hyphenationSplit>

/** A finished run, kept for the comparison of optimisers. */
interface RunRecord {
  readonly id: number
  readonly settings: CrfRunInput
  readonly result: CrfRunResult
}

const describe = (s: CrfRunInput) => (s.c1 > 0 ? `OWL-QN c₁ ${s.c1}, c₂ ${s.c2}` : `L-BFGS c₂ ${s.c2}`)
const presetOf = (templates: string) =>
  Object.entries(HYPHENATION_TEMPLATES).find(([, v]) => v === templates)?.[0] ?? 'edited'

/** The CRF's hyphens of a word: Viterbi, or wherever P(B) > ½; with the marginals P(B) per letter. */
function crfHyphens(model: Model, word: string, decision: Decision) {
  const table = hyphenationTables([word])[0]
  const marginals = model.predictMarginalsSingle(table).map((m) => m['B'] ?? 0)
  const tags =
    decision === 'viterbi'
      ? model.predictSingle(table).map((l) => (l === 'B' ? 1 : 0))
      : marginals.map((p) => (p > 0.5 ? 1 : 0))
  return { hyphens: hyphensOf(tags), marginals }
}

/** Liang's hyphens of a word (the letters a hyphen follows) from the TeX patterns. */
const liangHyphens = (patterns: ReturnType<typeof hyphenationPatternsEnUs>, word: string) =>
  hyphenate(word, patterns).points.map((p) => p - 1)

/** A word with its hyphens; against the dictionary's, wrong hyphens in the danger colour and missed points as dots. */
function Marked({
  word,
  hyphens,
  truth,
}: {
  word: string
  hyphens: readonly number[]
  truth: readonly number[] | null
}) {
  const t = useTokens()
  const got = new Set(hyphens)
  const want = new Set(truth ?? [])
  return (
    <span className="font-mono">
      {[...word].map((c, i) => (
        <span key={i}>
          {c}
          {got.has(i) && i < word.length - 1 ? (
            <span style={{ color: truth && !want.has(i) ? t.danger : t.fg, fontWeight: 700 }}>-</span>
          ) : truth && want.has(i) && i < word.length - 1 ? (
            <span style={{ color: t.danger }}>·</span>
          ) : null}
        </span>
      ))}
    </span>
  )
}

function ScoreTable({ rows }: { rows: { name: string; colour: string; scores: GapScores | null; note: string }[] }) {
  return (
    <table className="w-full text-xs">
      <thead>
        <tr className="text-left opacity-70">
          <th className="py-1 pr-2 font-medium">method</th>
          <th className="py-1 pr-2 font-medium">precision</th>
          <th className="py-1 pr-2 font-medium">recall</th>
          <th className="py-1 font-medium">F₀.₅</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.name} className="border-t border-current/10">
            <td className="py-0.5 pr-2">
              <span className="mr-1 inline-block size-2 rounded-full" style={{ background: r.colour }} />
              {r.name} <span className="opacity-60">{r.note}</span>
            </td>
            <td className="py-0.5 pr-2 font-semibold">{r.scores ? pct(r.scores.precision) : '—'}</td>
            <td className="py-0.5 pr-2">{r.scores ? pct(r.scores.recall) : '—'}</td>
            <td className="py-0.5">{r.scores ? pct(r.scores.fHalf) : '—'}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Empty({ children }: { children: ReactNode }) {
  return <div className="py-8 text-center text-sm opacity-70">{children}</div>
}

const button = (on: boolean) =>
  `rounded border px-2 py-0.5 text-xs ${on ? 'border-current font-semibold' : 'border-current/20'}`

export function HyphenationCrfShowcase() {
  const t = useTokens()
  const split = useMemo(() => hyphenationSplit(), [])
  const [source, setSource] = useState(HYPHENATION_TEMPLATES.classic)
  const parseError = useMemo(() => {
    try {
      crfppExtractor(source)
      return null
    } catch (e) {
      return e instanceof Error ? e.message : String(e)
    }
  }, [source])
  const { values, set } = useParams({
    trainWords: 0,
    minFrequency: 1,
    maxIterations: 60,
    optimiser: 'lbfgs' as Optimiser,
    c1: 0.5,
    c2: 0.05,
    decision: 'viterbi' as Decision,
  })
  const { trainWords, minFrequency, maxIterations, optimiser, c1, c2, decision } = values
  const settings: CrfRunInput = useMemo(
    () => ({ templates: source, trainWords, minFrequency, maxIterations, c1: optimiser === 'owlqn' ? c1 : 0, c2 }),
    [source, trainWords, minFrequency, maxIterations, optimiser, c1, c2],
  )
  // A run starts on Train: the job is idle until a request exists, and each request is a new input.
  const [requested, setRequested] = useState<CrfRunInput | null>(null)
  const stages = useMemo(
    () => [workerStage<unknown, CrfRunResult>({ name: 'training', createWorker, input: () => requested })],
    [requested],
  )
  const job = useJob<CrfRunResult>({ stages, inputs: [requested], active: requested !== null })
  const [records, setRecords] = useState<RunRecord[]>([])
  const latest = records.at(-1) ?? null
  if (job.phase === 'done' && job.result && requested && latest?.result !== job.result)
    setRecords([...records, { id: records.length + 1, settings: requested, result: job.result }])
  const running = requested !== null && job.phase !== 'done' && job.phase !== 'error'
  const model = useMemo(
    () => (latest ? crf({ features: crfppExtractor(latest.settings.templates) }).revive(latest.result.params) : null),
    [latest],
  )
  const result = latest?.result ?? null
  const patterns = useMemo(() => hyphenationPatternsEnUs(), [])
  const liangScores = useMemo(
    () =>
      gapScores(
        split.test.map((i) => split.tags[i]),
        split.test.map((i) => {
          const w = split.words[i]
          const h = new Set(liangHyphens(patterns, w))
          return [...w].map((_, k) => (h.has(k) ? 1 : 0))
        }),
      ),
    [split, patterns],
  )
  const crfScores = result ? (decision === 'viterbi' ? result.viterbi : result.posterior) : null
  const scoreRows = [
    { name: "Liang's algorithm", colour: slot(t, LIANG_SLOT), scores: liangScores, note: '(TeX en-US patterns)' },
    {
      name: 'linear-chain CRF',
      colour: slot(t, CRF_SLOT),
      scores: crfScores,
      note: result ? `(${DECISION_NAME[decision]}, iteration ${result.iterations})` : '(press Train above)',
    },
  ]
  const decisionControl = (
    <ControlPanel title="decision">
      <Choice label="decode by" value={decision} options={DECISIONS} onChange={(v) => set({ decision: v })} />
    </ControlPanel>
  )
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                {
                  name: 'objective',
                  x: result.history.iteration,
                  y: result.history.objective,
                  colour: slot(t, CRF_SLOT),
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          legend: false,
          title: 'penalised objective',
          x: { label: 'iteration' },
          y: { label: 'objective', scale: 'log' },
        },
      ),
    [result, t],
  )
  const buildNonzeros = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                {
                  name: 'non-zero weights',
                  x: result.history.iteration,
                  y: result.history.nonzeros,
                  colour: slot(t, 2),
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          legend: false,
          title: 'non-zero weights',
          x: { label: 'iteration' },
          y: { label: 'weights' },
        },
      ),
    [result, t],
  )
  const buildHeldOut = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                {
                  name: 'precision',
                  x: result.history.scoredAt,
                  y: result.history.precision,
                  colour: slot(t, 0),
                  markers: true,
                },
                {
                  name: 'recall',
                  x: result.history.scoredAt,
                  y: result.history.recall,
                  colour: slot(t, 1),
                  markers: true,
                },
                { name: 'F₀.₅', x: result.history.scoredAt, y: result.history.fHalf, colour: t.fg, dash: 'dashed' },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'held-out gaps (Viterbi)',
          x: { label: 'iteration' },
          y: { label: 'score', limits: [0.5, 1] },
        },
      ),
    [result, t],
  )
  const earlier = records.slice(0, -1)
  const buildPr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            scoreRows.flatMap((r) =>
              r.scores
                ? [{ name: r.name, x: [r.scores.recall], y: [r.scores.precision], colour: r.colour, size: 11 }]
                : [],
            ),
          ),
          ...(earlier.length
            ? [
                points([
                  {
                    name: 'earlier CRF runs',
                    x: earlier.map((r) => (decision === 'viterbi' ? r.result.viterbi : r.result.posterior).recall),
                    y: earlier.map((r) => (decision === 'viterbi' ? r.result.viterbi : r.result.posterior).precision),
                    colour: t.muted,
                    size: 7,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'held-out precision and recall',
          x: { label: 'recall', limits: [0.5, 1] },
          y: { label: 'precision', limits: [0.5, 1] },
        },
      ),
    // scoreRows is rebuilt each render from these
    [earlier, decision, liangScores, crfScores, t],
  )
  const nonzero = result ? (result.history.nonzeros.at(-1) ?? 0) : 0
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Train a CRF hyphenator"
        purpose="Hyphenation as tagging: each letter gets B (a hyphen follows) or O, and a linear-chain CRF over CRF++ templates learns which letter n-grams around a gap predict a hyphen."
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · data and features" columns={3}>
              <NumberField
                label={`training words (0 = all ${split.train.length})`}
                value={trainWords}
                onChange={(v) => set({ trainWords: v })}
                min={0}
                max={split.train.length}
                integer
                ladder={[0, 1000, 3000]}
              />
              <NumberField
                label="-f: keep strings seen at least f times"
                value={minFrequency}
                onChange={(v) => set({ minFrequency: v })}
                min={1}
                max={20}
                integer
              />
              <NumberField
                label="most iterations"
                value={maxIterations}
                onChange={(v) => set({ maxIterations: v })}
                min={1}
                max={500}
                integer
                ladder={[30, 60, 100, 150]}
              />
            </ControlPanel>
            <ControlPanel title="2 · optimiser and regularisation" columns={3}>
              <Choice
                label="optimiser"
                value={optimiser}
                options={OPTIMISERS}
                onChange={(v) => set({ optimiser: v })}
              />
              {optimiser === 'owlqn' && (
                <NumberField
                  label="L1 c₁"
                  value={c1}
                  onChange={(v) => set({ c1: v })}
                  min={0.001}
                  max={10}
                  step={0.05}
                  ladder={[0.1, 0.5, 1]}
                />
              )}
              <NumberField
                label="L2 c₂"
                value={c2}
                onChange={(v) => set({ c2: v })}
                min={0}
                max={10}
                step={0.01}
                ladder={[0.01, 0.05, 0.5, 1]}
              />
            </ControlPanel>
            <ControlPanel title="3 · templates (CRF++ syntax)">
              <div className="flex w-full flex-col gap-2">
                <Select
                  label="preset"
                  value={presetOf(source)}
                  options={[
                    ...PRESETS,
                    ...(presetOf(source) === 'edited' ? [{ value: 'edited', label: 'edited' }] : []),
                  ]}
                  onChange={(v) => v !== 'edited' && setSource(HYPHENATION_TEMPLATES[v])}
                />
                <textarea
                  aria-label="templates"
                  className="h-40 w-full rounded border border-current/20 bg-transparent p-2 font-mono text-xs"
                  value={source}
                  onChange={(e) => setSource(e.target.value)}
                  spellCheck={false}
                />
                {parseError && (
                  <div className="text-xs" style={{ color: t.danger }}>
                    {parseError}
                  </div>
                )}
              </div>
            </ControlPanel>
            <div className="flex items-center gap-3 text-xs">
              <button
                type="button"
                className={button(true)}
                disabled={parseError !== null || running}
                onClick={() => setRequested({ ...settings })}
              >
                {running ? 'training…' : 'Train'}
              </button>
              <div className="h-1.5 w-48 rounded bg-current/10">
                <div
                  className="h-1.5 rounded"
                  style={{
                    width: `${Math.round(100 * (running ? job.progress : result ? 1 : 0))}%`,
                    background: slot(t, CRF_SLOT),
                  }}
                />
              </div>
              <span className="opacity-70">
                {running
                  ? `${Math.round(100 * job.progress)} % of ${requested?.maxIterations ?? maxIterations} iterations`
                  : result
                    ? `${result.iterations} iterations${result.converged ? ', converged' : ''}, ${(result.ms / 1000).toFixed(1)} s`
                    : 'not trained'}
              </span>
            </div>
          </div>
        }
        readouts={[
          { label: 'precision (Viterbi)', value: result ? pct(result.viterbi.precision) : '—' },
          { label: 'recall (Viterbi)', value: result ? pct(result.viterbi.recall) : '—' },
          { label: 'F₀.₅ (Viterbi)', value: result ? pct(result.viterbi.fHalf) : '—' },
          { label: 'precision (posterior)', value: result ? pct(result.posterior.precision) : '—' },
          { label: 'recall (posterior)', value: result ? pct(result.posterior.recall) : '—' },
          { label: 'attributes', value: result ? result.params.attributes.length.toLocaleString() : '—' },
          { label: 'non-zero weights', value: result ? nonzero.toLocaleString() : '—' },
          { label: 'time', value: result ? `${(result.ms / 1000).toFixed(1)} s` : '—' },
        ]}
        caption={`omai crf with crfppExtractor turns each training word of hyphenationWords into a table of [letter, class] (class V for a e i o u y, else C) with labels B or O, keeps the template strings seen at least f times, and trains in a worker one iteration at a time; every 5 iterations it hyphenates the ${split.test.length} held-out words by Viterbi and scores every gap. The classic preset reads letters −2 … +3 around the gap after the current letter, the bigrams, trigrams and a 4-gram across it, and the vowel/consonant pattern. c₂ is the L2 coefficient (CRF++'s -c C is c₂ = 1/(2C)); OWL-QN adds c₁‖λ‖₁ and keeps only the weights the data need. The default run (all training words, 60 L-BFGS iterations) takes about a minute.`}
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
          <ResponsiveChart aspect={1.2} build={buildObjective} />
          <ResponsiveChart aspect={1.2} build={buildNonzeros} />
          <ResponsiveChart aspect={1.2} build={buildHeldOut} />
        </div>
      </FigureFrame>

      <FigureFrame
        width="fill"
        height="auto"
        title="Against Liang's patterns, and L1 against L2"
        purpose="On the same held-out words, the CRF's hyphens are compared with Liang's algorithm on the TeX patterns; trained with OWL-QN, the CRF keeps a small fraction of its weights at the same precision."
        controls={decisionControl}
        caption="Every row counts the same gaps of the same held-out words. Liang's algorithm uses TeX's American English patterns, which were built for typesetting (fewer, safer breaks) rather than learnt from this dictionary. The run table collects each finished CRF run: train with L-BFGS, then switch the optimiser to OWL-QN and train again to see how many weights L1 keeps. A weight is non-zero when it is not exactly 0."
      >
        <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <div className="flex flex-col gap-3 overflow-x-auto">
            <ScoreTable rows={scoreRows} />
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left opacity-70">
                  <th className="py-1 pr-2 font-medium">CRF run</th>
                  <th className="py-1 pr-2 font-medium">templates</th>
                  <th className="py-1 pr-2 font-medium">precision</th>
                  <th className="py-1 pr-2 font-medium">recall</th>
                  <th className="py-1 pr-2 font-medium">non-zero weights</th>
                  <th className="py-1 font-medium">time</th>
                </tr>
              </thead>
              <tbody>
                {records.length === 0 && (
                  <tr>
                    <td colSpan={6} className="py-2 opacity-70">
                      Finished runs are listed here.
                    </td>
                  </tr>
                )}
                {records.map((r) => {
                  const s = decision === 'viterbi' ? r.result.viterbi : r.result.posterior
                  const nz = r.result.history.nonzeros.at(-1) ?? 0
                  const all =
                    r.result.params.state.length + r.result.params.transition.length + r.result.params.bigram.length
                  return (
                    <tr key={r.id} className="border-t border-current/10">
                      <td className="py-0.5 pr-2">{describe(r.settings)}</td>
                      <td className="py-0.5 pr-2">{presetOf(r.settings.templates)}</td>
                      <td className="py-0.5 pr-2 font-semibold">{pct(s.precision)}</td>
                      <td className="py-0.5 pr-2">{pct(s.recall)}</td>
                      <td className="py-0.5 pr-2">
                        {nz.toLocaleString()} / {all.toLocaleString()} ({pct(nz / Math.max(1, all))})
                      </td>
                      <td className="py-0.5">{(r.result.ms / 1000).toFixed(1)} s</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <ResponsiveChart aspect={1} build={buildPr} />
        </div>
      </FigureFrame>

      <WordFigure
        split={split}
        model={model}
        decision={decision}
        decisionControl={decisionControl}
        templates={latest?.settings.templates ?? null}
      />
      <FeaturesFigure model={model} />
      <ErrorsFigure split={split} model={model} decision={decision} />
    </>
  )
}

// ── Type a word ──────────────────────────────────────────────────────────────────────────────────────────────────────

function WordFigure({
  split,
  model,
  decision,
  decisionControl,
  templates,
}: {
  split: Split
  model: Model | null
  decision: Decision
  decisionControl: ReactNode
  templates: string | null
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
  const dictionary = useMemo(() => new Map(split.words.map((w, i) => [w, i])), [split])
  const truth = useMemo(() => {
    const i = dictionary.get(word)
    return i === undefined ? null : hyphensOf(split.tags[i])
  }, [dictionary, word, split])
  const result = useMemo(
    () => (model && valid ? crfHyphens(model, word, decision) : null),
    [model, word, valid, decision],
  )
  const other = useMemo(
    () => (model && valid ? crfHyphens(model, word, decision === 'viterbi' ? 'posterior' : 'viterbi') : null),
    [model, word, valid, decision],
  )
  const [pin, setPin] = useState<{ word: string; n: number } | null>(null)
  const [hover, setHover] = useState<number | null>(null)
  const pinned = pin && pin.word === word ? Math.min(pin.n, word.length - 1) : null
  const n = hover ?? pinned ?? (result ? result.marginals.indexOf(Math.max(...result.marginals)) : 0)
  // The strings firing at letter n, with their weights for O and B in the trained model.
  const firing = useMemo(() => {
    if (!model || !valid || !templates) return []
    const weights = model.stateFeatures()
    const edges = model.bigramFeatures()
    const table = hyphenationTables([word])[0]
    return crfppExtractor(templates)
      .explain(table, Math.max(0, n))
      .map((f) => ({
        template: f.template,
        feature: f.feature,
        kind: f.kind,
        o: f.kind === 'unigram' ? (weights[f.feature]?.['O'] ?? 0) : Number.NaN,
        b: f.kind === 'unigram' ? (weights[f.feature]?.['B'] ?? 0) : Number.NaN,
        edges: f.kind === 'bigram' ? edges[f.feature] : undefined,
      }))
  }, [model, valid, templates, word, n])
  const gaps = Math.max(0, word.length - 1)
  const buildBars = useCallback(
    (fig: Figure) => {
      if (!result) return cartesian([], { figure: fig })
      const x = Array.from({ length: gaps }, (_, i) => i)
      return cartesian(
        [
          histogram(x, {
            name: 'P(B | word)',
            bins: x.flatMap((i) => [i - 0.35, i + 0.35]),
            weights: result.marginals.slice(0, gaps),
            colour: slot(t, CRF_SLOT),
            opacity: 0.85,
          }),
          lines([{ name: '½', x: [-0.5, gaps - 0.5], y: [0.5, 0.5], colour: t.muted, dash: 'dashed' }]),
          ...(truth && truth.length
            ? [points([{ name: 'dictionary point', x: truth, y: truth.map(() => 0.98), colour: t.fg, size: 8 }])]
            : []),
        ],
        {
          figure: fig,
          legend: false,
          title: 'P(hyphen after the letter)',
          x: {
            label: 'gap after letter n',
            limits: [-0.6, gaps - 0.4],
            ticks: { interval: 1 },
            format: (v: number) => {
              const i = Math.round(v)
              return i >= 0 && i < gaps ? `${word[i]}|${word[i + 1]}` : ''
            },
          },
          y: { label: 'P(B)', limits: [0, 1] },
        },
      )
    },
    [result, gaps, truth, word, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Type any word"
      purpose="For one word: the CRF's per-letter marginal P(hyphen after this letter), its hyphenation by Viterbi or marginal decoding against the dictionary's, and the feature strings that fire at a letter with their weights."
      controls={
        <div className="flex w-full flex-col gap-3">
          {decisionControl}
          <ControlPanel title="word">
            <div className="flex flex-wrap items-center gap-2">
              <input
                aria-label="word"
                className="w-48 rounded border border-current/20 bg-transparent px-2 py-0.5 font-mono text-sm"
                value={typed}
                onChange={(e) => setTyped(e.target.value)}
              />
              {EXAMPLES.map((w) => (
                <button key={w} type="button" className={button(w === word)} onClick={() => setTyped(w)}>
                  {w}
                </button>
              ))}
            </div>
          </ControlPanel>
        </div>
      }
      readouts={
        valid
          ? [
              {
                label: 'dictionary',
                value: truth ? <Marked word={word} hyphens={truth} truth={null} /> : 'not in the sample',
              },
              {
                label: `CRF (${DECISION_NAME[decision]})`,
                value: result ? <Marked word={word} hyphens={result.hyphens} truth={truth} /> : '—',
              },
              {
                label: `CRF (${DECISION_NAME[decision === 'viterbi' ? 'posterior' : 'viterbi']})`,
                value: other ? <Marked word={word} hyphens={other.hyphens} truth={truth} /> : '—',
              },
            ]
          : []
      }
      caption="The bars are the marginals P(y_n = B | word) from forward–backward (predictMarginals), one per gap; the dots mark the dictionary's points when the word is in the sample. The hyphens shown follow the decision: the Viterbi path is the most probable labelling of the whole word; marginal (posterior) decoding puts a hyphen wherever P(B) > P(O), which maximises the expected number of correct labels. With two labels marginal decoding is the ½ threshold on the bars; the readouts show both, with wrong hyphens and missed points in red. Hover over a letter, or click one to pin it, to list the strings firing at that letter with their weights for O and B."
    >
      {!valid ? (
        <Empty>Type a word of at least two letters a–z.</Empty>
      ) : !result ? (
        <Empty>Train the CRF in the first figure.</Empty>
      ) : (
        <div className="flex flex-col gap-3">
          <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildBars} />
          <div className="flex flex-wrap items-center gap-1 text-xs" onMouseLeave={() => setHover(null)}>
            <span className="opacity-70">letter n</span>
            {[...word].map((c, i) => (
              <button
                key={i}
                type="button"
                aria-label={`letter ${i} ${c}`}
                onMouseEnter={() => setHover(i)}
                onClick={() => setPin({ word, n: i })}
                className={`rounded border px-1.5 font-mono ${i === n ? 'border-current' : 'border-current/20'} ${pinned === i ? 'outline-2' : ''} ${result.hyphens.includes(i) ? 'font-bold' : ''}`}
              >
                {c}
                {result.hyphens.includes(i) ? '-' : ''}
              </button>
            ))}
          </div>
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left opacity-70">
                <th className="py-0.5 pr-2 font-medium">template</th>
                <th className="py-0.5 pr-2 font-medium">string at letter {n}</th>
                <th className="py-0.5 pr-2 text-right font-medium">λ for O</th>
                <th className="py-0.5 text-right font-medium">λ for B</th>
              </tr>
            </thead>
            <tbody>
              {firing.map((f) => (
                <tr key={f.template} className="border-t border-current/10">
                  <td className="py-0.5 pr-2 font-mono">{f.template}</td>
                  <td className="py-0.5 pr-2 font-mono">{f.feature}</td>
                  {f.kind === 'unigram' ? (
                    <>
                      <td className="py-0.5 pr-2 text-right font-mono tabular-nums">{f.o.toFixed(2)}</td>
                      <td
                        className="py-0.5 text-right font-mono tabular-nums"
                        style={{ color: f.b > f.o ? slot(t, CRF_SLOT) : undefined }}
                      >
                        {f.b.toFixed(2)}
                      </td>
                    </>
                  ) : (
                    <td colSpan={2} className="py-0.5 text-right font-mono tabular-nums">
                      {f.edges
                        ? Object.entries(f.edges)
                            .map(([k, w]) => `${k} ${w.toFixed(2)}`)
                            .join(' · ')
                        : '—'}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </FigureFrame>
  )
}

// ── The most informative features ────────────────────────────────────────────────────────────────────────────────

/** Per label, the strings that favour it most over the other label: λ_k minus the mean of the string's weights. */
function topRelative(model: Model, label: string, top: number) {
  const weights = model.stateFeatures()
  return Object.entries(weights)
    .map(([feature, w]) => {
      const vs = model.classes.map((c) => w[c] ?? 0)
      const mean = vs.reduce((a, b) => a + b, 0) / vs.length
      return { feature, score: (w[label] ?? 0) - mean }
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, top)
}

function FeaturesFigure({ model }: { model: Model | null }) {
  const t = useTokens()
  const edges = model ? model.bigramFeatures() : null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The most informative features"
      purpose="The largest weights per label show what the CRF has learned about English hyphenation: which letter pairs a hyphen falls between, and which it never splits."
      caption="For each label, the unigram strings that favour it most over the other label, ranked by λ_k minus the mean of the string's weights (with two labels, half the log-odds the string adds). A string such as U11:n/t with a large B weight reads 'the current letter is n and the next is t': a hyphen between them. The transitions are the weights of the bigram template B on each label pair: a hyphen is rarely followed by another at the next letter."
    >
      {model ? (
        <div className="flex flex-col gap-3">
          <div className="grid gap-4 md:grid-cols-2">
            {model.classes.map((y) => (
              <div key={y}>
                <div className="mb-1 text-xs font-medium">label {y}</div>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-left opacity-70">
                      <th className="py-0.5 pr-2 font-medium">string</th>
                      <th className="py-0.5 text-right font-medium">λ_k − mean λ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {topRelative(model, y, 14).map((f) => (
                      <tr key={f.feature} className="border-t border-current/10">
                        <td className="py-0.5 pr-2 font-mono">
                          {f.feature}/{y}
                        </td>
                        <td className="py-0.5 text-right font-mono tabular-nums" style={{ color: slot(t, 0) }}>
                          {f.score.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
          <div className="text-xs opacity-80">
            transitions λ_B:{' '}
            {edges && Object.keys(edges).length
              ? Object.entries(edges)
                  .flatMap(([a, pairs]) => Object.entries(pairs).map(([k, w]) => `${a} ${k}: ${w.toFixed(2)}`))
                  .join('; ')
              : 'none'}
          </div>
        </div>
      ) : (
        <Empty>Train the CRF in the first figure.</Empty>
      )}
    </FigureFrame>
  )
}

// ── Errors ───────────────────────────────────────────────────────────────────────────────────────────────────────────

type Show = 'all' | 'wrong' | 'missed'
const SHOWS: { value: Show; label: string }[] = [
  { value: 'all', label: 'every error' },
  { value: 'wrong', label: 'wrong hyphens' },
  { value: 'missed', label: 'missed points' },
]

function ErrorsFigure({ split, model, decision }: { split: Split; model: Model | null; decision: Decision }) {
  const errors = useMemo(() => {
    if (!model) return null
    const words = split.test.map((i) => split.words[i])
    const tables = hyphenationTables(words)
    const decided =
      decision === 'viterbi'
        ? model.predict(tables).map((ls) => hyphensOf(ls.map((l) => (l === 'B' ? 1 : 0))))
        : model.predictMarginals(tables).map((ms) => hyphensOf(ms.map((m) => ((m['B'] ?? 0) > 0.5 ? 1 : 0))))
    return split.test
      .map((i, k) => {
        const h = decided[k]
        const truth = hyphensOf(split.tags[i])
        const want = new Set(truth)
        const got = new Set(h)
        return {
          word: split.words[i],
          hyphens: h,
          truth,
          wrong: h.filter((p) => !want.has(p)).length,
          missed: truth.filter((p) => !got.has(p)).length,
        }
      })
      .filter((e) => e.wrong + e.missed > 0)
  }, [model, split, decision])
  const { values, set } = useParams({ show: 'all' as Show })
  const shown =
    errors?.filter((e) => (values.show === 'wrong' ? e.wrong > 0 : values.show === 'missed' ? e.missed > 0 : true)) ??
    []
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Errors against the dictionary"
      purpose="The held-out words the CRF hyphenates differently from Moby, with wrong hyphens in red and missed points as dots; many 'wrong' hyphens are defensible breaks."
      controls={
        <ControlPanel title="show">
          <Choice label="show" value={values.show} options={SHOWS} onChange={(v) => set({ show: v })} />
        </ControlPanel>
      }
      readouts={
        errors
          ? [
              { label: 'words with an error', value: `${errors.length} / ${split.test.length}` },
              { label: 'wrong hyphens', value: String(errors.reduce((a, e) => a + e.wrong, 0)) },
              { label: 'missed points', value: String(errors.reduce((a, e) => a + e.missed, 0)) },
            ]
          : []
      }
      caption="Each held-out word the CRF (decided as in the word figure) hyphenates differently from the dictionary, in the sample's alphabetical order after the shuffle (the first 240 shown). Moby splits by syllable, as in 'man-y', where a typesetter would not break, so part of the disagreement is the dictionary's convention rather than the model's mistake."
    >
      {!errors ? (
        <Empty>Train the CRF in the first figure.</Empty>
      ) : (
        <div className="grid max-h-96 grid-cols-[repeat(auto-fill,minmax(10rem,1fr))] gap-x-4 gap-y-1 overflow-auto text-sm">
          {shown.slice(0, 240).map((e) => (
            <Marked key={e.word} word={e.word} hyphens={e.hyphens} truth={e.truth} />
          ))}
        </div>
      )}
    </FigureFrame>
  )
}
