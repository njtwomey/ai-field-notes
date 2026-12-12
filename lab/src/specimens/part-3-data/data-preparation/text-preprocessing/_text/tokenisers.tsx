/**
 * Tokenisers side by side: eight omai-engine tokenizer pipelines trained on one corpus (./suite), one text cut by each,
 * their fertility and compression, and one subword trainer stepped merge by merge (or round by round).
 */
import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { nurseryRhymes } from 'omai-engine/datasets'
import { encode, type Encoding } from 'omai-engine/text'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'
import {
  BPE_FAMILY,
  encodeWith,
  SUBWORD_KINDS,
  textStatistics,
  TOKENISER_CORPUS,
  TOKENISER_KINDS,
  TOKENISER_LABELS,
  tokeniserSuite,
  trainingTrace,
  type SubwordKind,
  type SuiteOptions,
} from './suite'
import { Body, SourceSpan, TokenChips, type Span } from './tokens'

const DEFAULT_TEXT = `The newest tokenisers don't split 1234567 the same way!
Unicode: café, naïve, Straße, 東京, привет, 🙂👍🏽 and é (a combining accent).`

type CorpusChoice = 'about tokenisers' | 'nursery rhymes' | 'your text'
const CORPORA: { value: CorpusChoice; label: string }[] = [
  { value: 'about tokenisers', label: 'about tokenisers' },
  { value: 'nursery rhymes', label: 'nursery rhymes (omai)' },
  { value: 'your text', label: 'your text' },
]

const f2 = (v: number) => (Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—')

function corpusOf(choice: CorpusChoice, text: string): string[] {
  if (choice === 'your text') return text.split('\n').filter((l) => l.trim().length > 0)
  if (choice === 'nursery rhymes') return [...(nurseryRhymes().documents ?? [])]
  return [...TOKENISER_CORPUS]
}

/** A run made on demand on the main thread: `train` snapshots the settings; `shown` is the last finished run. */
function useTrainedRun<S, R>(settings: S, compute: (s: S) => R, name: string) {
  const [trained, setTrained] = useState<S | null>(null)
  const job = useJob<R>({
    inputs: [trained],
    active: trained !== null,
    stages: [{ name, run: () => compute(trained as S) }],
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

/** The Train (or Stop) button, a progress bar while running, a status line and extra actions. */
function TrainBar({
  run,
  status,
  actions,
}: {
  run: { running: boolean; progress: number; stale: boolean; train: () => void; stop: () => void; error: unknown }
  status: string
  actions?: ReactNode
}) {
  return (
    <div className="flex w-full flex-wrap items-center gap-3 text-xs">
      <button
        type="button"
        className="rounded-md border border-input px-3 py-1 font-medium hover:bg-muted"
        onClick={run.running ? run.stop : run.train}
      >
        {run.running ? 'Stop' : 'Train'}
      </button>
      {actions}
      {run.running && <progress className="h-1.5 w-32" value={run.progress} max={1} />}
      <span className="text-muted-foreground">
        {run.error ? String(run.error) : status}
        {run.stale && !run.running ? ' · settings changed: press Train to rerun' : ''}
      </span>
    </div>
  )
}

/** Horizontal bars, one per category (top to bottom in the given order). */
function hbars(
  fig: Figure,
  values: readonly number[],
  names: readonly string[],
  colour: string,
  x: string,
  title: string,
) {
  const n = values.length
  return cartesian(
    [
      polygons(
        values.map((v, k) => {
          const y = n - 1 - k
          const corners: [number, number][] = [
            [0, y - 0.35],
            [Number.isFinite(v) ? v : 0, y - 0.35],
            [Number.isFinite(v) ? v : 0, y + 0.35],
            [0, y + 0.35],
          ]
          return { name: x, colour, opacity: 1, edges: false, points: corners }
        }),
      ),
    ],
    {
      figure: fig,
      legend: false,
      title,
      x: { label: x, limits: [0, Math.max(1e-9, ...values.filter(Number.isFinite)) * 1.05] },
      y: {
        limits: [-0.5, n - 0.5],
        ticks: { interval: 1 },
        format: (v: number) => (Number.isInteger(v) ? (names[n - 1 - v] ?? '') : ''),
      },
    },
  )
}

type SuiteSettings = SuiteOptions & { corpus: CorpusChoice; typed: string }

// ── Figure 1: one text under every tokeniser ─────────────────────────────────────────────────────────────────────────

export function TokenisersComparedSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    corpus: 'about tokenisers' as CorpusChoice,
    vocabularySize: 400,
    pattern: 'gpt2' as SuiteOptions['pattern'],
    splitDigits: false as boolean,
    wordMinCount: 1,
    lowercaseWords: false as boolean,
    dropout: false as boolean,
    p: 0.2,
  })
  const { corpus, vocabularySize, pattern, splitDigits, wordMinCount, lowercaseWords, dropout, p } = values
  const [text, setText] = useState(DEFAULT_TEXT)
  const [seed, setSeed] = useState(0)
  // Hover previews a span; click pins it (again, empty space or Escape: unpins).
  const [hover, setHover] = useState<Span | null>(null)
  const [pinned, setPinned] = useState<Span | null>(null)
  const hot = hover ?? pinned
  const pin = (span: Span) =>
    setPinned((old) => (old !== null && old[0] === span[0] && old[1] === span[1] ? null : span))
  const unpin = () => setPinned(null)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPinned(null)
    }
    globalThis.addEventListener('keydown', onKey)
    return () => globalThis.removeEventListener('keydown', onKey)
  }, [])
  const settings: SuiteSettings = {
    corpus,
    typed: corpus === 'your text' ? text : '',
    vocabularySize,
    pattern,
    splitDigits,
    wordMinCount,
    lowercaseWords,
  }
  const trained = useTrainedRun(
    settings,
    (s: SuiteSettings) => tokeniserSuite(corpusOf(s.corpus, s.typed), s),
    'training',
  )
  const suite = trained.shown?.result ?? null

  const rows = useMemo(() => {
    if (!suite) return null
    return TOKENISER_KINDS.map((kind) => {
      const tok = suite[kind]
      const e = encodeWith(tok, kind, text, dropout ? p : 0, seed)
      return { kind, tok, e, stats: textStatistics(tok, text, e) }
    })
  }, [suite, text, dropout, p, seed])

  const names = TOKENISER_KINDS.map((k) => TOKENISER_LABELS[k])
  const buildFertility = useCallback(
    (fig: Figure) =>
      hbars(
        fig,
        (rows ?? []).map((r) => r.stats.fertility),
        names,
        t.tab0,
        'tokens per word',
        'fertility',
      ),
    [rows, names, t],
  )
  const buildCompression = useCallback(
    (fig: Figure) =>
      hbars(
        fig,
        (rows ?? []).map((r) => r.stats.bytesPerToken),
        names,
        t.tab1,
        'UTF-8 bytes per token',
        'compression',
      ),
    [rows, names, t],
  )

  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="One text, eight tokenisers"
        purpose="Tokenisers differ in their units: bytes and characters never meet an unknown symbol but make long sequences; words are short but leave rare words unknown; subword models sit between."
        controls={
          <div className="flex w-full flex-col gap-3">
            <div className="flex flex-wrap items-end gap-3">
              <Select label="train on" value={corpus} options={CORPORA} onChange={(v) => set({ corpus: v })} />
              <NumberField
                label="subword vocabulary"
                value={vocabularySize}
                onChange={(v) => set({ vocabularySize: v })}
                min={100}
                max={1200}
                step={50}
                integer
              />
              <Select
                label="byte-level split"
                value={pattern}
                options={[
                  { value: 'gpt2', label: 'gpt2' },
                  { value: 'cl100k', label: 'cl100k' },
                  { value: 'o200k', label: 'o200k' },
                ]}
                onChange={(v) => set({ pattern: v })}
              />
              <Toggle label="split digits (LLaMA)" value={splitDigits} onChange={(v) => set({ splitDigits: v })} />
              <NumberField
                label="word min count"
                value={wordMinCount}
                onChange={(v) => set({ wordMinCount: v })}
                min={1}
                max={5}
                step={1}
                integer
              />
              <Toggle label="lower-case words" value={lowercaseWords} onChange={(v) => set({ lowercaseWords: v })} />
              <Toggle label="BPE-dropout" value={dropout} onChange={(v) => set({ dropout: v })} />
              {dropout && (
                <NumberField
                  label="dropout p"
                  value={p}
                  onChange={(v) => set({ p: v })}
                  min={0.05}
                  max={0.6}
                  step={0.05}
                />
              )}
            </div>
            <TrainBar
              run={trained}
              status={trained.running ? 'training' : suite ? 'trained' : 'not trained'}
              actions={
                dropout && (
                  <button
                    type="button"
                    className="rounded-md border border-input px-3 py-1 hover:bg-muted"
                    onClick={() => setSeed((s) => s + 1)}
                  >
                    Re-sample
                  </button>
                )
              }
            />
            <div className="flex flex-col gap-2" onClick={unpin}>
              <textarea
                aria-label="text to tokenise"
                value={text}
                onChange={(ev) => setText(ev.target.value)}
                className="w-full rounded-md border border-input bg-transparent px-2 py-1 font-mono text-xs"
                rows={3}
              />
              <div className="rounded border p-2">
                <div className="mb-1 text-xs text-muted-foreground">
                  offsets: the source span of the hovered or pinned token (hover a word, click to pin)
                </div>
                <SourceSpan text={text} span={hot} onHover={setHover} pinned={pinned} onPin={pin} />
              </div>
            </div>
          </div>
        }
        readouts={
          hot
            ? [
                { label: 'hovered span', value: `[${hot[0]}, ${hot[1]})` },
                { label: 'source', value: JSON.stringify(text.slice(hot[0], hot[1])) },
              ]
            : []
        }
        caption="Press Train to train every tokeniser on the chosen corpus (well under a second; omai tokenizer pipelines, each trained on the words its own normaliser and pre-tokeniser cut): characters (with byte fallback), words with a word-level vocabulary (omai's Whitespace pre-tokeniser), and five subword models at the vocabulary size set above; byte-level BPE and SentencePiece BPE hold their 256 byte tokens on top of it. The byte tokeniser (ByT5) needs no training. Type in the box: each row shows the text cut by one tokeniser. Chips alternate two colours; dashed chips are special tokens ([CLS], [SEP]), red ones the unknown token, green ones &lt;0xNN&gt; byte-fallback tokens; ␣ is a space. Hover a word of the text, or a chip of any row (its title gives id and offsets), to preview; click to pin it (click it again, click empty space or press Escape to unpin). The span is marked in the text and, through the offsets, the chips of every tokeniser that cover it light up while the rest dim, so one word can be followed across all eight cuts. The word tokeniser keeps every word of the corpus seen at least min-count times (no size cap; lower-casing if set, in training and encoding), so its unknowns are exactly the words the corpus never contained: on the default text, numbers, accented and non-Latin words and emoji. Raise min-count to watch coverage fall, or lower-case to watch it rise. With BPE-dropout on, the three BPE models skip each merge with probability p; Re-sample draws another segmentation."
      >
        <Body>
          <div className="flex flex-col gap-3" onClick={unpin}>
            {!rows ? (
              <div className="py-6 text-center text-sm text-muted-foreground">
                Press Train: the eight tokenisers are trained on the corpus, then cut the text above.
              </div>
            ) : (
              rows.map(({ kind, tok, e, stats }) => (
                <div key={kind} className="grid grid-cols-[13rem_1fr] items-start gap-3 border-t pt-2">
                  <div className="text-xs">
                    <div className="font-medium">
                      {TOKENISER_LABELS[kind]}
                      {dropout && BPE_FAMILY.includes(kind) ? ' · dropout' : ''}
                    </div>
                    <div className="text-muted-foreground tabular-nums">
                      {stats.tokens} tokens · {f2(stats.fertility)} per word · {f2(stats.bytesPerToken)} B/token
                    </div>
                    <div className="text-muted-foreground tabular-nums">vocabulary {tok.size}</div>
                    <div
                      className={
                        'tabular-nums ' +
                        (stats.unknownRate > 0 ? 'font-semibold text-destructive' : 'text-muted-foreground')
                      }
                    >
                      UNK {Math.round(100 * stats.unknownRate)}% of tokens · {Math.round(100 * stats.wordCoverage)}% of
                      words covered
                    </div>
                  </div>
                  <TokenChips
                    e={e}
                    unknownId={tok.unknownId}
                    hot={hot}
                    onHover={setHover}
                    pinned={pinned}
                    onPin={pin}
                  />
                </div>
              ))
            )}
          </div>
        </Body>
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="Fertility and compression"
        purpose="Fertility (tokens per word) and compression (bytes per token) are two views of one trade-off: the fewer tokens a text takes, the more each token carries."
        caption="For the text above, per tokeniser (omai tokenizerStatistics): tokens per run of non-space characters, and UTF-8 bytes per token. Bytes give exactly 1 byte per token; words give the fewest tokens until unknown words appear (counted in the first figure). Train above first."
      >
        {!rows ? (
          <div className="py-6 text-center text-sm text-muted-foreground">Press Train in the figure above.</div>
        ) : (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <ResponsiveChart aspect={1.3} build={buildFertility} />
            <ResponsiveChart aspect={1.3} build={buildCompression} />
          </div>
        )}
      </FigureFrame>
      <TrainingFigure text={text} corpus={corpus} />
    </>
  )
}

// ── Figure 3: training one subword model, step by step ───────────────────────────────────────────────────────────────

const isBpe = (k: SubwordKind) => k === 'bpe' || k === 'byteLevelBpe' || k === 'sentencePiece' || k === 'wordPiece'

type StepSettings = { kind: SubwordKind; vocabularySize: number; corpus: CorpusChoice; typed: string }

function TrainingFigure({ text, corpus }: { text: string; corpus: CorpusChoice }) {
  const t = useTokens()
  const { values, set } = useParams({ kind: 'bpe' as SubwordKind, vocabularySize: 200 })
  const { kind, vocabularySize } = values
  const settings: StepSettings = { kind, vocabularySize, corpus, typed: corpus === 'your text' ? text : '' }
  const trained = useTrainedRun(
    settings,
    (s: StepSettings) => trainingTrace(s.kind, corpusOf(s.corpus, s.typed), s.vocabularySize),
    'training',
  )
  const run = trained.shown?.result ?? null
  const steps = useMemo(() => run?.steps ?? [], [run])
  const count = Math.max(1, steps.length)
  const playback = usePlayback(count, { fps: 8 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(playback.frame, count - 1)
  const s = steps[at]
  const shownKind = run?.kind ?? kind
  const tok = useMemo(() => (run ? run.tokeniserAt(at) : null), [run, at])
  const encoding: Encoding | null = useMemo(() => (tok ? encode(tok.tokenizer, text) : null), [tok, text])
  const [hot, setHot] = useState<Span | null>(null)
  const stepLabel = shownKind === 'unigram' ? 'EM step or pruning round' : 'merge'
  const objectiveLabel = isBpe(shownKind) ? 'corpus length (symbols)' : 'EM objective'
  const buildCurve = useCallback(
    (which: 'size' | 'objective') => (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: which,
              x: steps.map((_, k) => k),
              y: steps.map((x) => x[which]),
              colour: which === 'size' ? t.tab0 : t.tab1,
            },
          ]),
          points([{ name: 'this step', x: [at], y: [s ? s[which] : 0], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: stepLabel },
          y: { label: which === 'size' ? 'vocabulary size' : objectiveLabel },
        },
      ),
    [steps, at, s, t, stepLabel, objectiveLabel],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training a subword vocabulary, step by step"
      purpose="BPE and WordPiece grow a vocabulary one merge at a time; the unigram model shrinks a large one round by round. Each step changes how the same text is cut."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              label="model"
              value={kind}
              options={SUBWORD_KINDS.map((k) => ({ value: k, label: TOKENISER_LABELS[k] }))}
              onChange={(v) => set({ kind: v })}
            />
            <NumberField
              label="vocabulary size"
              value={vocabularySize}
              onChange={(v) => set({ vocabularySize: v })}
              min={60}
              max={800}
              step={20}
              integer
            />
          </div>
          <TrainBar
            run={trained}
            status={trained.running ? 'training' : run ? `${steps.length - 1} steps` : 'not trained'}
          />
          {steps.length > 0 && <Player controller={playback} stamp={(k) => `step ${k} of ${count - 1}`} />}
        </div>
      }
      playback={playback}
      readouts={
        s
          ? [
              { label: 'step', value: at },
              { label: 'last change', value: s.change },
              { label: 'vocabulary', value: s.size },
              { label: isBpe(shownKind) ? 'corpus symbols' : 'objective', value: f2(s.objective) },
              ...(encoding ? [{ label: 'tokens in the text', value: encoding.tokens.length }] : []),
            ]
          : []
      }
      caption="Press Train to run the chosen trainer to its vocabulary size, on the corpus picked in the first figure, through the model's own normaliser and pre-tokeniser (omai bpeTrainingAlgorithm, or unigramTrainingAlgorithm for the unigram model; WordPiece is trained as HF does, BPE with the ## prefix). Step 0 is the alphabet (BPE, WordPiece) or the seed vocabulary of frequent substrings (unigram); play or drag the step to see the text above re-cut with the vocabulary of that step. The curve counts specials, alphabet and learned pieces; SentencePiece BPE adds its 256 byte-fallback tokens to the model. The BPE-family objective is the corpus length in symbols, which falls by the merged pair's count at each merge; the unigram model's is the trainer's EM objective, one point per EM step or pruning round."
    >
      {!s || !tok ? (
        <div className="py-6 text-center text-sm text-muted-foreground">
          Press Train: the trainer's steps appear here, from step 0.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="flex min-w-0 flex-col gap-1">
            <div className="text-xs text-muted-foreground">the text, cut with the vocabulary of this step</div>
            <Body>
              <SourceSpan text={text} span={hot} />
              {encoding && <TokenChips e={encoding} unknownId={tok.unknownId} hot={hot} onHover={setHot} />}
            </Body>
          </div>
          <div className="flex min-w-0 flex-col gap-1">
            <div className="text-xs text-muted-foreground">vocabulary and objective</div>
            <ResponsiveChart aspect={720 / 200} build={buildCurve('size')} />
            <ResponsiveChart aspect={720 / 200} build={buildCurve('objective')} />
          </div>
        </div>
      )}
    </FigureFrame>
  )
}
