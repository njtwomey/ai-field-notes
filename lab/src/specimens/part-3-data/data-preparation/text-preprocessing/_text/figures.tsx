/**
 * One corpus through the text pipeline on omai-engine's text module: normalisation and tokens with offsets, byte-pair
 * encoding stepped merge by merge (bpeTrainingAlgorithm), the bag of words weighted by TF-IDF and BM25, and word and
 * character n-grams hashed into a fixed number of columns. Drawn with omai-render.
 */
import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { nurseryRhymes, workedExampleCorpus } from 'omai-engine/datasets'
import { toDense } from 'omai-engine/numerics/sparse'
import { toArray } from 'omai-engine/tensor'
import {
  analyze,
  bertPreTokenize,
  bm25,
  bm25Scores,
  countVectorize,
  featureHash,
  normaliseText,
  porterStem,
  PRE_TOKENIZER_PATTERNS,
  regexSpans,
  removeStopWords,
  sentenceSpans,
  SKLEARN_TOKEN_PATTERN,
  subword,
  tfidfWeights,
  treebankSpans,
  tweetTokenize,
  WORD_PUNCT_PATTERN,
} from 'omai-engine/text'
import { iterate } from 'omai-engine/trace'
import { cartesian, histogram, lines, matrix, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'
import { Body } from './tokens'

// ── The corpus, shared by every figure on the page ───────────────────────────────────────────────────────────────────

const times = (word: string, n: number) => Array.from({ length: n }, () => word)

/** The small corpora the notes work by hand (figure data). */
const NAMED_CORPORA = {
  'cat-sat-on-the-mat': [
    'the cat sat on the mat',
    'the dog sat on the log',
    'the cat chased the dog',
    'a dog and a cat played',
    'the bird sang',
  ],
  pets: [
    'the cat is a pet',
    'the dog is a pet',
    'we fed the cat',
    'we fed the dog',
    'the vet saw the cat',
    'the vet saw the dog',
    'the cat chased the mouse',
    'the dog chased the cat',
    'the mouse ate the cheese',
    'the mouse ate the grain',
    'we ate the cheese',
    'the cat slept',
    'the dog slept',
  ],
  'low-lower-newest-widest': [
    [...times('low', 5), ...times('lower', 2), ...times('newest', 6), ...times('widest', 3)].join(' '),
  ],
  'hug-pug-pun': [
    [...times('hug', 10), ...times('pug', 5), ...times('pun', 12), ...times('bun', 4), ...times('hugs', 5)].join(' '),
  ],
} as const
type CorpusName = keyof typeof NAMED_CORPORA
type Source = CorpusName | 'deerwester titles' | 'nursery rhymes' | 'your text'
const SOURCES: { value: Source; label: string }[] = [
  ...(Object.keys(NAMED_CORPORA) as CorpusName[]).map((value) => ({ value, label: value })),
  { value: 'deerwester titles', label: 'Deerwester titles (omai)' },
  { value: 'nursery rhymes', label: 'nursery rhymes (omai)' },
  { value: 'your text', label: 'your text' },
]

function documentsOf(source: Source, typed: string): string[] {
  if (source === 'your text') return typed.split('\n').filter((l) => l.trim().length > 0)
  if (source === 'deerwester titles') return [...(workedExampleCorpus('deerwester').documents ?? [])]
  if (source === 'nursery rhymes') return [...(nurseryRhymes().documents ?? [])]
  return [...NAMED_CORPORA[source]]
}

type Unit =
  | 'words'
  | 'wordsAndPunctuation'
  | 'whitespace'
  | 'alphanumeric'
  | 'bert'
  | 'gpt2'
  | 'cl100k'
  | 'o200k'
  | 'treebank'
  | 'casual'
  | 'sentences'
  | 'characters'
const UNIT_NAMES: Unit[] = [
  'words',
  'wordsAndPunctuation',
  'whitespace',
  'alphanumeric',
  'bert',
  'gpt2',
  'cl100k',
  'o200k',
  'treebank',
  'casual',
  'sentences',
  'characters',
]
const UNITS = UNIT_NAMES.map((value) => ({ value, label: value }))

/** Runs of letters, marks and digits: the word tokens features count. */
const WORDS = /[\p{L}\p{M}\p{N}_]+/gu

/** A text cut into tokens, each with its [start, end) offsets in UTF-16 code units. */
interface Tokenisation {
  readonly source: string
  readonly tokens: string[]
  readonly offsets: (readonly [number, number])[]
}

const fromSpans = (source: string, spans: readonly (readonly [number, number])[]): Tokenisation => ({
  source,
  tokens: spans.map(([s, e]) => source.slice(s, e)),
  offsets: [...spans],
})

/** Spans of tokens found in order in the source (for tokenisers that return strings only). */
function locate(source: string, tokens: readonly string[]): Tokenisation {
  const offsets: [number, number][] = []
  let at = 0
  for (const t of tokens) {
    const s = source.indexOf(t, at)
    const start = s < 0 ? at : s
    offsets.push([start, start + (s < 0 ? 0 : t.length)])
    at = s < 0 ? at : s + t.length
  }
  return { source, tokens: [...tokens], offsets }
}

/** A document cut by one of the units (omai-engine tokenisers and pre-tokeniser patterns). */
function cut(doc: string, unit: Unit): Tokenisation {
  switch (unit) {
    case 'characters': {
      const spans: [number, number][] = []
      let i = 0
      for (const c of doc) {
        spans.push([i, i + c.length])
        i += c.length
      }
      return fromSpans(doc, spans)
    }
    case 'treebank':
      return fromSpans(doc, treebankSpans(doc))
    case 'casual':
      return locate(doc, tweetTokenize(doc))
    case 'sentences':
      return fromSpans(doc, sentenceSpans(doc))
    case 'bert':
      return fromSpans(doc, bertPreTokenize(doc))
    case 'gpt2':
    case 'cl100k':
    case 'o200k':
      return fromSpans(doc, regexSpans(doc, PRE_TOKENIZER_PATTERNS[unit]))
    case 'whitespace':
      return fromSpans(doc, regexSpans(doc, /\S+/u))
    case 'alphanumeric':
      return fromSpans(doc, regexSpans(doc, SKLEARN_TOKEN_PATTERN))
    case 'wordsAndPunctuation':
      return fromSpans(doc, regexSpans(doc, WORD_PUNCT_PATTERN))
    default:
      return fromSpans(doc, regexSpans(doc, WORDS))
  }
}

const DEFAULT_TEXT = `Tokenisers split text into tokens.
The café's naïve résumé — ﬁne print, ２０２４.
Stemming maps connected, connecting and connection to one stem.`

/** A processed corpus: raw and normalised documents, their tokenisations, and the tokens features are built from. */
interface Processed {
  raw: string[]
  docs: string[]
  tokenised: Tokenisation[]
  /** Word tokens after stop-word removal and stemming, per document: what the features count. */
  terms: string[][]
  /** Word tokens of the normalised text (no stemming), what BPE trains on. */
  words: string[]
}

/** Text with each token's span tinted, alternating two shades; hovering a token shows its offsets. */
function TokenText({ t, highlight }: { t: Tokenisation; highlight?: (token: string, k: number) => boolean }) {
  const tk = useTokens()
  const parts: ReactNode[] = []
  let at = 0
  t.tokens.forEach((tok, k) => {
    const [s, e] = t.offsets[k] ?? [at, at]
    if (s > at) parts.push(<span key={`g${k}`}>{t.source.slice(at, s)}</span>)
    const hot = highlight?.(tok, k) ?? false
    const c = hot ? tk.tab1 : tk.tab0
    parts.push(
      <span
        key={k}
        title={`${JSON.stringify(tok)}  [${s}, ${e})`}
        className="rounded-sm px-px"
        style={{
          background: `color-mix(in srgb, ${c} ${hot ? 45 : k % 2 ? 14 : 26}%, transparent)`,
          outline: hot ? `1px solid ${c}` : undefined,
        }}
      >
        {s === e ? <span className="text-muted-foreground">·</span> : t.source.slice(s, e)}
      </span>,
    )
    at = Math.max(at, e)
  })
  if (at < t.source.length) parts.push(<span key="end">{t.source.slice(at)}</span>)
  return <div className="font-mono text-sm leading-7 whitespace-pre-wrap">{parts}</div>
}

function Chips({ items, hot, label }: { items: readonly string[]; hot?: string; label: string }) {
  return (
    <div className="flex flex-wrap items-center gap-1 text-xs">
      <span className="mr-1 text-muted-foreground">{label}</span>
      {items.map((x, i) => (
        <span
          key={i}
          className={
            'rounded border px-1.5 py-0.5 font-mono ' +
            (x === hot ? 'border-primary bg-primary/15 font-semibold' : 'bg-muted')
          }
        >
          {x}
        </span>
      ))}
    </div>
  )
}

/** Two panels side by side (stacked when narrow), each with a small title. */
function Columns({ panels }: { panels: { title: string; body: ReactNode }[] }) {
  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
      {panels.map((p) => (
        <div key={p.title} className="flex min-w-0 flex-col gap-1">
          <div className="text-xs text-muted-foreground">{p.title}</div>
          {p.body}
        </div>
      ))}
    </div>
  )
}

// ── Figure 1: corpus, normalisation and tokens ───────────────────────────────────────────────────────────────────────

export function TextPipelineSpecimen() {
  const { values, set } = useParams({
    corpus: 'cat-sat-on-the-mat' as Source,
    unit: 'words' as Unit,
    caseFold: true as boolean,
    stripAccents: false as boolean,
    stopWords: false as boolean,
    stem: false as boolean,
  })
  const { corpus, unit, caseFold, stripAccents, stopWords, stem } = values
  const [typed, setTyped] = useState(DEFAULT_TEXT)

  const processed: Processed = useMemo(() => {
    const raw = documentsOf(corpus, typed)
    const docs = raw.map((d) =>
      normaliseText(d, { form: 'NFKC', caseFold, ...(stripAccents ? { stripAccents: 'unicode' as const } : {}) }),
    )
    const tokenised = docs.map((d) => cut(d, unit))
    const wordLists = docs.map((d) => cut(d, 'words').tokens)
    const terms = wordLists.map((ws) => {
      const kept = stopWords ? removeStopWords(ws) : [...ws]
      return stem ? kept.map((w) => porterStem(w)) : kept
    })
    return { raw, docs, tokenised, terms, words: wordLists.flat() }
  }, [corpus, typed, unit, caseFold, stripAccents, stopWords, stem])

  const tokens = processed.tokenised.reduce((s, t) => s + t.tokens.length, 0)
  const types = new Set(processed.tokenised.flatMap((t) => t.tokens)).size
  const first = processed.tokenised[0]
  const rows = first ? first.offsets.slice(0, 40) : []

  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Characters to tokens"
        purpose="A tokeniser is a function from text to spans: each token is a substring with offsets, so the text can always be rebuilt from them."
        controls={
          <>
            <Select label="corpus" value={corpus} options={SOURCES} onChange={(v) => set({ corpus: v })} />
            <Select label="tokeniser" value={unit} options={UNITS} onChange={(v) => set({ unit: v })} />
            <Toggle label="case folding" value={caseFold} onChange={(v) => set({ caseFold: v })} />
            <Toggle label="strip accents" value={stripAccents} onChange={(v) => set({ stripAccents: v })} />
            <Toggle label="drop stop words" value={stopWords} onChange={(v) => set({ stopWords: v })} />
            <Toggle label="Porter stems" value={stem} onChange={(v) => set({ stem: v })} />
          </>
        }
        readouts={[
          { label: 'documents', value: processed.docs.length },
          { label: 'tokens', value: tokens },
          { label: 'distinct tokens', value: types },
        ]}
        caption="Pick a corpus or type your own (one document per line). Normalisation (NFKC, case folding, accent stripping; omai normaliseText) runs before tokenising; hover a token for its [start, end) offsets in UTF-16 code units. The tokenisers: regular expressions (words, scikit-learn's alphanumeric, word-and-punctuation, BERT's pre-tokeniser, and the GPT-2, cl100k and o200k pre-tokeniser patterns, which keep spaces so the tokens rebuild the text), the Penn Treebank and casual (tweet) rules as NLTK applies them, Punkt-style sentences, and characters. The table lists the first document's tokens with their Porter stems. Subword tokenisers side by side: the page Text: tokenisers compared."
      >
        <Body>
          {corpus === 'your text' && (
            <textarea
              aria-label="your text"
              value={typed}
              onChange={(e) => setTyped(e.target.value)}
              className="w-full rounded-md border border-input bg-transparent px-2 py-1 font-mono text-xs"
              rows={4}
            />
          )}
          <Columns
            panels={[
              {
                title: 'normalised text, tokens tinted',
                body: (
                  <div className="flex flex-col gap-2">
                    {processed.tokenised.slice(0, 12).map((t, d) => (
                      <TokenText key={d} t={t} />
                    ))}
                    {processed.docs.length > 12 && (
                      <span className="text-xs text-muted-foreground">
                        … {processed.docs.length - 12} more documents
                      </span>
                    )}
                  </div>
                ),
              },
              {
                title: 'first document: tokens, offsets, stems',
                body: (
                  <table className="w-full text-xs tabular-nums">
                    <thead className="text-muted-foreground">
                      <tr>
                        <th className="text-left font-normal">token</th>
                        <th className="text-right font-normal">start</th>
                        <th className="text-right font-normal">end</th>
                        <th className="pl-3 text-left font-normal">stem</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono">
                      {rows.map(([s, e], k) => (
                        <tr key={k}>
                          <td>{JSON.stringify(first?.tokens[k])}</td>
                          <td className="text-right">{s}</td>
                          <td className="text-right">{e}</td>
                          <td className="pl-3">{porterStem(first?.tokens[k] ?? '')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ),
              },
            ]}
          />
        </Body>
      </FigureFrame>
      <BpeFigure processed={processed} />
      <WeightingFigure processed={processed} />
      <NgramFigure processed={processed} />
    </>
  )
}

// ── Figure 2: BPE merges, step by step ───────────────────────────────────────────────────────────────────────────────

/** One step of BPE training: the merges so far, with their counts, the vocabulary and the corpus length. */
interface BpeStep {
  readonly merges: { left: string; right: string; merged: string; count: number }[]
  readonly vocabulary: string[]
  readonly symbols: number
}

const SUFFIX = '</w>'

function BpeFigure({ processed }: { processed: Processed }) {
  const t = useTokens()
  const { values, set } = useParams({ merges: 40, minCount: 2 })
  const { merges, minCount } = values
  const run = useMemo(() => {
    if (processed.words.length === 0) return null
    const counts = new Map<string, number>()
    for (const w of processed.words) counts.set(w, (counts.get(w) ?? 0) + 1)
    let symbols = 0
    for (const [w, c] of counts) symbols += c * [...w].length
    const algorithm = subword.bpeTrainingAlgorithm(counts, {
      vocabSize: 1_000_000,
      minFrequency: minCount,
      endOfWordSuffix: SUFFIX,
    })
    const steps: BpeStep[] = []
    const done: BpeStep['merges'] = []
    for (const { t: k, state } of iterate(algorithm, { maxSteps: merges, seed: 0 })) {
      if (k > 0 && state.last) {
        const [left, right] = state.last.pair
        done.push({ left, right, merged: state.last.token, count: state.last.count })
        symbols -= state.last.count
      }
      steps.push({ merges: [...done], vocabulary: [...state.tokens], symbols })
    }
    const final = steps[steps.length - 1]
    return { steps, vocab: new Map((final?.vocabulary ?? []).map((tok, i) => [tok, i])) }
  }, [processed.words, merges, minCount])
  const count = run?.steps.length ?? 1
  const playback = usePlayback(count, { fps: 4 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(playback.frame, count - 1)
  const s = run?.steps[at] ?? null
  const merge = s && at > 0 ? (s.merges[at - 1] ?? null) : null
  const text = processed.docs.slice(0, 8).join('\n')
  const encoded = useMemo((): Tokenisation | null => {
    if (!run || !s) return null
    const model = subword.bpeModel(
      run.vocab,
      s.merges.map((m) => [m.left, m.right] as const),
      { endOfWordSuffix: SUFFIX },
    )
    const tokens: string[] = []
    const offsets: [number, number][] = []
    for (const [ws, we] of regexSpans(text, WORDS))
      for (const piece of subword.bpeTokenize(model, text.slice(ws, we))) {
        tokens.push(piece.token)
        offsets.push([ws + piece.start, ws + piece.end])
      }
    return { source: text, tokens, offsets }
  }, [run, s, text])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Σ count × symbols',
              x: (run?.steps ?? []).map((_, k) => k),
              y: (run?.steps ?? []).map((st) => st.symbols),
              colour: t.tab0,
            },
          ]),
          points([{ name: 'this step', x: [at], y: [s?.symbols ?? 0], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        { figure: fig, legend: false, x: { label: 'merge' }, y: { label: 'corpus length (symbols)' } },
      ),
    [run, at, s, t],
  )
  const recent = s ? s.merges.slice(-12).reverse() : []

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Byte-pair encoding, merge by merge"
      purpose="BPE grows a vocabulary bottom up: each step merges the most frequent adjacent pair, and the corpus gets shorter by that pair's count."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="merges"
              value={merges}
              onChange={(v) => set({ merges: v })}
              min={5}
              max={200}
              step={1}
              integer
            />
            <NumberField
              label="min pair count"
              value={minCount}
              onChange={(v) => set({ minCount: v })}
              min={1}
              max={10}
              step={1}
              integer
            />
          </div>
          <Player controller={playback} stamp={(k) => `merge ${k} of ${count - 1}`} />
        </div>
      }
      playback={playback}
      readouts={
        s
          ? [
              { label: 'merge', value: merge ? `${merge.left} + ${merge.right} → ${merge.merged}` : 'none yet' },
              { label: 'pair count', value: merge ? merge.count : '–' },
              { label: 'vocabulary', value: s.vocabulary.length },
              { label: 'corpus length', value: s.symbols },
            ]
          : []
      }
      caption="Trained on the word tokens of the corpus above with omai bpeTrainingAlgorithm (character level, end-of-word suffix &lt;/w&gt;). Step 0 is every word split into characters. Each step merges the most frequent adjacent pair (ties: the pair with the smallest ids, as HF tokenizers); the text shows the first documents encoded with the merges so far, the newest merged symbol outlined. Training stops at the merge budget or when the best pair occurs fewer than the minimum count."
    >
      {!s ? (
        <div className="text-sm text-muted-foreground">No words to train on.</div>
      ) : (
        <Columns
          panels={[
            {
              title: 'the text, encoded with the merges so far',
              body: (
                <Body>
                  {encoded && <TokenText t={encoded} highlight={(tok) => merge !== null && tok === merge.merged} />}
                  <Chips label="newest merges" items={recent.map((m) => `${m.merged} (${m.count})`)} />
                  <Chips label="vocabulary" items={s.vocabulary} hot={merge?.merged} />
                </Body>
              ),
            },
            { title: 'corpus length in symbols', body: <ResponsiveChart aspect={1.3} build={build} /> },
          ]}
        />
      )}
    </FigureFrame>
  )
}

// ── Figure 3: TF-IDF and BM25 ────────────────────────────────────────────────────────────────────────────────────────

type TfScheme = 'raw' | 'log' | 'binary'
type IdfScheme = 'smooth' | 'standard' | 'none'
type NormScheme = 'l2' | 'l1' | 'none'
const TF: { value: TfScheme; label: string }[] = [
  { value: 'raw', label: 'raw' },
  { value: 'log', label: 'log (1 + log tf)' },
  { value: 'binary', label: 'binary' },
]
const IDF: { value: IdfScheme; label: string }[] = [
  { value: 'smooth', label: 'smooth' },
  { value: 'standard', label: 'standard' },
  { value: 'none', label: 'none' },
]
const NORM: { value: NormScheme; label: string }[] = [
  { value: 'l2', label: 'l2' },
  { value: 'l1', label: 'l1' },
  { value: 'none', label: 'none' },
]

/** A tokens-as-is analyzer: documents are their terms joined by spaces (terms never contain one). */
const asTerms = (doc: string): string[] => doc.split(' ').filter((x) => x.length > 0)

/** Bars at integer positions 0..n-1, as a histogram layer with one bin per bar. */
const barLayer = (ys: readonly number[], name: string, colour: string) =>
  histogram(
    ys.map((_, k) => k),
    { bins: ys.flatMap((_, k) => [k - 0.35, k + 0.35]), weights: [...ys], name, colour, opacity: 1 },
  )

function WeightingFigure({ processed }: { processed: Processed }) {
  const t = useTokens()
  const { values, set } = useParams({
    terms: 16,
    tf: 'raw' as TfScheme,
    idf: 'smooth' as IdfScheme,
    norm: 'l2' as NormScheme,
    k1: 1.2,
    b: 0.75,
    delta: 0,
  })
  const { terms, tf, idf, norm, k1, b, delta } = values
  const docs = useMemo(() => processed.terms.slice(0, 30), [processed.terms])
  const [query, setQuery] = useState('cat mat')

  const data = useMemo(() => {
    if (docs.length === 0 || docs.every((d) => d.length === 0)) return null
    // The full vocabulary is weighted; the most frequent terms are shown.
    const joined = docs.map((d) => d.join(' '))
    const raw = countVectorize(joined, { analyzer: asTerms })
    const bag = tf === 'binary' ? countVectorize(joined, { analyzer: asTerms, binary: true }) : raw
    const counts = toArray(toDense(raw.matrix)) as number[][]
    const names = raw.vectorizer.featureNames
    const totals = names.map((_, j) => counts.reduce((s, r) => s + (r[j] ?? 0), 0))
    const shown = totals
      .map((n, j) => ({ n, j }))
      .sort((p, q) => q.n - p.n || p.j - q.j)
      .slice(0, terms)
      .sort((p, q) => p.j - q.j)
      .map((e) => e.j)
    const pick = (m: number[][]) => m.map((r) => shown.map((j) => r[j] ?? 0))
    const weights = tfidfWeights(bag.matrix, {
      norm,
      useIdf: idf !== 'none',
      smoothIdf: idf === 'smooth',
      sublinearTf: tf === 'log',
    })
    const w = pick(toArray(toDense(weights)) as number[][])
    const index = bm25(docs, { variant: delta > 0 ? 'plus' : 'okapi', k1, b, ...(delta > 0 ? { delta } : {}) })
    // A term's BM25 weight in a document is the document's score for the one-term query.
    const perTerm = shown.map((j) => bm25Scores(index, [names[j] ?? '']))
    const bw = docs.map((_, d) => perTerm.map((s) => s[d] ?? 0))
    const vocabulary = new Set(names)
    const qTokens = cut(normaliseText(query, { form: 'NFKC', caseFold: true }), 'words').tokens.map((x) =>
      vocabulary.has(x) ? x : porterStem(x),
    )
    const scores = bm25Scores(index, qTokens)
    return { names: shown.map((j) => names[j] ?? ''), w, bw, scores }
  }, [docs, terms, tf, idf, norm, k1, b, delta, query])

  const docNames = useMemo(() => docs.map((_, d) => `d${d + 1}`), [docs])
  const termNames = data?.names
  const buildMatrix = useCallback(
    (z: number[][], title: string, label: string) => (fig: Figure) =>
      cartesian([matrix(z, { rowLabels: docNames, colLabels: termNames ?? [], ramp: 'blues', label })], {
        figure: fig,
        title,
      }),
    [docNames, termNames],
  )
  const buildBars = useCallback(
    (ys: readonly number[], name: string, colour: string, yLabel: string) => (fig: Figure) =>
      cartesian([barLayer(ys, name, colour)], {
        figure: fig,
        legend: false,
        x: {
          label: 'document',
          limits: [-0.5, Math.max(0.5, ys.length - 0.5)],
          ticks: { interval: 1 },
          format: (v: number) => (Number.isInteger(v) ? (docNames[v] ?? '') : ''),
        },
        y: { label: yLabel },
      }),
    [docNames],
  )
  const best = data ? data.scores.indexOf(Math.max(...data.scores)) : -1

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bag of words, TF-IDF and BM25"
      purpose="Both weightings scale a term's count by how rare it is across documents; BM25 also saturates repeated terms and corrects for document length."
      controls={
        <>
          <NumberField
            label="terms shown"
            value={terms}
            onChange={(v) => set({ terms: v })}
            min={4}
            max={40}
            step={1}
            integer
          />
          <Select label="tf" value={tf} options={TF} onChange={(v) => set({ tf: v })} />
          <Select label="idf" value={idf} options={IDF} onChange={(v) => set({ idf: v })} />
          <Select label="norm" value={norm} options={NORM} onChange={(v) => set({ norm: v })} />
          <NumberField label="BM25 k₁" value={k1} onChange={(v) => set({ k1: v })} min={0} max={3} step={0.1} />
          <NumberField label="BM25 b" value={b} onChange={(v) => set({ b: v })} min={0} max={1} step={0.05} />
          <NumberField label="BM25+ δ" value={delta} onChange={(v) => set({ delta: v })} min={0} max={2} step={0.1} />
          <label className="flex items-center gap-2 text-sm">
            <span className="text-muted-foreground">BM25 query</span>
            <input
              aria-label="BM25 query"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="h-8 max-w-64 rounded-md border border-input bg-transparent px-2"
            />
          </label>
        </>
      }
      readouts={
        data
          ? [
              { label: 'documents', value: docs.length },
              { label: 'best match', value: best >= 0 ? `d${best + 1}` : '—' },
            ]
          : []
      }
      caption="Columns are the most frequent terms of the corpus above (after stop-word removal and stemming, if set there); rows are documents (at most 30). Left: TF-IDF (omai tfidfWeights with scikit-learn's schemes: raw, 1 + log or binary tf; smoothed, standard or no idf; l2, l1 or no row norm; raw, smooth, l2 is scikit-learn's default). Right: BM25 term weights (omai bm25 as rank_bm25's Okapi, or BM25+ when δ > 0), each the document's score for that one term. Bottom: each document's BM25 score for the query, and its length."
    >
      {!data ? (
        <div className="text-sm text-muted-foreground">No terms to weigh.</div>
      ) : (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <ResponsiveChart aspect={1.1} build={buildMatrix(data.w, 'TF-IDF', 'tf-idf')} />
          <ResponsiveChart aspect={1.1} build={buildMatrix(data.bw, 'BM25 weights', 'BM25 weight')} />
          <ResponsiveChart aspect={2.2} build={buildBars(data.scores, 'score', t.tab0, 'BM25 score of the query')} />
          <ResponsiveChart
            aspect={2.2}
            build={buildBars(
              docs.map((d) => d.length),
              'length',
              t.muted,
              'document length (tokens)',
            )}
          />
        </div>
      )}
    </FigureFrame>
  )
}

// ── Figure 4: n-grams and hashing ────────────────────────────────────────────────────────────────────────────────────

type NgramUnit = 'word' | 'character' | 'character in words'
const NGRAM_UNITS: { value: NgramUnit; label: string }[] = [
  { value: 'word', label: 'word' },
  { value: 'character', label: 'character' },
  { value: 'character in words', label: 'character in words' },
]

function NgramFigure({ processed }: { processed: Processed }) {
  const t = useTokens()
  const { values, set } = useParams({
    unit: 'word' as NgramUnit,
    lo: 2,
    hi: 2,
    top: 15,
    features: 16,
    signed: true as boolean,
  })
  const { unit, lo, hi, top, features, signed } = values
  const data = useMemo(() => {
    const range: [number, number] = [Math.min(lo, hi), Math.max(lo, hi)]
    const grams = processed.docs.map((d, k) =>
      unit === 'word'
        ? analyze((processed.terms[k] ?? []).join(' '), { tokenizer: asTerms, lowercase: false, ngramRange: range })
        : analyze(d, { analyzer: unit === 'character' ? 'char' : 'char_wb', lowercase: false, ngramRange: range }),
    )
    const counts = new Map<string, number>()
    for (const g of grams.flat()) counts.set(g, (counts.get(g) ?? 0) + 1)
    const best = [...counts.entries()].sort((a, c) => c[1] - a[1] || (a[0] < c[0] ? -1 : 1)).slice(0, top)
    const hashed = toArray(
      toDense(featureHash(grams.slice(0, 30), { nFeatures: features, alternateSign: signed })),
    ) as number[][]
    return { grams, distinct: counts.size, best, hashed }
  }, [processed, unit, lo, hi, top, features, signed])
  const buildGrams = useCallback(
    (fig: Figure) => {
      const names = data.best.map(([g]) => JSON.stringify(g).slice(1, -1))
      const n = names.length
      return cartesian(
        [
          polygons(
            data.best.map(([, c], k) => {
              const y = n - 1 - k
              const corners: [number, number][] = [
                [0, y - 0.35],
                [c, y - 0.35],
                [c, y + 0.35],
                [0, y + 0.35],
              ]
              return { name: 'count', colour: t.tab0, opacity: 1, edges: false, points: corners }
            }),
          ),
        ],
        {
          figure: fig,
          legend: false,
          title: 'most frequent n-grams',
          x: { label: 'count' },
          y: {
            limits: [-0.5, Math.max(0.5, n - 0.5)],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (names[n - 1 - v] ?? '') : ''),
          },
        },
      )
    },
    [data, t],
  )
  const buildHashed = useCallback(
    (fig: Figure) => {
      const m = Math.max(1e-9, ...data.hashed.flat().map(Math.abs))
      return cartesian(
        [
          matrix(data.hashed, {
            rowLabels: data.hashed.map((_, d) => `d${d + 1}`),
            colLabels: Array.from({ length: features }, (_, j) => String(j)),
            ramp: signed ? 'rdbu' : 'blues',
            ...(signed ? { centre: 0, range: [-m, m] as [number, number] } : {}),
            label: 'hashed count',
          }),
        ],
        { figure: fig, title: 'hashed counts' },
      )
    },
    [data, features, signed],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="n-grams and feature hashing"
      purpose="n-grams add local order to a bag of words at the price of many more features; hashing caps the feature count at m columns without a vocabulary."
      controls={
        <>
          <Select label="n-grams of" value={unit} options={NGRAM_UNITS} onChange={(v) => set({ unit: v })} />
          <NumberField label="n from" value={lo} onChange={(v) => set({ lo: v })} min={1} max={5} step={1} integer />
          <NumberField label="n to" value={hi} onChange={(v) => set({ hi: v })} min={1} max={5} step={1} integer />
          <NumberField label="top" value={top} onChange={(v) => set({ top: v })} min={5} max={30} step={1} integer />
          <NumberField
            label="hash columns m"
            value={features}
            onChange={(v) => set({ features: v })}
            min={4}
            max={64}
            step={1}
            integer
          />
          <Toggle label="signed hashing" value={signed} onChange={(v) => set({ signed: v })} />
        </>
      }
      readouts={[
        { label: 'n-grams', value: data.grams.reduce((s, g) => s + g.length, 0) },
        { label: 'distinct', value: data.distinct },
        { label: 'per column (load)', value: formatValue(data.distinct / features) },
      ]}
      caption="Word n-grams use the terms of the corpus above; character n-grams use the normalised text, either across the whole text or inside space-padded words (scikit-learn's char_wb; omai analyze). Right: every document's n-grams hashed into m columns with MurmurHash3 (omai featureHash, as FeatureHasher); with signs, collisions can cancel (cells near zero), without them they only add."
    >
      <div className="grid grid-cols-1 gap-3 md:grid-cols-[1fr_1.2fr]">
        <ResponsiveChart aspect={1} build={buildGrams} />
        <ResponsiveChart aspect={1} build={buildHashed} />
      </div>
    </FigureFrame>
  )
}
