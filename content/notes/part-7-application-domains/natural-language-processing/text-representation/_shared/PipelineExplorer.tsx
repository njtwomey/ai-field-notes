import { useMemo, useState } from 'react'
import { FigureFrame, Toggle, useParams, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Textarea } from '@/components/ui/textarea'
import { cn } from '@/lib/utils'
import { NEGATIONS, STOP_WORDS, counts, lemmatise, ngrams, normalise, porterStem, tokenise } from './text'

const CORPUS = [
  'The cats are chasing the mice in the garden.',
  'A cat chased a mouse, and the mouse ran away.',
  "Dogs don't like cats, but this dog likes the cat.",
  'The children were running while the dog was barking.',
  "It isn't a bad film; it's not boring at all.",
  "The Café's résumé-writing course starts on 3 May.",
]

type Morph = 'none' | 'porter' | 'lemma'
type Grams = '1' | '1-2' | '2'
type Weight = 'count' | 'binary' | 'tfidf'
type Settings = {
  casefold: boolean
  accents: boolean
  contractions: boolean
  stop: boolean
  keepNegation: boolean
  morph: Morph
  grams: Grams
}

const SENTENCES: { value: string; label: string }[] = [
  ...CORPUS.map((_, i) => ({ value: String(i), label: String(i + 1) })),
  { value: 'custom', label: 'custom' },
]
const MORPHS: { value: Morph; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'porter', label: 'Porter stem' },
  { value: 'lemma', label: 'lemma' },
]
const GRAMS: { value: Grams; label: string }[] = [
  { value: '1', label: 'unigrams' },
  { value: '1-2', label: '1 + 2' },
  { value: '2', label: 'bigrams' },
]
const WEIGHTS: { value: Weight; label: string }[] = [
  { value: 'count', label: 'count' },
  { value: 'binary', label: 'binary' },
  { value: 'tfidf', label: 'TF-IDF' },
]

/** One token after the pipeline, with whether a stop list removed it. */
type Tok = { raw: string; term: string; removed: boolean }

function process(text: string, s: Settings): Tok[] {
  const norm = normalise(text, {
    unicode: 'NFKC',
    casefold: s.casefold,
    stripAccents: s.accents,
    expandContractions: s.contractions,
    numbers: true,
  })
  return tokenise(norm).map((raw) => {
    const lower = raw.toLowerCase()
    // The list is lower case, so without case folding it misses "The": the interaction the notes describe.
    const removed = s.stop && STOP_WORDS.has(raw) && !(s.keepNegation && NEGATIONS.has(raw))
    const term = s.morph === 'porter' ? porterStem(raw) : s.morph === 'lemma' ? lemmatise(raw) : raw
    // Stemmers and the lemmatiser work on lower case; keep the surface case when folding is off and nothing changed.
    return { raw, term: s.morph !== 'none' && term === lower ? (s.casefold ? lower : raw) : term, removed }
  })
}

function features(toks: Tok[], grams: Grams): string[] {
  const kept = toks.filter((t) => !t.removed).map((t) => t.term)
  const orders = grams === '1' ? [1] : grams === '2' ? [2] : [1, 2]
  return orders.flatMap((n) => ngrams(kept, n))
}

/** Raw text → normalised tokens → stop words → stems or lemmas → n-grams → weighted bag, over a six-sentence corpus. */
export function PipelineExplorer() {
  const { values: state, set } = useParams({
    sentence: '0' as string,
    morph: 'none' as Morph,
    grams: '1' as Grams,
    weight: 'count' as Weight,
    casefold: true as boolean,
    accents: false as boolean,
    contractions: false as boolean,
    stop: false as boolean,
    keepNegation: true as boolean,
  })
  const { sentence, casefold, accents, contractions, stop, keepNegation, morph, grams, weight } = state
  // Typed text is kept while a corpus sentence is shown, and comes back with "custom".
  const [custom, setCustom] = useState(CORPUS[0])
  const text = sentence === 'custom' ? custom : CORPUS[Number(sentence)]

  const r = useMemo(() => {
    const s: Settings = { casefold, accents, contractions, stop, keepNegation, morph, grams }
    const docs = sentence === 'custom' ? [...CORPUS, text] : CORPUS
    const docFeatures = docs.map((d) => features(process(d, s), grams))
    const df = counts(docFeatures.flatMap((f) => [...new Set(f)]))
    const toks = process(text, s)
    const tf = counts(features(toks, grams))
    const N = docs.length
    const rows = [...tf.entries()]
      .map(([term, n]) => {
        const d = df.get(term) ?? 1
        const idf = Math.log(N / d)
        const w = weight === 'count' ? n : weight === 'binary' ? 1 : n * idf
        return { term, n, d, idf, w }
      })
      .sort((a, b) => b.w - a.w || a.term.localeCompare(b.term))
    return { toks, rows, N, vocab: df.size }
  }, [text, sentence, casefold, accents, contractions, stop, keepNegation, morph, grams, weight])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="From raw text to a bag of words"
      caption="Pick a sentence or type one. Each control is one pipeline step; the chips show the tokens after it (struck through when a stop list removes them), and the table shows the resulting features with their weight. Corpus vocabulary is the number of distinct features across all six sentences: watch it shrink with case folding and stemming, and grow with bigrams. Stemming uses Porter's 1980 rules; lemmatisation uses a small built-in dictionary."
      controls={
        <>
          <Select label="sentence" value={sentence} options={SENTENCES} onChange={(v) => set({ sentence: v })} />
          <Select
            label="stemming or lemmatisation"
            value={morph}
            options={MORPHS}
            onChange={(v) => set({ morph: v })}
          />
          <Select label="n-grams" value={grams} options={GRAMS} onChange={(v) => set({ grams: v })} />
          <Select label="weighting" value={weight} options={WEIGHTS} onChange={(v) => set({ weight: v })} />
          <Toggle label="case folding" value={casefold} onChange={(v) => set({ casefold: v })} />
          <Toggle label="strip accents" value={accents} onChange={(v) => set({ accents: v })} />
          <Toggle label="expand contractions" value={contractions} onChange={(v) => set({ contractions: v })} />
          <Toggle label="remove stop words" value={stop} onChange={(v) => set({ stop: v })} />
          {stop && (
            <Toggle label="…but keep negations" value={keepNegation} onChange={(v) => set({ keepNegation: v })} />
          )}
        </>
      }
      readouts={[
        { label: 'tokens kept', value: `${r.toks.filter((t) => !t.removed).length} / ${r.toks.length}` },
        { label: 'distinct features here', value: r.rows.length },
        { label: 'corpus vocabulary', value: r.vocab },
        { label: 'documents N', value: r.N },
      ]}
    >
      <div className="flex flex-col gap-3">
        <Textarea
          value={text}
          onChange={(e) => {
            setCustom(e.target.value)
            set({ sentence: 'custom' })
          }}
          className="min-h-10 font-mono text-sm"
          aria-label="text to process"
        />
        <div className="flex flex-wrap gap-1.5">
          {r.toks.map((t, i) => (
            <span
              key={i}
              className={cn(
                'inline-flex flex-col items-center rounded-md border px-2 py-1 font-mono text-xs',
                t.removed && 'border-dashed text-muted-foreground line-through',
              )}
            >
              <span>{t.term}</span>
              {t.term !== t.raw && <span className="text-[10px] text-muted-foreground">{t.raw}</span>}
            </span>
          ))}
        </div>
        <div className="max-h-72 overflow-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>feature</TableHead>
                <TableHead>tf</TableHead>
                <TableHead>df</TableHead>
                <TableHead>idf = ln(N / df)</TableHead>
                <TableHead>weight</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {r.rows.map((row) => (
                <TableRow key={row.term}>
                  <TableCell className="font-mono text-xs">{row.term}</TableCell>
                  <TableCell className="font-mono text-xs tabular-nums">{row.n}</TableCell>
                  <TableCell className="font-mono text-xs tabular-nums">{row.d}</TableCell>
                  <TableCell className="font-mono text-xs tabular-nums">{formatNumber(row.idf)}</TableCell>
                  <TableCell className="font-mono text-xs tabular-nums">{formatNumber(row.w)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </div>
    </FigureFrame>
  )
}
