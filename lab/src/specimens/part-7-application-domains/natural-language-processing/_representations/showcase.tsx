/**
 * Words as vectors: a corpus turned into a matrix by one of seven representations (one-hot, bag of words, word
 * n-grams, character shingles, term–document, co-occurrence, random indexing), its items mapped by the cosine
 * geometry of their rank-k vectors, with nearest neighbours, the matrix and its spectrum. Every number comes from
 * omai-engine/text through `compute.ts`; the shingles and analogy figures follow.
 */
import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, histogram, lines, points, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useOverlay,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import { AnalogyFigure } from './analogies'
import {
  bagOf,
  cosineMap,
  type MatrixWeighting,
  neighbours as nearest,
  PETS,
  randomIndexRows,
  shinglesOf,
  spectrum,
  termDocument,
  termTerm,
  tokensOf,
  TOPIC_CORPUS_TOPICS,
  topicCorpus,
  vocabularyOf,
  wordNgrams,
} from './compute'
import { ShingleFigure } from './shingles'

// ── The corpus ───────────────────────────────────────────────────────────────────────────────────────────────────────

type Source = 'topic corpus' | 'pets' | 'your text'

/** A tokenised corpus with what is known of its topics. */
export interface Corpus {
  /** Normalised documents, one sentence each. */
  docs: string[]
  tokens: readonly (readonly string[])[]
  /** Each document's topic (an index into `topics`), when the corpus was generated with topics. */
  labels: number[] | null
  topics: readonly string[]
  /** Each word's topic name, when known. */
  wordTopics: Readonly<Record<string, string>> | null
}

const DEFAULT_TEXT = `the cat chased the mouse in the garden
the dog chased the cat in the garden
the cook baked the bread in the kitchen
the baker baked the cake in the kitchen
the bus drove to the city
the car drove to the town`

/** Word groups: the topics, then function words, then anything else. */
const WORD_GROUPS: readonly string[] = [...TOPIC_CORPUS_TOPICS, 'function']

// ── The representations ──────────────────────────────────────────────────────────────────────────────────────────────

type Rep = 'one-hot' | 'bag of words' | 'n-grams' | 'shingles' | 'term–document' | 'co-occurrence' | 'random indexing'
const REPS: readonly { value: Rep; label: string }[] = (
  ['one-hot', 'bag of words', 'n-grams', 'shingles', 'term–document', 'co-occurrence', 'random indexing'] as const
).map((value) => ({ value, label: value }))
const WEIGHTINGS: readonly { value: MatrixWeighting; label: string }[] = (
  ['raw', 'binary', 'log', 'tfidf', 'ppmi'] as const
).map((value) => ({ value, label: value }))
const SOURCES: readonly { value: Source; label: string }[] = (['topic corpus', 'pets', 'your text'] as const).map(
  (value) => ({ value, label: value }),
)
type Distance = 'uniform' | 'harmonic'
type Sort = 'topic' | 'frequency' | 'alphabetical' | 'clustered'
type Items = 'words' | 'documents'

/** What a representation gives: a matrix whose rows are the items embedded, and names for its rows and columns. */
export interface Model {
  rep: Rep
  /** Items × features. */
  matrix: number[][]
  itemKind: 'word' | 'document'
  items: readonly string[]
  /** The group of each item: an index into `groupNames`. */
  groups: number[]
  groupNames: readonly string[]
  features: readonly string[]
  /** Signed entries (random indexing): a diverging colour scale. */
  signed: boolean
  /** One-hot only: the vocabulary × positions matrix of the first documents, and its position labels. */
  positions?: { matrix: number[][]; tokens: string[] }
}

function wordGroups(words: readonly string[], corpus: Corpus): { groups: number[]; groupNames: readonly string[] } {
  const topics = corpus.wordTopics
  if (!topics) return { groups: words.map(() => 0), groupNames: ['words'] }
  // An 'other' group only when some word has no known topic.
  const known = words.every((w) => WORD_GROUPS.includes(topics[w] ?? ''))
  const names = known ? WORD_GROUPS : [...WORD_GROUPS, 'other']
  return {
    groups: words.map((w) => {
      const k = names.indexOf(topics[w] ?? '')
      return k < 0 ? names.length - 1 : k
    }),
    groupNames: names,
  }
}

function documentGroups(corpus: Corpus): { groups: number[]; groupNames: readonly string[] } {
  return corpus.labels
    ? { groups: corpus.labels, groupNames: corpus.topics }
    : { groups: corpus.docs.map(() => 0), groupNames: ['documents'] }
}

/** Rows of a matrix, keeping only some columns. */
const pickColumns = (m: number[][], cols: readonly number[]) => m.map((r) => cols.map((j) => r[j]))
const identity = (n: number) =>
  Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)))

/** A click on a chart, in data coordinates. */
function Pick({ onPick }: { onPick: (p: readonly [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return <Backdrop onPointerDown={(e) => onPick(dataOf(e))} cursor="pointer" />
}

/** Points split by group, one set per group in its palette slot. */
function groupedPoints(
  t: Tokens,
  x: readonly number[],
  y: readonly number[],
  groups: readonly number[],
  names: readonly string[],
  extra: (i: number) => Partial<PointSet> & { label?: string | null } = () => ({}),
): PointSet[] {
  return names
    .map((name, g): PointSet | null => {
      const idx = x.flatMap((_, i) => (groups[i] === g ? [i] : []))
      if (idx.length === 0) return null
      const labels = idx.map((i) => extra(i).label ?? '')
      return {
        name,
        x: idx.map((i) => x[i]),
        y: idx.map((i) => y[i]),
        colour: slot(t, Math.min(g, 7)),
        size: 6,
        ...(labels.some((l) => l !== '') ? { labels } : {}),
      }
    })
    .filter((p): p is PointSet => p !== null)
}

// ── The page ─────────────────────────────────────────────────────────────────────────────────────────────────────────

export function RepresentationsShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    corpus: 'topic corpus' as Source,
    sentences: 300,
    seed: 0,
    rep: 'co-occurrence' as Rep,
    items: 'words' as Items,
    tdWeighting: 'tfidf' as MatrixWeighting,
    ccWeighting: 'ppmi' as MatrixWeighting,
    window: 2,
    distance: 'uniform' as Distance,
    n: 2,
    shingle: 4,
    dimensions: 64,
    nonZeros: 4,
    k: 10,
    shown: 70,
  })
  const { corpus: source, sentences, seed, rep, items, tdWeighting, ccWeighting, window, distance } = values
  const { n, shingle, dimensions, nonZeros, k, shown } = values
  const [typed, setTyped] = useState(DEFAULT_TEXT)

  const corpus: Corpus = useMemo(() => {
    if (source === 'topic corpus') {
      const c = topicCorpus(seed, sentences)
      return {
        docs: c.documents,
        tokens: c.documents.map(tokensOf),
        labels: c.labels,
        topics: TOPIC_CORPUS_TOPICS,
        wordTopics: c.wordTopics,
      }
    }
    const raw = source === 'pets' ? PETS : typed.split('\n')
    const docs = raw.map((d) => tokensOf(d).join(' ')).filter((d) => d.trim().length > 0)
    return { docs, tokens: docs.map(tokensOf), labels: null, topics: [], wordTopics: null }
  }, [source, sentences, seed, typed])

  const model: Model | null = useMemo(() => {
    const docs = corpus.tokens
    if (docs.length < 2 || docs.every((d) => d.length === 0)) return null
    const words = vocabularyOf(docs)
    const wordModel = (matrix: number[][], features: readonly string[], signed = false): Model => ({
      rep,
      matrix,
      itemKind: 'word',
      items: words,
      ...wordGroups(words, corpus),
      features,
      signed,
    })
    const docModel = (matrix: number[][], features: readonly string[]): Model => ({
      rep,
      matrix,
      itemKind: 'document',
      items: corpus.docs,
      ...documentGroups(corpus),
      features,
      signed: false,
    })
    switch (rep) {
      case 'one-hot': {
        // Each word is a row of the identity; the matrix view shows the first documents' tokens one-hot.
        const first = docs.slice(0, 6).flat()
        const at = new Map(words.map((w, i) => [w, i]))
        return {
          ...wordModel(identity(words.length), words),
          positions: { matrix: words.map((_, i) => first.map((w) => (at.get(w) === i ? 1 : 0))), tokens: first },
        }
      }
      case 'bag of words':
      case 'term–document': {
        const td = termDocument(docs, words, rep === 'bag of words' ? 'raw' : tdWeighting)
        if (items === 'documents')
          return docModel(
            corpus.docs.map((_, d) => td.map((r) => r[d])),
            words,
          )
        return wordModel(
          td,
          corpus.docs.map((_, d) => `d${d + 1}`),
        )
      }
      case 'n-grams': {
        const grams = wordNgrams(docs, n)
        const features = vocabularyOf(grams)
        return features.length ? docModel(bagOf(grams, features), features) : null
      }
      case 'shingles': {
        const sets = shinglesOf(corpus.docs, shingle)
        const features = vocabularyOf(sets)
        return features.length ? docModel(bagOf(sets, features, true), features) : null
      }
      case 'co-occurrence': {
        if (docs.every((d) => d.length < 2)) return null
        return wordModel(termTerm(docs, words, { window, distance, weighting: ccWeighting }), words)
      }
      case 'random indexing':
        return wordModel(
          randomIndexRows(docs, words, { dimensions, nonZeros, window }),
          Array.from({ length: dimensions }, (_, j) => `r${j + 1}`),
          true,
        )
    }
  }, [corpus, rep, items, tdWeighting, ccWeighting, window, distance, n, shingle, dimensions, nonZeros])

  // The scree (the leading singular values of the whole matrix, independent of k) and the rank-40 item vectors.
  const spec = useMemo(() => {
    if (!model) return null
    const m = model.matrix.length
    const K = Math.min(40, m, model.matrix[0]?.length ?? 0)
    if (model.rep === 'one-hot' || K < 1)
      return {
        values: Array.from({ length: K }, () => 1),
        energy: Array.from({ length: K }, () => 1 / m),
        vectors: model.matrix,
      }
    return spectrum(model.matrix, K)
  }, [model])

  // Rank-k coordinates of every item, and the plane map of the items shown.
  const embedded = useMemo(() => {
    if (!model || !spec) return null
    const m = model.matrix.length
    const count = Math.min(shown, m)
    if (model.rep === 'one-hot') {
      // No plane keeps V points equidistant: they are drawn on a circle, and the vectors stay the identity's rows.
      const angle = (i: number) => (2 * Math.PI * i) / count
      return {
        vectors: model.matrix,
        rank: m,
        x: Array.from({ length: count }, (_, i) => Math.cos(angle(i))),
        y: Array.from({ length: count }, (_, i) => Math.sin(angle(i))),
        count,
      }
    }
    const rank = Math.min(k, spec.values.length)
    const vectors = spec.vectors.map((r) => r.slice(0, rank))
    const plane = cosineMap(vectors.slice(0, count))
    return { vectors, rank, ...plane, count }
  }, [model, spec, k, shown])

  // The pin is a word (or document), so it survives a change of representation.
  const [pinned, setPinned] = useState<string | null>('cat')
  const pinnedIndex = model && pinned !== null ? model.items.indexOf(pinned) : -1
  const neighbours = useMemo(
    () => (embedded && pinnedIndex >= 0 ? nearest(embedded.vectors, pinnedIndex, 10) : []),
    [embedded, pinnedIndex],
  )
  const togglePin = useCallback((item: string) => setPinned((p) => (p === item ? null : item)), [])
  const pickNearest = ([px, py]: readonly [number, number]) => {
    if (!embedded || !model) return
    const sx = Math.max(...embedded.x) - Math.min(...embedded.x) || 1
    const sy = Math.max(...embedded.y) - Math.min(...embedded.y) || 1
    let best = -1
    let bestD = Infinity
    for (let i = 0; i < embedded.count; i++) {
      const d = ((embedded.x[i] - px) / sx) ** 2 + ((embedded.y[i] - py) / sy) ** 2
      if (d < bestD) [best, bestD] = [i, d]
    }
    // A click far from every point unpins.
    if (best < 0 || bestD > 0.03 ** 2) setPinned(null)
    else togglePin(model.items[best])
  }

  const label = useCallback(
    (i: number) => (model?.itemKind === 'document' ? `d${i + 1}` : (model?.items[i] ?? '')),
    [model],
  )
  const kept = embedded ? embedded.count : 0
  const strong = pinnedIndex >= 0 && pinnedIndex < kept
  const energyAtK = spec && embedded ? spec.energy.slice(0, embedded.rank).reduce((s, e) => s + e, 0) : 0

  const buildMap = useCallback(
    (fig: Figure) => {
      if (!model || !embedded) return cartesian([], { figure: fig })
      const layers: Layer[] = []
      if (rep === 'one-hot' && strong) {
        const others = Array.from({ length: kept }, (_, i) => i).filter((i) => i !== pinnedIndex)
        layers.push(
          lines([
            {
              x: others.flatMap((i) => [embedded.x[pinnedIndex], embedded.x[i], Number.NaN]),
              y: others.flatMap((i) => [embedded.y[pinnedIndex], embedded.y[i], Number.NaN]),
              colour: t.grid,
              width: 1,
            },
          ]),
        )
      }
      layers.push(
        points(
          groupedPoints(t, embedded.x, embedded.y, model.groups.slice(0, kept), model.groupNames, (i) => ({
            label: i === pinnedIndex ? null : label(i),
          })),
        ),
      )
      if (strong)
        layers.push(
          points([
            {
              name: 'pinned',
              x: [embedded.x[pinnedIndex]],
              y: [embedded.y[pinnedIndex]],
              labels: [label(pinnedIndex)],
              labelWeight: 'bold',
              colour: t.fg,
              size: 11,
            },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        title:
          rep === 'one-hot'
            ? 'one-hot words: all equidistant (drawn on a circle)'
            : `the ${model.itemKind === 'word' ? 'words' : 'documents'} at rank ${embedded.rank}, by cosine (first ${kept})`,
        x: { label: 'map axis 1' },
        y: { label: 'map axis 2' },
      })
    },
    [model, embedded, rep, strong, kept, pinnedIndex, label, t],
  )

  const showWindow = rep === 'co-occurrence' || rep === 'random indexing'
  const controls = (
    <div className="flex w-full flex-col gap-3">
      <ControlPanel title="corpus" columns={3}>
        <Select label="corpus" value={source} options={SOURCES} onChange={(v) => set({ corpus: v })} />
        {source === 'topic corpus' && (
          <NumberField
            label="sentences"
            value={sentences}
            onChange={(v) => set({ sentences: v })}
            min={50}
            max={800}
            step={10}
            integer
          />
        )}
        {source === 'topic corpus' && (
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={99} step={1} integer />
        )}
      </ControlPanel>
      {source === 'your text' && (
        <textarea
          aria-label="your text"
          value={typed}
          onChange={(e) => setTyped(e.target.value)}
          className="w-full rounded-md border border-input bg-transparent p-2 font-mono text-xs"
          rows={4}
        />
      )}
      <ControlPanel title="representation" columns={3}>
        <Select label="representation" value={rep} options={REPS} onChange={(v) => set({ rep: v })} />
        {(rep === 'term–document' || rep === 'bag of words') && (
          <Choice
            label="embed"
            value={items}
            options={[
              { value: 'words' as Items, label: 'words' },
              { value: 'documents' as Items, label: 'documents' },
            ]}
            onChange={(v) => set({ items: v })}
          />
        )}
        {rep === 'term–document' && (
          <Select
            label="weighting"
            value={tdWeighting}
            options={WEIGHTINGS}
            onChange={(v) => set({ tdWeighting: v })}
          />
        )}
        {rep === 'co-occurrence' && (
          <Select
            label="weighting"
            value={ccWeighting}
            options={WEIGHTINGS}
            onChange={(v) => set({ ccWeighting: v })}
          />
        )}
        {showWindow && (
          <NumberField
            label="window"
            value={window}
            onChange={(v) => set({ window: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
        )}
        {rep === 'co-occurrence' && (
          <Choice
            label="by distance"
            value={distance}
            options={[
              { value: 'uniform' as Distance, label: 'uniform' },
              { value: 'harmonic' as Distance, label: 'harmonic' },
            ]}
            onChange={(v) => set({ distance: v })}
          />
        )}
        {rep === 'n-grams' && (
          <NumberField label="n" value={n} onChange={(v) => set({ n: v })} min={1} max={3} step={1} integer />
        )}
        {rep === 'shingles' && (
          <NumberField
            label="shingle k"
            value={shingle}
            onChange={(v) => set({ shingle: v })}
            min={2}
            max={8}
            step={1}
            integer
          />
        )}
        {rep === 'random indexing' && (
          <NumberField
            label="index dimensions"
            value={dimensions}
            onChange={(v) => set({ dimensions: v })}
            min={8}
            max={256}
            step={8}
            integer
          />
        )}
        {rep === 'random indexing' && (
          <NumberField
            label="non-zeros"
            value={nonZeros}
            onChange={(v) => set({ nonZeros: v })}
            min={2}
            max={10}
            step={2}
            integer
          />
        )}
        {rep !== 'one-hot' && (
          <NumberField label="rank k" value={k} onChange={(v) => set({ k: v })} min={2} max={40} step={1} integer />
        )}
        <NumberField
          label="items shown"
          value={shown}
          onChange={(v) => set({ shown: v })}
          min={20}
          max={150}
          step={5}
          integer
        />
      </ControlPanel>
    </div>
  )

  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Words as vectors"
        purpose="A word is known by the company it keeps: rows of a co-occurrence or term–document matrix, compressed by a truncated SVD, put words of one topic or one syntactic role together; one-hot rows put every word at the same distance from every other."
        controls={controls}
        readouts={
          model
            ? [
                { label: 'documents', value: corpus.docs.length },
                { label: 'matrix', value: `${model.matrix.length} × ${model.matrix[0]?.length ?? 0}` },
                rep === 'one-hot'
                  ? { label: 'distance between any two words', value: '√2 (cosine 0)' }
                  : {
                      label: `energy in the first ${embedded?.rank ?? 0} components`,
                      value: `${(100 * energyAtK).toFixed(1)}%`,
                    },
                ...(pinned && pinnedIndex >= 0 ? [{ label: 'pinned', value: pinned }] : []),
              ]
            : []
        }
        caption="The corpus: generated sentences about animals, food, vehicles, colours and places, all built from the same frames ('the cat chases the mouse', 'some buses stop near the market', 'the painter paints the wall red'); or the pets sentences, or your own text (one document per line). Each representation turns the corpus into a matrix whose rows are the items (words, or documents for n-grams and shingles). The map shows the items' rank-k vectors (latent semantic analysis, U_k Σ_k) by their cosine geometry: unit-length rows, centred, on their top two principal axes. Colours are true topics (function words: the, a, some, in, near, to); hover a point to read its word. Click a word in the map or in the list to pin it and see its nearest neighbours by cosine at rank k; click it again or click empty space to unpin. Drag rank k and the window: at k = 2 the map is crowded, around k = 10 topics and roles separate, at large k noise returns. The co-occurrence window is symmetric. With one-hot, every pair of words is at distance √2 with cosine 0, so the neighbour list is a tie and no plane can show the geometry (drawn on a circle)."
      >
        {!model || !embedded ? (
          <div className="text-sm text-muted-foreground">
            Too little text: at least two non-empty documents are needed.
          </div>
        ) : (
          <div className="grid w-full gap-3 md:grid-cols-[minmax(0,2.4fr)_minmax(0,1fr)]">
            <div role="group" aria-label="the items' map">
              <ResponsiveChart aspect={1.25} build={buildMap} overlay={<Pick onPick={pickNearest} />} />
            </div>
            <div className="flex flex-col gap-1">
              <div className="text-xs font-medium text-muted-foreground">
                {pinned && pinnedIndex >= 0
                  ? `nearest to “${model.itemKind === 'document' ? label(pinnedIndex) : pinned}” by cosine`
                  : 'nearest neighbours'}
              </div>
              <NeighbourList
                model={model}
                pinnedIndex={pinnedIndex}
                neighbours={neighbours}
                label={label}
                onPick={(i) => togglePin(model.items[i])}
                tokens={t}
              />
            </div>
          </div>
        )}
      </FigureFrame>
      {model && embedded && spec && (
        <MatrixFigure
          model={model}
          embedded={embedded}
          scree={spec}
          corpus={corpus}
          pinnedIndex={pinnedIndex}
          onPin={(i) => togglePin(model.items[i])}
        />
      )}
      <ShingleFigure corpus={corpus} />
      {model && embedded && <AnalogyFigure model={model} vectors={embedded.vectors} rank={embedded.rank} />}
    </>
  )
}

// ── The neighbour list ───────────────────────────────────────────────────────────────────────────────────────────────

function NeighbourList({
  model,
  pinnedIndex,
  neighbours,
  label,
  onPick,
  tokens,
}: {
  model: Model
  pinnedIndex: number
  neighbours: readonly { index: number; cosine: number }[]
  label: (i: number) => string
  onPick: (i: number) => void
  tokens: Tokens
}) {
  if (pinnedIndex < 0)
    return <div className="text-xs text-muted-foreground">Click a point in the map, or a word below, to pin it.</div>
  const colour = (i: number) => slot(tokens, Math.min(model.groups[i], 7))
  return (
    <div className="flex max-h-96 flex-col gap-1 overflow-auto pr-1 text-xs">
      {model.itemKind === 'document' && (
        <div className="mb-1 font-mono text-[11px] text-muted-foreground">{model.items[pinnedIndex]}</div>
      )}
      {neighbours.map(({ index, cosine }) => (
        <button
          key={index}
          type="button"
          onClick={() => onPick(index)}
          className="flex items-center gap-2 rounded px-1 py-0.5 text-left hover:bg-muted"
          title={model.itemKind === 'document' ? model.items[index] : `${model.groupNames[model.groups[index]]}`}
        >
          <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ background: colour(index) }} />
          <span className="w-24 shrink-0 truncate font-mono">{label(index)}</span>
          <span className="relative h-2 flex-1 rounded bg-muted">
            <span
              className="absolute inset-y-0 left-0 rounded"
              style={{ width: `${Math.max(0, cosine) * 100}%`, background: colour(index) }}
            />
          </span>
          <span className="w-10 text-right font-mono tabular-nums">{cosine.toFixed(2)}</span>
        </button>
      ))}
    </div>
  )
}

// ── The matrix and the scree ─────────────────────────────────────────────────────────────────────────────────────────

const MAX_COLUMNS = 120
const SORTS: readonly { value: Sort; label: string }[] = (
  ['topic', 'frequency', 'alphabetical', 'clustered'] as const
).map((value) => ({ value, label: value }))

/** Bars of heights `y` at positions `x` (empty when there are none). */
const bars = (x: readonly number[], y: readonly number[], colour: string, name: string): Layer[] =>
  x.length === 0
    ? []
    : [histogram(x, { bins: x.flatMap((c) => [c - 0.35, c + 0.35]), weights: y, colour, opacity: 1, name })]

function MatrixFigure({
  model,
  embedded,
  scree,
  corpus,
  pinnedIndex,
  onPin,
}: {
  model: Model
  embedded: { x: number[]; y: number[]; count: number; rank: number }
  scree: { values: number[]; energy: number[] }
  corpus: Corpus
  pinnedIndex: number
  onPin: (i: number) => void
}) {
  const t = useTokens()
  const { values, set } = useParams({ sort: 'topic' as Sort, rows: 60 })
  const { sort, rows } = values

  const view = useMemo(() => {
    const count = Math.min(rows, embedded.count)
    const idx = Array.from({ length: count }, (_, i) => i)
    const angle = (i: number) => Math.atan2(embedded.y[i], embedded.x[i])
    const order =
      sort === 'frequency'
        ? idx
        : sort === 'alphabetical'
          ? [...idx].sort((a, b) => (model.items[a] < model.items[b] ? -1 : model.items[a] > model.items[b] ? 1 : 0))
          : sort === 'topic'
            ? [...idx].sort((a, b) => model.groups[a] - model.groups[b] || a - b)
            : [...idx].sort((a, b) => angle(a) - angle(b))
    const full = model.matrix
    let columns: number[]
    let names: string[]
    let z: number[][]
    const positions = model.positions
    if (positions) {
      // One-hot: the first documents' tokens as columns.
      names = positions.tokens
      z = order.map((i) => positions.matrix[i])
    } else if (model.rep === 'co-occurrence') {
      // The contexts are the same words: order the columns like the rows, so blocks sit on the diagonal.
      columns = order
      names = columns.map((j) => model.features[j])
      z = pickColumns(
        order.map((i) => full[i]),
        columns,
      )
    } else if (model.itemKind === 'word' && model.rep !== 'random indexing' && corpus.labels) {
      // Documents as columns, grouped by topic.
      const labels = corpus.labels
      const docs = labels.map((_, d) => d).slice(0, MAX_COLUMNS * 2)
      columns = (
        sort === 'topic' || sort === 'clustered' ? [...docs].sort((a, b) => labels[a] - labels[b] || a - b) : docs
      ).slice(0, MAX_COLUMNS * 2)
      names = columns.map((j) => model.features[j])
      z = pickColumns(
        order.map((i) => full[i]),
        columns,
      )
    } else {
      // The heaviest columns.
      const weight = model.features.map((_, j) => full.reduce((s, r) => s + Math.abs(r[j]), 0))
      columns = weight
        .map((w, j) => ({ w, j }))
        .sort((a, b) => b.w - a.w || a.j - b.j)
        .slice(0, model.rep === 'random indexing' ? model.features.length : MAX_COLUMNS)
        .map((e) => e.j)
        .sort((a, b) => a - b)
      names = columns.map((j) => model.features[j])
      z = pickColumns(
        order.map((i) => full[i]),
        columns,
      )
    }
    return { order, names, z }
  }, [model, embedded, sort, rows, corpus.labels])

  const itemName = useCallback((i: number) => (model.itemKind === 'document' ? `d${i + 1}` : model.items[i]), [model])
  const at = view.order.indexOf(pinnedIndex)
  const R = view.order.length
  const C = view.names.length
  const cumulative = scree.energy.reduce<number[]>((acc, e) => [...acc, (acc[acc.length - 1] ?? 0) + e], [])
  const comps = scree.energy.map((_, i) => i + 1)
  const colLabel = model.positions
    ? 'position in the first documents'
    : model.itemKind === 'word' && model.rep !== 'co-occurrence' && model.rep !== 'random indexing'
      ? 'document'
      : 'feature'
  // Row 0 of the heatmap is drawn at the bottom: the first item in the order sits at the top.
  const surface = useMemo(() => {
    const zRev = [...view.z].reverse()
    const m = Math.max(1e-12, ...zRev.flat().map(Math.abs))
    const rowName = (r: number) => itemName(view.order[R - 1 - r])
    return heatmap(zRev, {
      x: view.names.map((_, j) => j),
      y: view.order.map((_, r) => r),
      smooth: 'cells',
      ...(model.signed ? { ramp: 'rdbu' as const, centre: 0, range: [-m, m] as const } : { ramp: 'blues' as const }),
      label: 'weight',
      ...(R * C <= 4000
        ? { cellText: (v: number, r: number, c: number) => `${rowName(r)} · ${view.names[c]}: ${formatNumber(v)}` }
        : {}),
    })
  }, [view, model.signed, itemName, R, C])
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          ...(at >= 0
            ? [
                lines([
                  {
                    x: [-0.5, C - 0.5, Number.NaN, -0.5, C - 0.5],
                    y: [R - 1 - at - 0.5, R - 1 - at - 0.5, Number.NaN, R - 1 - at + 0.5, R - 1 - at + 0.5],
                    colour: t.fg,
                    width: 1.5,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: model.rep,
          legend: false,
          x: {
            label: colLabel,
            limits: [-0.5, C - 0.5],
            format: (v) => (Number.isInteger(v) ? (view.names[v] ?? '') : ''),
          },
          y: {
            label: model.itemKind,
            limits: [-0.5, R - 0.5],
            format: (v) => (Number.isInteger(v) ? itemName(view.order[R - 1 - v] ?? -1) : ''),
          },
        },
      ),
    [surface, at, C, R, t, model, colLabel, view, itemName],
  )
  const buildScree = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...bars(comps.slice(0, embedded.rank), scree.energy.slice(0, embedded.rank), t.tab0, 'share, first k'),
          ...bars(comps.slice(embedded.rank), scree.energy.slice(embedded.rank), t.muted, 'share, beyond k'),
          lines([{ name: 'running total', x: comps, y: cumulative, colour: t.fg }]),
        ],
        {
          figure: fig,
          title: 'scree',
          x: { label: 'component', limits: [0, Math.max(2, comps.length + 1)] },
          y: { label: 'share of ‖A‖²_F', limits: [0, 1] },
        },
      ),
    [comps, scree, embedded.rank, cumulative, t],
  )
  const pickRow = ([, y]: readonly [number, number]) => {
    const r = R - 1 - Math.round(y)
    if (r >= 0 && r < R) onPin(view.order[r])
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The matrix and its spectrum"
      purpose="Every representation is a matrix; the singular values say how much of it a rank-k approximation keeps, and the scree's elbow is where structure gives way to noise."
      controls={
        <>
          <Select label="sort rows" value={sort} options={SORTS} onChange={(v) => set({ sort: v })} />
          <NumberField
            label="rows"
            value={rows}
            onChange={(v) => set({ rows: v })}
            min={10}
            max={120}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'rows shown', value: `${R} of ${model.matrix.length}` },
        { label: 'columns shown', value: `${C} of ${model.matrix[0]?.length ?? 0}` },
        { label: 'σ₁', value: formatNumber(scree.values[0] ?? 0) },
        { label: 'kept at k', value: `${(100 * (cumulative[embedded.rank - 1] ?? 1)).toFixed(1)}%` },
      ]}
      caption="Left: the matrix itself, rows the most frequent items, columns documents (term–document, grouped by topic), context words (co-occurrence, in the rows' order, so topical blocks sit on the diagonal), the most common n-grams or shingles, random-index dimensions (signed), or, for one-hot, the positions of the first documents' tokens (one 1 per column). Sort the rows by topic, frequency, alphabet, or 'clustered' (by angle in the map above). Click a row to pin its item; the pinned row is outlined. Right: the leading singular values as shares σᵢ²/‖A‖²_F (bars; the first k in colour) and their running total (line). One-hot's identity has every singular value equal to 1: no direction matters more than another."
    >
      <div className="grid w-full gap-3 md:grid-cols-[minmax(0,2.4fr)_minmax(0,1fr)]">
        <ResponsiveChart aspect={1.3} build={buildMatrix} overlay={<Pick onPick={pickRow} />} />
        <ResponsiveChart aspect={0.8} build={buildScree} />
      </div>
    </FigureFrame>
  )
}
