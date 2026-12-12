import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { MORPH_GROUPS } from '../_shared/corpora'
import type { SubwordInput, SubwordResult } from '../_shared/subword.stage'

/** The query words: forms the corpus never writes, misspellings and new derivations, and one seen form. */
const QUERIES: { word: string; stem: string; kind: string }[] = [
  { word: 'climbing', stem: 'climb', kind: 'form never seen' },
  { word: 'roasted', stem: 'roast', kind: 'form never seen' },
  { word: 'polisher', stem: 'polish', kind: 'form never seen' },
  { word: 'crawls', stem: 'crawl', kind: 'form never seen' },
  { word: 'climbng', stem: 'climb', kind: 'misspelt' },
  { word: 'bakking', stem: 'bake', kind: 'misspelt' },
  { word: 'cleened', stem: 'clean', kind: 'misspelt' },
  { word: 'marhced', stem: 'march', kind: 'misspelt' },
  { word: 'overcooked', stem: 'cook', kind: 'new derivation' },
  { word: 'walkers', stem: 'walk', kind: 'new derivation' },
  { word: 'unwashed', stem: 'wash', kind: 'new derivation' },
  { word: 'walked', stem: 'walk', kind: 'seen in training' },
]
const QUERY_OPTIONS = QUERIES.map((q) => ({ value: q.word, label: `${q.word} (${q.kind})` }))
const QUERY_INPUT = QUERIES.map(({ word, stem }) => ({ word, stem }))
const RELATIONS = ['same stem', 'other stem, same group', 'other group']

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * fastText on a corpus of inflected verbs: where a word the model never saw lands among the forms it did see, and its
 * nearest forms by cosine similarity.
 */
export function SubwordNeighbours() {
  const t = useTokens()
  const { values, set } = useParams({ query: 'climbing', minn: 3, maxn: 5, dimension: 16, epochs: 10, seed: 1 })
  const { query, minn, maxn, dimension, epochs, seed } = values

  const stages = useMemo(() => {
    const input: SubwordInput = { minn, maxn: Math.max(minn, maxn), dimension, epochs, seed, queries: QUERY_INPUT }
    return [
      contentStage<undefined, SubwordResult>({
        name: 'training fastText',
        module: 'text-and-sequence-representations/_shared/subword',
        fn: 'subwordVectors',
        input: () => input,
      }),
    ]
  }, [minn, maxn, dimension, epochs, seed])
  const job = useJob<SubwordResult>({ stages, inputs: [minn, maxn, dimension, epochs, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const q = result?.queries.find((x) => x.word === query)
  const kind = QUERIES.find((x) => x.word === query)?.kind ?? ''

  const buildPlane = useCallback(
    (fig: Figure) => {
      if (!result || !q) return cartesian([], { figure: fig, aspect: 'equal' })
      const colours = [t.tab0, t.tab1, t.tab2]
      const near = q.neighbours.slice(0, 5)
      const at = (w: string) => result.plane[result.forms.findIndex((f) => f.word === w)] ?? [0, 0]
      return cartesian(
        [
          lines([
            {
              x: near.flatMap((n) => [q.at[0], at(n.word)[0], Number.NaN]),
              y: near.flatMap((n) => [q.at[1], at(n.word)[1], Number.NaN]),
              colour: t.fg,
              width: 1,
              opacity: 0.5,
            },
          ]),
          points([
            ...MORPH_GROUPS.map((g, gi) => {
              const idx = result.forms.map((f, i) => (f.group === gi ? i : -1)).filter((i) => i >= 0)
              return {
                name: g.name,
                x: idx.map((i) => result.plane[i][0]),
                y: idx.map((i) => result.plane[i][1]),
                colour: colours[gi],
                size: 7,
                opacity: stale ? 0.35 : 0.8,
              }
            }),
            { name: q.word, x: [q.at[0]], y: [q.at[1]], colour: t.fg, symbol: 'diamond', size: 14 },
            {
              x: [q.at[0], ...near.map((n) => at(n.word)[0])],
              y: [q.at[1], ...near.map((n) => at(n.word)[1])],
              labels: [q.word, ...near.map((n) => n.word)],
              labelSize: 11,
              labelPosition: 'right' as const,
              labelColour: t.fg,
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'fastText vectors of the training forms, first two principal components',
          aspect: 'equal',
          x: { label: 'PC 1' },
          y: { label: 'PC 2' },
        },
      )
    },
    [result, q, t, stale],
  )

  const buildBars = useCallback(
    (fig: Figure) => {
      const ns = q?.neighbours ?? []
      const colours = [t.tab3, t.tab4, t.muted]
      const layers = [0, 1, 2].flatMap((r) => {
        const xs = ns.map((n, i) => (n.relation === r ? i + 1 : -1)).filter((x) => x > 0)
        if (xs.length === 0) return []
        return [
          histogram(xs, {
            bins: xs.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: xs.map((k) => ns[k - 1].cosine),
            colour: colours[r],
            name: RELATIONS[r],
            opacity: stale ? 0.4 : 1,
          }),
        ]
      })
      return cartesian(
        [
          ...layers,
          ...(ns.length > 0
            ? [
                points([
                  {
                    x: ns.map((_, i) => i + 1),
                    y: ns.map((n) => Math.max(0, n.cosine)),
                    labels: ns.map((n) => n.word),
                    labelSize: 11,
                    labelPosition: 'top' as const,
                    symbol: 'none',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: q ? `nearest training forms to "${q.word}"` : 'nearest training forms',
          x: { label: 'rank', limits: [0.4, 8.6] },
          y: { label: 'cosine similarity (centred)', limits: [Math.min(0, ...ns.map((n) => n.cosine)), 1.15] },
        },
      )
    },
    [q, t, stale],
  )

  const sameStem = q ? q.neighbours.slice(0, 5).filter((n) => n.relation === 0).length : undefined
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Vectors for words never seen"
      caption={`A corpus of 1,500 short sentences about 15 verb stems in three groups (blue moving, orange cooking, green cleaning), each written with the endings -, -s, -ed, -ing and -er. A form's sentence holds a grammatical word that agrees with its ending, the stem's own cue word half the time, and two words of its group. The forms climbing, roasted, polisher, crawls and toasting never occur. fastText (skip-gram, ${dimension} dimensions, ${epochs} epochs, character n-grams of length ${minn} to ${Math.max(minn, maxn)} hashed into ${result?.buckets ?? 4000} buckets) represents every word as the mean of its n-gram vectors, so the query, the ink diamond, gets a vector from its pieces; lines join it to its five nearest training forms. Vectors are centred on the mean training form before comparing. Word-level skip-gram has no vector for any query except walked.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Select label="query word" value={query} options={QUERY_OPTIONS} onChange={(v) => set({ query: v })} />
          <NumberField
            label="shortest n-gram"
            value={minn}
            onChange={(v) => set({ minn: v })}
            min={1}
            max={6}
            integer
            ladder={[1, 2, 3, 4]}
          />
          <NumberField
            label="longest n-gram"
            value={maxn}
            onChange={(v) => set({ maxn: v })}
            min={1}
            max={6}
            integer
            ladder={[3, 4, 5, 6]}
          />
          <NumberField
            label="dimension"
            value={dimension}
            onChange={(v) => set({ dimension: v })}
            min={4}
            max={32}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={40}
            integer
            ladder={[2, 5, 10, 20]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'query', value: q ? `${q.word} (${kind})` : '—' },
        { label: 'character n-grams seen in training', value: q ? `${q.seen} of ${q.ngrams.length}` : '—' },
        { label: 'same stem among 5 nearest', value: sameStem === undefined ? '—' : `${sameStem} of 5` },
        {
          label: 'nearest form',
          value: q?.neighbours[0]
            ? `${q.neighbours[0].word} (${formatNumber(q.neighbours[0].cosine, { digits: 2 })})`
            : '—',
        },
        { label: 'word-level skip-gram', value: q ? (q.inVocabulary ? 'has a vector' : 'no vector') : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
        <ResponsiveChart className="min-w-0" square build={buildBars} />
      </div>
      {q ? (
        <p className="mt-2 text-sm text-muted-foreground">
          n-grams of {`<${q.word}>`}: {q.ngrams.join(' ')}
        </p>
      ) : null}
    </FigureFrame>
  )
}
