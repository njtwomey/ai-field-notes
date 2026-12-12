/**
 * Analogies by vector offset on the page's word vectors: a − b + c answered by 3CosAdd (`offsetAnalogy`, omai-engine's
 * `analogy`), the three inputs excluded, with the rank of the answer the corpus's frames imply.
 */
import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { offsetAnalogy } from './compute'
import type { Model } from './showcase'

/** Analogies the topic corpus can support, with the answer its frames imply. */
const PRESETS = {
  'cats − cat + dog': ['cats', 'cat', 'dog', 'dogs'],
  'buses − bus + car': ['buses', 'bus', 'car', 'cars'],
  'chase − chases + bakes': ['chase', 'chases', 'bakes', 'bake'],
  'paints − painter + baker': ['paints', 'painter', 'baker', 'bakes'],
  'fish − cat + chef': ['fish', 'cat', 'chef', 'bread'],
  custom: ['', '', '', ''],
} as const
type Preset = keyof typeof PRESETS
const PRESET_OPTIONS: readonly { value: Preset; label: string }[] = (Object.keys(PRESETS) as Preset[]).map((value) => ({
  value,
  label: value,
}))
const COUNT = 8

/** Horizontal bars of lengths `x` at rows `y`. */
const rowBars = (y: readonly number[], x: readonly number[], colour: string, name: string): Layer[] =>
  y.length === 0
    ? []
    : [
        histogram(y, {
          bins: y.flatMap((r) => [r - 0.35, r + 0.35]),
          weights: x,
          horizontal: true,
          colour,
          opacity: 1,
          name,
        }),
      ]

export function AnalogyFigure({ model, vectors, rank }: { model: Model; vectors: number[][]; rank: number }) {
  const t = useTokens()
  const { values, set } = useParams({ preset: 'cats − cat + dog' as Preset })
  const { preset } = values
  const [typed, setTyped] = useState<[string, string, string]>(['cats', 'cat', 'dog'])
  const [a, b, c] = preset === 'custom' ? typed : [PRESETS[preset][0], PRESETS[preset][1], PRESETS[preset][2]]
  const expected = preset === 'custom' ? null : PRESETS[preset][3]

  const result = useMemo(() => {
    if (model.itemKind !== 'word') return { error: 'Analogies need word vectors: pick a word representation above.' }
    const missing = [a, b, c].filter((x) => !model.items.includes(x))
    if (missing.length > 0) return { error: `Not in the vocabulary: ${missing.join(', ')}.` }
    const all = offsetAnalogy(vectors, model.items, a, b, c, model.items.length - 3)
    const at = expected ? all.findIndex((x) => x.word === expected) : -1
    return { answers: all.slice(0, COUNT), rankOfExpected: at >= 0 ? at + 1 : null }
  }, [model, vectors, a, b, c, expected])

  const answers = result.answers ?? []
  const names = answers.map((x) => x.word)
  const n = names.length
  const build = useCallback(
    (fig: Figure) => {
      const rows = names.map((_, i) => n - 1 - i)
      const hit = expected ? names.indexOf(expected) : -1
      const others = rows.filter((_, i) => i !== hit)
      const lo = Math.min(0, ...answers.map((x) => x.cosine))
      return cartesian(
        [
          ...rowBars(
            others,
            answers.filter((_, i) => i !== hit).map((x) => x.cosine),
            t.tab0,
            'cosine',
          ),
          ...(hit >= 0 ? rowBars([n - 1 - hit], [answers[hit].cosine], t.fg, 'expected answer') : []),
        ],
        {
          figure: fig,
          x: { label: 'cosine to â − b̂ + ĉ', limits: [lo, 1] },
          y: {
            limits: [-0.5, Math.max(0.5, n - 0.5)],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (names[n - 1 - v] ?? '') : ''),
          },
        },
      )
    },
    [names, n, answers, expected, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Analogies by vector offset"
      purpose="If a relation is a consistent direction in the space, a − b + c lands near the word that completes the analogy; in a small corpus only relations its frames repeat (number agreement, agent and action) come out."
      controls={
        <>
          <Select label="analogy" value={preset} options={PRESET_OPTIONS} onChange={(v) => set({ preset: v })} />
          {preset === 'custom' && (
            <div className="flex flex-wrap items-center gap-2 text-sm">
              {(['a', 'b', 'c'] as const).map((name, i) => (
                <label key={name} className="flex items-center gap-1">
                  <span className="text-muted-foreground">{i === 0 ? 'a' : i === 1 ? '− b' : '+ c'}</span>
                  <input
                    aria-label={name}
                    value={typed[i]}
                    onChange={(e) =>
                      setTyped((old) => {
                        const next: [string, string, string] = [...old]
                        next[i] = e.target.value.trim().toLowerCase()
                        return next
                      })
                    }
                    className="h-8 w-28 rounded-md border border-input bg-transparent px-2"
                  />
                </label>
              ))}
            </div>
          )}
        </>
      }
      readouts={[
        { label: 'query', value: `${a} − ${b} + ${c}` },
        { label: 'vectors', value: `${model.rep}, rank ${rank}` },
        ...(expected && 'rankOfExpected' in result
          ? [{ label: `rank of “${expected}”`, value: result.rankOfExpected ?? 'absent' }]
          : []),
      ]}
      caption="The answer is the word whose unit vector has the highest cosine with â − b̂ + ĉ, the three inputs excluded (3CosAdd), using the rank-k vectors of the representation chosen above. The presets are relations the corpus's frames repeat: plural nouns take base-form verbs, each agent has its own actions and objects. Expect partial success: with a few hundred sentences and a hundred-odd words the expected answer is often near the top rather than first, and it changes with the weighting, window and rank. Co-occurrence with PPMI and k near 10 does best here; one-hot cannot do it at all, since every offset is equally far from every word. The expected answer's bar is in ink."
    >
      {'error' in result ? (
        <div className="text-sm text-muted-foreground">{result.error}</div>
      ) : (
        <ResponsiveChart aspect={720 / 280} build={build} />
      )}
    </FigureFrame>
  )
}
