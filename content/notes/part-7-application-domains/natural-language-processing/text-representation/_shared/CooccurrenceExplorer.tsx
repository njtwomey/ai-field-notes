import { useMemo } from 'react'
import { cdist } from 'omai-engine/numerics/geometry'
import { cooccurrence, pmi } from 'omai-engine/text'
import { item } from 'omai-engine/tensor'
import { FigureFrame, NumberField, useParams, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { cn } from '@/lib/utils'

const TOY_CORPUS = [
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
]

const SENTENCES = TOY_CORPUS.map((s) => s.split(' '))
const ROWS = ['cat', 'dog', 'mouse', 'cheese', 'grain', 'vet']

/** omai's co-occurrence matrix of the corpus: M[w][c] = number of times c is within `window` tokens of w. */
const counts = (window: number) => cooccurrence(SENTENCES, { window })
const VOCAB = counts(1).words
const INDEX = new Map(VOCAB.map((w, i) => [w, i]))

/** Positive PMI in bits, with the context distribution raised to the power alpha and renormalised. */
const ppmiBits = (window: number, alpha: number): number[][] =>
  pmi(counts(window), { positive: true, alpha }).rows.map((r) => Array.from(r, (v) => v / Math.LN2))

/** Cosine similarity of two rows (0 when either is zero, as cdist's cosine distance is 1 there). */
const cosine = (a: number[], b: number[]) => 1 - item(cdist([a], [b], 'cosine'))

type Measure = 'count' | 'ppmi'
type Alpha = '1' | '0.75'
const MEASURES: { value: Measure; label: string }[] = [
  { value: 'count', label: 'count' },
  { value: 'ppmi', label: 'PPMI (bits)' },
]
const ALPHAS: { value: Alpha; label: string }[] = [
  { value: '1', label: '1 (none)' },
  { value: '0.75', label: '0.75' },
]

/** Word–context matrix of a thirteen-sentence corpus, as raw counts or PPMI, with the cosines they imply. */
export function CooccurrenceExplorer() {
  const { values: state, set } = useParams({ span: 2, measure: 'ppmi' as Measure, alpha: '1' as Alpha })

  const { M, W, max } = useMemo(() => {
    const raw = counts(state.span).rows.map((r) => Array.from(r))
    const weights = state.measure === 'count' ? raw : ppmiBits(state.span, Number(state.alpha))
    const peak = Math.max(...ROWS.flatMap((r) => weights[INDEX.get(r)!]))
    return { M: raw, W: weights, max: peak || 1 }
  }, [state.span, state.measure, state.alpha])

  const row = (w: string) => W[INDEX.get(w)!]
  const total = M.flat().reduce((a, b) => a + b, 0)
  const ramp = palette.sequential
  const shade = (v: number) => ramp[Math.min(ramp.length - 1, Math.floor((v / max) * (ramp.length - 1)))]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Word–context matrix: counts against PPMI"
      caption="Each row is a word's vector over contexts: how often each context word falls within the window around it, in the thirteen sentences listed in the note. Raw counts are dominated by 'the', so every noun looks like every other. PPMI keeps only contexts that co-occur more than chance. Context smoothing ($\alpha = 0.75$) lowers the PMI of rare contexts."
      controls={
        <>
          <NumberField
            label="window (tokens each side)"
            value={state.span}
            onChange={(v) => set({ span: v })}
            min={1}
            max={4}
            step={1}
            integer
          />
          <Choice label="cell value" value={state.measure} options={MEASURES} onChange={(v) => set({ measure: v })} />
          <Choice
            label="context smoothing $\alpha$"
            value={state.alpha}
            options={ALPHAS}
            onChange={(v) => set({ alpha: v })}
          />
        </>
      }
      readouts={[
        { label: 'pairs |D|', value: total },
        { label: 'cos(cat, dog)', value: formatNumber(cosine(row('cat'), row('dog'))) },
        { label: 'cos(cat, mouse)', value: formatNumber(cosine(row('cat'), row('mouse'))) },
        { label: 'cos(cat, cheese)', value: formatNumber(cosine(row('cat'), row('cheese'))) },
        { label: 'cos(mouse, cheese)', value: formatNumber(cosine(row('mouse'), row('cheese'))) },
      ]}
    >
      <div className="overflow-x-auto">
        <table className="border-separate border-spacing-0.5 font-mono text-[11px] tabular-nums">
          <thead>
            <tr>
              <th />
              {VOCAB.map((c) => (
                <th key={c} className="h-16 w-9 align-bottom font-normal text-muted-foreground">
                  <span className="inline-block origin-bottom-left translate-x-3 -rotate-60 whitespace-nowrap">
                    {c}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ROWS.map((r) => (
              <tr key={r}>
                <th className="pr-2 text-right font-normal text-muted-foreground">{r}</th>
                {row(r).map((v, j) => (
                  <td
                    key={j}
                    className={cn(
                      'h-7 w-9 rounded-sm text-center',
                      v === 0 ? 'bg-muted/40 text-muted-foreground/50' : v / max > 0.55 ? 'text-white' : 'text-black',
                    )}
                    style={v === 0 ? undefined : { backgroundColor: shade(v) }}
                  >
                    {v === 0 ? '·' : state.measure === 'count' ? v : v.toFixed(1)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </FigureFrame>
  )
}
