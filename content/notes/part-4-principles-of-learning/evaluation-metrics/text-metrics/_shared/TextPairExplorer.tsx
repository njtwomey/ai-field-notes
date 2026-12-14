import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Readouts, ResponsiveChart, useParams, useTokens, Choice, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Textarea } from '@/components/ui/textarea'
import { cn } from '@/lib/utils'
import { textPairMetrics } from './text'

type Focus = 'bleu' | 'chrf' | 'rouge' | 'wer'

const PRESETS = {
  paraphrase: { label: 'one word changed', ref: 'the cat is on the mat', hyp: 'the cat sat on the mat' },
  order: { label: 'word order', ref: 'police killed the gunman', hyp: 'the gunman killed police' },
  short: { label: 'too short', ref: 'the quick brown fox jumps over the lazy dog', hyp: 'the quick fox' },
  asr: {
    label: 'speech transcript',
    ref: 'the quick brown fox jumps over the lazy dog',
    hyp: 'the quick brown fox jumped over a lazy dog today',
  },
} as const
type Preset = keyof typeof PRESETS | 'custom'
type Beta = '1' | '2' | '3'
const PRESET_OPTIONS: { value: Preset; label: string }[] = [
  ...(Object.keys(PRESETS) as (keyof typeof PRESETS)[]).map((k) => ({ value: k, label: PRESETS[k].label })),
  { value: 'custom', label: 'custom' },
]
const BETAS: { value: Beta; label: string }[] = [
  { value: '1', label: '1' },
  { value: '2', label: '2' },
  { value: '3', label: '3' },
]

const TITLES: Record<Focus, string> = {
  bleu: 'BLEU on one sentence pair',
  chrf: 'chrF on one sentence pair',
  rouge: 'ROUGE on one sentence pair',
  wer: 'Word error rate and its alignment',
}

const CAPTIONS: Record<Focus, string> = {
  bleu: 'Edit the reference and the hypothesis, or pick an example. The bars are the clipped $n$-gram precisions $p_1$ to $p_4$; BLEU is their geometric mean times the brevity penalty. A single missing 4-gram match sends sentence-level BLEU to zero, which is why it is reported over a corpus or smoothed.',
  chrf: 'Edit the reference and the hypothesis, or pick an example. The lines are the character $n$-gram precision (solid) and recall (dashed) for $n = 1$ to 6, with spaces removed; chrF is the $F_\\beta$ score of their averages. Character n-grams give partial credit to a word with the right stem and the wrong ending.',
  rouge:
    'Edit the reference and the hypothesis, or pick an example. ROUGE-1 and ROUGE-2 count shared unigrams and bigrams; ROUGE-L uses the longest common subsequence, which rewards words in the right order without requiring them to be adjacent.',
  wer: 'Edit the reference and the hypothesis, or pick an example. The alignment is the minimum-edit one: each reference word is matched, substituted or deleted, and extra hypothesis words are insertions. WER divides the edits by the reference length, so it exceeds 1 when the hypothesis is much longer.',
}

/** A sentence pair with every text metric computed live; `focus` chooses the detail shown. */
export function TextPairExplorer({ focus }: { focus: Focus }) {
  const first = focus === 'wer' ? 'asr' : 'paraphrase'
  // The text typed by the reader; shown while the example is 'custom'.
  const [custom, setCustom] = useState<{ ref: string; hyp: string }>({
    ref: PRESETS[first].ref,
    hyp: PRESETS[first].hyp,
  })
  const t = useTokens()
  const { values: state, set } = useParams({ preset: first as Preset, beta: '2' as Beta })

  const { ref, hyp } = state.preset === 'custom' ? custom : PRESETS[state.preset]
  const edit = (next: { ref: string; hyp: string }) => {
    setCustom(next)
    set({ preset: 'custom' })
  }

  const m = useMemo(() => {
    const s = textPairMetrics(ref, hyp, Number(state.beta))
    return { b: s.bleu, bs: s.smoothedBleu, c: s.chrf, r1: s.rouge1, r2: s.rouge2, rl: s.rougeL, e: s.wer, cer: s.cer }
  }, [ref, hyp, state.beta])

  const buildBleu = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram([1, 2, 3, 4], {
            bins: [1, 2, 3, 4].flatMap((k) => [k - 0.4, k + 0.4]),
            weights: m.b.precisions,
            name: 'clipped precision $p_n$',
            colour: t.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: { label: '$n$-gram order', limits: [0.5, 4.5], ticks: { interval: 1 } },
          y: { label: '$p_n$', limits: [0, 1] },
        },
      ),
    [m, t],
  )
  const buildChrf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'precision', x: [1, 2, 3, 4, 5, 6], y: m.c.precisions, colour: t.tab0, width: 2 },
            { name: 'recall', x: [1, 2, 3, 4, 5, 6], y: m.c.recalls, colour: t.tab1, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'character $n$-gram order', limits: [1, 6], ticks: { interval: 1 } },
          y: { label: 'score', limits: [0, 1] },
        },
      ),
    [m, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={TITLES[focus]}
      caption={CAPTIONS[focus]}
      exportFormats={focus === 'bleu' || focus === 'chrf' ? undefined : []}
      controls={
        <>
          <Select label="example" value={state.preset} options={PRESET_OPTIONS} onChange={(v) => set({ preset: v })} />
          {focus === 'chrf' && (
            <Choice
              label="$\beta$ (weight of recall)"
              value={state.beta}
              options={BETAS}
              onChange={(v) => set({ beta: v })}
            />
          )}
        </>
      }
      readouts={[
        { label: 'BLEU', value: formatNumber(m.b.score) },
        { label: 'smoothed BLEU', value: formatNumber(m.bs) },
        { label: `chrF${state.beta}`, value: formatNumber(m.c.F) },
        { label: 'ROUGE-L F', value: formatNumber(m.rl.F) },
        { label: 'WER', value: formatNumber(m.e.wer) },
        { label: 'CER', value: formatNumber(m.cer) },
      ]}
    >
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1 text-xs text-muted-foreground">
          reference
          <Textarea
            value={ref}
            onChange={(e) => edit({ ref: e.target.value, hyp })}
            className="min-h-10 font-mono text-sm text-foreground"
          />
        </label>
        <label className="space-y-1 text-xs text-muted-foreground">
          hypothesis
          <Textarea
            value={hyp}
            onChange={(e) => edit({ ref, hyp: e.target.value })}
            className="min-h-10 font-mono text-sm text-foreground"
          />
        </label>
      </div>

      {focus === 'bleu' && (
        <div className="space-y-2">
          <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildBleu} />
          <Readouts
            items={[
              { label: 'matched / total n-grams', value: m.b.matched.map((v, i) => `${v}/${m.b.total[i]}`).join(', ') },
              { label: 'hypothesis length c', value: String(m.b.hypLength) },
              { label: 'reference length r', value: String(m.b.refLength) },
              { label: 'brevity penalty', value: formatNumber(m.b.bp) },
            ]}
          />
        </div>
      )}

      {focus === 'chrf' && (
        <div className="space-y-2">
          <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildChrf} />
          <Readouts
            items={[
              { label: 'average precision', value: formatNumber(m.c.P) },
              { label: 'average recall', value: formatNumber(m.c.R) },
            ]}
          />
        </div>
      )}

      {focus === 'rouge' && (
        <div className="overflow-x-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>score</TableHead>
                <TableHead>matches</TableHead>
                <TableHead>precision</TableHead>
                <TableHead>recall</TableHead>
                <TableHead>F1</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {[
                ['ROUGE-1', m.r1.matched, m.r1],
                ['ROUGE-2', m.r2.matched, m.r2],
                ['ROUGE-L', m.rl.lcs, m.rl],
              ].map(([name, k, s]) => {
                const v = s as { P: number; R: number; F: number }
                return (
                  <TableRow key={name as string}>
                    <TableCell className="font-mono">{name as string}</TableCell>
                    <TableCell className="font-mono tabular-nums">{k as number}</TableCell>
                    <TableCell className="font-mono tabular-nums">{formatNumber(v.P)}</TableCell>
                    <TableCell className="font-mono tabular-nums">{formatNumber(v.R)}</TableCell>
                    <TableCell className="font-mono tabular-nums">{formatNumber(v.F)}</TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        </div>
      )}

      {focus === 'wer' && (
        <div className="space-y-2">
          <div className="flex flex-wrap gap-1.5">
            {m.e.ops.map((o, i) => (
              <span
                key={i}
                className={cn(
                  'inline-flex flex-col items-center rounded-md border px-2 py-1 font-mono text-xs',
                  o.op === 'hit' ? 'border-transparent bg-muted' : 'border-foreground',
                )}
              >
                <span className={cn(o.op === 'ins' && 'text-muted-foreground')}>{o.ref ?? '∅'}</span>
                <span className={cn(o.op === 'del' && 'text-muted-foreground')}>{o.hyp ?? '∅'}</span>
                <span className="text-[10px] text-muted-foreground uppercase">
                  {o.op === 'hit' ? 'match' : o.op === 'sub' ? 'S' : o.op === 'del' ? 'D' : 'I'}
                </span>
              </span>
            ))}
          </div>
          <Readouts
            items={[
              { label: 'H, S, D, I', value: `${m.e.H}, ${m.e.S}, ${m.e.D}, ${m.e.I}` },
              { label: 'MER', value: formatNumber(m.e.mer) },
              { label: 'WIL', value: formatNumber(m.e.wil) },
              { label: 'WIP', value: formatNumber(m.e.wip) },
            ]}
          />
        </div>
      )}
    </FigureFrame>
  )
}
