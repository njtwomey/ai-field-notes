import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { bars, cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figure'
import { type Candidates, CONTEXT, LINES, type WordFillInput, type WordFillResult } from '../_shared/word-fill'

const WORDS = LINES.map((line) => line.split(' '))
const LINE_OPTIONS = LINES.map((line, i) => ({ value: String(i), label: line }))
const POS = Array.from({ length: CONTEXT }, (_, i) => i)
const percent = (v: number) => `${formatNumber(100 * v, { digits: 3 })}%`
const EMPTY: Candidates = { words: [], probs: [] }

/** Which keys the hidden word's query may read: row 0 causal, row 1 bidirectional. */
function visibility(hidden: number): number[][] {
  return [POS.map((j) => (j < hidden ? 1 : j === hidden ? 0.5 : 0)), POS.map((j) => (j === hidden ? 0.5 : 1))]
}

/** Fill in a hidden word with a bidirectional encoder and with the same model under a causal mask. */
export function MaskedFill() {
  const t = useTokens()
  const { values, set } = useParams({ line: '0', hidden: 4, steps: 400, learningRate: 0.05, seed: 1 })
  const line = Math.min(WORDS.length - 1, Math.max(0, Number(values.line)))
  const words = WORDS[line] ?? []
  const hidden = Math.min(CONTEXT - 1, Math.max(0, Math.round(values.hidden)))
  const input: WordFillInput = useMemo(
    () => ({ steps: values.steps, learningRate: values.learningRate, seed: values.seed }),
    [values.steps, values.learningRate, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, WordFillResult>({
        name: 'training the encoder and the causal model',
        module: 'architecture-families/_shared/word-fill',
        fn: 'fill',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<WordFillResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const bi = result?.bidirectional[line]?.[hidden] ?? EMPTY
  const causal = result?.causal[line]?.[hidden] ?? EMPTY
  const buildMask = useCallback(
    (fig: Figure) => {
      const wordAt = (v: number) => (Math.round(v) === hidden ? '[MASK]' : (words[Math.round(v)] ?? ''))
      return cartesian(
        [
          heatmap(visibility(hidden), {
            x: POS,
            y: [0, 1],
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'may read',
          }),
        ],
        {
          figure: fig,
          title: 'which words the hidden position reads',
          x: { limits: [-0.5, CONTEXT - 0.5], ticks: { interval: 1 }, format: wordAt },
          y: {
            limits: [-0.5, 1.5],
            ticks: { interval: 1 },
            format: (v: number) => (Math.round(v) === 1 ? 'bidirectional' : 'causal'),
          },
        },
      )
    },
    [hidden, words],
  )

  const buildCandidates = useCallback(
    (c: Candidates, name: string, colour: string) => (fig: Figure) =>
      cartesian(
        [
          bars(
            c.words.length > 0 ? c.words : ['…'],
            [{ name, values: c.probs.length > 0 ? c.probs : [0], colour: stale ? t.muted : colour }],
            { horizontal: true },
          ),
        ],
        {
          figure: fig,
          title: name,
          legend: false,
          x: { label: 'probability', limits: [0, 1], format: 'percent' },
          y: { inverse: true },
        },
      ),
    [stale, t],
  )
  const buildBi = useMemo(() => buildCandidates(bi, 'bidirectional encoder', t.tab0), [buildCandidates, bi, t])
  const buildCausal = useMemo(() => buildCandidates(causal, 'causal mask', t.tab1), [buildCandidates, causal, t])

  const top = (c: Candidates) => (c.words.length === 0 ? '…' : `${c.words[0]} (${percent(c.probs[0] ?? 0)})`)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Filling in a hidden word from both sides"
      purpose="Pick a line and drag the hidden position to compare what a bidirectional encoder and the same model under a causal mask predict for the masked word."
      caption={`Two one-block transformers (width 16, two heads) learn the words of 16 nursery rhymes (${result?.corpus.tokens ?? 522} words and punctuation marks, ${result?.corpus.vocabulary ?? 221} distinct) with the same masked-language-modelling objective: windows of ${CONTEXT} words, 15% of positions selected, 80% of those replaced by [MASK], 10% by a random word and 10% left as they are, and a cross-entropy loss on the selected positions only. They differ only in the attention mask. Top: the keys the hidden position may read under each mask; the hidden position itself holds [MASK]. Bottom: each model's five most probable words for the hidden position. With the right context the encoder often finds the word, as in "a little [MASK] , its fleece", where the left context alone fits many words. The readouts give the share of hidden words filled in correctly over 256 random windows of the rhymes. These are the rhymes the models were trained on, so the scores measure fill-in from context, not generalisation. Training runs in the worker, about 3 s per model. Drag the vertical line to move the hidden word.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Select label="line" value={values.line} options={LINE_OPTIONS} onChange={(v) => set({ line: v })} />
          <NumberField
            label="hidden position"
            value={hidden}
            onChange={(v) => set({ hidden: Math.min(CONTEXT - 1, Math.max(0, Math.round(v))) })}
            min={0}
            max={CONTEXT - 1}
            step={1}
            integer
          />
          <NumberField
            label="training steps"
            value={values.steps}
            onChange={(v) => set({ steps: Math.max(20, Math.round(v)) })}
            min={20}
            max={2000}
            step={10}
            integer
            ladder={[200, 400, 800]}
          />
          <NumberField
            label="peak learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.2}
            step={0.005}
            ladder={[0.02, 0.05, 0.1]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'hidden word', value: words[hidden] ?? '' },
        { label: 'encoder guess', value: top(bi) },
        { label: 'causal guess', value: top(causal) },
        { label: 'filled in correctly, encoder', value: result ? percent(result.accuracy.bidirectional) : '…' },
        { label: 'filled in correctly, causal', value: result ? percent(result.accuracy.causal) : '…' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 130}
        narrowAspect={2.2}
        build={buildMask}
        overlay={
          <DraggableLine
            axis="x"
            value={hidden}
            onChange={(v) => set({ hidden: Math.min(CONTEXT - 1, Math.max(0, Math.round(v))) })}
            min={0}
            max={CONTEXT - 1}
            step={1}
            label="hidden position"
            colour={t.tab2}
          />
        }
      />
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <ResponsiveChart aspect={360 / 200} build={buildBi} />
        <ResponsiveChart aspect={360 / 200} build={buildCausal} />
      </div>
    </FigureFrame>
  )
}
