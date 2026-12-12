import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  BATCH,
  exactMarginals,
  jointVersusProduct,
  LENGTH,
  type MaskInput,
  type MaskResult,
  maskedPositions,
  predicted,
  SENTENCES,
  VOCAB,
  WIDTH,
} from '../_shared/mask-predict'

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const words = (tokens: readonly number[]) => tokens.map((w) => VOCAB[w]).join(' ')
const SENTENCE_OPTIONS = SENTENCES.map((s, k) => ({ value: k, label: words(s.tokens) }))
const DEFAULT_SENTENCE = Math.max(
  0,
  SENTENCES.findIndex((s) => words(s.tokens) === 'eve drove to san jose usa'),
)
/** The ordinary tokens (all but the mask token), the categories of the left panel. */
const TOKEN_INDEX = VOCAB.map((_, k) => k).slice(1)

/**
 * A bidirectional transformer trained by masked language modelling on a 27-sentence corpus whose exact conditionals are
 * known: its prediction at a masked position against the true conditional, and, with two positions masked, the
 * product of its two predictions against the true joint distribution.
 */
export function MaskAndPredict() {
  const t = useTokens()
  const { values, set } = useParams({
    sentence: DEFAULT_SENTENCE,
    pattern: (1 << 3) | (1 << 4),
    inspect: 3,
    maskRate: 0.4,
    steps: 250,
    learningRate: 0.02,
    seed: 1,
  })
  const { sentence, pattern, inspect, maskRate, steps, learningRate, seed } = values
  const masked = useMemo(() => maskedPositions(pattern), [pattern])
  const position = masked.includes(inspect) ? inspect : masked[0]
  const tokens = SENTENCES[sentence]?.tokens ?? []

  const stages = useMemo(
    () => [
      contentStage<undefined, MaskResult>({
        name: 'training the masked language model',
        module: 'self-supervision/_shared/mask-predict',
        fn: 'maskPredict',
        input: (): MaskInput => ({ maskRate, steps, learningRate, seed }),
      }),
    ],
    [maskRate, steps, learningRate, seed],
  )
  const job = useJob<MaskResult>({ stages, inputs: [maskRate, steps, learningRate, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const made = run?.input
  const stale =
    made === undefined ||
    made.maskRate !== maskRate ||
    made.steps !== steps ||
    made.learningRate !== learningRate ||
    made.seed !== seed
  const opacity = stale ? 0.4 : 1
  const pending = job.phase === 'error' ? 'failed' : 'training…'

  const exact = useMemo(() => {
    if (position === undefined) return undefined
    const rows = exactMarginals(tokens, masked)
    return rows[masked.indexOf(position)]
  }, [tokens, masked, position])
  const model = useMemo(
    () => (run && position !== undefined ? predicted(run, sentence, pattern, position) : undefined),
    [run, sentence, pattern, position],
  )
  const pairs = useMemo(() => (run ? jointVersusProduct(run, sentence, pattern) : undefined), [run, sentence, pattern])
  const kl =
    exact && model
      ? exact.reduce((s, p, v) => s + (p > 0 ? p * Math.log(p / Math.max(model[v] ?? 0, 1e-12)) : 0), 0)
      : NaN
  const truth = position === undefined ? undefined : tokens[position]

  const buildMarginal = useCallback(
    (fig: Figure) =>
      cartesian(
        exact && model
          ? [
              histogram(
                TOKEN_INDEX.map((k) => k - 0.2),
                {
                  bins: TOKEN_INDEX.flatMap((k) => [k - 0.4, k]),
                  weights: TOKEN_INDEX.map((k) => exact[k] ?? 0),
                  name: 'exact conditional',
                  colour: t.tab1,
                },
              ),
              histogram(
                TOKEN_INDEX.map((k) => k + 0.2),
                {
                  bins: TOKEN_INDEX.flatMap((k) => [k, k + 0.4]),
                  weights: TOKEN_INDEX.map((k) => model[k] ?? 0),
                  name: 'model',
                  colour: t.tab0,
                  opacity,
                },
              ),
            ]
          : [],
        {
          figure: fig,
          title:
            position === undefined
              ? 'mask a position to see its prediction'
              : `prediction at position ${position + 1} (true token: ${VOCAB[truth ?? 0]})`,
          x: {
            limits: [0.5, VOCAB.length - 0.5],
            ticks: { interval: 1, rotate: 45 },
            format: (v: number) => (Number.isInteger(v) && v >= 1 ? (VOCAB[v] ?? '') : ''),
          },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [exact, model, position, truth, opacity, t],
  )

  const buildPairs = useCallback(
    (fig: Figure) => {
      const shown = pairs?.pairs ?? []
      const index = shown.map((_, k) => k)
      return cartesian(
        shown.length > 0
          ? [
              histogram(
                index.map((k) => k - 0.2),
                {
                  bins: index.flatMap((k) => [k - 0.4, k]),
                  weights: shown.map((p) => p.joint),
                  name: 'exact joint',
                  colour: t.tab1,
                },
              ),
              histogram(
                index.map((k) => k + 0.2),
                {
                  bins: index.flatMap((k) => [k, k + 0.4]),
                  weights: shown.map((p) => p.product),
                  name: 'product of model marginals',
                  colour: t.tab0,
                  opacity,
                },
              ),
            ]
          : [],
        {
          figure: fig,
          title:
            masked.length < 2
              ? 'mask two positions to compare pairs'
              : `pairs at positions ${(masked[0] ?? 0) + 1} and ${(masked[1] ?? 0) + 1}`,
          x: {
            limits: [-0.5, Math.max(shown.length, 1) - 0.5],
            ticks: { interval: 1, rotate: 45 },
            format: (v: number) => {
              const p = Number.isInteger(v) ? shown[v] : undefined
              return p ? `${VOCAB[p.first]} ${VOCAB[p.second]}` : ''
            },
          },
          y: { label: 'probability', limits: [0, 0.6] },
        },
      )
    },
    [pairs, masked, opacity, t],
  )

  const toggle = (k: number) => (
    <Toggle
      key={k}
      label={`mask ${k + 1}: ${VOCAB[tokens[k] ?? 0]}`}
      value={((pattern >> k) & 1) === 1}
      onChange={(v) => set({ pattern: v ? pattern | (1 << k) : pattern & ~(1 << k) })}
    />
  )
  const last = run?.losses[run.losses.length - 1]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A masked language model learns each conditional, not the joint"
      caption={`The corpus has 27 sentences of six tokens, "name verb to city country", with known probabilities: three equally likely names; New York (0.3), New Delhi (0.2), Los Angeles (0.2), San Diego (0.15) and San Jose (0.15); travellers to India fly, others fly or drive with probability one half. One bidirectional transformer block of width ${WIDTH} is trained with Adam on batches of ${BATCH} sentences: each position is selected with the mask rate, and a selected token becomes [MASK] 80% of the time, a random token 10% of the time and stays 10% of the time. The rate is higher than BERT's 15% because a sentence has only six tokens. Pick a sentence and the positions to mask; the model sees [MASK] there. Left: the model's distribution at one masked position beside the exact conditional given the visible tokens. Right: with two positions masked, the exact joint distribution of the pair beside the product of the model's two predictions, which is all a masked language model provides. Masking both words of the city in "eve drove to san jose usa" leaves new, los or san for the first word and york, angeles, diego or jose for the second; the product scores pairs such as "san york" as highly as "new york".`}
      controls={
        <>
          <Select label="sentence" value={sentence} options={SENTENCE_OPTIONS} onChange={(v) => set({ sentence: v })} />
          {Array.from({ length: LENGTH }, (_, k) => toggle(k))}
          <Select
            label="position to inspect"
            value={position ?? inspect}
            options={(masked.length > 0 ? masked : [inspect]).map((k) => ({
              value: k,
              label: `${k + 1}: ${VOCAB[tokens[k] ?? 0]}`,
            }))}
            onChange={(v) => set({ inspect: v })}
          />
          <NumberField
            label="mask rate"
            value={maskRate}
            onChange={(v) => set({ maskRate: v })}
            min={0.05}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 250, 500, 1000]}
            slider={false}
          />
          <NumberField
            label="Adam step size"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.005, 0.01, 0.02, 0.05]}
            slider={false}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'model probability of the true token',
          value:
            model && truth !== undefined ? formatNumber(model[truth] ?? 0) : position === undefined ? '–' : pending,
        },
        {
          label: 'exact probability of the true token',
          value: exact && truth !== undefined ? formatNumber(exact[truth] ?? 0) : '–',
        },
        { label: 'KL(exact ‖ model), nats', value: Number.isFinite(kl) ? formatNumber(kl) : '–' },
        {
          label: 'product mass on pairs that never occur',
          value: pairs ? formatNumber(pairs.impossibleMass) : masked.length < 2 ? '–' : pending,
        },
        { label: 'final training loss', value: last ? formatNumber(last.loss) : pending },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={360 / 300} build={buildMarginal} />
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={360 / 300} build={buildPairs} />
      </div>
    </FigureFrame>
  )
}
