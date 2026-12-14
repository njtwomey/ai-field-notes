import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pointerGenerator } from '../_shared/seq2seq'

const SOURCE = ['germany', 'beat', 'argentina', '2-0', 'on', 'saturday']
const VOCAB = ['<unk>', 'the', 'germany', 'beat', 'won', 'team', 'on', 'saturday']
// One decoder step per word of the summary "germany beat argentina 2-0": the attention over the source, the
// vocabulary distribution and a generation probability, as a trained pointer-generator might produce them.
interface Step {
  readonly target: string
  readonly attention: readonly number[]
  readonly vocab: readonly number[]
  readonly pGen: number
}
const FIRST: Step = {
  target: 'germany',
  attention: [0.7, 0.1, 0.08, 0.04, 0.04, 0.04],
  vocab: [0.1, 0.25, 0.3, 0.05, 0.05, 0.15, 0.05, 0.05],
  pGen: 0.55,
}
const STEPS: Step[] = [
  FIRST,
  {
    target: 'beat',
    attention: [0.1, 0.62, 0.15, 0.05, 0.04, 0.04],
    vocab: [0.05, 0.05, 0.02, 0.4, 0.35, 0.05, 0.05, 0.03],
    pGen: 0.7,
  },
  {
    target: 'argentina',
    attention: [0.05, 0.05, 0.75, 0.07, 0.04, 0.04],
    vocab: [0.45, 0.2, 0.05, 0.02, 0.03, 0.15, 0.05, 0.05],
    pGen: 0.2,
  },
  {
    target: '2-0',
    attention: [0.03, 0.04, 0.08, 0.77, 0.04, 0.04],
    vocab: [0.5, 0.1, 0.05, 0.02, 0.03, 0.05, 0.15, 0.1],
    pGen: 0.15,
  },
]

/**
 * One decoder step of a pointer-generator summariser. The final distribution over the extended vocabulary (the fixed
 * vocabulary plus the source words outside it) is pGen times the vocabulary distribution plus (1 - pGen) times the
 * attention summed over the source positions that hold each word.
 */
export function CopyGate() {
  const t = useTokens()
  const { values, set } = useParams({ step: 3, learned: true as boolean, pGen: 0.5 })
  const step = STEPS[values.step - 1] ?? FIRST
  const pGen = values.learned ? step.pGen : values.pGen
  const mix = useMemo(() => pointerGenerator(VOCAB, step.vocab, SOURCE, step.attention, pGen), [step, pGen])
  const total = mix.generate.map((g, i) => g + (mix.copy[i] ?? 0))
  const target = mix.words.indexOf(step.target)
  const unk = mix.words.indexOf('<unk>')

  const buildMix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            mix.words,
            [
              { name: 'generated: $p_{\\mathrm{gen}} P_{\\mathrm{vocab}}(w)$', values: mix.generate, colour: t.tab0 },
              {
                name: 'copied: $(1 - p_{\\mathrm{gen}})$ $\\times$ attention on $w$',
                values: mix.copy,
                colour: t.tab1,
              },
            ],
            { stacked: true },
          ),
        ],
        {
          figure: fig,
          x: { label: 'extended vocabulary', ticks: { interval: 0, rotate: 30 } },
          y: { label: '$P(w)$', limits: [0, 1] },
        },
      ),
    [mix, t],
  )
  const buildAttention = useCallback(
    (fig: Figure) =>
      cartesian([bars(SOURCE, [{ name: 'attention', values: step.attention, colour: t.tab1 }])], {
        figure: fig,
        legend: false,
        x: { label: 'source position', ticks: { interval: 0, rotate: 30 } },
        y: { label: 'attention $a_i$', limits: [0, 1] },
      }),
    [step, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Generate or copy: the pointer-generator at one step"
      caption="A pointer-generator writes the summary 'germany beat argentina 2-0' of the source 'germany beat argentina 2-0 on saturday'. Its fixed vocabulary has eight entries and lacks 'argentina' and '2-0', so a plain decoder could only write <unk> for them. At each step the final distribution adds two parts: the vocabulary distribution scaled by the generation probability $p_{\mathrm{gen}}$ (blue) and the attention distribution over source positions scaled by $1 - p_{\mathrm{gen}}$ (orange), summed over every position that holds the word. The two source words outside the vocabulary join it for this sentence. The attention, vocabulary distributions and learned gates are set by hand to look like a trained model's. Switch off 'learned gate' to set $p_{\mathrm{gen}}$ yourself: at $p_{\mathrm{gen}} = 1$ the model can only generate, at $p_{\mathrm{gen}} = 0$ it can only copy."
      controls={
        <>
          <NumberField
            label="decoder step"
            value={values.step}
            onChange={(v) => set({ step: v })}
            min={1}
            max={STEPS.length}
            step={1}
            integer
          />
          <Toggle label="learned gate" value={values.learned} onChange={(v) => set({ learned: v })} />
          <NumberField
            label="generation probability $p_{\mathrm{gen}}$"
            value={values.learned ? step.pGen : values.pGen}
            onChange={(v) => set({ pGen: v, learned: false })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'target word', value: step.target },
        { label: '$p_{\\mathrm{gen}}$', value: formatNumber(pGen, { digits: 2 }) },
        { label: 'P(target)', value: formatNumber(total[target] ?? 0, { digits: 3 }) },
        {
          label: 'P(target), generator alone',
          value: formatNumber(step.vocab[VOCAB.indexOf(step.target)] ?? 0, { digits: 3 }),
        },
        { label: 'P(<unk>)', value: formatNumber(total[unk] ?? 0, { digits: 3 }) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={720 / 380} narrowAspect={1} build={buildMix} />
        <ResponsiveChart className="min-w-0" aspect={0.9} build={buildAttention} />
      </div>
    </FigureFrame>
  )
}
