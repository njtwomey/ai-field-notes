import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { entropy } from 'omai-engine/information'
import { item, softmax as softmaxOf, toFlat } from 'omai-engine/tensor'
import { barBins } from '../../../../_shared/axis-helpers'

/** Next-token logits at the answer boundary for tokens that are not answer codes; fixed, as a trained model sets them. */
const OTHERS = [
  { token: 'The', logit: 1.2 },
  { token: '{', logit: 0.4 },
  { token: 'Based', logit: 0.9 },
  { token: 'I', logit: -0.3 },
  { token: '"', logit: 0.1 },
] as const

/** The softmax of logits divided by the temperature t. */
const softmax = (z: readonly number[], t: number): number[] => [...toFlat(softmaxOf(z.map((v) => v / t)))]

/** A numeric category axis: integer positions labelled by `labels`. */
const categoryAxis = (label: string, labels: readonly string[]) => ({
  label,
  limits: [-0.5, labels.length - 0.5] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => (Number.isInteger(v) ? (labels[v] ?? '') : ''),
})

/**
 * One question with options A, B, C (and an optional "none" option D). The left panel is the model's next-token
 * distribution over a small vocabulary; the right panel is the decision: a softmax over the code logits alone.
 */
export function AnswerScoring() {
  const t = useTokens()
  const { values: state, set } = useParams({
    zA: 3.5,
    zB: 2.6,
    zC: 0.5,
    none: false as boolean,
    zD: 3.0,
    t: 1,
  })
  const codes = useMemo(() => (state.none ? ['A', 'B', 'C', 'D'] : ['A', 'B', 'C']), [state.none])
  const codeLogits = useMemo(
    () => (state.none ? [state.zA, state.zB, state.zC, state.zD] : [state.zA, state.zB, state.zC]),
    [state.none, state.zA, state.zB, state.zC, state.zD],
  )

  const vocab = useMemo(() => [...codes, ...OTHERS.map((o) => o.token)], [codes])
  const full = useMemo(() => softmax([...codeLogits, ...OTHERS.map((o) => o.logit)], 1), [codeLogits])
  const q = useMemo(() => softmax(codeLogits, state.t), [codeLogits, state.t])

  const n = codes.length
  const k = q.indexOf(Math.max(...q))
  const mass = full.slice(0, n).reduce((a, b) => a + b, 0)
  const typesafe = (q[k] - 1 / n) / (1 - 1 / n)
  const entropyConf = 1 - item(entropy(q)) / Math.log(n)

  const codeIdx = useMemo(() => codes.map((_, i) => i), [codes])
  const otherIdx = useMemo(() => OTHERS.map((_, i) => n + i), [n])

  const buildVocab = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(codeIdx, {
            ...barBins(codeIdx, full.slice(0, n), 0.35),
            name: 'answer codes',
            colour: t.tab0,
            opacity: 1,
          }),
          histogram(otherIdx, {
            ...barBins(otherIdx, full.slice(n), 0.35),
            name: 'other tokens',
            colour: t.muted,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: categoryAxis('next token', vocab),
          y: { label: 'probability over the vocabulary (T = 1)', limits: [0, 1] },
        },
      ),
    [codeIdx, otherIdx, full, n, vocab, t],
  )
  const buildDecision = useCallback(
    (fig: Figure) =>
      cartesian(
        [histogram(codeIdx, { ...barBins(codeIdx, q, 0.35), name: 'decision q', colour: t.tab0, opacity: 1 })],
        {
          figure: fig,
          x: categoryAxis('option code', codes),
          y: { label: 'decision probability q', limits: [0, 1] },
        },
      ),
    [codeIdx, q, codes, t],
  )

  const logitField = (key: 'zA' | 'zB' | 'zC' | 'zD', label: string) => (
    <NumberField label={label} value={state[key]} onChange={(v) => set({ [key]: v })} min={-2} max={6} step={0.1} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reading a decision from next-token logits"
      controls={
        <>
          {logitField('zA', 'logit of A')}
          {logitField('zB', 'logit of B')}
          {logitField('zC', 'logit of C')}
          <Toggle label={'add a "none" option D'} value={state.none} onChange={(none) => set({ none })} />
          {logitField('zD', 'logit of D')}
          <NumberField
            label="temperature T"
            value={state.t}
            onChange={(v) => set({ t: v })}
            min={0.25}
            max={4}
            step={0.05}
            ladder={[0.5, 1, 2.179]}
            slider={false}
          />
        </>
      }
      caption="Left: the model's next-token distribution at the end of the prompt, where the answer would begin. Answer codes are coloured; other tokens are grey. Right: the decision, a softmax over the code logits alone, divided by T. The grey tokens enter only the left panel: however much probability they take, the decision on the right does not change. Adding a 'none' option takes probability from A, B and C because the decision always sums to 1 over the options offered."
      readouts={[
        { label: 'answer', value: codes[k] },
        { label: 'mass on codes (T = 1)', value: formatNumber(mass) },
        { label: '(p_max − 1/n)/(1 − 1/n)', value: formatNumber(typesafe) },
        { label: '1 − H/ln n', value: formatNumber(entropyConf) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart aspect={432 / 260} narrowAspect={1.3} build={buildVocab} />
        <ResponsiveChart aspect={288 / 260} narrowAspect={1.3} build={buildDecision} />
      </div>
    </FigureFrame>
  )
}
