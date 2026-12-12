import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Select, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { softmax as softmaxOf, toFlat } from 'omai-engine/tensor'
import { barBins } from '../../../../_shared/axis-helpers'

type Option = { name: string; score: number }
type Scenario = { text: string; question: string; options: Option[]; none: number; rating?: boolean }

/** Made-up scores a fine-tuned model might give each answer's letter; they follow the option, not its letter. */
type ScenarioName = 'yesno' | 'categories' | 'rating' | 'nofit'
const SCENARIOS: Record<ScenarioName, Scenario> = {
  yesno: {
    text: 'Hi, I was charged twice this month. Can you refund one of the payments?',
    question: 'Is the customer asking for a refund?',
    options: [
      { name: 'no', score: -1 },
      { name: 'yes', score: 4 },
    ],
    none: -2,
  },
  categories: {
    text: 'Hi, I was charged twice this month. Can you refund one of the payments?',
    question: 'Which team should handle this message?',
    options: [
      { name: 'billing', score: 3.8 },
      { name: 'technical', score: 0.5 },
      { name: 'account', score: 1.2 },
      { name: 'sales', score: -0.5 },
    ],
    none: 0.2,
  },
  rating: {
    text: 'Hi, I was charged twice this month. Can you refund one of the payments?',
    question: 'How upset is the customer, from 0 (calm) to 4 (furious)?',
    options: [
      { name: '0', score: 0.8 },
      { name: '1', score: 2.0 },
      { name: '2', score: 1.6 },
      { name: '3', score: 0.2 },
      { name: '4', score: -1 },
    ],
    none: -3,
    rating: true,
  },
  nofit: {
    text: 'My parcel says delivered but nothing arrived. Where is it?',
    question: 'Which team should handle this message?',
    options: [
      { name: 'billing', score: 0.4 },
      { name: 'technical', score: -0.5 },
      { name: 'account', score: 0.1 },
      { name: 'sales', score: -1 },
    ],
    none: 2.5,
  },
}

/** Things the model might also want to write next, which are not answers; their scores are ignored. */
const OTHER = [
  { token: 'Sure', score: 1.5 },
  { token: 'The', score: 1.0 },
  { token: 'I', score: 0.5 },
]

const softmax = (z: number[]): number[] => [...toFlat(softmaxOf(z))]

const SCENARIO_OPTIONS: { value: ScenarioName; label: string }[] = [
  { value: 'yesno', label: 'a yes-or-no question' },
  { value: 'categories', label: 'pick one of several categories' },
  { value: 'rating', label: 'a rating from 0 to 4' },
  { value: 'nofit', label: 'a message no category fits' },
]

/** A numeric category axis: integer positions labelled by `labels`. */
const categoryAxis = (label: string, labels: readonly string[]) => ({
  label,
  limits: [-0.5, labels.length - 0.5] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => (Number.isInteger(v) ? (labels[v] ?? '') : ''),
})

export function Demystify() {
  const t = useTokens()
  const { values: state, set } = useParams({
    scenario: 'categories' as ScenarioName,
    none: false as boolean,
    reverse: false as boolean,
  })
  const sc = SCENARIOS[state.scenario]

  const options = useMemo(() => {
    let list = [...sc.options]
    if (state.reverse) list = list.reverse()
    if (state.none && !sc.rating) list.push({ name: 'none of these', score: sc.none })
    return list.map((o, i) => ({ ...o, letter: String.fromCharCode(65 + i) }))
  }, [sc, state.none, state.reverse])

  const all = useMemo(() => softmax([...options.map((o) => o.score), ...OTHER.map((o) => o.score)]), [options])
  const q = useMemo(() => softmax(options.map((o) => o.score)), [options])
  const k = q.indexOf(Math.max(...q))
  const onLetters = all.slice(0, options.length).reduce((a, b) => a + b, 0)
  const expected = sc.rating ? options.reduce((s, o, i) => s + Number(o.name) * q[i], 0) : NaN

  const n = options.length
  const letterX = useMemo(() => options.map((_, i) => i), [options])
  const otherX = useMemo(() => OTHER.map((_, i) => n + i), [n])
  const nextLabels = useMemo(() => [...options.map((o) => o.letter), ...OTHER.map((o) => o.token)], [options])
  const answerLabels = useMemo(() => options.map((o) => `${o.letter} = ${o.name}`), [options])

  const buildNext = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(letterX, {
            ...barBins(letterX, all.slice(0, n), 0.35),
            name: 'answer letters',
            colour: t.tab0,
            opacity: 1,
          }),
          histogram(otherX, {
            ...barBins(otherX, all.slice(n), 0.35),
            name: 'other words',
            colour: t.muted,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: categoryAxis('what the model could write next', nextLabels),
          y: { label: 'chance (whole vocabulary)', limits: [0, 1] },
        },
      ),
    [letterX, otherX, all, n, nextLabels, t],
  )
  const buildAnswer = useCallback(
    (fig: Figure) =>
      cartesian(
        [histogram(letterX, { ...barBins(letterX, q, 0.35), name: 'probability', colour: t.tab0, opacity: 1 })],
        {
          figure: fig,
          x: categoryAxis('answer', answerLabels),
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [letterX, q, answerLabels, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One question, from prompt to answer"
      controls={
        <>
          <Select
            label="scenario"
            value={state.scenario}
            options={SCENARIO_OPTIONS}
            onChange={(scenario) => set({ scenario })}
          />
          <Toggle label={'offer "none of these"'} value={state.none} onChange={(none) => set({ none })} />
          <Toggle
            label="list the options in reverse order"
            value={state.reverse}
            onChange={(reverse) => set({ reverse })}
          />
        </>
      }
      caption="Top: what the model reads, simplified. The allowed answers are written into the prompt as plain text, each with a letter, and the prompt stops where the reply would start. Left: how much the model wants to write each possible next word (a few of about 250,000); the letters are coloured. Right: keep only the letters, rescale them to add up to 1, and look each letter up in the list. Nothing is generated. Turn on 'none of these' in the scenario no category fits; reverse the order and see the letters move while each answer keeps its probability."
      readouts={[
        { label: 'answer', value: sc.rating ? `${formatNumber(expected)} (average level)` : options[k].name },
        { label: 'probability', value: formatNumber(q[k]) },
        { label: "share of the model's next-word chance on the letters", value: formatNumber(onLetters) },
      ]}
    >
      <pre className="mb-4 rounded-md border bg-muted/40 p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap">
        {`Choose the best answer. Reply with its letter only.\n\nText: ${sc.text}\nQuestion: ${sc.question}\n`}
        {options.map((o) => `${o.letter}: ${o.name}\n`).join('')}
        {'\nAnswer: '}
        <span className="rounded-sm border border-dashed border-primary px-1 text-primary">? (read, not written)</span>
      </pre>
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 240} narrowAspect={1.3} build={buildNext} />
        <ResponsiveChart aspect={360 / 240} narrowAspect={1.3} build={buildAnswer} />
      </div>
    </FigureFrame>
  )
}
