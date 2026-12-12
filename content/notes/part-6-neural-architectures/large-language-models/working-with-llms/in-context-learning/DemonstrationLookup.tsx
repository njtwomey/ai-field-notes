import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { demonstrationTrace, MAX_PAIRS, TOKEN_NAMES, TOKENS } from '../_shared/demonstration-trace'

const name = (t: number): string => TOKEN_NAMES[t] ?? '?'

/**
 * In-context learning of a lookup table by a planted induction circuit: the probability of each label in a prompt of
 * demonstration pairs followed by the same inputs in a new order, and where the induction head looks for the chosen one.
 */
export function DemonstrationLookup() {
  const t = useTokens()
  const { values, set } = useParams({ seed: 3, pairs: 4, ablate: false as boolean, picked: 0 })
  const { seed, pairs, ablate } = values

  const trace = useMemo(() => demonstrationTrace(seed, pairs, ablate), [seed, pairs, ablate])
  const { tokens, steps } = trace
  const labelPositions = useMemo(() => steps.map((s) => s.position), [steps])
  const last = labelPositions.at(-1) ?? 2
  // The chosen label: the first of the repeated questions unless the reader has dragged elsewhere.
  const position = Math.min(last, Math.max(2, values.picked > 0 ? values.picked : 2 + 2 * pairs))
  const step = steps.find((s) => s.position === position) ?? steps[0]

  const buildTrace = useCallback(
    (fig: Figure) => {
      const round = (r: 1 | 2) => steps.filter((s) => s.round === r)
      const first = round(1)
      const second = round(2)
      const boundary = 2 * pairs + 0.5
      return cartesian(
        [
          lines([
            {
              name: 'one in eight',
              x: [0.5, last + 0.5],
              y: [1 / TOKENS, 1 / TOKENS],
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'questions start', x: [boundary, boundary], y: [0, 1.05], colour: t.muted, dash: 'dotted' },
          ]),
          points([
            ...(first.length
              ? [
                  {
                    name: 'demonstrations',
                    x: first.map((s) => s.position),
                    y: first.map((s) => s.probability),
                    colour: t.tab1,
                    size: 9,
                  },
                ]
              : []),
            ...(second.length
              ? [
                  {
                    name: 'repeated questions',
                    x: second.map((s) => s.position),
                    y: second.map((s) => s.probability),
                    colour: t.tab0,
                    size: 9,
                  },
                ]
              : []),
            {
              name: 'labels',
              x: steps.map((s) => s.position),
              y: steps.map(() => 1.05),
              labels: steps.map((s) => `${name(s.input)}→${name(s.label)}`),
              labelPosition: 'inside' as const,
              symbol: 'none' as const,
              colour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'probability of each label',
          x: { label: 'position of the label in the prompt', limits: [0.5, last + 0.5], ticks: { interval: 2 } },
          y: { label: 'probability', limits: [0, 1.12] },
        },
      )
    },
    [steps, pairs, last, t],
  )

  const keys = useMemo(() => (step?.attention ?? []).map((_, i) => i), [step])
  const buildAttention = useCallback(
    (fig: Figure) =>
      cartesian(
        keys.length
          ? [
              columns([
                {
                  x: keys,
                  height: [...(step?.attention ?? [])],
                  width: 0.7,
                  name: 'induction head attention',
                  colour: t.tab0,
                  opacity: 1,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: `induction head reading from position ${position - 1} (${name(step?.input ?? 0)})`,
          x: {
            label: 'key position and token',
            limits: [-0.5, keys.length - 0.5],
            ticks: { interval: 0, fontFamily: 'monospace' },
            format: (v: number) => (Number.isInteger(v) ? `${v} ${name(tokens[v] ?? 0)}` : ''),
          },
          y: { label: 'attention weight', limits: [0, 1] },
        },
      ),
    [keys, step, position, tokens, t],
  )

  const mean = (r: 1 | 2): number => {
    const ps = steps.filter((s) => s.round === r).map((s) => s.probability)
    return ps.length ? ps.reduce((a, b) => a + b, 0) / ps.length : Number.NaN
  }
  // Below 0.2 the model spreads its probability almost evenly over the eight tokens.
  const predicted = step === undefined ? '' : step.top < 0.2 ? 'no preference' : name(step.predicted)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A lookup table learned in context"
      caption={`The prompt lists ${pairs} demonstration pair${pairs === 1 ? '' : 's'} x→y of distinct tokens, then asks for every x again in a new order, each followed by its y. The model is a two-layer transformer whose weights are set by hand so that it contains one induction circuit (a previous-token head and an induction head) and nothing else. Top: the probability the model gives each label, read at the position of its x. A demonstration's label cannot be predicted and gets one in eight; a repeated question's label gets almost all the probability, because the induction head at x attends to the token after the earlier x and copies it. Drag the vertical line to choose a label; below, the induction head's attention from that label's x over the prompt so far. With the induction head knocked out, its attention is unchanged but its output is removed, and every label falls back to one in eight.`}
      controls={
        <>
          <NumberField
            label="demonstration pairs"
            value={pairs}
            onChange={(v) => set({ pairs: Math.min(MAX_PAIRS, Math.max(1, Math.round(v))), picked: 0 })}
            min={1}
            max={MAX_PAIRS}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)), picked: 0 })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <Toggle label="knock out the induction head" value={ablate} onChange={(v) => set({ ablate: v })} />
        </>
      }
      readouts={[
        { label: 'prompt', value: tokens.map(name).join(' ') },
        { label: 'mean probability, demonstrations', value: formatNumber(mean(1), { digits: 3 }) },
        { label: 'mean probability, repeated questions', value: formatNumber(mean(2), { digits: 3 }) },
        {
          label: 'chosen label',
          value: step
            ? `${name(step.input)}→${name(step.label)}, p = ${formatNumber(step.probability, { digits: 3 })}`
            : '',
        },
        { label: 'model predicts', value: predicted },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.4}
          build={buildTrace}
          overlay={
            <DraggableLine
              axis="x"
              value={position}
              min={2}
              max={last}
              step={2}
              label="chosen label"
              onChange={(v) => set({ picked: Math.min(last, Math.max(2, 2 * Math.round(v / 2))) })}
            />
          }
        />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildAttention} />
      </div>
    </FigureFrame>
  )
}
