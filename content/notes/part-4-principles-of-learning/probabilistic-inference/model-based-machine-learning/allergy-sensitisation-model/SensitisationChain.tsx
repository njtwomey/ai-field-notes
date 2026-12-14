import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { posterior, type ChainParams } from '../_shared/sensitisation'

const AGES = [1, 3, 5, 8]
/** Illustrative classes, not fitted values: parameters of the sensitisation chain for each kind of child. */
const CLASSES: { name: string; params: ChainParams; prior: number }[] = [
  { name: 'rarely sensitised', params: { initial: 0.02, gain: 0.03, retain: 0.5 }, prior: 0.7 },
  { name: 'early and persistent', params: { initial: 0.4, gain: 0.4, retain: 0.95 }, prior: 0.1 },
  { name: 'later onset', params: { initial: 0.02, gain: 0.25, retain: 0.9 }, prior: 0.2 },
]
type Result = 'pos' | 'neg' | 'none'
const OPTIONS = [
  { value: 'pos' as const, label: '+' },
  { value: 'neg' as const, label: '−' },
  { value: 'none' as const, label: 'not done' },
]
const CLASS_OPTIONS = [
  { value: 'unknown', label: 'unknown' },
  ...CLASSES.map((c, i) => ({ value: String(i), label: c.name })),
]
const toTest = (r: Result) => (r === 'none' ? null : r === 'pos')

/** Toggle skin-test results at four ages; see sensitisation over time and the posterior over classes. */
export function SensitisationChain() {
  const t = useTokens()
  const { values, set } = useParams({
    age1: 'neg' as Result,
    age3: 'neg' as Result,
    age5: 'pos' as Result,
    age8: 'pos' as Result,
    cls: 'unknown' as string,
    sensitivity: 0.8,
    falsePositive: 0.05,
  })

  const { age1, age3, age5, age8 } = values
  const key = [age1, age3, age5, age8].join()
  const { post, byClass } = useMemo(() => {
    const tests = key.split(',').map((r) => toTest(r as Result))
    const tp = { sensitivity: values.sensitivity, falsePositive: values.falsePositive }
    const known = values.cls === 'unknown' ? null : Number(values.cls)
    const classes = known === null ? CLASSES : [CLASSES[known]]
    const post = posterior(
      classes.map((c) => c.params),
      known === null ? CLASSES.map((c) => c.prior) : [1],
      tests,
      tp,
    )
    const byClass = posterior(
      CLASSES.map((c) => c.params),
      CLASSES.map((c) => c.prior),
      tests,
      tp,
    ).classPosterior
    return { post, byClass }
  }, [key, values.cls, values.sensitivity, values.falsePositive])

  const build = useCallback(
    (fig: Figure) => {
      const observed = key.split(',').map((r) => (r === 'none' ? null : r === 'pos' ? 1 : 0))
      const idx = observed.flatMap((o, i) => (o === null ? [] : [i]))
      return cartesian(
        [
          lines([{ name: 'P(sensitised)', x: AGES, y: post.sensitised, colour: t.tab0, width: 2 }]),
          points([
            { name: 'P(sensitised) at test ages', x: AGES, y: post.sensitised, colour: t.tab0 },
            ...(idx.length > 0
              ? [
                  {
                    name: 'test result (1 = positive)',
                    x: idx.map((i) => AGES[i]),
                    y: idx.map((i) => observed[i] as number),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 12,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'age (years)', limits: [0.5, 8.5] },
          y: { label: 'probability', limits: [0, 1] },
        },
      )
    },
    [post, key, t],
  )

  const test = (name: 'age1' | 'age3' | 'age5' | 'age8', label: string) => (
    <Choice
      label={label}
      value={values[name]}
      options={OPTIONS}
      onChange={(v) =>
        set(name === 'age1' ? { age1: v } : name === 'age3' ? { age3: v } : name === 'age5' ? { age5: v } : { age8: v })
      }
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sensitisation over time, seen through a noisy test"
      caption="One child and one allergen. Sensitisation follows a two-state Markov chain over ages 1, 3, 5 and 8; a skin-prick test at each of these ages is positive with probability equal to its sensitivity if the child is sensitised, and with the false-positive rate if not. Blue: the posterior probability that the child is sensitised at each age; ink diamonds: the observed test results (1 = positive). The class, a gate, chooses the chain's initial, gain and retain probabilities. Choose 'unknown' to average over classes and read off the posterior class probabilities. The class parameters here are illustrative, not the study's."
      controls={
        <>
          <ControlPanel title="skin test at age" columns={4} collapsible={false}>
            {test('age1', '1')}
            {test('age3', '3')}
            {test('age5', '5')}
            {test('age8', '8')}
          </ControlPanel>
          <Select label="class" value={values.cls} options={CLASS_OPTIONS} onChange={(v) => set({ cls: v })} />
          <NumberField
            label="test sensitivity"
            value={values.sensitivity}
            onChange={(v) => set({ sensitivity: v })}
            min={0.5}
            max={1}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="false-positive rate"
            value={values.falsePositive}
            onChange={(v) => set({ falsePositive: v })}
            min={0}
            max={0.3}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
        </>
      }
      readouts={CLASSES.map((c, i) => ({ label: `P(${c.name})`, value: formatNumber(byClass[i]) }))}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
