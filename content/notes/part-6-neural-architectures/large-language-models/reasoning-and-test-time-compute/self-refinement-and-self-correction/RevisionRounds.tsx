import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { refinementAccuracy, refinementLimit } from '../_shared/test-time-curves'

type Preset = 'intrinsic' | 'critic' | 'verifier' | 'custom'
const PRESETS: Record<Exclude<Preset, 'custom'>, { fix: number; spoil: number }> = {
  intrinsic: { fix: 0.03, spoil: 0.05 },
  critic: { fix: 0.3, spoil: 0.1 },
  verifier: { fix: 0.4, spoil: 0.02 },
}
const PRESET_OPTIONS: { value: Preset; label: string }[] = [
  { value: 'intrinsic', label: 'no feedback (intrinsic)' },
  { value: 'critic', label: 'feedback from a critic' },
  { value: 'verifier', label: 'feedback from tests or a checker' },
  { value: 'custom', label: 'custom' },
]

/**
 * Accuracy over rounds of revision as a two-state Markov chain: each round a wrong answer is fixed with probability
 * fix and a right one is spoiled with probability spoil. Beside it, the same loop stopped by an oracle at the first
 * correct answer, which never spoils.
 */
export function RevisionRounds() {
  const t = useTokens()
  const { values, set } = useParams({
    preset: 'critic' as Preset,
    start: 0.5,
    fix: 0.3,
    spoil: 0.1,
    rounds: 8,
  })
  const { preset, start, fix, spoil } = values
  const rounds = Math.max(1, Math.min(30, Math.round(values.rounds)))
  const xs = useMemo(() => Array.from({ length: rounds + 1 }, (_, r) => r), [rounds])
  const plain = useMemo(() => refinementAccuracy(start, fix, spoil, rounds), [start, fix, spoil, rounds])
  const oracle = useMemo(() => refinementAccuracy(start, fix, 0, rounds), [start, fix, rounds])
  const limit = refinementLimit(start, fix, spoil)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'revise every round', x: xs, y: plain, colour: t.tab0, width: 2 },
            { name: 'stop at the first correct answer (oracle)', x: xs, y: oracle, colour: t.muted, dash: 'dashed' },
          ]),
          points([{ name: 'each round', x: xs, y: plain, colour: t.tab0, size: 6 }]),
          referenceLines(
            { y: [{ value: limit, label: `limit fix / (fix + spoil) = ${formatNumber(limit, { digits: 3 })}` }] },
            { colour: t.fg, dash: 'dotted' },
          ),
        ],
        {
          figure: fig,
          x: { label: 'round of revision (0 = first answer)', limits: [-0.3, rounds + 0.3] },
          y: { label: 'P(answer is correct)', limits: [0, 1.02] },
        },
      ),
    [xs, plain, oracle, limit, rounds, t],
  )

  const choose = (p: Preset) => set(p === 'custom' ? { preset: p } : { preset: p, ...PRESETS[p] })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Revision as a two-state chain"
      caption="Each round the model reviews its current answer and may rewrite it. A wrong answer becomes right with probability fix; a right answer becomes wrong with probability spoil. Accuracy moves from the first answer's accuracy towards fix / (fix + spoil) whatever the start, so revision helps only when the start is below that limit. Without feedback, fix is small and spoil is not, and the limit sits below a good first answer. Feedback from tests or a checker raises fix and nearly removes spoil. The dashed line stops the loop at the first correct answer, as an oracle would; it never spoils and overstates what revision without an oracle achieves. Drag the starting point on the left axis."
      controls={
        <>
          <Select label="feedback" value={preset} options={PRESET_OPTIONS} onChange={choose} />
          <NumberField
            label="first-answer accuracy"
            value={start}
            onChange={(v) => set({ start: Math.min(1, Math.max(0, v)) })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="fix: P(wrong → right)"
            value={fix}
            onChange={(v) => set({ fix: Math.min(1, Math.max(0, v)), preset: 'custom' })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="spoil: P(right → wrong)"
            value={spoil}
            onChange={(v) => set({ spoil: Math.min(1, Math.max(0, v)), preset: 'custom' })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 2, 4, 8, 16, 30]}
          />
        </>
      }
      readouts={[
        { label: 'after one round', value: formatNumber(plain[1] ?? start, { digits: 3 }) },
        { label: `after ${rounds} rounds`, value: formatNumber(plain[rounds] ?? start, { digits: 3 }) },
        { label: 'limit', value: formatNumber(limit, { digits: 3 }) },
        {
          label: 'revision helps',
          value: start < limit ? 'yes: start is below the limit' : 'no: start is at or above',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.1}
        build={build}
        overlay={
          <DraggablePoints
            colour={t.tab1}
            points={[[0, start]]}
            labels={['first-answer accuracy']}
            constrain={inBox([0, 0], [0, 1])}
            onChange={(pts) => {
              const p = pts[0]
              if (p) set({ start: Math.round(100 * Math.min(1, Math.max(0, p[1]))) / 100 })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
