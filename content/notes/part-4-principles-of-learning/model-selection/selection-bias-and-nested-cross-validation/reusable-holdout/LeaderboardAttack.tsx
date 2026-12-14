import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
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
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figureHooks'
import type { AttackInput, AttackMechanism, AttackSeries } from '../_shared/boosting-attack.stage'

const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

const NAMES: Record<AttackMechanism, string> = {
  exact: 'full-precision leaderboard',
  rounded: 'rounded leaderboard',
  ladder: 'Ladder',
  'parameter-free': 'parameter-free Ladder',
  thresholdout: 'Thresholdout',
}

type Third = 'parameter-free' | 'thresholdout' | 'rounded'
const THIRDS: { value: Third; label: string }[] = [
  { value: 'parameter-free', label: 'parameter-free Ladder' },
  { value: 'thresholdout', label: 'Thresholdout ($T = 0.04$, $\\sigma = 0.01$)' },
  { value: 'rounded', label: 'leaderboard rounded to 2 decimals' },
]

/** Data colour k of the site palette, one per leaderboard. */
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2][k] ?? t.fg

/** The study and the design it was run with, so a finished result is drawn with its own k and mechanisms. */
type AttackRun = { input: AttackInput; series: AttackSeries[] }

/**
 * Blum and Hardt's boosting attack against three leaderboards on the same holdout and the same random submissions.
 * After each submission t the attacker submits the majority vote of the submissions it has kept; solid lines are what
 * each leaderboard reports for that vote, thin lines the vote's loss on fresh labels, whose expectation is ½. The study
 * runs in the stage worker.
 */
export function LeaderboardAttack() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 4000, k: 1000, eta: 0.01, third: 'parameter-free' as Third, seed: 1 })
  const { n, k, eta, third, seed } = state
  const stages = useMemo(() => {
    const input: AttackInput = {
      n,
      k,
      eta,
      digits: 2,
      threshold: 0.04,
      sigma: 0.01,
      mechanisms: ['exact', 'ladder', third],
      seed,
    }
    return [
      contentStage<undefined, AttackSeries[]>({
        name: 'attacking',
        module: 'selection-bias-and-nested-cross-validation/_shared/boosting-attack',
        fn: 'boostingAttack',
        input: () => input,
      }),
      { name: 'done', weight: 0, run: (series: AttackSeries[]): AttackRun => ({ input, series }) },
    ]
  }, [n, k, eta, third, seed])
  const job = useJob<AttackRun>({ stages, inputs: [stages] })
  const view = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const shownK = view?.input.k ?? k
  const mechanisms = view?.input.mechanisms ?? []
  const ts = useMemo(() => Array.from({ length: shownK }, (_, i) => i + 1), [shownK])
  const [picked, setPicked] = useState<number | null>(null)
  const t = Math.min(shownK, Math.max(1, picked ?? shownK))

  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const series = view?.series ?? []
      const curves: Curve[] = [
        { name: 'true loss $\\tfrac{1}{2}$', x: [1, shownK], y: [0.5, 0.5], colour: tk.muted, dash: 'dashed' },
        ...series.map((r, i) => ({
          name: `${NAMES[mechanisms[i]]}: fresh loss`,
          x: ts,
          y: r.fresh,
          colour: slotColour(tk, i),
          width: 1,
          opacity: 0.6 * opacity,
        })),
        ...series.map((r, i) => ({
          name: `${NAMES[mechanisms[i]]}: reported`,
          x: ts,
          y: r.reported,
          colour: slotColour(tk, i),
          opacity,
        })),
      ]
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'submissions $t$', limits: [1, Math.max(2, shownK)] },
        y: { label: 'loss of the majority vote', limits: [0.3, 0.6] },
      })
    },
    [view, stale, shownK, mechanisms, ts, tk],
  )

  const readouts = view
    ? [
        ...view.series.map((r, i) => ({
          label: `${NAMES[mechanisms[i]]} at $t = ${t}$: reported / fresh`,
          value: `${fmt(r.reported[t - 1])} / ${fmt(r.fresh[t - 1])}`,
        })),
        {
          label: 'submissions kept at t',
          value: view.series.map((r, i) => `${NAMES[mechanisms[i]]} ${r.kept[t - 1]}`).join(', '),
        },
        ...(mechanisms[2] === 'thresholdout'
          ? [{ label: 'Thresholdout budget spent', value: String(view.series[2]?.spent ?? 0) }]
          : []),
      ]
    : [{ label: 'status', value: job.phase === 'error' ? String(job.error) : 'computing…' }]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The boosting attack against three leaderboards"
      controls={
        <>
          <NumberField
            label="holdout size $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={20000}
            integer
            ladder={[1000, 4000, 10000]}
          />
          <NumberField
            label="submissions $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={10}
            max={5000}
            integer
            ladder={[200, 1000, 3000]}
          />
          <NumberField
            label="Ladder step $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.0001}
            max={0.2}
            ladder={[0.005, 0.01, 0.02, 0.05]}
          />
          <Select label="third leaderboard" value={third} options={THIRDS} onChange={(v) => set({ third: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={readouts}
      caption={`A holdout of $n$ random binary labels and $k$ submissions of random label vectors, each with true loss exactly $\\tfrac{1}{2}$. After each submission $t$ the attacker submits the majority vote of the submissions it has kept: against the full-precision leaderboard, those scored at loss $\\tfrac{1}{2}$ or less; against the Ladders, those that moved the leaderboard; against Thresholdout, those whose answer was $\\tfrac{1}{2}$ or less. Solid lines, one colour per leaderboard: what each leaderboard reports for the vote. Thin lines in the same colour: the vote's loss on $n$ fresh labels, the truth, whose expectation is $\\tfrac{1}{2}$ (grey, dashed). The full-precision report falls like $\\tfrac{1}{2} - c\\sqrt{t/n}$ while the fresh loss stays at $\\tfrac{1}{2}$; the Ladder's report stays within about $\\eta$ of $\\tfrac{1}{2}$. Every leaderboard sees the same holdout and the same submissions. Drag the amber vertical line to read off one submission.`}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab3}
            axis="x"
            value={t}
            onChange={(x) => setPicked(Math.min(shownK, Math.max(1, Math.round(x))))}
            min={1}
            max={shownK}
            step={1}
            label={`t = ${t}`}
          />
        }
      />
    </FigureFrame>
  )
}
