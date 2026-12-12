import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { StumpsInput, StumpsRun } from '../../_shared/boosting.stage'

type Data = StumpsInput['data']
const DATA: { value: Data; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'circles', label: 'two circles' },
]
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const NONE: StumpsRun = {
  weighted: [],
  trainIndex: [],
  trainError: [],
  at: [],
  testError: [],
  learned: 0,
  stopped: null,
}

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * AdaBoost with decision stumps as the weak learners. Each stump only beats a coin on its reweighted sample; the vote
 * of many drives the training error to zero, as the boosting theorem predicts, while the test error levels off. The
 * fit runs in the stage worker.
 */
export function WeakToStrong() {
  const t = useTokens()
  const { values, set } = useParams({ data: 'moons' as Data, noise: 0.15, rounds: 300, seed: 1 })
  const { data, noise, rounds, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, StumpsRun>({
        name: 'boosting',
        module: 'learning-theory/_shared/boosting',
        fn: 'weakToStrong',
        input: (): StumpsInput => ({ data, noise, rounds, seed }),
      }),
    ],
    [data, noise, rounds, seed],
  )
  const job = useJob<StumpsRun>({ stages, inputs: [data, noise, rounds, seed] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const opacity = job.phase === 'running' || r === NONE ? 0.4 : 1
  const roundNumbers = useMemo(() => r.weighted.map((_, i) => i + 1), [r.weighted])
  const lastTrain = r.trainError[r.trainError.length - 1] ?? NaN
  const lastTest = r.testError[r.testError.length - 1] ?? NaN
  const firstEdge = 0.5 - (r.weighted[0] ?? NaN)
  const lastEdge = 0.5 - (r.weighted[r.weighted.length - 1] ?? NaN)
  const top = Math.max(2, rounds)

  const buildStumps = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [{ value: 0.5, label: '½: chance' }] }, { colour: t.muted, dash: 'dashed' }),
          ...(roundNumbers.length > 0
            ? [
                points([
                  {
                    name: 'εₜ',
                    x: roundNumbers,
                    y: r.weighted,
                    colour: t.tab0,
                    size: 5,
                    opacity: 0.75 * opacity,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'each weak learner',
          x: { label: 'round t', limits: [1, top], scale: 'log' },
          y: { label: 'weighted error εₜ of stump t', limits: [0, 0.55] },
        },
      ),
    [roundNumbers, r, top, opacity, t],
  )
  const buildVote = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training error', x: r.trainIndex, y: r.trainError, colour: t.fg, width: 2, opacity },
            { name: 'test error', x: r.at, y: r.testError, colour: t.tab1, width: 2, markers: true, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'the vote of T learners',
          x: { label: 'rounds T', limits: [1, top], scale: 'log' },
          y: { label: 'error of the vote', limits: [0, 0.5] },
        },
      ),
    [r, top, opacity, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Weak stumps, strong vote"
      purpose="Every stump AdaBoost adds beats a coin on its own reweighted sample, by an edge γₜ = ½ − εₜ that shrinks as the rounds go on. The weighted vote of T stumps drives the training error to zero, as the boosting theorem promises when the edges stay away from zero."
      controls={
        <>
          <Select label="data" value={data} options={DATA} onChange={(v) => set({ data: v })} />
          <NumberField
            label="input noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.4}
            step={0.01}
          />
          <NumberField
            label="rounds T"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={10}
            max={1000}
            integer
            ladder={[50, 100, 300, 1000]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={9999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        {
          label: 'stumps kept',
          value: r === NONE ? '—' : `${r.learned}${r.stopped ? ` (stopped: ${r.stopped})` : ''}`,
        },
        { label: 'first edge γ₁', value: fmt(firstEdge) },
        { label: 'last edge', value: fmt(lastEdge) },
        { label: 'training error', value: fmt(lastTrain) },
        { label: 'test error', value: fmt(lastTest) },
      ]}
      caption="AdaBoost (aifn adaBoost, decision stumps) on 200 training points, tested on 2,000 fresh points from the same distribution. Left: the weighted training error εₜ of each round's stump, on the weights of that round; every value lies below ½ (dashed), so every stump is a weak learner, but the edges shrink as the weights concentrate on hard points. Right: the training error (ink) and test error of the weighted vote after T rounds, on a log scale of rounds. At the opening values the training error reaches zero within a dozen rounds and the test error settles near 0.03. Raise the input noise to 0.3 so that the moons overlap: no stump sequence is consistent any more, the edges shrink faster, the training error stays above zero after 300 rounds, and the test error creeps up as the vote fits noise (0.108 after 50 rounds, 0.117 after 300)."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildStumps} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildVote} />
      </div>
    </FigureFrame>
  )
}
