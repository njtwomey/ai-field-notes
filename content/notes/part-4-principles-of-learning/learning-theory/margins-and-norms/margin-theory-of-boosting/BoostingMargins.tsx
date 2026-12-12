import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Layer, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { MarginsInput, MarginsRun } from '../../_shared/boosting.stage'

type Data = MarginsInput['data']
const DATA: { value: Data; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'circles', label: 'two circles' },
]
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const NONE: MarginsRun = {
  learned: 0,
  distributions: [],
  errorRounds: [],
  testError: [],
  trainIndex: [],
  trainError: [],
}

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * AdaBoost with small trees. The normalised margin of a training example is the vote for its label minus the vote
 * against, as a fraction of all votes. Its distribution keeps moving right after the training error has reached zero,
 * while the test error stays put, as the margin theory of boosting predicts. The fit runs in the stage worker.
 */
export function BoostingMargins() {
  const t = useTokens()
  const { values, set } = useParams({ data: 'moons' as Data, noise: 0.15, depth: 2, rounds: 1000, seed: 2 })
  const { data, noise, depth, rounds, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, MarginsRun>({
        name: 'boosting',
        module: 'learning-theory/_shared/boosting',
        fn: 'boostingMargins',
        input: (): MarginsInput => ({ data, noise, depth, rounds, seed }),
      }),
    ],
    [data, noise, depth, rounds, seed],
  )
  const job = useJob<MarginsRun>({ stages, inputs: [data, noise, depth, rounds, seed] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running' || r === NONE
  const firstZero = useMemo(() => {
    const i = r.trainError.findIndex((e) => e === 0)
    return i < 0 ? NaN : r.trainIndex[i]
  }, [r.trainError, r.trainIndex])
  const last = r.distributions.length > 0 ? r.distributions[r.distributions.length - 1] : undefined
  const opacity = stale ? 0.4 : 1

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training error', x: r.trainIndex, y: r.trainError, colour: t.fg, width: 2, opacity },
            {
              name: 'test error',
              x: r.errorRounds,
              y: r.testError,
              colour: t.tab1,
              width: 2,
              markers: true,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'errors against rounds',
          x: { label: 'rounds T', limits: [1, Math.max(2, rounds)], scale: 'log' },
          y: { label: 'error of the vote', limits: [0, 0.3] },
        },
      ),
    [r, rounds, opacity, t],
  )
  const buildMargins = useCallback(
    (fig: Figure) => {
      const n = r.distributions.length
      const layers: Layer[] = [referenceLines({ x: [{ value: 0, label: '0' }] }, { colour: t.muted, dash: 'dashed' })]
      if (n > 0)
        layers.push(
          lines(
            r.distributions.map((d, i) => ({
              name: `after ${d.round} rounds`,
              x: d.curve.x,
              y: d.curve.y,
              colour: i === n - 1 ? t.fg : i === 0 ? t.tab0 : t.tab2,
              width: 2,
              opacity,
            })),
          ),
        )
      return cartesian(layers, {
        figure: fig,
        title: 'training margin distribution',
        x: { label: 'normalised margin y f(x)', limits: [-1, 1] },
        y: { label: 'fraction of training points with margin ≤ value', limits: [0, 1] },
      })
    },
    [r, opacity, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Margins keep growing after the training error is zero"
      purpose="The training error of AdaBoost reaches zero after a few rounds, but later rounds keep moving the training margins to the right. The margin bound depends on those margins and on the base class, not on the number of rounds, and the test error does not rise."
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
            label="tree depth of each learner"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={4}
            integer
            ladder={[1, 2, 3]}
            slider={false}
          />
          <NumberField
            label="rounds T"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={60}
            max={2000}
            integer
            ladder={[100, 300, 1000]}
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
        { label: 'trees kept', value: r === NONE ? '—' : String(r.learned) },
        {
          label: 'training error zero from round',
          value: r === NONE ? '—' : Number.isFinite(firstZero) ? String(firstZero) : 'never',
        },
        { label: `smallest margin after ${last?.round ?? '—'}`, value: fmt(last?.smallest ?? NaN) },
        { label: `fraction with margin ≤ 0.1 after ${last?.round ?? '—'}`, value: fmt(last?.belowTenth ?? NaN) },
        { label: 'final test error', value: fmt(r.testError[r.testError.length - 1] ?? NaN) },
      ]}
      caption="AdaBoost (aifn adaBoost) with decision trees of the chosen depth on 300 training points, tested on 2,000 fresh points. Left: the training error (ink) and the test error of the weighted vote after T rounds, on a log scale of rounds. Right: the cumulative distribution of the normalised training margins y f(x) = (vote for the true label − vote against)/(total vote), after 5 rounds, 50 rounds and the last round; a curve further right means larger margins. At the opening values (two moons, noise 0.15, depth 2, 1,000 rounds, seed 2) the training error is zero from round 9. The smallest training margin then grows from 0.08 after 20 rounds to 0.19 after 50 and 0.25 after 1,000, while the test error moves only from 0.012 to 0.016 although the vote holds 50 times as many trees. Raise the noise to 0.3 so that the classes overlap: the training error reaches zero only at round 143, by fitting points that sit on the wrong side. The smallest margin creeps up to 0.05, but the share of training points with margin at most 0.1 rises from 0.15 after 50 rounds to 0.40 after 1,000, and the test error rises from 0.100 to 0.116."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildErrors} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildMargins} />
      </div>
    </FigureFrame>
  )
}
