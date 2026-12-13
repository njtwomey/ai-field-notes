import { useCallback, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { learnerColour, regretChart, regretRange, useLastResult } from '../_shared/figure'
import type { OnsInput, OnsResult } from './ons.stage'

/** GD and 1/alpha for squared loss on the unit ball with |x| <= 1 and |y| <= 1. */
const GD = 8
const INV_ALPHA = 8

/**
 * The online Newton step against online gradient descent on online least squares in the unit ball, regret on a log
 * axis of rounds, where logarithmic regret is a straight line.
 */
export function OnsRegret() {
  const t = useTokens()
  const { values, set } = useParams({
    dim: 3,
    rounds: 5000,
    noise: 1,
    gamma: 0.5,
    epsilon: 1,
    logAxis: true as boolean,
    seed: 1,
  })
  const { dim, rounds, noise, gamma, epsilon, logAxis, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, OnsResult>({
        name: 'running',
        module: 'online-newton-step-and-exp-concavity/ons',
        fn: 'onsStudy',
        input: (): OnsInput => ({ dim, rounds, noise, gamma, epsilon, seed }),
      }),
    ],
    [dim, rounds, noise, gamma, epsilon, seed],
  )
  const job = useJob<OnsResult>({ stages, inputs: [stages] })
  const run = useLastResult<OnsResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const opacity = job.phase === 'running' ? 0.4 : 1

  const yLimits = useHeldRange(
    regretRange(run ? [run.onsRegret, run.ogdRegret, run.theoryRegret] : []),
    `${dim}-${rounds}-${noise}-${seed}`,
  )

  const build = useCallback(
    (fig: Figure) =>
      regretChart(
        fig,
        run
          ? [
              {
                name: 'online gradient descent, $\\eta_t = D/(G\\sqrt{t})$',
                regret: run.ogdRegret,
                colour: learnerColour(t, 'ogd'),
                opacity,
              },
              { name: 'online Newton step', regret: run.onsRegret, colour: learnerColour(t, 'ons'), opacity },
              {
                name: 'online Newton step, theoretical $\\gamma$ and $\\varepsilon$',
                regret: run.theoryRegret,
                colour: learnerColour(t, 'ons'),
                dash: 'dashed',
                opacity,
              },
            ]
          : [],
        { yLimits, logRounds: logAxis, yLabel: 'regret against the least-squares fit' },
      ),
    [run, yLimits, logAxis, opacity, t],
  )

  const last = (xs: readonly number[] | undefined) => (xs && xs.length > 0 ? formatNumber(xs[xs.length - 1] ?? 0) : '…')
  const bound = 4 * (GD + INV_ALPHA) * (dim * Math.log(1 + rounds / 64) + 1)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Logarithmic regret on exp-concave losses"
      caption="Online least squares: $x_t$ uniform on the unit sphere in $d$ dimensions, $y_t = \langle w^*, x_t \rangle$ + noise clipped to [−1, 1], loss $f_t(w) = (\langle w, x_t \rangle - y_t)^2$ over the unit ball. Every loss is 1/8-exp-concave with gradients of norm at most $G = 4$, and $D = 2$. The online Newton step (green) preconditions by $A_t = \varepsilon I + \sum_s g_s g_s^\top$; online gradient descent (blue) takes the anytime steps $D/(G\sqrt{t})$. With rounds on a log axis, the Newton step's regret grows along a straight line (order $d \log T$), while gradient descent's bends upwards (order $\sqrt{T}$ on noisy labels). The dashed curve uses the theoretical $\gamma = 1/64$ and $\varepsilon = 1024$: it carries the guarantee but takes steps so short that it trails both for thousands of rounds. Set the noise to 0 and both learners have small regret: the separation needs a sequence that keeps the learner moving."
      controls={
        <>
          <NumberField
            label="$\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.005}
            max={20}
            log
            ladder={[1 / 64, 0.1, 0.5, 2]}
          />
          <NumberField
            label="$\varepsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0.01}
            max={10000}
            log
            ladder={[0.1, 1, 1024]}
          />
          <NumberField
            label="dimension $d$"
            value={dim}
            onChange={(v) => set({ dim: v })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[1, 3, 10]}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={100}
            max={20000}
            step={100}
            integer
            ladder={[1000, 5000, 20000]}
          />
          <NumberField
            label="label noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <Toggle label="log rounds" value={logAxis} onChange={(v) => set({ logAxis: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'online Newton step', value: last(run?.onsRegret) },
        { label: 'online gradient descent', value: last(run?.ogdRegret) },
        { label: 'Newton step, theoretical $\\gamma, \\varepsilon$', value: last(run?.theoryRegret) },
        { label: 'guarantee $4(GD + 1/\\alpha)(d \\log(1 + T/64) + 1)$', value: formatNumber(bound) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={360 / 300} build={build} />
    </FigureFrame>
  )
}
