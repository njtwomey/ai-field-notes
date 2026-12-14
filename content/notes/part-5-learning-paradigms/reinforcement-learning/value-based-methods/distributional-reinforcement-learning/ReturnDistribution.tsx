import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { wasserstein1d } from 'omai-engine/optim'
import { item } from 'omai-engine/tensor'
import {
  asDiscrete,
  cdfSteps,
  exactReturns,
  learnReturns,
  meanOf,
  quantileLevels,
  type Representation,
  V_MAX,
  V_MIN,
} from '../_shared/return-distribution'

const REPRESENTATIONS: { value: Representation; label: string }[] = [
  { value: 'quantile', label: 'quantiles (quantile TD)' },
  { value: 'categorical', label: 'atoms (categorical TD)' },
]
/** Step sizes and sizes that suit each representation: quantile steps are in units of return, categorical ones are mixing weights. */
const DEFAULTS: Record<Representation, { alpha: number; size: number }> = {
  quantile: { alpha: 0.3, size: 20 },
  categorical: { alpha: 0.03, size: 11 },
}
/** At most this many snapshots, so the player runs for about five seconds. */
const FRAMES = 300

/**
 * Tabular distributional TD on the ledge walk: the learnt return distributions of the two start actions, as CDFs,
 * against the exact ones, scrubbed over episodes with the player.
 */
export function ReturnDistribution() {
  const t = useTokens()
  const { values, set } = useParams({
    representation: 'quantile' as Representation,
    size: DEFAULTS.quantile.size,
    slip: 0.07,
    alpha: DEFAULTS.quantile.alpha,
    episodes: 3000,
    seed: 1,
  })
  const { representation, size, slip, alpha, episodes, seed } = values
  const trace = useMemo(
    () =>
      learnReturns({
        representation,
        size,
        slip,
        alpha,
        episodes,
        seed,
        every: Math.max(1, Math.round(episodes / FRAMES)),
      }),
    [representation, size, slip, alpha, episodes, seed],
  )
  const frames = trace.ledge.length
  const play = usePlayback(frames, { fps: 60 })
  const { pause, seek } = play
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const k = Math.min(play.frame, frames - 1)

  const exact = useMemo(() => exactReturns(slip), [slip])
  const learnt = useMemo(
    () => ({
      ledge: asDiscrete(trace.ledge[k] ?? [], trace.support),
      detour: asDiscrete(trace.detour[k] ?? [], trace.support),
    }),
    [trace, k],
  )

  const build = useCallback(
    (fig: Figure) => {
      const exactLedge = cdfSteps(exact.ledge.values, exact.ledge.probabilities, V_MIN, V_MAX)
      const exactDetour = cdfSteps(exact.detour.values, exact.detour.probabilities, V_MIN, V_MAX)
      const ledge = cdfSteps(learnt.ledge.values, learnt.ledge.probabilities, V_MIN, V_MAX)
      const detour = cdfSteps(learnt.detour.values, learnt.detour.probabilities, V_MIN, V_MAX)
      const levels = quantileLevels(size)
      return cartesian(
        [
          lines([
            { name: 'exact: ledge', x: exactLedge.x, y: exactLedge.y, colour: t.tab0, dash: 'dashed', width: 1 },
            { name: 'exact: detour', x: exactDetour.x, y: exactDetour.y, colour: t.tab1, dash: 'dashed', width: 1 },
            { name: 'learnt: ledge', x: ledge.x, y: ledge.y, colour: t.tab0, width: 2 },
            { name: 'learnt: detour', x: detour.x, y: detour.y, colour: t.tab1, width: 2 },
          ]),
          ...(representation === 'quantile'
            ? [
                points([
                  {
                    name: 'ledge quantiles at levels $(2i - 1)/2N$',
                    x: [...learnt.ledge.values].sort((a, b) => a - b),
                    y: levels.slice(0, learnt.ledge.values.length),
                    colour: t.tab0,
                    size: 5,
                  },
                ]),
              ]
            : []),
          points([
            {
              name: 'exact means',
              x: [meanOf(exact.ledge), meanOf(exact.detour)],
              y: [0, 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'return from the start', limits: [V_MIN, V_MAX] },
          y: { label: 'cumulative probability', limits: [-0.03, 1.03] },
        },
      )
    },
    [exact, learnt, representation, size, t],
  )

  // Every fall returns at most −10 and the safe walk returns 7, so the fall probability is the CDF at 0.
  const fall = exact.ledge.cdf(0)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning return distributions on the ledge walk"
      caption={`From the start, the ledge reaches the goal in 3 steps and the detour in 7. Every step pays −1 and reaching the goal pays 10, so the detour always returns 3 and a safe ledge walk returns 7. Each ledge step slips with probability $p$, which ends the walk with reward −10, so the ledge returns −10, −11 or −12 when it slips. Episodes pick the ledge or the detour at random and the learner updates the return distribution of every state-action pair from each transition, bootstrapping from the next pair's distribution. The plot shows cumulative distribution functions of the return from the start, learnt (solid) against exact (dashed), for the ledge (blue) and the detour (orange); the ink diamonds are the exact means. Quantile TD moves $N$ quantiles, drawn for the ledge as dots at heights $(2i - 1)/2N$, towards the matching quantiles of the targets. Categorical TD keeps probabilities on $N$ evenly spaced atoms from ${V_MIN} to ${V_MAX} and projects each target onto them, which smears point masses that fall between atoms. At $p = 0.07$ the ledge has the higher mean although one walk in five along it ends in a fall; at $p$ above about 0.08 the detour has the higher mean. Use the player to watch the distributions form.`}
      controls={
        <>
          <Choice
            label="representation"
            value={representation}
            options={REPRESENTATIONS}
            onChange={(v) => set({ representation: v, ...DEFAULTS[v] })}
            width="auto"
          />
          <NumberField
            label={representation === 'quantile' ? 'quantiles $N$' : 'atoms $N$'}
            value={size}
            onChange={(v) => set({ size: v })}
            min={2}
            max={51}
            step={1}
            integer
            ladder={representation === 'quantile' ? [10, 20, 50] : [11, 26, 51]}
          />
          <NumberField
            label="slip probability $p$"
            value={slip}
            onChange={(v) => set({ slip: v })}
            min={0}
            max={0.3}
            step={0.01}
            ladder={[0.03, 0.07, 0.15]}
          />
          <NumberField
            label="step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.005}
            max={1}
            step={0.005}
            ladder={representation === 'quantile' ? [0.1, 0.3, 0.5] : [0.01, 0.03, 0.1]}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={100}
            max={20000}
            step={100}
            integer
            ladder={[1000, 3000, 10000]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          <div className="w-full">
            <Player controller={play} stamp={(i) => `after episode ${trace.episodes[Math.min(i, frames - 1)] ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'episodes learnt from', value: String(trace.episodes[k] ?? 0) },
        {
          label: 'ledge: learnt mean, exact mean, chance of a fall',
          value: `${formatNumber(meanOf(learnt.ledge))}, ${formatNumber(meanOf(exact.ledge))}, ${formatNumber(fall)}`,
        },
        {
          label: 'detour: learnt mean, exact mean',
          value: `${formatNumber(meanOf(learnt.detour))}, ${formatNumber(meanOf(exact.detour))}`,
        },
        {
          label: '1-Wasserstein distance to exact (ledge)',
          value: formatNumber(
            item(
              wasserstein1d(learnt.ledge.values, exact.ledge.values, {
                uWeights: learnt.ledge.probabilities,
                vWeights: exact.ledge.probabilities,
              }),
            ),
          ),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
