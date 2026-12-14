import { useCallback, useMemo } from 'react'
import { bars, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { learnerColour, useLastResult } from '../_shared/figure'
import { type ChainInput, type ChainStudy, LEARNER_LABELS, type Learner } from '../_shared/river-study'

const LEARNERS: Learner[] = ['epsilon-greedy', 'optimistic-q', 'r-max', 'ucb-vi']

/**
 * R-max and UCB-VI against ε-greedy and optimistically initialised Q-learning on RiverSwim (`../_shared/river-study`,
 * in the stage worker): mean cumulative regret per episode, and the share of time steps each learner spent in each state.
 */
export function OptimisticChain() {
  const t = useTokens()
  const { values, set } = useParams({ n: 6, horizon: 20, m: 3, scale: 0.05, episodes: 200, repeats: 8, seed: 1 })
  const { n, horizon, m, scale, episodes, repeats, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, ChainStudy>({
        name: 'training',
        module: 'exploration/_shared/river',
        fn: 'chainStudy',
        input: (): ChainInput => ({
          n,
          horizon,
          episodes,
          repeats,
          seed,
          learners: LEARNERS,
          m,
          scale,
          beta: 1,
          epsilon: 0.1,
          prior: 0.2,
        }),
      }),
    ],
    [n, horizon, m, scale, episodes, repeats, seed],
  )
  const job = useJob<ChainStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'

  const buildRegret = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: 'episode', limits: [1, Math.max(2, episodes)] as [number, number] },
        y: { label: 'cumulative regret' },
      }
      if (!study) return cartesian([], axes)
      return cartesian(
        [
          lines(
            LEARNERS.flatMap((learner) => {
              const r = study.results[learner]
              if (!r) return []
              return [
                {
                  name: LEARNER_LABELS[learner],
                  x: r.regret.map((_, i) => i + 1),
                  y: r.regret,
                  colour: learnerColour(t, learner),
                  width: 2,
                },
              ]
            }),
          ),
        ],
        axes,
      )
    },
    [study, episodes, t],
  )

  const buildVisits = useCallback(
    (fig: Figure) => {
      const categories = Array.from({ length: n }, (_, s) => String(s))
      const groups = study
        ? LEARNERS.flatMap((learner) => {
            const r = study.results[learner]
            if (!r || r.visits.length !== n) return []
            const total = r.visits.reduce((a, b) => a + b, 0) || 1
            return [
              {
                name: LEARNER_LABELS[learner],
                values: r.visits.map((v) => v / total),
                colour: learnerColour(t, learner),
              },
            ]
          })
        : []
      if (groups.length === 0)
        return cartesian([], { figure: fig, x: { label: 'state' }, y: { label: 'share of steps' } })
      return cartesian([bars(categories, groups)], {
        figure: fig,
        x: { label: 'state (0 = left bank)' },
        y: { label: 'share of steps', limits: [0, 1] },
        legend: false,
      })
    },
    [study, n, t],
  )

  const final = (learner: Learner) => {
    const r = study?.results[learner]
    return r ? formatNumber(r.regret[r.regret.length - 1]) : '–'
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Optimism on RiverSwim"
      caption={`RiverSwim with ${n} states: swimming left always succeeds and pays 0.005 at the left bank; swimming right advances with probability 0.35 and pays 1 at the right bank. Every episode starts at the left bank and lasts $H$ steps. Regret is the optimal expected $H$-step return minus the return collected, summed over episodes and averaged over ${repeats} runs. $\\varepsilon$-greedy Q-learning ($\\varepsilon = 0.1$) settles for the left bank. Q-learning with every value initialised at $1/(1 - \\gamma) = 20$ explores, but slowly. R-max treats a state-action pair as unknown until it has been tried $m$ times, and plans in a model where unknown pairs pay 1 on every step. UCB-VI adds the bonus $cH/\\sqrt{N(s, a)}$ to each estimated reward. With $m = 1$ a single unlucky try marks swimming right as useless and R-max stops exploring; with large $m$ it explores longer than it needs to. A UCB-VI bonus scale $c$ above about 0.3 keeps it exploring for the whole run. Left: cumulative regret. Right: the share of all time steps each learner spent in each state.`}
      controls={
        <>
          <NumberField
            label="visit threshold $m$ (R-max)"
            value={m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[1, 3, 10, 30]}
          />
          <NumberField
            label="bonus scale $c$ (UCB-VI)"
            value={scale}
            onChange={(v) => set({ scale: v })}
            min={0}
            max={2}
            step={0.01}
            ladder={[0.01, 0.05, 0.3, 1]}
          />
          <NumberField label="states $n$" value={n} onChange={(v) => set({ n: v })} min={3} max={12} step={1} integer />
          <NumberField
            label="episode length $H$"
            value={horizon}
            onChange={(v) => set({ horizon: v })}
            min={5}
            max={60}
            step={1}
            integer
            ladder={[10, 20, 40]}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[100, 200, 500]}
          />
          <NumberField
            label="runs"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 8, 20]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <span className="text-xs text-muted-foreground">
            {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
          </span>
        </>
      }
      readouts={[
        { label: 'optimal $H$-step return', value: study ? formatNumber(study.optimal) : '–' },
        ...LEARNERS.map((learner) => ({ label: `final regret, ${LEARNER_LABELS[learner]}`, value: final(learner) })),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]" style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildRegret} />
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildVisits} />
      </div>
    </FigureFrame>
  )
}
