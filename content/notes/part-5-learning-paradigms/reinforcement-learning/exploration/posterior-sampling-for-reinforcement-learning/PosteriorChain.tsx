import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { learnerColour, useLastResult } from '../_shared/figure'
import { type ChainInput, type ChainStudy, LEARNER_LABELS, type Learner, psrlTrace } from '../_shared/river-study'

const LEARNERS: Learner[] = ['epsilon-greedy', 'count-bonus', 'ucb-vi', 'psrl']
/** Episodes of the single PSRL run the player steps through. */
const TRACE_EPISODES = 60

/**
 * PSRL on RiverSwim. Left: mean cumulative regret of PSRL, UCB-VI, count-bonus and ε-greedy Q-learning
 * (`../_shared/river-study`, in the stage worker). Right: one PSRL run episode by episode: for each state, the
 * posterior of the probability that swimming right advances (mean ± one standard deviation), the value drawn for the
 * episode, the true value, and the first action of the sampled MDP's optimal policy.
 */
export function PosteriorChain() {
  const t = useTokens()
  const { values, set } = useParams({ n: 6, horizon: 20, prior: 0.2, episodes: 200, repeats: 8, seed: 1 })
  const { n, horizon, prior, episodes, repeats, seed } = values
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
          m: 3,
          scale: 0.05,
          beta: 1,
          epsilon: 0.1,
          prior,
        }),
      }),
    ],
    [n, horizon, prior, episodes, repeats, seed],
  )
  const job = useJob<ChainStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'

  const trace = useMemo(
    () => psrlTrace({ n, horizon, episodes: TRACE_EPISODES, seed, prior }),
    [n, horizon, seed, prior],
  )
  const walk = usePlayback(trace.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const ep = trace[Math.min(walk.frame, trace.length - 1)]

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

  const buildTrace = useCallback(
    (fig: Figure) => {
      const states = ep.mean.map((_, s) => s)
      const truth = states.map((s) => (s === 0 ? 0.4 : s === n - 1 ? 0.6 : 0.35))
      const whiskers = { x: [] as number[], y: [] as number[] }
      states.forEach((s) => {
        whiskers.x.push(s, s, Number.NaN)
        whiskers.y.push(Math.max(0, ep.mean[s] - ep.sd[s]), Math.min(1, ep.mean[s] + ep.sd[s]), Number.NaN)
      })
      return cartesian(
        [
          lines([
            { name: 'true probability', x: states, y: truth, colour: t.muted, width: 1, dash: 'dashed' },
            {
              name: 'posterior mean $\\pm$ sd',
              x: whiskers.x,
              y: whiskers.y,
              colour: learnerColour(t, 'psrl'),
              width: 3,
            },
          ]),
          points([
            { name: 'posterior mean', x: states, y: ep.mean, colour: learnerColour(t, 'psrl'), size: 7 },
            { name: 'sampled for this episode', x: states, y: ep.sampled, colour: t.fg, symbol: 'diamond', size: 10 },
            {
              name: 'sampled policy',
              x: states,
              y: states.map(() => 1.08),
              labels: ep.policy.map((a) => (a === 1 ? '→' : '←')),
              labelPosition: 'inside',
              labelColour: t.fg,
              labelWeight: 'bold',
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'state (0 = left bank)', limits: [-0.5, n - 0.5] as [number, number], ticks: { interval: 1 } },
          y: { label: 'P(swim right advances)', limits: [0, 1.15] as [number, number] },
          legend: false,
        },
      )
    },
    [ep, n, t],
  )

  const final = (learner: Learner) => {
    const r = study?.results[learner]
    return r ? formatNumber(r.regret[r.regret.length - 1]) : '–'
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Posterior sampling on RiverSwim"
      caption={`Left: cumulative regret over ${episodes} episodes of $H = ${horizon}$ steps, averaged over ${repeats} runs, on RiverSwim with ${n} states. PSRL draws each transition distribution from a Dirichlet posterior with prior weight $\\alpha_0$ on every next state and each mean reward from a Gaussian posterior, then follows the drawn MDP's optimal policy for the whole episode. UCB-VI uses the bonus scale $c = 0.05$, the count-bonus learner is one-step Q-learning with $1/\\sqrt{N(s, a)}$ added to each reward and every value started at $1/(1 - \\gamma) = 20$, and $\\varepsilon$-greedy uses $\\varepsilon = 0.1$. Right: one PSRL run, episode by episode with the player. Dots and bars are the posterior mean and standard deviation of the probability that swimming right advances (at the right bank: that it stays there); diamonds are the values drawn for the episode; the dashed line is the truth; the arrows are the sampled policy's first action in each state. Early draws scatter widely, so some episodes swim right all the way and others rest on the left bank; as the counts grow the draws close in on the truth and every episode swims right. A large $\\alpha_0$ spreads prior mass over every state as a possible next state and slows learning.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="Dirichlet prior $\alpha_0$"
              value={prior}
              onChange={(v) => set({ prior: v })}
              min={0.01}
              max={5}
              step={0.01}
              ladder={[0.05, 0.2, 1]}
            />
            <NumberField
              label="states $n$"
              value={n}
              onChange={(v) => set({ n: v })}
              min={3}
              max={12}
              step={1}
              integer
            />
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
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={99}
              step={1}
              integer
            />
            <span className="text-xs text-muted-foreground">
              {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
            </span>
          </div>
          <Player controller={walk} stamp={(k) => `episode ${k + 1} of ${trace.length}`} />
        </div>
      }
      readouts={[
        ...LEARNERS.map((learner) => ({ label: `final regret, ${LEARNER_LABELS[learner]}`, value: final(learner) })),
        { label: 'sampled reward at the right bank', value: formatNumber(ep.bankReward) },
        { label: 'return of this episode', value: formatNumber(ep.ret) },
        { label: 'tries of swimming right per state', value: ep.tries.join(' / ') },
      ]}
      playback={walk}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildRegret} style={{ opacity: running ? 0.6 : 1 }} />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildTrace} />
      </div>
    </FigureFrame>
  )
}
