import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { EPSILON, GAMMA, type HerInput, type HerShown, type HerStudy } from '../_shared/bit-flip'
import { blockMeans, useLastResult } from '../_shared/figure'

const BLOCK = 25

/** Mean weight of flipping a bit that differs from the goal, and of flipping one that already matches it. */
function weightSplit(w: readonly number[] | undefined): string {
  if (!w || w.length === 0) return '–'
  let differ = 0
  let match = 0
  for (let a = 0; a < w.length / 4; a++) {
    differ += ((w[a * 4 + 1] ?? 0) + (w[a * 4 + 2] ?? 0)) / 2
    match += ((w[a * 4] ?? 0) + (w[a * 4 + 3] ?? 0)) / 2
  }
  const n = w.length / 4
  return `${formatNumber(differ / n)} vs ${formatNumber(match / n)}`
}

/**
 * Goal-conditioned Q-learning on bit flipping with no relabelling, with the final state as the relabelled goal, and
 * with four future states per step (`../_shared/bit-flip`, omai `goalConditionedQ`, in the stage worker): the fraction
 * of training episodes that reach their goal.
 */
export function HindsightBitFlip() {
  const t = useTokens()
  const { values, set } = useParams({ n: 10, episodes: 1000, alpha: 0.02, runs: 3, seed: 1 })
  const { n, episodes, alpha, runs, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, HerStudy>({
        name: 'training',
        module: 'hierarchical-and-goal-conditioned/_shared/her',
        fn: 'herStudy',
        input: (): HerInput => ({ n, episodes, alpha, runs, seed }),
      }),
    ],
    [n, episodes, alpha, runs, seed],
  )
  const job = useJob<HerStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'

  const build = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: 'training episode', limits: [1, Math.max(2, episodes)] as [number, number] },
        y: { label: 'episodes that reach the goal', limits: [0, 1] as [number, number] },
      }
      if (!study) return cartesian([], axes)
      const curve = (v: readonly number[]) => {
        const y = blockMeans(v, BLOCK)
        return { x: y.map((_, i) => i * BLOCK + (BLOCK + 1) / 2), y }
      }
      return cartesian(
        [
          lines([
            { name: 'no relabelling', ...curve(study.success.none), colour: t.tab0 },
            { name: 'hindsight: final state', ...curve(study.success.final), colour: t.tab1 },
            { name: 'hindsight: 4 future states', ...curve(study.success.future), colour: t.tab2 },
          ]),
        ],
        axes,
      )
    },
    [study, episodes, t],
  )

  const lastRate = (k: HerShown) => {
    const v = study?.success[k]
    if (!v || v.length === 0) return '–'
    const tail = v.slice(-100)
    return `${Math.round((100 * tail.reduce((a, b) => a + b, 0)) / tail.length)}%`
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hindsight relabelling on bit flipping"
      caption={`Each episode draws $n$ start bits and $n$ goal bits; an action flips one bit; every step pays −1 until the bits equal the goal (reward 0, end of episode), and the episode is cut off after $n$ steps. The agent learns one linear Q-function for all goals: its features pair each action's bit with the same bit of the goal, and it acts $\\varepsilon$-greedily ($\\varepsilon = ${EPSILON}$, $\\gamma = ${GAMMA}$). After each episode it replays the episode's transitions with goals it actually reached: none, the final state, or four states reached later in the episode. The curves are the fraction of training episodes that reach their goal, averaged over ${runs} runs and over blocks of ${BLOCK} episodes. Without relabelling, a random walk of $n$ flips almost never matches all $n$ bits once $n$ reaches about 8, so every reward is −1 and the values cannot tell a useful flip from a useless one.`}
      controls={
        <>
          <NumberField
            label="bits $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={30}
            step={1}
            integer
            ladder={[5, 10, 15, 20]}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={100}
            max={3000}
            step={100}
            integer
            ladder={[500, 1000, 2000]}
          />
          <NumberField
            label="step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.001}
            max={0.5}
            step={0.001}
            ladder={[0.01, 0.02, 0.05, 0.1]}
          />
          <NumberField
            label="runs"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[1, 3, 5]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <span className="text-xs text-muted-foreground">
            {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
          </span>
        </>
      }
      readouts={[
        {
          label: 'success in the last 100 episodes: none / final / future',
          value: [lastRate('none'), lastRate('final'), lastRate('future')].join(' / '),
        },
        {
          label: 'weight of flipping a differing bit vs a matching bit (future, first run)',
          value: weightSplit(study?.weights.future),
        },
      ]}
    >
      <div style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart aspect={720 / 300} build={build} />
      </div>
    </FigureFrame>
  )
}
