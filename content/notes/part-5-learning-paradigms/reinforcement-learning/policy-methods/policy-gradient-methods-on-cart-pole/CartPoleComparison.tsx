import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  type JobStage,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { episodeCurve } from 'omai-engine/rl'
import { meanCurve, type Run } from '../_shared/learning-curves'
import type { CartPoleInput, Method } from './cart-pole-runs.stage'

const METHODS: readonly { key: Method; label: string }[] = [
  { key: 'reinforce', label: 'REINFORCE' },
  { key: 'baseline', label: 'REINFORCE with baseline' },
  { key: 'a2c', label: 'A2C' },
  { key: 'ppo', label: 'PPO' },
]
const BINS = 30
type Runs = Partial<Record<Method, Run[]>>
const EMPTY: Runs = {}

/**
 * REINFORCE, REINFORCE with a value baseline, A2C and PPO on cart-pole over several seeds, trained in the stage worker
 * one method at a time: the mean episode return against environment steps with a 95% bootstrap band over seeds.
 */
export function CartPoleComparison() {
  const t = useTokens()
  const { values, set } = useParams({
    steps: 15000,
    seeds: 3,
    seed: 1,
    reinforce: true as boolean,
    baseline: true as boolean,
    a2c: true as boolean,
    ppo: true as boolean,
    eachSeed: false as boolean,
  })
  const { steps, seeds, seed } = values
  const colour: Record<Method, string> = useMemo(
    () => ({ reinforce: t.tab1, baseline: t.tab2, a2c: t.tab4, ppo: t.tab0 }),
    [t],
  )
  const settings = `${steps}/${seeds}/${seed}`
  // The runs finished so far, for the settings they were trained with.
  const [shown, setShown] = useState<{ settings: string; runs: Runs }>({ settings, runs: EMPTY })
  const stages = useMemo(
    () =>
      METHODS.map(({ key }): JobStage => {
        const block = contentStage<Runs | undefined, Run[]>({
          name: `training ${key}`,
          module: 'policy-gradient-methods-on-cart-pole/cart-pole-runs',
          fn: 'cartPoleRuns',
          input: (): CartPoleInput => ({ method: key, steps, seeds, firstSeed: seed }),
        })
        return {
          name: block.name,
          // PPO's epochs make it the slowest, A2C's frequent updates next.
          weight: key === 'ppo' ? 4 : key === 'a2c' ? 3 : 1,
          run: async (prev: Runs | undefined, ctx) => {
            const runs = await block.run(prev, ctx)
            const next: Runs = { ...(prev ?? EMPTY), [key]: runs }
            if (!ctx.cancelled()) setShown({ settings: `${steps}/${seeds}/${seed}`, runs: next })
            return next
          },
        }
      }),
    [steps, seeds, seed],
  )
  const job = useJob<Runs>({ stages, inputs: [stages] })
  const running = job.phase === 'running'
  const fresh = shown.settings === settings
  const shownSteps = Number(shown.settings.split('/')[0])

  const curves = useMemo(
    () =>
      METHODS.map(({ key, label }) => {
        const runs = shown.runs[key] ?? []
        return { key, label, runs, mean: meanCurve(runs, shownSteps, BINS, 0) }
      }),
    [shown, shownSteps],
  )
  const visible = curves.filter((c) => values[c.key] && c.mean.x.length > 0)
  /** One seed's binned curve on the shared grid. */
  const binned = useCallback(
    (r: Run) => episodeCurve(r.endSteps, r.returns, { steps: shownSteps, bins: BINS }),
    [shownSteps],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(visible.length === 0
            ? []
            : [
                band(
                  visible.map((c) => ({
                    name: `${c.label}, 95% interval`,
                    x: c.mean.x,
                    lower: c.mean.lower,
                    upper: c.mean.upper,
                    colour: colour[c.key],
                    opacity: 0.15,
                  })),
                ),
              ]),
          ...(values.eachSeed && visible.length > 0
            ? [
                lines(
                  visible.flatMap((c) =>
                    c.runs.map((r) => {
                      const curve = binned(r)
                      return {
                        name: `${c.label}, seed ${r.seed}`,
                        x: curve.x,
                        y: curve.values,
                        colour: colour[c.key],
                        width: 0.8,
                        opacity: 0.5,
                      }
                    }),
                  ),
                ),
              ]
            : []),
          ...(visible.length === 0
            ? []
            : [
                lines(
                  visible.map((c) => ({
                    name: c.label,
                    x: c.mean.x,
                    y: c.mean.value,
                    colour: colour[c.key],
                    width: 2.5,
                  })),
                ),
              ]),
        ],
        {
          figure: fig,
          x: { label: 'environment steps', limits: [0, shownSteps] },
          y: { label: 'episode return (mean over seeds)', limits: [0, 500] },
        },
      ),
    [visible, values.eachSeed, binned, shownSteps, colour],
  )

  const final = (key: Method) => {
    const c = curves.find((x) => x.key === key)
    if (!c || c.runs.length === 0) return running ? 'training…' : '–'
    const last = c.runs.map((r) => binned(r).values[BINS - 1])
    return `${formatNumber(last.reduce((a, b) => a + b, 0) / last.length)} (seeds: ${last.map((v) => formatNumber(Math.round(v))).join(', ')})`
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Policy-gradient methods on cart-pole"
      caption={`Four methods train the same policy network, one hidden layer of 32 tanh units, on CartPole-v1 in the site worker, one method after another (${running ? `training: ${Math.round(job.progress * 100)}%` : 'done'}). REINFORCE updates after every episode with Adam at a learning rate of 0.01, without a baseline and with a learned value baseline. A2C takes an RMSprop step every 5 steps at 0.007 with bootstrapped 5-step advantages. PPO collects 256 steps, then runs 10 epochs of minibatches of 64 with Adam at 0.003, clip range 0.2 and GAE with λ = 0.95. Each curve is the mean over seeds of the episode returns, averaged in 30 bins of environment steps; the band is a 95% bootstrap interval of that mean. An episode ends when the pole falls or after 500 steps, so 500 is the most an episode can return. With the defaults (3 seeds, 15,000 steps), PPO ends at 500 on every seed, the baseline lifts REINFORCE from about 140 to about 460, and A2C varies most between seeds.`}
      controls={
        <>
          <NumberField
            label="environment steps per run"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={2000}
            max={60000}
            integer
            ladder={[5000, 10000, 15000, 30000, 60000]}
          />
          <NumberField
            label="seeds"
            value={seeds}
            onChange={(v) => set({ seeds: v })}
            min={1}
            max={10}
            integer
            ladder={[1, 3, 5, 10]}
          />
          <NumberField
            label="first seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
          {METHODS.map(({ key, label }) => (
            <Toggle
              key={key}
              label={label}
              value={values[key]}
              onChange={(v) => set({ [key]: v } as Partial<typeof values>)}
            />
          ))}
          <Toggle label="show each seed" value={values.eachSeed} onChange={(v) => set({ eachSeed: v })} />
        </>
      }
      readouts={METHODS.map(({ key, label }) => ({ label: `${label}, last bin`, value: final(key) }))}
    >
      <div style={{ opacity: running || !fresh ? 0.6 : 1 }}>
        <ResponsiveChart aspect={720 / 340} build={build} />
      </div>
    </FigureFrame>
  )
}
