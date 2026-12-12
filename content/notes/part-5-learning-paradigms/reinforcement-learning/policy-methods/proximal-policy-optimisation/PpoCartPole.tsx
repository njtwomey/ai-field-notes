import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { PpoCartPole as PpoResult, PpoCartPoleInput } from './ppo-cart-pole.stage'

/** The smallest KL drawn on the log axis. */
const FLOOR = 1e-5

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** PPO on cart-pole in the worker: episode returns and the KL divergence of each update, with and without clipping. */
export function PpoCartPole() {
  const t = useTokens()
  const { values, set } = useParams({
    clipRange: 0.2,
    epochs: 10,
    learningRate: 0.003,
    steps: 15000,
    seed: 1,
    compare: false as boolean,
  })
  const input: PpoCartPoleInput = useMemo(() => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, PpoResult>({
        name: 'training',
        module: 'proximal-policy-optimisation/ppo-cart-pole',
        fn: 'ppoCartPole',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<PpoResult>({ stages, inputs: [input] })
  const result = useLastResult<PpoResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const runs = result?.runs ?? []

  const buildReturns = useCallback(
    (fig: Figure) =>
      cartesian(
        runs.length === 0
          ? []
          : [
              lines(
                runs.map((r) => ({
                  name: `return, ${r.label}`,
                  x: r.endSteps,
                  y: r.returns,
                  colour: r.label === 'clipped' ? t.tab0 : t.tab1,
                  width: 1.5,
                })),
              ),
            ],
        {
          figure: fig,
          x: { label: 'environment steps', limits: [0, values.steps] },
          y: { label: 'episode return', limits: [0, 500] },
        },
      ),
    [runs, values.steps, t],
  )
  const buildKl = useCallback(
    (fig: Figure) =>
      cartesian(
        runs.length === 0
          ? []
          : [
              lines(
                runs.map((r) => ({
                  name: `KL per update, ${r.label}`,
                  x: r.updateSteps,
                  y: r.approxKl.map((k) => Math.max(k, FLOOR)),
                  colour: r.label === 'clipped' ? t.tab0 : t.tab1,
                  markers: true,
                })),
              ),
            ],
        {
          figure: fig,
          x: { label: 'environment steps', limits: [0, values.steps] },
          y: { label: 'approximate KL of the update', scale: 'log', limits: [FLOOR, 10] },
        },
      ),
    [runs, values.steps, t],
  )

  const summary = (label: string) => {
    const r = runs.find((x) => x.label === label)
    if (!r || r.returns.length === 0) return '–'
    const tail = r.returns.slice(-10)
    const mean = tail.reduce((a, b) => a + b, 0) / tail.length
    return `${formatNumber(mean)} (largest KL ${formatNumber(Math.max(...r.approxKl))})`
  }
  const running = job.phase === 'running'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="PPO on cart-pole, with and without clipping"
      caption="omai's PPO trains a policy and value network of 32 hidden units on CartPole-v1 in the site worker: rollouts of 256 steps, minibatches of 64, GAE with λ = 0.95, Adam, and the number of epochs and the clip range set below. An episode ends when the pole falls or after 500 steps, so 500 is the most an episode can return. Left: the return of every episode. Right: the approximate KL divergence between the policy before and after each update, on a log scale. Switch on the comparison to train the same agent with clipping turned off. With 10 epochs and a learning rate of 0.003, the unclipped run makes updates with KL divergences above 0.1 and its returns collapse, while the clipped run keeps each update near 0.01 and reaches 500. With one epoch, clipping hardly matters."
      controls={
        <>
          <NumberField
            label="clip range ε"
            value={values.clipRange}
            onChange={(v) => set({ clipRange: v })}
            min={0.02}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.2, 0.3, 0.5]}
          />
          <NumberField
            label="epochs per update"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={30}
            integer
            ladder={[1, 3, 5, 10, 20]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.0001}
            max={0.03}
            log
            ladder={[0.0003, 0.001, 0.003, 0.01]}
          />
          <NumberField
            label="environment steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={2000}
            max={60000}
            integer
            ladder={[5000, 10000, 15000, 30000, 60000]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
          <Toggle label="also train without clipping" value={values.compare} onChange={(v) => set({ compare: v })} />
        </>
      }
      readouts={[
        { label: 'mean of the last 10 returns, clipped', value: summary('clipped') },
        { label: 'mean of the last 10 returns, not clipped', value: values.compare ? summary('not clipped') : '–' },
        { label: 'status', value: running ? 'training…' : result ? 'done' : 'starting' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2" style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart aspect={1.1} build={buildReturns} />
        <ResponsiveChart aspect={1.1} build={buildKl} />
      </div>
    </FigureFrame>
  )
}
