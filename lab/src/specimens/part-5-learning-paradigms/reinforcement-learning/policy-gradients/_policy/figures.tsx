/**
 * Policy-gradient agents on the gym, on omai-engine: REINFORCE with a learned baseline, A2C and PPO (`reinforce`,
 * `a2c`, `ppo`) on the cart-pole and DDPG (`ddpg`) on the pendulum's continuous torque, all trained in a worker by
 * the shared gym trainer (classic-control-environments/_gym), and offline Q-learning from logged transitions with and
 * without CQL's conservative term (./offline-run.ts in ./offline.worker.ts).
 */
import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  Choice,
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import type { GymSetup } from '@lab/specimens/part-3-data/environments/classic-control-environments/_gym/gym-run'
import {
  GymTrainer,
  useTrainingRun,
} from '@lab/specimens/part-3-data/environments/classic-control-environments/_gym/trainer'
import { CHECKPOINTS, type OfflineCheckpoint, type OfflineRun, type OfflineSettings } from './offline-run'

const fmt = (v: number | undefined) =>
  v === undefined || !Number.isFinite(v) ? '—' : formatValue(Number(v.toPrecision(3)))

type AgentKey = 'reinforce' | 'a2c' | 'ppo'
const AGENTS: { value: AgentKey; label: string }[] = [
  { value: 'reinforce', label: 'REINFORCE with baseline' },
  { value: 'a2c', label: 'A2C' },
  { value: 'ppo', label: 'PPO (clipped)' },
]
const LABEL: Record<AgentKey, string> = { reinforce: 'REINFORCE with baseline', a2c: 'A2C', ppo: 'PPO (clipped)' }
const RATE: Record<AgentKey, number> = { reinforce: 3e-3, a2c: 1e-3, ppo: 3e-4 }

// ── 1 · On-policy agents on the cart-pole ───────────────────────────────────────────────────────────────────────────

export function PolicyGradientCartPole() {
  const { values, set } = useParams({
    agent: 'reinforce' as AgentKey,
    learningRate: 3e-3,
    width: 64,
    nSteps: 16,
    entropy: 0.01,
    horizon: 512,
    epochs: 10,
    clipRange: 0.2,
  })
  const { agent, learningRate, width, nSteps, entropy, horizon, epochs, clipRange } = values
  const run = useTrainingRun({ budget: 'steps', episodes: 200, steps: 20_000 })
  const setup: GymSetup = useMemo(() => {
    const hidden = [width, width]
    return {
      env: { kind: 'cartPole', jitter: 0.05 },
      agent:
        agent === 'a2c'
          ? { kind: 'a2c', learningRate, hidden, nSteps, entCoef: entropy }
          : agent === 'ppo'
            ? { kind: 'ppo', learningRate, hidden, nSteps: horizon, nEpochs: epochs, clipRange }
            : { kind: 'reinforce', learningRate, hidden },
    }
  }, [agent, learningRate, width, nSteps, entropy, horizon, epochs, clipRange])
  const scalars =
    agent === 'ppo'
      ? [
          { key: 'entropy', label: 'entropy' },
          { key: 'clipFraction', label: 'clip fraction' },
          { key: 'approxKl', label: 'approx KL' },
        ]
      : [
          { key: 'policyLoss', label: 'policy loss' },
          { key: 'valueLoss', label: 'value loss' },
          { key: 'entropy', label: 'entropy' },
        ]
  return (
    <GymTrainer
      title="Policy gradients on the cart-pole"
      purpose="A softmax policy network is pushed along the gradient of expected return, log π(a|o) weighted by an advantage: REINFORCE uses whole-episode returns minus a learned baseline, A2C bootstrapped n-step returns, and PPO reuses each rollout for several epochs while clipping how far the action probabilities may move."
      setup={setup}
      run={run}
      runTitle="2 · training run"
      fps={120}
      scalars={scalars}
      actions={<span className="text-xs opacity-70">suggested learning rate: {RATE[agent]}</span>}
      controls={
        <ControlPanel title="1 · agent" columns={4}>
          <Choice label="agent" value={agent} options={AGENTS} onChange={(v) => set({ agent: v })} />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-5}
            max={1}
            log
            ladder={[3e-4, 1e-3, 3e-3, 1e-2]}
          />
          <NumberField
            label="hidden width (2 layers)"
            value={width}
            onChange={(v) => set({ width: v })}
            min={4}
            max={512}
            integer
            ladder={[16, 32, 64, 128]}
          />
          {agent === 'a2c' && (
            <>
              <NumberField
                label="A2C steps per update"
                value={nSteps}
                onChange={(v) => set({ nSteps: v })}
                min={1}
                max={2048}
                integer
                ladder={[5, 16, 64]}
              />
              <NumberField
                label="entropy bonus"
                value={entropy}
                onChange={(v) => set({ entropy: v })}
                min={0}
                max={1}
                ladder={[0, 0.001, 0.01, 0.05]}
              />
            </>
          )}
          {agent === 'ppo' && (
            <>
              <NumberField
                label="PPO steps per rollout"
                value={horizon}
                onChange={(v) => set({ horizon: v })}
                min={16}
                max={8192}
                integer
                ladder={[128, 512, 2048]}
              />
              <NumberField
                label="PPO epochs"
                value={epochs}
                onChange={(v) => set({ epochs: v })}
                min={1}
                max={50}
                integer
                ladder={[1, 4, 10]}
              />
              <NumberField
                label="PPO clip ε"
                value={clipRange}
                onChange={(v) => set({ clipRange: v })}
                min={0.01}
                max={1}
                ladder={[0.1, 0.2, 0.3]}
              />
            </>
          )}
        </ControlPanel>
      }
      caption={`omai cartPole and ${LABEL[agent]} (omai ${agent}: policy and value networks 4 → ${width} → ${width} → 2 and → 1, tanh, Adam at ${learningRate}). REINFORCE updates once per episode; A2C every ${nSteps} steps; PPO every ${horizon} steps with ${epochs} epochs of minibatches of 64, GAE λ = 0.95. Drag the line on the learning curve to pick an episode, then replay it or evaluate the greedy policy as it stood after it. The scalars are the agent's values at each episode's end; the clip fraction is the share of PPO's minibatch rows whose probability ratio left [1 − ε, 1 + ε].`}
    />
  )
}

// ── 2 · DDPG on the pendulum ────────────────────────────────────────────────────────────────────────────────────────

export function DdpgPendulum() {
  const { values, set } = useParams({
    actorLearningRate: 1e-3,
    criticLearningRate: 1e-3,
    noise: 0.1,
    warmup: 1000,
    theta0: Math.PI,
  })
  const { actorLearningRate, criticLearningRate, noise, warmup, theta0 } = values
  const run = useTrainingRun({ budget: 'steps', episodes: 60, steps: 12_000 })
  const setup: GymSetup = useMemo(
    () => ({
      env: { kind: 'pendulum', maxTorque: 2, levels: 0, hanging: false },
      agent: { kind: 'ddpg', actorLearningRate, criticLearningRate, noiseSigma: noise, learningStarts: warmup },
    }),
    [actorLearningRate, criticLearningRate, noise, warmup],
  )
  return (
    <GymTrainer
      title="DDPG on the pendulum's continuous torque"
      purpose="With a continuous action there is no max over actions to take, so DDPG learns a deterministic actor μ(o) and moves it uphill on a learned critic Q(o, a): the deterministic policy gradient ∇_a Q(o, a)·∇_θ μ(o), from replayed transitions and slowly moving target networks."
      setup={setup}
      run={run}
      runTitle="3 · training run"
      scalars={[{ key: 'qValue', label: 'mean Q(o, μ(o))' }]}
      start={{ theta: theta0, onChange: (v) => set({ theta0: v }) }}
      controls={
        <>
          <ControlPanel title="1 · DDPG" columns={4}>
            <NumberField
              label="actor learning rate"
              value={actorLearningRate}
              onChange={(v) => set({ actorLearningRate: v })}
              min={1e-5}
              max={1}
              log
              ladder={[1e-4, 3e-4, 1e-3]}
            />
            <NumberField
              label="critic learning rate"
              value={criticLearningRate}
              onChange={(v) => set({ criticLearningRate: v })}
              min={1e-5}
              max={1}
              log
              ladder={[3e-4, 1e-3, 3e-3]}
            />
            <NumberField
              label="exploration noise (× u_max)"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.5}
              step={0.01}
              slider
            />
            <NumberField
              label="random steps first"
              value={warmup}
              onChange={(v) => set({ warmup: v })}
              min={0}
              max={20_000}
              integer
              ladder={[0, 500, 1000, 2000]}
            />
          </ControlPanel>
          <ControlPanel title="2 · evaluation" columns={1}>
            <NumberField
              label="evaluation start θ₀ (rad, 0 upright)"
              value={theta0}
              onChange={(v) => set({ theta0: v })}
              min={-Math.PI}
              max={Math.PI}
              step={0.01}
              slider
            />
          </ControlPanel>
        </>
      }
      caption="omai pendulum (Gymnasium's Pendulum-v1: random start, 200 steps, reward −(θ² + 0.1 θ̇² + 0.001 u²), torque in [−2, 2]) and omai ddpg (actor 3 → 64 → 64 → 1 squashed into the torque range, critic 4 → 64 → 64 → 1, ReLU, Adam, batch 64, τ = 0.005, Gaussian noise). Training needs some 10 000 steps to swing up and hold the rod from every start; at roughly 130 steps a second in the worker that is about a minute and a half. Earlier policies spin the rod round instead. Evaluate plays the greedy actor from the start θ₀: drag the start marker on the circle."
    />
  )
}

// ── 3 · Offline: CQL against offline DQN ────────────────────────────────────────────────────────────────────────────

const createOfflineWorker = () => new Worker(new URL('./offline.worker.ts', import.meta.url), { type: 'module' })
const sameSettings = (a: OfflineSettings, b: OfflineSettings) => JSON.stringify(a) === JSON.stringify(b)
const CQL_SLOT = 0
const DQN_SLOT = 1

export function OfflineCql() {
  const t = useTokens()
  const { values, set } = useParams({ episodes: 30, epsilon: 0.5, steps: 3000, alpha: 1, seed: 1 })
  const settings: OfflineSettings = values
  const [requested, setRequested] = useState<OfflineSettings | null>(null)
  const stages = useMemo(
    () => [
      workerStage<unknown, OfflineRun>({ name: 'training', createWorker: createOfflineWorker, input: () => requested }),
    ],
    [requested],
  )
  const job = useJob<OfflineRun>({ stages, inputs: [requested], active: requested !== null })
  const [trained, setTrained] = useState<{ settings: OfflineSettings; run: OfflineRun } | null>(null)
  if (job.phase === 'done' && job.result !== undefined && requested !== null && trained?.run !== job.result)
    setTrained({ settings: requested, run: job.result })
  const running = requested !== null && job.phase !== 'done' && job.phase !== 'error'
  const stale = trained !== null && !sameSettings(trained.settings, settings)
  const r = trained?.run ?? null
  const count = Math.max(r?.cql.length ?? 0, 1)
  const pb = usePlayback(count, { fps: 4 })
  const at = Math.min(pb.frame, count - 1)
  const steps = trained?.settings.steps ?? settings.steps
  const behaviour = r ? r.log.returns.reduce((a, b) => a + b, 0) / Math.max(1, r.log.returns.length) : Number.NaN
  const step = r?.cql[at]?.step ?? 0
  const series = (cs: readonly OfflineCheckpoint[] | undefined, f: (c: OfflineCheckpoint) => number) => ({
    x: (cs ?? []).map((c) => c.step),
    y: (cs ?? []).map(f),
  })
  const buildReturn = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              lines([
                {
                  name: 'behaviour',
                  x: [0, steps],
                  y: [behaviour, behaviour],
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1.5,
                },
                {
                  name: 'CQL',
                  ...series(r.cql, (c) => c.greedyReturn),
                  colour: slot(t, CQL_SLOT),
                  markers: true,
                  width: 2,
                },
                {
                  name: 'offline DQN',
                  ...series(r.dqn, (c) => c.greedyReturn),
                  colour: slot(t, DQN_SLOT),
                  markers: true,
                  width: 2,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: r ? `greedy return${stale ? ' (settings changed since)' : ''}` : 'press Train to start',
          x: { label: 'gradient updates', limits: [0, steps] },
          y: { label: 'greedy return (fresh episodes)', limits: [0, 520] },
        },
      ),
    [r, steps, behaviour, stale, t],
  )
  const buildValue = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              lines([
                { name: 'CQL', ...series(r.cql, (c) => c.softMaxQ), colour: slot(t, CQL_SLOT), width: 2 },
                { name: 'offline DQN', ...series(r.dqn, (c) => c.softMaxQ), colour: slot(t, DQN_SLOT), width: 2 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'estimated value on the log',
          x: { label: 'gradient updates', limits: [0, steps] },
          y: { label: 'mean log Σₐ exp Q(o, a) on the log' },
        },
      ),
    [r, steps, t],
  )
  const marker = r ? (
    <DraggableLine
      axis="x"
      value={step}
      label={`update ${step}`}
      min={0}
      max={steps}
      onChange={(v) => {
        const cs = r.cql
        let best = 0
        cs.forEach((c, i) => {
          if (Math.abs(c.step - v) < Math.abs((cs[best]?.step ?? 0) - v)) best = i
        })
        pb.seek(best)
      }}
    />
  ) : undefined
  const done = r ? r.cql.length + r.dqn.length : 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Offline RL: conservative Q-learning"
      purpose="Trained only on logged transitions, Q-learning's max picks actions the log never tried, and nothing corrects their values; CQL adds α(log Σₐ exp Q(o, a) − Q(o, a_logged)), which keeps the learnt values near the data and the greedy policy near what the data supports."
      playback={pb}
      controls={
        <div className="flex flex-col gap-2">
          <ControlPanel title="1 · logged data" columns={2}>
            <NumberField
              label="behaviour episodes"
              value={values.episodes}
              onChange={(v) => set({ episodes: v })}
              min={1}
              max={500}
              integer
              ladder={[10, 30, 100]}
            />
            <NumberField
              label="behaviour randomness ε"
              value={values.epsilon}
              onChange={(v) => set({ epsilon: v })}
              min={0}
              max={1}
              step={0.05}
              slider
            />
          </ControlPanel>
          <ControlPanel title="2 · offline training" columns={3}>
            <NumberField
              label="gradient updates"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={100_000}
              integer
              ladder={[1000, 3000, 10_000]}
            />
            <NumberField
              label="CQL weight α"
              value={values.alpha}
              onChange={(v) => set({ alpha: v })}
              min={0}
              max={100}
              ladder={[0.1, 0.5, 1, 5]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              integer
              ladder={false}
            />
          </ControlPanel>
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <button
              type="button"
              className="rounded border border-current px-2 py-0.5 text-xs font-semibold"
              onClick={() => setRequested(running ? null : { ...settings })}
            >
              {running ? 'Stop' : trained ? 'Retrain' : 'Train'}
            </button>
            <div className="h-1.5 w-48 rounded bg-current/10">
              <div
                className="h-1.5 rounded"
                style={{
                  width: `${Math.round(100 * (running ? job.progress : r ? 1 : 0))}%`,
                  background: slot(t, CQL_SLOT),
                }}
              />
            </div>
            <span className="opacity-70" style={stale ? { color: t.danger } : undefined}>
              {running
                ? `${Math.round(100 * job.progress)} % of ${2 * (CHECKPOINTS + 1)} checkpoints`
                : r
                  ? `${done} / ${2 * (CHECKPOINTS + 1)} checkpoints${stale ? ' · settings changed: Train again to use them' : ''}`
                  : 'not trained'}
            </span>
          </div>
          <ControlPanel title="3 · checkpoint" columns={1}>
            <Player controller={pb} stamp={(i) => `update ${r?.cql[i]?.step ?? 0}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'transitions', value: r ? r.log.n : '—' },
        { label: 'behaviour return', value: fmt(behaviour) },
        { label: `CQL greedy return (update ${step})`, value: fmt(r?.cql[at]?.greedyReturn) },
        { label: 'offline DQN greedy return', value: fmt(r?.dqn[at]?.greedyReturn) },
        { label: 'CQL term', value: fmt(r?.cql[at]?.cqlTerm) },
      ]}
      caption="A threshold policy on omai's cartPole (push towards the pole's lean, a random push with probability ε) is logged with collectDataset; the same Q-network (omai cqlLearner, 4 → 64 → 64 → 2) is trained on the log by offlineAlgorithm twice, with the CQL term (α as set) and without it (offline DQN, run with α = 10⁻⁹ so that the learner reports the term): Huber TD loss to a target network copied every 100 updates, Adam, batches of 64. Left: the greedy policy's mean return over five fresh episodes at each checkpoint. Right: the mean of log Σₐ exp Q(o, a), a soft max over the two actions (within log 2 of max_a Q), on the logged states of the batches since the previous checkpoint. Press Train; play the checkpoints or drag the marker."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2" style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart aspect={1.4} build={buildReturn} overlay={marker} />
        <ResponsiveChart aspect={1.4} build={buildValue} overlay={marker} />
      </div>
    </FigureFrame>
  )
}
