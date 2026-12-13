/**
 * The environment protocol on a discrete control problem: omai's CartPole-v1 (`cartPole`) with a start jitter, and
 * four agents in the shared gym trainer (../_gym): the cross-entropy method over linear threshold policies (composed
 * from omai random draws), omai's `dqn` with the RL Baselines3 Zoo recipe as a preset, a bang-bang LQR from the
 * linearised `cartPoleModel` (`lqrAgent`) and `randomAgent`.
 */
import { useMemo } from 'react'
import { ControlPanel, NumberField, Toggle, useParams, Choice } from 'omai-render/react'
import type { GymSetup } from '../_gym/gym-run'
import { GymTrainer, useTrainingRun } from '../_gym/trainer'

type AgentKey = 'cem' | 'dqn' | 'lqr' | 'random'
const AGENTS: { value: AgentKey; label: string }[] = [
  { value: 'cem', label: 'cross-entropy method' },
  { value: 'dqn', label: 'DQN' },
  { value: 'lqr', label: 'LQR bang-bang' },
  { value: 'random', label: 'random' },
]
const LABEL: Record<AgentKey, string> = {
  cem: 'cross-entropy method',
  dqn: 'DQN',
  lqr: 'LQR bang-bang',
  random: 'random',
}

/**
 * The RL Baselines3 Zoo's DQN recipe for CartPole-v1 (hyperparams/dqn.yml, 50 000 steps) as page fields, with ε's decay
 * as a fraction of the step budget as SB3 states it. It is the page's default; the network fields are separate and stay
 * 32 × 2 (the Zoo's is 256 × 2).
 */
const SB3_STEPS = 50_000
const PRESET = {
  learningRate: 2.3e-3,
  updateEvery: 256,
  gradientSteps: 128,
  batchSize: 64,
  targetSync: 10,
  bufferSize: 100_000,
  double: false as boolean,
  gamma: 0.99,
  warmup: 1000,
  epsilonEnd: 0.04,
  epsilonFraction: 0.16,
  clipNorm: 10,
}

export function CartPoleTrainerSpecimen() {
  const { values, set } = useParams({
    agent: 'cem' as AgentKey,
    jitter: 0.05,
    population: 20,
    ...PRESET,
    advanced: false as boolean,
    depth: 2,
    width: 32,
  })
  const run = useTrainingRun({ budget: 'steps', episodes: 200, steps: SB3_STEPS })
  const { agent, jitter, population, depth, width } = values
  const { learningRate, updateEvery, gradientSteps, batchSize, targetSync, bufferSize, double } = values
  const { gamma, warmup, epsilonEnd, epsilonFraction, clipNorm, advanced } = values
  // SB3 states ε's decay as a fraction of the step budget; under an episode budget the steps field's value is used.
  const budget = run.values.steps
  const epsilonSteps = Math.max(1, Math.round(epsilonFraction * budget))
  const network = `4 → ${Array.from({ length: depth }, () => `${width} → `).join('')}2, ReLU`
  const setup: GymSetup = useMemo(
    () => ({
      env: { kind: 'cartPole', jitter },
      agent:
        agent === 'cem'
          ? { kind: 'cem', population }
          : agent === 'dqn'
            ? {
                kind: 'dqn',
                learningRate,
                trainFrequency: updateEvery,
                gradientSteps,
                batchSize,
                targetUpdateInterval: targetSync,
                bufferSize,
                double,
                gamma,
                learningStarts: warmup,
                epsilonEnd,
                explorationSteps: epsilonSteps,
                maxGradNorm: clipNorm,
                hidden: new Array<number>(depth).fill(width),
              }
            : { kind: agent },
    }),
    [
      agent,
      jitter,
      population,
      learningRate,
      updateEvery,
      gradientSteps,
      batchSize,
      targetSync,
      bufferSize,
      double,
      gamma,
      warmup,
      epsilonEnd,
      epsilonSteps,
      clipNorm,
      depth,
      width,
    ],
  )
  const isDqn = agent === 'dqn'
  const detail =
    agent === 'cem'
      ? ` (population ${population}, elite 20 %, one episode per member; the greedy policy is the mean weight vector)`
      : isDqn
        ? ` (${double ? 'double DQN' : 'DQN'} with a ${network} Q-network, on Stable-Baselines3's schedule (budget as set below), random actions for the first ${warmup}, then ε-greedy with ε from 1 to ${epsilonEnd} over ${epsilonSteps.toLocaleString()} steps (that fraction of a ${budget.toLocaleString()}-step budget); every ${updateEvery} steps ${gradientSteps} Adam steps at ${learningRate} on the Huber loss of batches of ${batchSize} (γ ${gamma}, gradients clipped to norm ${clipNorm}), from the last ${bufferSize.toLocaleString()} transitions; the target network copied every ${targetSync} steps. The SB3 recipe trains at roughly 500 steps a second in the worker, so 50 000 steps take one to two minutes. ε, the loss and the mean Q of the sampled batch are the agent's values at each episode's end)`
        : ''
  return (
    <GymTrainer
      title="Environment × agent: a cart-pole"
      purpose={`Gymnasium's CartPole-v1 on the environment protocol: two actions, +1 per step, terminated when the pole passes 12° or the cart leaves the track, truncated at 500. The cross-entropy method learns a linear threshold policy from returns alone; DQN learns action values with a ${network} network from replayed transitions; LQR bang-bang balances from the model's autodiff linearisation without learning.`}
      setup={setup}
      run={run}
      runTitle="4 · training run"
      // 120 steps a second is about 2.4× real time at τ = 0.02 s, so a 500-step episode plays in about 4 s.
      fps={120}
      scalars={
        isDqn
          ? [
              { key: 'epsilon', label: 'ε' },
              { key: 'loss', label: 'loss' },
              { key: 'qValue', label: 'mean Q' },
            ]
          : agent === 'cem'
            ? [
                { key: 'generation', label: 'generation' },
                { key: 'sigma', label: 'mean σ of the weights' },
              ]
            : undefined
      }
      actions={
        isDqn && (
          <button
            type="button"
            className="rounded border border-current/20 px-2 py-0.5 text-xs"
            aria-label="SB3 RL Zoo preset"
            onClick={() => {
              run.set({ budget: 'steps', steps: SB3_STEPS })
              set(PRESET)
            }}
          >
            SB3 RL Zoo preset
          </button>
        )
      }
      controls={
        <>
          <ControlPanel title="1 · environment and agent" columns={3}>
            <Choice label="agent" value={agent} options={AGENTS} onChange={(v) => set({ agent: v })} />
            <NumberField
              label="initial jitter"
              value={jitter}
              onChange={(v) => set({ jitter: v })}
              min={0}
              max={0.2}
              step={0.01}
              slider
            />
            {agent === 'cem' && (
              <NumberField
                label="CEM population"
                value={population}
                onChange={(v) => set({ population: v })}
                min={4}
                max={1000}
                integer
                ladder={[10, 20, 50, 100]}
              />
            )}
          </ControlPanel>
          {isDqn && (
            <ControlPanel title="2 · DQN" columns={4}>
              <NumberField
                label="learning rate"
                value={learningRate}
                onChange={(v) => set({ learningRate: v })}
                min={1e-5}
                max={1}
                log
                ladder={[1e-4, 3e-4, 1e-3, 2.3e-3]}
              />
              <NumberField
                label="train every (steps)"
                value={updateEvery}
                onChange={(v) => set({ updateEvery: v })}
                min={1}
                max={10_000}
                integer
                ladder={[1, 4, 10, 256]}
              />
              <NumberField
                label="gradient steps per round"
                value={gradientSteps}
                onChange={(v) => set({ gradientSteps: v })}
                min={1}
                max={4096}
                integer
                ladder={[1, 16, 64, 128]}
              />
              <NumberField
                label="batch size"
                value={batchSize}
                onChange={(v) => set({ batchSize: v })}
                min={1}
                max={4096}
                integer
                ladder={[32, 64, 128, 256]}
              />
              <NumberField
                label="target sync (steps)"
                value={targetSync}
                onChange={(v) => set({ targetSync: v })}
                min={1}
                max={100_000}
                integer
                ladder={[10, 100, 500, 1000]}
              />
              <NumberField
                label="buffer size"
                value={bufferSize}
                onChange={(v) => set({ bufferSize: v })}
                min={1}
                max={1_000_000}
                integer
                ladder={[10_000, 50_000, 100_000]}
              />
              <Toggle label="double DQN" value={double} onChange={(v) => set({ double: v })} />
              <Toggle label="advanced" value={advanced} onChange={(v) => set({ advanced: v })} />
            </ControlPanel>
          )}
          {isDqn && advanced && (
            <ControlPanel title="2b · DQN, advanced" columns={5}>
              <NumberField
                label="γ"
                value={gamma}
                onChange={(v) => set({ gamma: v })}
                min={0}
                max={1}
                ladder={[0.95, 0.98, 0.99, 0.995]}
              />
              <NumberField
                label="learning starts (steps)"
                value={warmup}
                onChange={(v) => set({ warmup: v })}
                min={0}
                max={100_000}
                integer
                ladder={[0, 500, 1000, 5000]}
              />
              <NumberField
                label="final ε"
                value={epsilonEnd}
                onChange={(v) => set({ epsilonEnd: v })}
                min={0}
                max={1}
                ladder={[0.01, 0.04, 0.05, 0.1]}
              />
              <NumberField
                label="ε decay (fraction of budget)"
                value={epsilonFraction}
                onChange={(v) => set({ epsilonFraction: v })}
                min={0}
                max={1}
                ladder={[0.1, 0.16, 0.25, 0.5]}
              />
              <NumberField
                label="gradient clip (norm)"
                value={clipNorm}
                onChange={(v) => set({ clipNorm: v })}
                min={0.01}
                max={1000}
                log
                ladder={[1, 10, 100]}
              />
            </ControlPanel>
          )}
          {isDqn && (
            <ControlPanel title="3 · network" columns={2}>
              <NumberField
                label="hidden layers"
                value={depth}
                onChange={(v) => set({ depth: v })}
                min={1}
                max={4}
                integer
                slider
              />
              <NumberField
                label="width"
                value={width}
                onChange={(v) => set({ width: v })}
                min={4}
                max={512}
                integer
                ladder={[16, 32, 64, 128, 256]}
              />
            </ControlPanel>
          )}
        </>
      }
      caption={`omai cartPole (CartPole-v1: Euler, τ = 0.02 s, force ±10 N, start state uniform in ±${jitter}, 500 steps) and ${LABEL[agent]}${detail}. Press Train; drag the line on the learning curve to pick an episode, then replay it or evaluate the greedy policy as it stood after it.`}
    />
  )
}
