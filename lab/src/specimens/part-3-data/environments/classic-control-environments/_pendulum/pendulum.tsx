/**
 * The environment protocol on a continuous control problem: omai's Pendulum-v1 (`pendulum`, Gymnasium's dynamics)
 * with a torque limit, optional torque levels and a hanging start, driven by omai's energy swing-up (`swingUpAgent`),
 * an LQR from the linearised `pendulumModel` (`lqrAgent`) or random torques, in the shared gym trainer (../_gym).
 */
import { useMemo } from 'react'
import { ControlPanel, NumberField, useParams, Choice } from 'omai-render/react'
import type { GymSetup } from '../_gym/gym-run'
import { GymTrainer, useTrainingRun } from '../_gym/trainer'

type AgentKind = 'swingUp' | 'lqr' | 'random'
type Actions = 'box' | '5'
type Reset = 'hanging' | 'random'

const AGENTS: { value: AgentKind; label: string }[] = [
  { value: 'swingUp', label: 'energy swing-up + LQR' },
  { value: 'lqr', label: 'LQR alone' },
  { value: 'random', label: 'random' },
]
const ACTIONS: { value: Actions; label: string }[] = [
  { value: 'box', label: 'box [−u, u]' },
  { value: '5', label: '5 torque levels' },
]
const RESETS: { value: Reset; label: string }[] = [
  { value: 'hanging', label: 'hanging' },
  { value: 'random', label: 'random (Gymnasium)' },
]
const HANGING = Math.PI

export function PendulumAgentSpecimen() {
  const { values, set } = useParams({
    agent: 'swingUp' as AgentKind,
    actions: 'box' as Actions,
    maxTorque: 2,
    reset: 'hanging' as Reset,
    theta0: HANGING,
  })
  const { agent, actions, maxTorque, reset, theta0 } = values
  const run = useTrainingRun({ budget: 'episodes', episodes: 8, steps: 1600 })
  const setup: GymSetup = useMemo(
    () => ({
      env: { kind: 'pendulum', maxTorque, levels: actions === 'box' ? 0 : 5, hanging: reset === 'hanging' },
      agent: { kind: agent },
    }),
    [agent, actions, maxTorque, reset],
  )
  return (
    <GymTrainer
      title="Environment × agent: an inverted pendulum"
      purpose="The environment protocol on a continuous control problem: Gymnasium's Pendulum-v1 with a box action, a differentiable dynamics model and a pendulum picture. An LQR gain from autodiff Jacobians of the model balances the rod near the top; an energy-pumping swing-up brings it there from hanging."
      setup={setup}
      run={run}
      runTitle="3 · training run"
      initialMode="evaluate"
      start={{ theta: theta0, onChange: (v) => set({ theta0: v }) }}
      controls={
        <>
          <ControlPanel title="1 · environment and agent" columns={4}>
            <Choice label="agent" value={agent} options={AGENTS} onChange={(v) => set({ agent: v })} />
            <Choice label="actions" value={actions} options={ACTIONS} onChange={(v) => set({ actions: v })} />
            <NumberField
              label="torque limit u (N·m)"
              value={maxTorque}
              onChange={(v) => set({ maxTorque: v })}
              min={0.5}
              max={2}
              step={0.1}
              slider
            />
            <Choice label="training starts" value={reset} options={RESETS} onChange={(v) => set({ reset: v })} />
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
      caption="omai pendulum (Pendulum-v1: Gymnasium's semi-implicit Euler step, dt = 0.05 s; reward −(θ² + 0.1 θ̇² + 0.001 u²); 200 steps per episode), its torque clipped to [−u, u] and, with 5 levels, rounded to the nearest of −u, −u/2, 0, u/2, u. Evaluate plays the agent from the start θ₀: drag the start marker on the circle (θ = π hangs, θ = 0 is upright); the agents here do not learn, so evaluation works before Train. Below: θ (wrapped to [−π, π)), θ̇ and the torque applied over the episode. The LQR alone cannot lift the rod from hanging; the swing-up hands over to it once |θ| < 0.6."
    />
  )
}
