/**
 * Pendulum-v1 (gymnasium's swing-up task, omai `pendulum`) for the continuous-control-on-a-pendulum note: rollouts of
 * a policy from a chosen start on omai's `pendulumDynamics`, the two classical controllers (omai's `swingUpAgent`,
 * energy pumping handing over to LQR near upright, and `lqrAgent` on the linearised `pendulumModel` alone), and the
 * three off-policy actor-critics with the settings the note uses (omai's `ddpg`, `td3` and `sac`), with their actors
 * passed between the worker and the page as JSON.
 */
import { ddpg, lqrAgent, sac, swingUpAgent, td3 } from 'omai-engine/agents'
import { angleNormalize, pendulum, pendulumDynamics, pendulumModel, type PendulumState } from 'omai-engine/environments'
import { key, keyFromPath } from 'omai-engine/random'
import type { Json } from 'omai-engine/base'
import { stateFromJson, stateToJson } from 'omai-engine/trace'

export type Method = 'ddpg' | 'td3' | 'sac'
export const HORIZON = 200

export type Policy = (observation: readonly number[]) => readonly number[]

const observe = (s: PendulumState) => [Math.cos(s[0]), Math.sin(s[0]), s[1]]

/** One episode of a policy from `start`: the wrapped angle and angular velocity at each step, and the return. */
export function rollout(policy: Policy, start: PendulumState) {
  let s = start
  const theta = [angleNormalize(s[0])]
  const omega = [s[1]]
  let total = 0
  for (let t = 0; t < HORIZON; t++) {
    const step = pendulumDynamics(s, policy(observe(s))[0] ?? 0)
    total -= step.cost
    s = step.state
    theta.push(angleNormalize(s[0]))
    omega.push(s[1])
  }
  return { theta, omega, total }
}

/** The angle and velocity of a rollout as a curve, broken (NaN) where the angle wraps from π to −π. */
export function phaseCurve(theta: readonly number[], omega: readonly number[]) {
  const x: number[] = []
  const y: number[] = []
  theta.forEach((th, i) => {
    if (i > 0 && Math.abs(th - theta[i - 1]) > Math.PI) {
      x.push(NaN)
      y.push(NaN)
    }
    x.push(th)
    y.push(omega[i])
  })
  return { x, y }
}

/** Pendulum-v1's own reset distribution (angle uniform in [−π, π), velocity uniform in [−1, 1]), seeded. */
export const testStarts = (n: number): PendulumState[] =>
  Array.from({ length: n }, (_, i) => pendulum.create().reset(keyFromPath(7, i)).state)

/** The mean return of a policy over the test starts. */
export const meanReturn = (policy: Policy, starts: readonly PendulumState[]) =>
  starts.reduce((acc, s) => acc + rollout(policy, s).total, 0) / starts.length

/** The classical controllers as policies on observations. */
export function classicalPolicies(): { swingUp: Policy; lqr: Policy } {
  const swing = swingUpAgent()
  const swingState = swing.init(key(0))
  const lqr = lqrAgent(pendulumModel(), { toState: (o) => [Math.atan2(o[1] ?? 0, o[0] ?? 1), o[2] ?? 0] })
  const lqrState = lqr.init(key(0))
  return { swingUp: (o) => swing.greedy(swingState, o), lqr: (o) => lqr.greedy(lqrState, o) }
}

/** The agent of a method: actor and critics of two hidden layers of 32 ReLU units, otherwise omai's defaults. */
export function agentOf(method: Method) {
  const env = pendulum.create()
  const hidden = [32, 32]
  if (method === 'ddpg') return ddpg(env, { hidden })
  if (method === 'td3') return td3(env, { hidden })
  return sac(env, { hidden, learningRate: 0.001 })
}

/** An agent state's actor as JSON, to cross from the worker to the page. */
export const actorToJson = (state: { readonly actor: unknown }): Json => stateToJson({ actor: state.actor })

/** The greedy policy of a method from its actor's JSON. */
export function policyFromJson(method: Method, actor: Json): Policy {
  const agent = agentOf(method)
  const state = { ...agent.init(key(0)), ...(stateFromJson(actor) as object) } as ReturnType<typeof agent.init>
  return (o) => agent.greedy(state, o)
}
