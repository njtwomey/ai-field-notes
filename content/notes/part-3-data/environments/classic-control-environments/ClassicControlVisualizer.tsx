import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type Env = 'cartpole' | 'mountain_car' | 'pendulum'

const ENV_OPTIONS: { value: Env; label: string }[] = [
  { value: 'cartpole', label: 'CartPole-v1: Inverted pendulum balancing' },
  { value: 'mountain_car', label: 'MountainCar-v0: Momentum accumulation' },
  { value: 'pendulum', label: 'Pendulum-v1: Non-linear continuous torque swing-up' },
]

type Policy = 'random' | 'heuristic'

const POLICY_OPTIONS: { value: Policy; label: string }[] = [
  { value: 'heuristic', label: 'Stabilizing / Energy-pumping feedback policy' },
  { value: 'random', label: 'Random action policy (uncontrolled baseline)' },
]

export function ClassicControlVisualizer() {
  const { values: state, set } = useParams({
    env: 'cartpole' as Env,
    policy: 'heuristic' as Policy,
    simulationSteps: 60,
  })

  const results = useMemo(() => {
    const rng = new Generator(
      keyFromPath(
        17,
        ENV_OPTIONS.findIndex((o) => o.value === state.env),
      ),
    )
    const steps = state.simulationSteps
    const timeSteps: number[] = []
    const primaryTrajectory: number[] = []
    const secondaryTrajectory: number[] = []

    let reward = 0
    let stateDim = 4
    let actionSpace = 'Discrete(2)'
    let success = false

    if (state.env === 'cartpole') {
      stateDim = 4 // [x, x_dot, theta, theta_dot]
      actionSpace = 'Discrete(2): {Left, Right}'

      let x = 0
      let theta = 0.03
      let xDot = 0
      let thetaDot = 0

      for (let t = 0; t < steps; t++) {
        timeSteps.push(t)
        primaryTrajectory.push(theta * (180 / Math.PI)) // angle in degrees
        secondaryTrajectory.push(x) // cart position

        if (Math.abs(theta) > 0.209 || Math.abs(x) > 2.4) {
          // Fallen over
          break
        }
        reward += 1.0

        // Step physics
        let force = 0
        if (state.policy === 'heuristic') {
          // PD feedback: push toward falling direction
          force = theta + 0.1 * thetaDot > 0 ? 10.0 : -10.0
        } else {
          force = item(rng.normal([], 0, 1)) > 0 ? 10.0 : -10.0
        }

        const costheta = Math.cos(theta)
        const sintheta = Math.sin(theta)
        const temp = (force + 0.05 * thetaDot * thetaDot * sintheta) / 1.1
        const thetaAcc = (9.8 * sintheta - costheta * temp) / (0.5 * (4.0 / 3.0 - (0.1 * costheta * costheta) / 1.1))
        const xAcc = temp - (0.05 * thetaAcc * costheta) / 1.1

        x += 0.02 * xDot
        xDot += 0.02 * xAcc
        theta += 0.02 * thetaDot
        thetaDot += 0.02 * thetaAcc
      }

      success = reward >= steps
    } else if (state.env === 'mountain_car') {
      stateDim = 2 // [position x, velocity v]
      actionSpace = 'Discrete(3): {Left, None, Right}'

      let pos = -0.5
      let vel = 0

      for (let t = 0; t < steps; t++) {
        timeSteps.push(t)
        primaryTrajectory.push(pos)
        secondaryTrajectory.push(vel * 10)

        if (pos >= 0.5) {
          success = true
          reward = -(t + 1)
          break
        }
        reward -= 1.0

        // Push -1 (left), 0 (none) or +1 (right); Gymnasium's actions 0, 1, 2 are these plus one
        let act = 0
        if (state.policy === 'heuristic') {
          // Energy pumping: push in the direction of the velocity
          act = vel >= 0 ? 1 : -1
        } else {
          act = Math.min(2, Math.floor(3 * item(rng.uniform([])))) - 1
        }

        vel += act * 0.001 - 0.0025 * Math.cos(3 * pos)
        vel = Math.max(-0.07, Math.min(0.07, vel))
        pos += vel
        pos = Math.max(-1.2, Math.min(0.6, pos))
        if (pos === -1.2 && vel < 0) vel = 0
      }
    } else {
      // Inverted pendulum (Gymnasium Pendulum-v1: m = l = 1, so I = 1/3 and the upright energy is g / 2)
      stateDim = 3 // [cos(theta), sin(theta), theta_dot]
      actionSpace = 'Box(-2.0, 2.0, (1,)): Continuous Torque'

      let th = Math.PI - 0.2 // started near bottom
      let thDot = 0

      for (let t = 0; t < steps; t++) {
        timeSteps.push(t)
        // Wrap the angle to [-pi, pi)
        const normalizedTh = ((((th + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI
        primaryTrajectory.push(normalizedTh)
        secondaryTrajectory.push(thDot)

        const stepCost = normalizedTh * normalizedTh + 0.1 * thDot * thDot
        reward -= stepCost

        let u = 0
        if (state.policy === 'heuristic') {
          // Energy-shaping swing-up (torque along the velocity while the energy is below the upright energy), then a PD
          // controller once the pendulum is within 0.6 rad of upright
          const energy = (thDot * thDot) / 6 + 4.9 * Math.cos(th)
          const raw = Math.abs(normalizedTh) < 0.6 ? -(10 * normalizedTh + 2 * thDot) : (4.9 - energy) * thDot
          u = Math.max(-2.0, Math.min(2.0, raw))
        } else {
          u = Math.max(-2.0, Math.min(2.0, item(rng.normal([], 0, 1.2))))
        }

        // Gymnasium's update: the new angular velocity first, then the angle with it
        const thAcc = ((3 * 9.8) / 2) * Math.sin(th) + 3 * u
        thDot = Math.max(-8.0, Math.min(8.0, thDot + 0.05 * thAcc))
        th += 0.05 * thDot
      }

      success = Math.abs(primaryTrajectory[primaryTrajectory.length - 1]) < 0.3
    }

    // Reference zero baseline
    const zeroLineX = [0, steps]
    const zeroLineY = [0, 0]

    return {
      timeSteps,
      primaryTrajectory,
      secondaryTrajectory,
      zeroLineX,
      zeroLineY,
      reward,
      stateDim,
      actionSpace,
      success,
    }
  }, [state.env, state.policy, state.simulationSteps])

  const yLabel =
    state.env === 'cartpole'
      ? 'pole deflection angle (degrees)'
      : state.env === 'mountain_car'
        ? 'car position x (goal >= 0.5)'
        : 'pendulum angle (rad, upright = 0)'

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'reference equilibrium baseline',
              x: results.zeroLineX,
              y: results.zeroLineY,
              colour: t.tab2,
              width: 1,
              dash: 'dashed',
            },
          ]),
          lines([
            {
              name: 'system state trajectory',
              x: results.timeSteps,
              y: results.primaryTrajectory,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'discrete step states',
              x: results.timeSteps,
              y: results.primaryTrajectory,
              colour: t.tab0,
              size: 3,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Trajectory of primary state variable over time',
          x: { label: 'simulation time step t', limits: [0, state.simulationSteps] },
          y: {
            label: yLabel,
            limits: state.env === 'cartpole' ? [-15, 15] : state.env === 'mountain_car' ? [-1.3, 0.7] : [-3.5, 3.5],
          },
        },
      ),
    [state, results, yLabel, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Classic control benchmarks: state dynamics, feedback policies, and physical constraints"
      caption="One state variable over time (blue) for three Gymnasium environments, chosen with the selector, under a feedback policy or random actions, simulated for the chosen number of steps; the green dashed line marks zero. CartPole shows the pole's angle in degrees: the cart must keep an unstable inverted pendulum upright, and the episode ends once the angle passes 12° or the cart leaves the track. MountainCar shows the car's position: the motor is too weak to climb the hill directly, so the feedback policy pushes along the velocity, rocking the car back and forth to build momentum; it reaches the goal at 0.5 after about 125 steps. Pendulum shows the angle from upright, in radians: the torque, limited to 2, pumps energy into the pendulum along its velocity until it swings close to upright, then a proportional-derivative controller holds it there, from about step 50."
      controls={
        <>
          <Select
            label="benchmark environment"
            value={state.env}
            options={ENV_OPTIONS}
            onChange={(v) => set({ env: v })}
          />
          <Select
            label="control policy"
            value={state.policy}
            options={POLICY_OPTIONS}
            onChange={(v) => set({ policy: v })}
          />
          <NumberField
            label="trajectory horizon (steps)"
            value={state.simulationSteps}
            onChange={(v) => set({ simulationSteps: v })}
            min={20}
            max={200}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'state space', value: `${results.stateDim}-dimensional vector` },
        { label: 'action space', value: results.actionSpace },
        { label: 'episode return', value: results.reward.toFixed(1) },
        { label: 'goal achieved', value: results.success ? 'Success (Stabilized)' : 'Failed / Incomplete' },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
