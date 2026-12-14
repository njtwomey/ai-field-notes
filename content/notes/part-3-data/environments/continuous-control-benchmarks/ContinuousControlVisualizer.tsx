import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type BenchmarkTask = 'half_cheetah' | 'hopper' | 'ant'

const BENCHMARK_TASK_OPTIONS: { value: BenchmarkTask; label: string }[] = [
  { value: 'half_cheetah', label: 'HalfCheetah-v4 (17-d state, 6-d action: continuous locomotion)' },
  { value: 'hopper', label: 'Hopper-v4 (11-d state, 3-d action: unstable monopod balance)' },
  { value: 'ant', label: 'Ant-v4 (27-d state, 8-d action: 3D multi-contact quadruped)' },
]

type PolicyCoordination = 'coordinated' | 'uncoordinated'

const POLICY_COORDINATION_OPTIONS: { value: PolicyCoordination; label: string }[] = [
  { value: 'coordinated', label: 'Coordinated rhythmic gait (trained actor-critic policy)' },
  { value: 'uncoordinated', label: 'Uncoordinated joint chatter (high torque / low progress)' },
]

export function ContinuousControlVisualizer() {
  const { values: state, set } = useParams({
    benchmarkTask: 'half_cheetah' as BenchmarkTask,
    policyCoordination: 'coordinated' as PolicyCoordination,
    ctrlPenalty: 0.1,
  })

  const results = useMemo(() => {
    const rng = new Generator(keyFromPath(82))
    const T = 60
    const timeIndices: number[] = []
    const forwardX: number[] = []
    const torqueEffort: number[] = []

    let currentX = 0
    let totalForwardReward = 0
    let totalCtrlCost = 0
    let survived = true

    let stateDim = 17
    let actionDim = 6

    if (state.benchmarkTask === 'half_cheetah') {
      stateDim = 17
      actionDim = 6
    } else if (state.benchmarkTask === 'hopper') {
      stateDim = 11
      actionDim = 3
    } else {
      stateDim = 27
      actionDim = 8
    }

    for (let t = 0; t <= T; t++) {
      timeIndices.push(t)

      let stepVx = 0
      let stepTorqueNorm = 0

      if (state.policyCoordination === 'coordinated') {
        if (state.benchmarkTask === 'half_cheetah') {
          // Steady forward gallop
          // Steady forward gallop
          stepVx = 3.5 + 0.4 * Math.sin(0.4 * t) + item(rng.normal([], 0, 0.1))
          stepTorqueNorm = 0.8 + 0.2 * Math.cos(0.4 * t)
        } else if (state.benchmarkTask === 'hopper') {
          // Periodic jumping contact
          // Periodic jumping contact
          const inAir = Math.sin(0.6 * t) > 0.2
          stepVx = inAir ? 2.8 : 0.8
          stepTorqueNorm = inAir ? 0.4 : 1.6
        } else {
          // Quadruped trot
          // Quadruped trot
          stepVx = 2.4 + item(rng.normal([], 0, 0.15))
          stepTorqueNorm = 1.2
        }
      } else {
        // Uncoordinated motor chattering: high energy, low forward progress
        // Uncoordinated motor chattering: high energy, low forward progress
        stepVx = 0.3 + item(rng.normal([], 0, 0.2))
        stepTorqueNorm = 2.8 + item(rng.normal([], 0, 0.3))
        if (state.benchmarkTask === 'hopper' && t > 18) {
          // Hopper falls over without balance
          // Hopper falls over without balance
          survived = false
          stepVx = 0
          stepTorqueNorm = 0
        }
      }

      currentX += stepVx * 0.05
      forwardX.push(currentX)
      torqueEffort.push(stepTorqueNorm)

      totalForwardReward += stepVx
      totalCtrlCost += state.ctrlPenalty * stepTorqueNorm ** 2

      if (!survived) break
    }

    const netEpisodeReturn = totalForwardReward - totalCtrlCost

    return {
      timeIndices,
      forwardX,
      torqueEffort,
      stateDim,
      actionDim,
      netEpisodeReturn,
      avgSpeed: currentX / Math.max(1, timeIndices.length * 0.05),
      survived,
    }
  }, [state.benchmarkTask, state.policyCoordination, state.ctrlPenalty])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'forward distance $x(t)$',
              x: results.timeIndices,
              y: results.forwardX,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            { name: 'locomotion phase steps', x: results.timeIndices, y: results.forwardX, colour: t.tab0, size: 3 },
          ]),
        ],
        {
          figure: fig,
          title: 'Forward body displacement over time',
          x: { label: 'simulation time step $t$ ($\\Delta t$ = 0.05 s)', limits: [0, 60] },
          y: { label: 'forward displacement $x$ (meters)', limits: [0, 12] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Continuous control locomotion benchmarks: state dimensions, forward velocity, and torque penalty"
      caption="Forward displacement $x(t)$ of a simulated MuJoCo robot over 60 steps of 0.05 s (blue), from illustrative velocity profiles for three robots chosen with the selector. The reward at each step is $r = v_{\mathrm{forward}} - c_{\mathrm{ctrl}} \|a\|^2$, forward speed less a penalty on the squared torque, and the readouts give the episode's net return. A coordinated gait moves steadily forward with moderate torque, at about 3.5 m/s for HalfCheetah. Uncoordinated joint chatter spends more torque and barely moves, and Hopper falls at step 19."
      controls={
        <>
          <Select
            label="continuous benchmark"
            value={state.benchmarkTask}
            options={BENCHMARK_TASK_OPTIONS}
            onChange={(v) => set({ benchmarkTask: v })}
          />
          <Select
            label="motor coordination"
            value={state.policyCoordination}
            options={POLICY_COORDINATION_OPTIONS}
            onChange={(v) => set({ policyCoordination: v })}
          />
          <NumberField
            label="torque penalty coefficient $c_{\mathrm{ctrl}}$"
            value={state.ctrlPenalty}
            onChange={(v) => set({ ctrlPenalty: v })}
            min={0.01}
            max={0.3}
            step={0.02}
          />
        </>
      }
      readouts={[
        { label: 'state space', value: `${results.stateDim}-d continuous vector` },
        { label: 'action space', value: `${results.actionDim}-d continuous torques` },
        { label: 'average forward velocity', value: `${results.avgSpeed.toFixed(2)} m/s` },
        { label: 'net episode return', value: results.netEpisodeReturn.toFixed(1) },
        { label: 'survival status', value: results.survived ? 'Survived horizon' : 'Terminated early (Torso fell)' },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
