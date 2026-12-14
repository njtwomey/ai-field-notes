import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type EnvironmentType = 'web_arena' | 'os_world' | 'alfworld'

const ENVIRONMENT_TYPE_OPTIONS: { value: EnvironmentType; label: string }[] = [
  { value: 'web_arena', label: 'WebArena: Browser DOM tree & accessibility actions' },
  { value: 'os_world', label: 'OSWorld: Desktop OS, bash shell & filesystem tools' },
  { value: 'alfworld', label: 'ALFWorld: Embodied text-guided household tasks' },
]

type AgentStrategy = 'grounded_react' | 'direct_plan'

const AGENT_STRATEGY_OPTIONS: { value: AgentStrategy; label: string }[] = [
  { value: 'grounded_react', label: 'ReAct loop (Observe -> Reason -> Act with error recovery)' },
  { value: 'direct_plan', label: 'Open-loop planning (fails on unexpected state changes)' },
]

/** Where each benchmark's illustrative surprise happens and how many extra steps a closed-loop agent spends on it. */
const PERTURBATION: Record<EnvironmentType, { at: number; cost: number; what: string }> = {
  web_arena: { at: 3, cost: 1, what: 'a cookie pop-up covers the page' },
  os_world: { at: 2, cost: 2, what: 'a file the plan expects is missing' },
  alfworld: { at: 4, cost: 2, what: 'the object is not where expected' },
}

export function AgentEnvironmentsVisualizer() {
  const { values: state, set } = useParams({
    environmentType: 'web_arena' as EnvironmentType,
    agentStrategy: 'grounded_react' as AgentStrategy,
    taskHorizon: 8,
  })

  const results = useMemo(() => {
    const H = state.taskHorizon
    const { at, cost } = PERTURBATION[state.environmentType]
    const perSubgoal = 100 / H
    const stepIndices: number[] = [0]
    const completionPct: number[] = [0]

    if (state.agentStrategy === 'direct_plan') {
      // The open-loop plan runs its H actions; from the surprise on they no longer change the state
      for (let step = 1; step <= H; step++) {
        stepIndices.push(step)
        completionPct.push(Math.min(step, at - 1) * perSubgoal)
      }
      const done = at - 1
      return {
        stepIndices,
        completionPct,
        stepsUsed: H,
        subgoalsDone: done,
        recoverySteps: 0,
        finalScore: done * perSubgoal,
      }
    }

    // ReAct: sub-goals before the surprise, `cost` recovery steps without progress, then the remaining sub-goals
    for (let step = 1; step <= H + cost; step++) {
      stepIndices.push(step)
      const done = step < at ? step : step < at + cost ? at - 1 : step - cost
      completionPct.push(done * perSubgoal)
    }
    return { stepIndices, completionPct, stepsUsed: H + cost, subgoalsDone: H, recoverySteps: cost, finalScore: 100 }
  }, [state.environmentType, state.agentStrategy, state.taskHorizon])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'task completion trajectory',
              x: results.stepIndices,
              y: results.completionPct,
              colour: state.agentStrategy === 'grounded_react' ? t.tab0 : t.tab1,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'environment tool step checkpoints',
              x: results.stepIndices,
              y: results.completionPct,
              colour: state.agentStrategy === 'grounded_react' ? t.tab0 : t.tab1,
              size: 5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Step-by-step progress towards task completion',
          x: { label: 'interaction step in environment (actions & tool calls)', limits: [0, state.taskHorizon + 2] },
          y: { label: 'verified task completion percentage (%)', limits: [0, 105] },
        },
      ),
    [state, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Web, tool-use, and embodied agent environments: grounding, error recovery, and task horizons"
      caption="Task completion against interaction steps for a task of $H$ sub-goals, one per step, from an illustrative rule. Each benchmark, chosen with the selector, springs one surprise: in WebArena a cookie pop-up covers the page at step 3 and takes one step to dismiss; in OSWorld a file the plan expects is missing at step 2 and takes two steps to recreate; in ALFWorld the object is not where expected at step 4 and takes two steps to find. An open-loop plan (orange) runs its $H$ actions but stalls at the surprise. A closed-loop ReAct agent (blue) reads the observation at every step, spends the recovery steps without progress and finishes every sub-goal that many steps late."
      controls={
        <>
          <Select
            label="agent benchmark"
            value={state.environmentType}
            options={ENVIRONMENT_TYPE_OPTIONS}
            onChange={(v) => set({ environmentType: v })}
          />
          <Select
            label="agent execution strategy"
            value={state.agentStrategy}
            options={AGENT_STRATEGY_OPTIONS}
            onChange={(v) => set({ agentStrategy: v })}
          />
          <NumberField
            label="sub-goal task steps"
            value={state.taskHorizon}
            onChange={(v) => set({ taskHorizon: v })}
            min={4}
            max={12}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'task completion', value: `${results.finalScore.toFixed(0)}%` },
        { label: 'sub-goals completed', value: `${results.subgoalsDone} / ${state.taskHorizon}` },
        {
          label: 'surprise',
          value: `${PERTURBATION[state.environmentType].what} (step ${PERTURBATION[state.environmentType].at})`,
        },
        {
          label: 'evaluation status',
          value:
            results.finalScore >= 100
              ? `completed in ${results.stepsUsed} steps (${results.recoverySteps} spent recovering)`
              : 'failed: the plan desynchronised from the environment',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
