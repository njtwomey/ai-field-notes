import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

type EnvironmentType = 'web_arena' | 'os_world' | 'alfworld'

const ENVIRONMENT_TYPE_OPTIONS: { value: EnvironmentType; label: string }[] = [
  { value: 'web_arena', label: 'WebArena: Browser DOM tree & accessibility actions' },
  { value: 'os_world', label: 'OSWorld: Desktop OS, bash shell & filesystem tools' },
  { value: 'alfworld', label: 'ALFWorld: Embodied text-guided household tasks' },
]

type AgentStrategy = 'grounded_react' | 'direct_plan'

const AGENT_STRATEGY_OPTIONS: { value: AgentStrategy; label: string }[] = [
  { value: 'grounded_react', label: 'ReAct loop (Observe -> Reason -> Act with error recovery)' },
  { value: 'direct_plan', label: 'Open-loop planning (fails on unexpected DOM changes)' },
]

export function AgentEnvironmentsVisualizer() {
  const { values: state, set } = useParams({
    environmentType: 'web_arena' as EnvironmentType,
    agentStrategy: 'grounded_react' as AgentStrategy,
    taskHorizon: 8,
  })

  const results = useMemo(() => {
    const H = state.taskHorizon
    const stepIndices: number[] = []
    const completionPct: number[] = []

    let currentCompletion = 0
    let toolSuccessCount = 0
    let recoveredErrors = 0
    let finalSuccess = false

    // An environmental perturbation (e.g. cookie popup, missing file, dynamic DOM change) occurs at step 3
    const perturbationStep = 3

    for (let step = 0; step <= H; step++) {
      stepIndices.push(step)

      if (step === 0) {
        completionPct.push(0)
        continue
      }

      if (state.agentStrategy === 'direct_plan') {
        if (step < perturbationStep) {
          currentCompletion += 100 / H
          toolSuccessCount++
        } else if (step === perturbationStep) {
          // Encounters unexpected environment state: plan desynchronizes
          // Model hallucinates next actions without effect
          toolSuccessCount = Math.max(0, toolSuccessCount)
          // Progress halts
        }
      } else {
        // Grounded ReAct
        if (step === perturbationStep) {
          // Detects unexpected modal/error, executes self-correction action
          recoveredErrors++
          currentCompletion += 50 / H // Partial recovery progress
          toolSuccessCount++
        } else {
          currentCompletion = Math.min(100, currentCompletion + 100 / H)
          toolSuccessCount++
        }
      }

      completionPct.push(Math.min(100, currentCompletion))
    }

    finalSuccess = currentCompletion >= 95

    return {
      stepIndices,
      completionPct,
      toolSuccessCount,
      recoveredErrors,
      finalSuccess,
      finalScore: currentCompletion,
    }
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
          x: { label: 'interaction step in environment (actions & tool calls)', limits: [0, state.taskHorizon] },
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
      caption="Simulating multi-step autonomous agent execution in WebArena, OSWorld, and ALFWorld. Open-loop planning fails when real environments present unexpected state transitions (e.g. dynamic cookie banners, missing bash dependencies, or moved household items), halting progress. Closed-loop ReAct agents parse observations at each step, ground actions in live DOM/system state, and execute recovery sub-plans to achieve verified task completion."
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
        { label: 'successful tool calls', value: `${results.toolSuccessCount} / ${state.taskHorizon}` },
        { label: 'environmental recoveries', value: `${results.recoveredErrors} error corrections` },
        {
          label: 'evaluation status',
          value: results.finalSuccess ? 'Task Completed & Verified' : 'Failed / Desynchronized',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
