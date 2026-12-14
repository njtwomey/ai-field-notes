import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { teamCurves, type TeamModel } from '../_shared/multi-agent-model'

const N_MAX = 16

/** Accuracy and cost against team size: independent voting on a depth task, orchestrated workers on a breadth task. */
export function TeamScaling() {
  const t = useTokens()
  const { values, set } = useParams({
    p: 0.7,
    correlation: 0.3,
    subtopics: 12,
    capacity: 3,
    handoff: 0.05,
    n: 4,
  })
  const { p, correlation, subtopics, capacity, handoff, n } = values
  const model: TeamModel = useMemo(
    () => ({ p, correlation, subtopics, capacity, q: 0.9, handoff, overhead: 0.2 }),
    [p, correlation, subtopics, capacity, handoff],
  )
  const curves = useMemo(() => teamCurves(N_MAX, model), [model])
  const here = curves.points[n - 1]
  const votingAcc = curves.points.map((x) => x.votingAccuracy)
  const orchAcc = curves.points.map((x) => x.orchestratedAccuracy)
  const votingCost = curves.points.map((x) => x.votingCost)
  const orchCost = curves.points.map((x) => x.orchestratedCost)
  const nextN = (x: number) => set({ n: Math.min(N_MAX, Math.max(1, Math.round(x))) })

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: curves.n, y: votingAcc, name: 'depth task: independent agents vote', colour: t.tab0, markers: true },
            { x: curves.n, y: orchAcc, name: 'breadth task: orchestrator and workers', colour: t.tab1, markers: true },
          ]),
          points([
            {
              x: [n, n],
              y: [here?.votingAccuracy ?? 0, here?.orchestratedAccuracy ?? 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'agents (voters or workers)', limits: [0.5, N_MAX + 0.5] },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      ),
    [curves, votingAcc, orchAcc, here, n, t],
  )

  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: curves.n, y: votingCost, name: 'voting', colour: t.tab0, markers: true },
            { x: curves.n, y: orchCost, name: 'orchestrated', colour: t.tab1, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'agents (voters or workers)', limits: [0.5, N_MAX + 0.5] },
          y: { label: 'cost in single-agent runs', limits: [0, N_MAX + 1] },
        },
      ),
    [curves, votingCost, orchCost, t],
  )

  const handle = (
    <DraggableLine colour={t.tab2} axis="x" value={n} onChange={nextN} min={1} max={N_MAX} step={1} label="agents" />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="When more agents pay for themselves"
      caption="A simple model of two kinds of task. On a depth task with one right answer, agents answer independently, each right with probability $p$, and take a majority vote; with probability $\rho$ all of them share one answer, an error mode they have in common, so accuracy levels off below 1 at $\rho p + (1 - \rho)$. On a breadth task of $M$ subtopics, of which one context holds $\kappa$, an orchestrator splits the work among workers; accuracy rises until the workers cover every subtopic, then stays flat, below a single worker's accuracy of 0.9 by the chance that a result is lost in the handoff. Cost counts single-agent runs: voting pays one run per agent, and orchestration pays for the subtopics covered plus 0.2 of a run per worker for messages and summaries. Drag the vertical line to read off a team size."
      controls={
        <>
          <NumberField
            label="one agent's accuracy $p$"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.3}
            max={0.95}
            step={0.05}
            ladder={[0.5, 0.7, 0.9]}
          />
          <NumberField
            label="shared errors $\rho$"
            value={correlation}
            onChange={(v) => set({ correlation: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.3, 0.6]}
          />
          <NumberField
            label="subtopics $M$"
            value={subtopics}
            onChange={(v) => set({ subtopics: v })}
            min={1}
            max={40}
            step={1}
            integer
            ladder={[6, 12, 24]}
          />
          <NumberField
            label="subtopics per context $\kappa$"
            value={capacity}
            onChange={(v) => set({ capacity: v })}
            min={1}
            max={12}
            step={1}
            integer
            ladder={[2, 3, 6]}
          />
          <NumberField
            label="handoff loss"
            value={handoff}
            onChange={(v) => set({ handoff: v })}
            min={0}
            max={0.5}
            step={0.01}
            ladder={[0, 0.05, 0.15]}
          />
        </>
      }
      readouts={[
        {
          label: `voting, ${n} agents`,
          value: `accuracy ${formatNumber(here?.votingAccuracy ?? 0)}, cost ${formatNumber(here?.votingCost ?? 0)}`,
        },
        {
          label: `orchestrated, ${n} workers`,
          value: `accuracy ${formatNumber(here?.orchestratedAccuracy ?? 0)}, cost ${formatNumber(here?.orchestratedCost ?? 0)}`,
        },
        { label: 'breadth covered', value: formatNumber(here?.coverage ?? 0) },
        { label: 'voting ceiling $\\rho p + (1 - \\rho)$', value: formatNumber(correlation * p + (1 - correlation)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={buildAccuracy} overlay={handle} />
      <ResponsiveChart aspect={720 / 220} narrowAspect={1.4} build={buildCost} overlay={handle} />
    </FigureFrame>
  )
}
