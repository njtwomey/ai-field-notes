import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { successiveHalvingSchedule, type AshaSchedule, type SimulationState } from 'omai-engine/tune'
import { learningCurves, simulate, spentOf } from '../_shared/learningCurves'

const slotOf = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** Promotions out of a rung that are not among the rung's best ⌊size/η⌋ once every evaluation in it is known. */
function mispromotions(s: SimulationState, eta: number) {
  let count = 0
  const rungs = new Set(s.evaluations.map((e) => e.rung))
  for (const k of rungs) {
    const sorted = s.evaluations.filter((e) => e.rung === k).sort((a, b) => a.loss - b.loss || a.config - b.config)
    const top = new Set(sorted.slice(0, Math.floor(sorted.length / eta)).map((e) => e.config))
    // A promotion records the rung it moves the configuration to.
    count += s.promotions.filter((p) => p.rung === k + 1 && !top.has(p.config)).length
  }
  return count
}

/** One run's facts: when the first full-budget result arrived, and how busy the workers were. */
function summary(s: SimulationState, R: number, workers: number) {
  const full = s.evaluations.filter((e) => e.budget === R).map((e) => e.end)
  return { firstFull: full.length ? Math.min(...full) : NaN, busy: spentOf(s.evaluations) / (workers * s.time) }
}

/**
 * Synchronous successive halving against ASHA on simulated workers (`simulateSchedule`): each bar is one evaluation,
 * from its start to its end, on the worker that ran it, coloured by rung. Training time equals the budget.
 */
export function AshaTimeline() {
  const { values: state, set } = useParams({ n: 81, maxBudget: 9, eta: 3, workers: 8, crossing: 0.5, seed: 4 })
  const { n, maxBudget, eta, workers, crossing, seed } = state

  const runs = useMemo(() => {
    const curves = learningCurves(keyFromPath(0, 'asha', seed), {
      n,
      budgets: Array.from({ length: maxBudget }, (_, i) => i + 1),
      crossing,
      noise: 0,
    })
    const schedule = successiveHalvingSchedule({
      nConfigs: n,
      minResource: 1,
      maxResource: maxBudget,
      reductionFactor: eta,
    })
    // ASHA over the same rungs, starting at most n configurations (the rows of the table).
    const asynchronous: AshaSchedule = {
      kind: 'asha',
      reductionFactor: eta,
      minResource: 1,
      maxResource: maxBudget,
      rungs: schedule.brackets[0].rungs.map((g) => g.resource),
    }
    const sync = simulate(curves, schedule, workers)
    const asha = simulate(curves, asynchronous, workers)
    const final = (s: SimulationState) => (s.incumbent ? curves.final[s.incumbent.config] : NaN)
    return { sync, asha, rungs: schedule.brackets[0].rungs.length, final, best: curves.final[curves.best] }
  }, [n, maxBudget, eta, workers, crossing, seed])

  const horizon = Math.ceil(Math.max(runs.sync.time, runs.asha.time))
  const playback = usePlayback(horizon + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [runs, pause, seek])
  const now = Math.min(playback.frame, horizon)

  const sync = summary(runs.sync, maxBudget, workers)
  const asha = summary(runs.asha, maxBudget, workers)
  const height = Math.min(320, 70 + 22 * workers)
  const barWidth = Math.max(3, Math.min(12, 120 / workers))
  const t = useTokens()
  const panel = useCallback(
    (s: SimulationState, firstFull: number, label: string) => (fig: Figure) => {
      const bars = Array.from({ length: runs.rungs }, (_, k) => {
        const evs = s.evaluations.filter((e) => e.rung === k && e.start < now)
        return {
          name: `rung ${k}`,
          x: evs.flatMap((e) => [e.start + 0.04, Math.max(e.start + 0.08, Math.min(e.end, now) - 0.04), NaN]),
          y: evs.flatMap((e) => [e.worker, e.worker, NaN]),
          colour: slotOf(t, k),
          width: barWidth,
        }
      })
      return cartesian(
        [
          lines(bars),
          ...(Number.isFinite(firstFull) && firstFull <= now
            ? [
                referenceLines(
                  { x: [{ value: firstFull, label: `${label}: first full-budget result` }] },
                  { colour: t.fg, dash: 'dashed' },
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'simulated time (budget units)', limits: [0, horizon] },
          y: {
            label: 'worker',
            limits: [-0.7, workers - 0.3],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
        },
      )
    },
    [runs, now, horizon, workers, barWidth, t],
  )
  const buildSync = useMemo(() => panel(runs.sync, sync.firstFull, 'synchronous'), [panel, runs, sync.firstFull])
  const buildAsha = useMemo(() => panel(runs.asha, asha.firstFull, 'ASHA'), [panel, runs, asha.firstFull])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Synchronous successive halving against ASHA"
      caption="Simulated workers run the same successive-halving schedule over the same learning curves; an evaluation takes as long as its budget. Each bar is one evaluation on one worker, coloured by rung. Top: synchronous successive halving, which starts a rung only when the previous rung has finished, so workers idle at the end of each rung and no configuration reaches R until the lower rungs are complete. Bottom: ASHA, which promotes a configuration as soon as it is in the top 1/η of the results its rung has so far, and otherwise starts a new configuration at the bottom rung. Play through time to see the first full-budget result arrive much earlier under ASHA. ASHA promotes a few configurations that a full rung would not have, so it spends somewhat more budget."
      playback={playback}
      controls={
        <>
          <NumberField
            label="configurations n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={3}
            max={243}
            integer
            ladder={[27, 81, 243]}
            slider={false}
          />
          <NumberField
            label="maximum budget R"
            value={maxBudget}
            onChange={(v) => set({ maxBudget: v })}
            min={3}
            max={81}
            integer
            ladder={[9, 27]}
            slider={false}
          />
          <NumberField
            label="reduction factor η"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={2}
            max={4}
            integer
            ladder={[2, 3, 4]}
            slider={false}
          />
          <NumberField
            label="workers"
            value={workers}
            onChange={(v) => set({ workers: v })}
            min={1}
            max={32}
            integer
            ladder={[4, 8, 16]}
            slider={false}
          />
          <NumberField
            label="crossing κ"
            value={crossing}
            onChange={(v) => set({ crossing: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `time ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'first result at R: synchronous / ASHA', value: `${sync.firstFull} / ${asha.firstFull}` },
        { label: 'total time: synchronous / ASHA', value: `${runs.sync.time} / ${runs.asha.time}` },
        {
          label: 'budget spent: synchronous / ASHA',
          value: `${spentOf(runs.sync.evaluations)} / ${spentOf(runs.asha.evaluations)}`,
        },
        {
          label: 'workers busy: synchronous / ASHA',
          value: `${Math.round(100 * sync.busy)}% / ${Math.round(100 * asha.busy)}%`,
        },
        { label: 'ASHA mispromotions', value: String(mispromotions(runs.asha, eta)) },
        {
          label: 'final loss returned: synchronous / ASHA / best',
          value: `${runs.final(runs.sync).toFixed(3)} / ${runs.final(runs.asha).toFixed(3)} / ${runs.best.toFixed(3)}`,
        },
      ]}
    >
      <div className="grid gap-2">
        <div className="text-xs text-muted-foreground">synchronous successive halving</div>
        <ResponsiveChart aspect={720 / height} narrowAspect={360 / height} build={buildSync} />
        <div className="text-xs text-muted-foreground">asynchronous successive halving (ASHA)</div>
        <ResponsiveChart aspect={720 / height} narrowAspect={360 / height} build={buildAsha} />
      </div>
    </FigureFrame>
  )
}
