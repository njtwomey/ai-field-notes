import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { ELLA_DEFAULTS, ellaStudy } from '../_shared/ella'

const fixed2 = (v: number | undefined) => (v === undefined ? '…' : v.toFixed(2))

/** ELLA's error on new tasks against the number of earlier tasks, beside single-task ridge and the true basis. */
export function EllaForwardTransfer() {
  const t = useTokens()
  const { values, set } = useParams({ seen: 10, newRows: 6, noise: 1, mu: 0.05, tasks: 20, seed: 4 })
  const { seen, newRows, noise, mu, tasks, seed } = values
  const study = useMemo(
    () => ellaStudy({ ...ELLA_DEFAULTS, newRows, noise, mu, tasks, seed }),
    [newRows, noise, mu, tasks, seed],
  )
  const shown = Math.min(Math.max(0, Math.round(seen)), tasks)

  const build = useCallback(
    (fig: Figure) => {
      const flat = (v: number) => ({ x: [0, tasks], y: [v, v] })
      const all = [...study.ella, study.single, study.oracle, study.zero]
      const low = Math.min(...all) * 0.7
      const high = Math.max(...all) * 1.4
      return cartesian(
        [
          lines([
            { name: 'ELLA: lasso code on the learnt basis', x: study.seen, y: study.ella, colour: t.tab0, width: 2 },
            { name: 'single-task ridge', ...flat(study.single), colour: t.tab1, dash: 'dashed' },
            { name: 'code on the true basis', ...flat(study.oracle), colour: t.fg, dash: 'dashed', width: 1 },
            { name: 'predicting zero', ...flat(study.zero), colour: t.muted, dash: 'dotted', width: 1 },
          ]),
          points([{ x: [shown], y: [study.ella[shown] ?? 0], colour: t.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'earlier tasks learnt', limits: [0, tasks] },
          y: { label: 'excess test error on a new task', scale: 'log', limits: [low, high] },
        },
      )
    },
    [study, shown, tasks, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward transfer through a shared basis"
      caption="Linear regression tasks in d = 10 dimensions whose weights are sparse combinations, two of k = 4 columns, of one hidden basis; targets carry standard normal noise. ELLA meets earlier tasks of 40 examples one at a time, starting from a random basis: for each it fits the task by least squares, computes a lasso code on the current basis and updates the basis in closed form (omai-engine linearModel, kron, linalg.solve). After each earlier task, 40 new tasks with a few examples each are fitted three ways: a lasso code on ELLA's basis, ridge regression on the task alone with its penalty chosen by leave-one-out (ridgeLoo), and a lasso code on the true basis. The curve is the mean excess test error |θ̂ − θ|², log scale. Drag the vertical line to read the error after a given number of earlier tasks. At the defaults (6 examples per new task, seed 4) ELLA's random starting basis is worse than learning alone (64.8 against 14.1); after one earlier task it is better (12.5), and after 17 it is within 2% of the true basis (3.71 against 3.66). With 2 examples per new task a code of four numbers is not determined, and ELLA stays worse than ridge (31.8 against 19.5 after 20 tasks); with 20 examples ridge reaches 0.97 and ELLA 0.33."
      controls={
        <>
          <NumberField
            label="examples per new task"
            value={newRows}
            onChange={(v) => set({ newRows: v })}
            min={2}
            max={40}
            step={1}
            integer
            ladder={[2, 6, 20]}
            slider={false}
          />
          <NumberField
            label="earlier tasks"
            value={tasks}
            onChange={(v) => set({ tasks: v, seen: Math.min(seen, v) })}
            min={1}
            max={40}
            step={1}
            integer
            ladder={[10, 20, 40]}
            slider={false}
          />
          <NumberField
            label="noise standard deviation"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="lasso weight μ"
            value={mu}
            onChange={(v) => set({ mu: v })}
            min={0.001}
            max={1}
            log
            ladder={[0.01, 0.05, 0.2]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={99}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: `ELLA after ${shown} earlier tasks`, value: fixed2(study.ella[shown]) },
        { label: 'single-task ridge', value: fixed2(study.single) },
        { label: 'code on the true basis', value: fixed2(study.oracle) },
        { label: 'predicting zero', value: fixed2(study.zero) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={shown}
            min={0}
            max={tasks}
            step={1}
            label="earlier tasks"
            onChange={(v) => set({ seen: Math.round(Math.min(tasks, Math.max(0, v))) })}
          />
        }
      />
    </FigureFrame>
  )
}
