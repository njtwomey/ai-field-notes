import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { stepReliability, taskSuccessCurve } from '../_shared/agent-reliability'

const N_MAX = 60

/** Task success against the number of steps, with and without a check that catches and retries wrong steps. */
export function CompoundingErrors() {
  const t = useTokens()
  const { values, set } = useParams({ q: 0.95, d: 0.8, r: 1, n: 20 })
  const { q, d, r, n } = values

  const plain = useMemo(() => taskSuccessCurve(q, N_MAX), [q])
  const step = useMemo(() => stepReliability(q, d, r), [q, d, r])
  const checked = useMemo(() => taskSuccessCurve(step.success, N_MAX), [step])
  const limit = useMemo(() => taskSuccessCurve(q / (1 - (1 - q) * d), N_MAX), [q, d])
  const plainAt = plain.success[n - 1] ?? 0
  const checkedAt = checked.success[n - 1] ?? 0

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: plain.n, y: plain.success, name: 'no checks', colour: t.tab1 },
            { x: checked.n, y: checked.success, name: `check and up to ${r} retries`, colour: t.tab0 },
            { x: limit.n, y: limit.success, name: 'unlimited retries', colour: t.muted, dash: 'dashed' },
          ]),
          points([{ x: [n, n], y: [plainAt, checkedAt], colour: t.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'steps in the task $n$', limits: [0, N_MAX] },
          y: { label: 'probability the task succeeds', limits: [0, 1] },
        },
      ),
    [plain, checked, limit, n, plainAt, checkedAt, r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Errors compound over the steps of an agent"
      caption="Each step of a task is right with probability $q$, and the task succeeds only if every step is. The orange curve is $q^n$ for a task of $n$ steps. The blue curve adds a check after each step that catches a wrong step with probability $d$ and retries it, at most $r$ times; the dashed curve allows unlimited retries. Drag the vertical line to read off a horizon. Retries cannot fix what the check misses: a step stays wrong with probability about $(1 - q)(1 - d)$, which sets the ceiling."
      controls={
        <>
          <NumberField
            label="step accuracy $q$"
            value={q}
            onChange={(v) => set({ q: v })}
            min={0.5}
            max={0.999}
            step={0.005}
            ladder={[0.9, 0.95, 0.99]}
          />
          <NumberField
            label="check catches a wrong step $d$"
            value={d}
            onChange={(v) => set({ d: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.5, 0.8, 1]}
          />
          <NumberField
            label="retries per step $r$"
            value={r}
            onChange={(v) => set({ r: v })}
            min={0}
            max={10}
            step={1}
            integer
            ladder={[0, 1, 2, 5]}
          />
        </>
      }
      readouts={[
        { label: `success at n = ${n}, no checks`, value: formatNumber(plainAt) },
        { label: `success at n = ${n}, with checks`, value: formatNumber(checkedAt) },
        { label: 'step accuracy with checks', value: formatNumber(step.success) },
        { label: 'attempts per step', value: formatNumber(step.attempts) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={n}
            onChange={(x) => set({ n: Math.min(N_MAX, Math.max(1, Math.round(x))) })}
            min={1}
            max={N_MAX}
            step={1}
            label="steps $n$"
          />
        }
      />
    </FigureFrame>
  )
}
