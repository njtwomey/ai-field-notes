import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, type Curve, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ALGORITHMS, DEFAULT_TUNING, laiRobbinsConstant, simulate, type AlgorithmId, type Tuning } from './bandits'
import { seededRand } from './rand'
import { slotColour, zeroRange } from '../../_shared/figure-helpers'

const START_MEANS = [0.6, 0.5, 0.45, 0.35, 0.2]
const HORIZONS = ['500', '1000', '2000', '5000'] as const
type Horizon = (typeof HORIZONS)[number]
const ARM_COUNTS = ['2', '3', '5'] as const
type ArmCount = (typeof ARM_COUNTS)[number]
type TuningKey = keyof Tuning

export type BanditSimulatorProps = {
  /** Algorithms switched on when the figure opens. */
  algorithms?: AlgorithmId[]
  /** Algorithms offered at all. Defaults to every algorithm. */
  offer?: AlgorithmId[]
  /** Tuning sliders to show. */
  tuning?: TuningKey[]
  /** Show the Lai-Robbins curve when the figure opens. */
  lowerBound?: boolean
  title?: string
  caption?: string
}

/** Every active algorithm on the same seeded reward draws, keyed by algorithm. Plain values in, so memoisation is exact. */
function simulateAll(
  activeKey: string,
  meansKey: string,
  horizon: number,
  runCount: number,
  seed: number,
  epsilon: number,
  etcM: number,
  decayC: number,
) {
  const ids = (activeKey ? activeKey.split(',') : []) as AlgorithmId[]
  const mu = meansKey.split(',').map(Number)
  const tuning = { epsilon, etcM, decayC }
  return new Map(ids.map((id) => [id, simulate(id, mu, horizon, runCount, seed, tuning, seededRand)] as const))
}

/**
 * A live Bernoulli bandit: cumulative pseudo-regret of several algorithms, averaged over seeded runs, and the share of
 * pulls one algorithm gives each arm. The arms' true means are draggable.
 */
export function BanditSimulator({
  algorithms = ['egreedy', 'ucb1', 'ts'],
  offer = ALGORITHMS.map((a) => a.id),
  tuning: tuningKeys = [],
  lowerBound = false,
  title = 'Bandit simulator',
  caption,
}: BanditSimulatorProps) {
  const t = useTokens()
  const [means, setMeans] = useState(START_MEANS)
  const { values, set } = useParams({
    armCount: '3' as ArmCount,
    horizon: '2000' as Horizon,
    runs: 20,
    seed: 1,
    epsilon: DEFAULT_TUNING.epsilon,
    decayC: DEFAULT_TUNING.decayC,
    etcM: DEFAULT_TUNING.etcM,
    showBound: lowerBound as boolean,
    focus: (algorithms[algorithms.length - 1] ?? 'ucb1') as AlgorithmId,
    // One switch per algorithm, in ALGORITHMS order.
    on: ALGORITHMS.map((a) => algorithms.includes(a.id)),
  })
  const focus = values.focus

  const k = Number(values.armCount)
  const T = Number(values.horizon)
  const armMeans = useMemo(() => means.slice(0, k), [means, k])
  const eps = values.epsilon
  const m = values.etcM
  const c = values.decayC
  const shown = ALGORITHMS.filter((a) => offer.includes(a.id))
  const isOn = (id: AlgorithmId) => values.on[ALGORITHMS.findIndex((a) => a.id === id)] ?? false
  const active = shown.filter((a) => isOn(a.id))

  // A string key, so the simulation reruns only when the set of algorithms changes, not on every render.
  const activeKey = active.map((a) => a.id).join(',')
  const meansKey = armMeans.join(',')
  const runCount = values.runs
  const seedValue = values.seed
  // The React Compiler cannot prove this memo is preserved and skips the component; the memo itself is exact, because
  // every dependency is a string or number, and it keeps the simulation from rerunning while a handle is dragged.
  /* oxlint-disable react/preserve-manual-memoization */
  const results = useMemo(
    () => simulateAll(activeKey, meansKey, T, runCount, seedValue, eps, m, c),
    [activeKey, meansKey, T, runCount, seedValue, eps, m, c],
  )
  /* oxlint-enable react/preserve-manual-memoization */

  const regretY = useHeldRange(zeroRange([...results.values()].flatMap((r) => r.regret)))
  const showBound = values.showBound
  const buildRegret = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = ALGORITHMS.filter((a) => results.has(a.id)).map((a) => {
        const r = results.get(a.id)
        return { name: a.label, x: r?.t ?? [], y: r?.regret ?? [], colour: slotColour(t, a.slot), width: 2 }
      })
      if (showBound) {
        const lr = laiRobbinsConstant(armMeans)
        const ts = results.values().next().value?.t ?? [T]
        curves.push({
          name: 'Lai–Robbins bound (asymptotic)',
          x: ts,
          y: ts.map((v) => lr * Math.log(v)),
          colour: t.fg,
          dash: 'dashed',
          width: 2,
        })
      }
      return cartesian(curves.length > 0 ? [lines(curves)] : [], {
        figure: fig,
        x: { label: 'round $t$', limits: [0, T] },
        y: { label: 'cumulative regret', limits: regretY },
      })
    },
    [results, showBound, armMeans, T, regretY, t],
  )

  const focused = active.find((a) => a.id === focus) ?? active[active.length - 1]
  const focusResult = focused ? results.get(focused.id) : undefined
  const buildArms = useCallback(
    (fig: Figure) => {
      const arms = armMeans.map((_, i) => i + 1)
      return cartesian(
        [
          ...(focused && focusResult
            ? [
                columns([
                  {
                    x: arms,
                    height: focusResult.pulls.map((p) => p / T),
                    width: 0.6,
                    name: 'share of pulls',
                    colour: slotColour(t, focused.slot),
                    opacity: 0.75,
                  },
                ]),
              ]
            : []),
          points([{ name: 'true mean', x: arms, y: armMeans, colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fig,
          x: { label: 'arm', limits: [0.5, k + 0.5], ticks: { interval: 1 } },
          y: { label: 'mean / share', limits: [0, 1] },
        },
      )
    },
    [armMeans, focused, focusResult, T, k, t],
  )

  const focusOptions = shown.filter((a) => isOn(a.id)).map((a) => ({ value: a.id, label: a.label }))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={title}
      caption={
        caption ??
        `Bernoulli arms with the true means shown as diamonds; drag a diamond's dark green handle to change an arm. Each curve is the cumulative pseudo-regret, the expected reward lost to pulling suboptimal arms, averaged over ${values.runs} seeded runs. Every algorithm sees the same reward draws. A curve that keeps a constant slope has linear regret; a curve that flattens has sublinear regret. The bars show how one algorithm split its pulls.`
      }
      controls={
        <>
          <Choice
            label="arms"
            value={values.armCount}
            options={ARM_COUNTS.map((v) => ({ value: v, label: v }))}
            onChange={(v) => set({ armCount: v })}
          />
          <Choice
            label="horizon $T$"
            value={values.horizon}
            options={HORIZONS.map((v) => ({ value: v, label: v }))}
            onChange={(v) => set({ horizon: v })}
          />
          <NumberField
            label="runs averaged"
            value={values.runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[1, 5, 20, 50]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
          {tuningKeys.includes('epsilon') && (
            <NumberField
              label="$\varepsilon$ (constant $\varepsilon$-greedy)"
              value={eps}
              onChange={(v) => set({ epsilon: v })}
              min={0}
              max={0.5}
              step={0.01}
            />
          )}
          {tuningKeys.includes('decayC') && (
            <NumberField
              label="$c$ (decaying $\varepsilon = \min(1, cK/t)$)"
              value={c}
              onChange={(v) => set({ decayC: v })}
              min={0.5}
              max={50}
              step={0.5}
              format={(v) => String(v)}
            />
          )}
          {tuningKeys.includes('etcM') && (
            <NumberField
              label="$m$ (explore-then-commit pulls per arm)"
              value={m}
              onChange={(v) => set({ etcM: v })}
              min={1}
              max={300}
              step={1}
              format={(v) => String(v)}
            />
          )}
          <Toggle label="Lai–Robbins bound" value={showBound} onChange={(v) => set({ showBound: v })} />
          {focusOptions.length > 1 && (
            <Select label="bars show" value={focus} options={focusOptions} onChange={(v) => set({ focus: v })} />
          )}
          {shown.map((a) => {
            const i = ALGORITHMS.findIndex((b) => b.id === a.id)
            return (
              <Toggle
                key={a.id}
                label={a.label}
                value={values.on[i] ?? false}
                onChange={(v) => set({ on: values.on.map((o, j) => (j === i ? v : o)) })}
              />
            )
          })}
        </>
      }
      readouts={active.map((a) => ({
        label: `${a.label}: regret`,
        value: formatNumber(results.get(a.id)?.regret.at(-1) ?? NaN),
      }))}
    >
      {/* min-w-0: a chart's fixed-width canvas would otherwise set its column's minimum and push the grid past the frame. */}
      <div className="grid gap-4 md:grid-cols-[2fr_1fr]">
        <ResponsiveChart className="min-w-0" aspect={480 / 280} build={buildRegret} />
        <ResponsiveChart
          className="min-w-0"
          aspect={240 / 280}
          build={buildArms}
          overlay={
            <DraggablePoints
              points={armMeans.map((v, i): [number, number] => [i + 1, v])}
              constrainEach={(i) => chain(alongAxis('y', i + 1), inBox([i + 1, i + 1], [0.01, 0.99]))}
              colour={t.tab5}
              labels={armMeans.map((_, i) => `arm ${i + 1}`)}
              onChange={(pts) =>
                setMeans((prev) =>
                  prev.map((v, j) => {
                    const p = pts[j]
                    return p ? Math.min(0.99, Math.max(0.01, Math.round(p[1] * 100) / 100)) : v
                  }),
                )
              }
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
