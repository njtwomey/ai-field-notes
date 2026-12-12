import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { APPLIANCES, exactPosterior, meanFieldPosterior, simulate } from './fhmm'

const N = 200
const T = Array.from({ length: N }, (_, n) => n + 1)
const X_LIMITS: Range = [0.5, N + 0.5]

/** A 0/1 sequence as a step line, so each state covers the width of its time step. */
function steps(values: number[]): { x: number[]; y: number[] } {
  return { x: values.flatMap((_, t) => [t + 0.5, t + 1.5]), y: values.flatMap((v) => [v, v]) }
}

/** An axis range that only grows (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** One appliance's panel: its true on/off state, the exact posterior and the mean-field approximation. */
function appliancePanel(t: Tokens, truth: number[], exact: number[], mf: number[]) {
  return (fig: Figure) =>
    cartesian(
      [
        lines([
          { name: 'on (truth)', ...steps(truth), colour: t.tab2, width: 2, area: true },
          { name: 'exact p(on | x)', x: T, y: exact, colour: t.tab0, width: 2 },
          { name: 'mean-field q(on)', x: T, y: mf, colour: t.tab1, width: 2, dash: 'dashed' },
        ]),
      ],
      { figure: fig, x: { label: 'time step', limits: X_LIMITS }, y: { label: 'p(on)', limits: [0, 1] } },
    )
}

/**
 * Energy disaggregation with an additive factorial HMM: each appliance is a two-state chain, and the meter reads the
 * sum of their powers plus noise. Exact inference over all 2^M joint states is compared with structured mean field.
 */
export function Disaggregation() {
  const t = useTokens()
  const { values, set } = useParams({ count: 3, sigma: 100, seed: 1 })
  const { count, sigma, seed } = values

  const r = useMemo(() => {
    const apps = APPLIANCES.slice(0, count)
    const sim = simulate(apps, N, sigma, seed)
    const exact = exactPosterior(apps, sim.x, sigma)
    const mf = meanFieldPosterior(apps, sim.x, sigma)
    const accuracy = (q: number[][]) =>
      q.reduce((s, row, m) => s + row.filter((p, n) => (p > 0.5 ? 1 : 0) === sim.states[m][n]).length, 0) /
      (N * apps.length)
    const total = steps(T.map((_, n) => apps.reduce((s, a, m) => s + a.power * sim.states[m][n], 0)))
    return { apps, sim, exact, mf, total, exactAccuracy: accuracy(exact), mfAccuracy: accuracy(mf) }
  }, [count, sigma, seed])
  const M = r.apps.length
  const K = 2

  const yRange = useHeldRange(niceRange(padRange(extentOf([...r.total.y, ...r.sim.x]) ?? [0, 1], 0.04)))
  const buildMeter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true total power', ...r.total, colour: t.tab2, width: 2, area: true },
            { name: 'meter reading x', x: T, y: r.sim.x, colour: t.tab0, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'time step', limits: X_LIMITS }, y: { label: 'power (W)', limits: yRange } },
      ),
    [r, yRange, t],
  )
  const panels = useMemo(() => r.apps.map((_, m) => appliancePanel(t, r.sim.states[m], r.exact[m], r.mf[m])), [r, t])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One meter, several appliances"
      caption="The meter reads only the total power. Each appliance is a two-state hidden chain, and the factorial HMM infers which appliances are on. Exact inference runs forward–backward over all 2^M combinations; structured mean field runs one forward–backward per appliance against the others' expected power. With more appliances and more noise, combinations with similar totals (a kettle against a heater plus a microwave) become hard to tell apart, and mean field can lock onto the wrong one."
      controls={
        <>
          <NumberField
            label="appliances M"
            value={count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="meter noise σ (W)"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={10}
            max={400}
            step={10}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: 'joint states Kᴹ', value: K ** M },
        { label: 'exact cost per step K²ᴹ', value: K ** (2 * M) },
        { label: 'mean-field cost per step and sweep M·K²', value: M * K * K },
        { label: 'exact accuracy', value: `${formatNumber(100 * r.exactAccuracy)}%` },
        { label: 'mean-field accuracy', value: `${formatNumber(100 * r.mfAccuracy)}%` },
      ]}
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildMeter} />
        <div className="grid gap-3 md:grid-cols-2">
          {r.apps.map((a, m) => (
            <div key={a.name} className="min-w-0 space-y-1">
              <div className="text-center text-xs text-muted-foreground">
                {a.name}, {a.power} W
              </div>
              <ResponsiveChart aspect={360 / 170} narrowAspect={1.6} build={panels[m]} />
            </div>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}
