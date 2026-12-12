import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const T = 100
type Sequence = 'alternating' | 'random'

/** Gradients z_t of the linear losses f_t(w) = z_t w on [-1, 1]. */
function gradients(sequence: Sequence, seed: number): number[] {
  if (sequence === 'alternating') return Array.from({ length: T }, (_, t) => (t === 0 ? 0.5 : t % 2 === 1 ? -1 : 1))
  const r = new Generator(keyFromPath(0, seed))
  return Array.from({ length: T }, () => (item(r.uniform([])) < 0.5 ? -1 : 1))
}

/** FTL and FTRL with ψ(w) = w²/2 on [-1, 1]: both are functions of the cumulative gradient S_t alone. */
function play(z: number[], eta: number) {
  const ftl: number[] = []
  const ftrl: number[] = []
  const regretFtl: number[] = []
  const regretFtrl: number[] = []
  let s = 0
  let lossFtl = 0
  let lossFtrl = 0
  for (let t = 0; t < T; t++) {
    const wFtl = s === 0 ? 0 : -Math.sign(s)
    const wFtrl = Math.max(-1, Math.min(1, -eta * s))
    ftl.push(wFtl)
    ftrl.push(wFtrl)
    lossFtl += z[t] * wFtl
    lossFtrl += z[t] * wFtrl
    s += z[t]
    // The best fixed decision in hindsight sits at the end of [-1, 1] opposite the sign of S_t.
    const best = -Math.abs(s)
    regretFtl.push(lossFtl - best)
    regretFtrl.push(lossFtrl - best)
  }
  return { ftl, ftrl, regretFtl, regretFtrl }
}

const ROUNDS = Array.from({ length: T }, (_, t) => t + 1)

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const SEQUENCES: { value: Sequence; label: string }[] = [
  { value: 'alternating', label: 'alternating' },
  { value: 'random', label: 'random ±1' },
]

/** Follow the leader against follow the regularised leader on one-dimensional linear losses. */
export function FtlFigure() {
  const tokens = useTokens()
  const { values, set } = useParams({ sequence: 'alternating' as Sequence, eta: 1 / Math.sqrt(2 * T), seed: 1 })
  const eta = values.eta
  const z = useMemo(() => gradients(values.sequence, values.seed), [values.sequence, values.seed])
  const result = useMemo(() => play(z, eta), [z, eta])
  const bound = useMemo(() => ROUNDS.map((t) => 1 / (2 * eta) + eta * t), [eta])

  const regretRange = useHeldRange(
    niceRange(padRange(extentOf([...result.regretFtl, ...result.regretFtrl, ...bound]) ?? [0, 1], 0.04)),
  )

  const buildDecisions = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'FTL', x: ROUNDS, y: result.ftl, colour: tokens.tab1 },
            { name: 'FTRL', x: ROUNDS, y: result.ftrl, colour: tokens.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round t', limits: [1, T] },
          y: { label: 'decision w_t', limits: [-1.05, 1.05] },
        },
      ),
    [result, tokens],
  )
  const buildRegret = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'FTL', x: ROUNDS, y: result.regretFtl, colour: tokens.tab1 },
            { name: 'FTRL', x: ROUNDS, y: result.regretFtrl, colour: tokens.tab0 },
            { name: 'FTRL bound 1/(2η) + ηt', x: ROUNDS, y: bound, colour: tokens.fg, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round t', limits: [1, T] },
          y: { label: 'regret against best fixed w', limits: regretRange },
        },
      ),
    [result, bound, regretRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Following the leader, with and without a regulariser"
      caption="Linear losses f_t(w) = z_t w on the interval [−1, 1]. With alternating gradients (z₁ = ½, then −1, +1, …) the leader flips every round to the end that the next loss punishes, and FTL's regret grows by 1 per round. FTRL with ψ(w) = w²/2 plays −ηS_t, a damped version of the same decision, and its regret stays under the bound 1/(2η) + ηt. A large η makes FTRL behave like FTL; a tiny η makes it sit at 0. On random signs the leader rarely switches and FTL does well."
      controls={
        <>
          <Choice
            label="gradients z_t"
            value={values.sequence}
            options={SEQUENCES}
            onChange={(v) => set({ sequence: v })}
          />
          <NumberField label="learning rate η" value={eta} onChange={(v) => set({ eta: v })} min={0.001} max={10} log />
          {values.sequence === 'random' && (
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={20}
              step={1}
              integer
            />
          )}
        </>
      }
      readouts={[
        { label: 'FTL regret', value: formatNumber(result.regretFtl[T - 1]) },
        { label: 'FTRL regret', value: formatNumber(result.regretFtrl[T - 1]) },
        { label: 'bound at T = 100', value: formatNumber(1 / (2 * eta) + eta * T) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildDecisions} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildRegret} />
      </div>
    </FigureFrame>
  )
}
