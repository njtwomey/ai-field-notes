import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Controls, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { adaptiveFilter } from 'omai-engine/signal'
import { item, toFlat } from 'omai-engine/tensor'

const M = 8
const STEPS = 800
const RUNS = 20
const NOISE = 0.01
const UNKNOWN = [0.8, -0.5, 0.35, 0.2, -0.15, 0.1, 0.05, -0.02]
const FLIPPED = UNKNOWN.map((v) => -v)
/** The unknown system flips sign halfway, to show tracking. */
const CHANGE = 400
const T = Array.from({ length: STEPS }, (_, n) => n)
const toDb = (v: number) => Math.max(-40, 10 * Math.log10(Math.max(v, 1e-12)))

/** Input u (AR(1) with correlation a, unit variance) and the noisy desired output d of one run, drawn in order. */
function draw(g: Generator, a: number, steps: number, system: (n: number) => readonly number[]) {
  const u: number[] = []
  const d: number[] = []
  let prev = item(g.normal([]))
  for (let n = 0; n < steps; n++) {
    prev = a * prev + Math.sqrt(1 - a * a) * item(g.normal([]))
    u.push(prev)
    const h = system(n)
    d.push(h.reduce((s, hk, k) => s + hk * (u[n - k] ?? 0), 0) + Math.sqrt(NOISE) * item(g.normal([])))
  }
  return { u, d }
}

/**
 * RLS and NLMS identifying the same system from strongly correlated input, averaged over runs. The system changes at
 * n = 400, so the forgetting factor's effect on tracking is visible as well as the convergence speed.
 */
export function RlsVsLms() {
  const { values, set } = useParams({ lambda: 0.99, corr: 0.9 })
  const tokens = useTokens()

  const r = useMemo(() => {
    const rls = new Array<number>(STEPS).fill(0)
    const nlms = new Array<number>(STEPS).fill(0)
    for (let run = 0; run < RUNS; run++) {
      const { u, d } = draw(new Generator(keyFromPath(0, 77 + run)), values.corr, STEPS, (n) =>
        n < CHANGE ? UNKNOWN : FLIPPED,
      )
      // RLS with forgetting factor λ from P = 100 I; NLMS with μ̃ = 0.5 for comparison.
      const eR = toFlat(adaptiveFilter('rls', u, d, { taps: M, mu: values.lambda, eps: 0.01 }).e)
      const eL = toFlat(adaptiveFilter('nlms', u, d, { taps: M, mu: 0.5, eps: 1e-6 }).e)
      for (let n = 0; n < STEPS; n++) {
        rls[n] += (eR[n] * eR[n]) / RUNS
        nlms[n] += (eL[n] * eL[n]) / RUNS
      }
    }
    return { rls: rls.map(toDb), nlms: nlms.map(toDb) }
  }, [values.lambda, values.corr])

  const memory = values.lambda < 1 ? 1 / (1 - values.lambda) : Infinity
  // The iteration axis only grows.
  const xRange = useHeldRange(T)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'NLMS (μ̃ = 0.5)', x: T, y: r.nlms, colour: tokens.tab0 },
            { name: `RLS (λ = ${values.lambda})`, x: T, y: r.rls, colour: tokens.tab1 },
            {
              name: 'noise floor',
              x: [0, STEPS],
              y: [toDb(NOISE), toDb(NOISE)],
              colour: tokens.tab2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'iteration n', limits: xRange },
          y: { label: 'mean-squared error (dB)', limits: [-40, 10] },
        },
      ),
    [r, values.lambda, xRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="RLS against NLMS on correlated input"
      caption="Both filters identify an 8-tap system from AR(1) input with correlation a; at n = 400 the system flips sign. RLS whitens the input through its inverse-correlation estimate P, so its convergence does not depend on the eigenvalue spread: it reaches the floor in a few tens of samples where NLMS takes hundreds. The forgetting factor λ sets RLS's memory, about 1/(1 − λ) samples: λ = 1 never forgets and cannot track the change; smaller λ tracks faster but leaves more excess error."
      controls={
        <Controls>
          <NumberField
            label="forgetting factor λ"
            value={values.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.9}
            max={1}
            step={0.005}
          />
          <NumberField
            label="input correlation a"
            value={values.corr}
            onChange={(v) => set({ corr: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
        </Controls>
      }
      readouts={[
        {
          label: 'effective memory 1/(1 − λ)',
          value: Number.isFinite(memory) ? `${formatNumber(memory)} samples` : '∞',
        },
      ]}
    >
      <ResponsiveChart aspect={2.4} narrowAspect={1.5} build={build} />
    </FigureFrame>
  )
}

/** An axis range that only grows: the union of every data range seen so far, made nice. */
function useHeldRange(values: readonly number[]): Range {
  const fit = niceRange(padRange(extentOf(values.filter(Number.isFinite)) ?? [0, 1], 0.04))
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}
