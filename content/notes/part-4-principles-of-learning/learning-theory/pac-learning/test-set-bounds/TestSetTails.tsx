import { useCallback, useMemo } from 'react'
import { binomial, keyFromPath } from 'omai-engine/random'
import { chernoffKlBound, hoeffdingBound } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const FLOOR = 1e-4
const TRIALS = 5000
const POINTS = 60

/**
 * The relative-entropy (Chernoff) bound on P(|test error − R| ≥ t), exp(−m kl(R + t ‖ R)) + exp(−m kl(R − t ‖ R)) capped
 * at 1; a side whose threshold leaves [0, 1] contributes 0.
 */
function chernoffTwoSided(m: number, risk: number, t: number) {
  const upper = risk + t <= 1 ? chernoffKlBound(m, risk, risk + t) : 0
  const lower = risk - t >= 0 ? chernoffKlBound(m, risk, risk - t) : 0
  return Math.min(1, upper + lower)
}

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

const floor = (a: ArrayLike<number>) => Array.from(a, (v) => Math.max(FLOOR, v))

/**
 * The test error of a classifier with true risk R on m held-out examples is the mean of m Bernoulli(R) losses. The
 * figure draws many test sets and plots how often the test error misses R by at least t, beside Hoeffding's bound and
 * the relative-entropy (Chernoff) bound that the exact binomial inversion tightens further.
 */
export function TestSetTails() {
  const tk = useTokens()
  const { values, set } = useParams({ risk: 0.05, m: 1000, t: 0.02, delta: 0.05, seed: 1 })
  const { risk, m, t, delta, seed } = values
  // The deviations worth plotting shrink like 1/√m.
  const tMax = Math.min(0.5, 2.5 / Math.sqrt(m))
  const thresholds = useMemo(() => Array.from({ length: POINTS }, (_, i) => ((i + 1) * tMax) / POINTS), [tMax])
  const c = useMemo(() => {
    // A test error is the mean of m Bernoulli(R) losses: a Binomial(m, R) count over m.
    const errors = toFlat(binomial(keyFromPath(0, 'test-set-bounds', seed), m, risk, [TRIALS]))
    const deviations = errors.map((k) => Math.abs(k / m - risk))
    return {
      t: thresholds,
      // A deviation at exactly t counts in the tail, up to a tolerance that keeps the lattice values of k / m.
      empirical: thresholds.map((v) => deviations.filter((d) => d >= v - 1e-12).length / TRIALS),
      chernoff: thresholds.map((v) => chernoffTwoSided(m, risk, v)),
      hoeffding: thresholds.map((v) => hoeffdingBound(m, v)),
    }
  }, [risk, m, seed, thresholds])
  const at = { chernoff: chernoffTwoSided(m, risk, t), hoeffding: hoeffdingBound(m, t) }
  // The simulated tail at the grid deviation nearest to t.
  const nearest = Math.min(POINTS - 1, Math.max(0, Math.round((t / tMax) * POINTS) - 1))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'simulated',
              x: c.t,
              y: Array.from(c.empirical, (v) => (v > 0 ? v : NaN)),
              colour: tk.fg,
              width: 2,
              markers: true,
            },
            { name: 'relative-entropy (Chernoff)', x: c.t, y: floor(c.chernoff), colour: tk.tab0, width: 2 },
            { name: 'Hoeffding', x: c.t, y: floor(c.hoeffding), colour: tk.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'deviation t = |test error − R(h)|', limits: [0, tMax] },
          y: { label: 'probability of a deviation ≥ t', limits: [FLOOR, 1], scale: 'log' },
        },
      ),
    [c, tMax, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How far a test error strays from the true risk"
      purpose="A test error is the mean of m independent Bernoulli(R) losses. Hoeffding's bound on its deviation ignores R; the relative-entropy bound uses it and sits far closer to the simulated tail when R is small."
      controls={
        <>
          <NumberField
            label="true risk R(h)"
            value={risk}
            onChange={(v) => set({ risk: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="test examples m"
            value={m}
            onChange={(v) => set({ m: v })}
            min={20}
            max={5000}
            integer
            ladder={[100, 300, 1000, 3000]}
          />
          <NumberField
            label="deviation t"
            value={t}
            onChange={(v) => set({ t: v })}
            min={0.001}
            max={0.5}
            step={0.001}
          />
          <NumberField
            label="confidence δ"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0.001}
            max={0.5}
            step={0.001}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={9999} integer />
        </>
      }
      readouts={[
        { label: `simulated at t ≈ ${fmt(c.t[nearest])}`, value: fmt(c.empirical[nearest]) },
        { label: 'relative-entropy bound', value: fmt(at.chernoff) },
        { label: 'Hoeffding bound', value: fmt(at.hoeffding) },
        { label: 'δ', value: fmt(delta) },
      ]}
      caption="Each of 5,000 simulated test sets has $m$ examples, each misclassified with probability $R(h)$. The ink curve is the fraction of test sets whose error misses $R(h)$ by at least $t$ (two-sided; it ends where no test set missed by that much). The green curve is Hoeffding's bound $2\exp(-2mt^2)$ and the blue curve the relative-entropy bound $\exp(-m\,\mathrm{kl}(R + t \,\|\, R)) + \exp(-m\,\mathrm{kl}(R - t \,\|\, R))$, both floored at $10^{-4}$. A bound at confidence $\delta$ is the deviation where its curve crosses the horizontal $\delta$ line. Drag the vertical line to read the three tails at one deviation, and the horizontal line to change $\delta$. At the opening values ($R(h) = 0.05$, $m = 1000$, $\delta = 0.05$) the relative-entropy curve crosses $\delta$ at $t = 0.019$ and Hoeffding's at $t = 0.043$."
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.2}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={tk.tab1}
              axis="x"
              value={Math.min(t, tMax)}
              onChange={(v) => set({ t: v })}
              min={0.001}
              max={tMax}
              step={0.001}
              label="t"
            />
            <DraggableLine
              colour={tk.tab1}
              axis="y"
              value={delta}
              onChange={(v) => set({ delta: Math.max(0.001, Math.min(0.5, Number(v.toPrecision(3)))) })}
              label="δ"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
