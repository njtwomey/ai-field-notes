/**
 * Concentration inequalities against simulated tails, McDiarmid on a function that is not a sum, and the law of large
 * numbers and central limit theorem by simulation, on omai-engine (the bounds of omai-engine/stats, the summand laws of
 * omai-engine/dists; the simulations are in concentration-study.ts).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { normal } from 'omai-engine/dists'
import { cartesian, density, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  concentrationStudy,
  lawMoments,
  mcdiarmidStudy,
  runningMeans,
  standardisedSums,
  type SummandLaw,
  tailBounds,
} from './concentration-study'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')
const BOUNDED: { value: SummandLaw; label: string }[] = [
  { value: 'bernoulli', label: 'Bernoulli(p)' },
  { value: 'uniform', label: 'uniform on [0, 1]' },
  { value: 'arcsine', label: 'arcsine on [0, 1]' },
]
const ALL: { value: SummandLaw; label: string }[] = [
  ...BOUNDED,
  { value: 'exponential', label: 'exponential (unbounded)' },
  { value: 'pareto', label: 'Pareto α = 1.5 (infinite variance)' },
]
const FLOOR = 1e-5
const floorAt = (a: readonly number[], low: number) => a.map((v) => Math.max(low, v))

/** The value, once it has stopped changing for `ms`: a simulation runs when a control settles, not on every drag frame. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-2">
      {groups.map((g) => (
        <div key={g.title} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

// ── 1 · Tail bounds ──────────────────────────────────────────────────────────────────────────────────────────────────

export function TailBoundsSpecimen() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    law: 'bernoulli' as SummandLaw,
    p: 0.1,
    n: 50,
    trials: 20_000,
    seed: 1,
    t: 0.1,
  })
  const { law, p, n, trials, seed, t } = v
  const inputs = useMemo(() => ({ law, p, n, trials, seed }), [law, p, n, trials, seed])
  const at0 = useSettled(inputs)
  const c = useMemo(() => concentrationStudy(at0.seed, at0.law, at0.p, at0.n, at0.trials), [at0])
  const stale = at0 !== inputs
  const at = tailBounds(t, n, c.mean, c.variance)
  const empiricalAt = useMemo(() => {
    let k = 0
    for (const m of c.means) if (Math.abs(m - c.mean) >= t - 1e-12) k++
    return k / c.means.length
  }, [c, t])

  const buildTail = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Chernoff (KL)', x: c.t, y: floorAt(c.chernoff, FLOOR), colour: tk.tab0 },
            { name: 'Bernstein', x: c.t, y: floorAt(c.bernstein, FLOOR), colour: tk.tab1 },
            { name: 'Hoeffding', x: c.t, y: floorAt(c.hoeffding, FLOOR), colour: tk.tab2 },
            { name: 'Chebyshev', x: c.t, y: floorAt(c.chebyshev, FLOOR), colour: tk.tab3, dash: 'dashed' },
            {
              name: 'simulated',
              x: c.t,
              y: c.empirical.map((e) => (e > 0 ? e : Number.NaN)),
              colour: tk.fg,
              markers: true,
              opacity: stale ? 0.5 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'tail probability',
          x: { label: 'deviation t', limits: [0, 0.5] },
          y: { label: 'P(|X̄ₙ − μ| ≥ t)', scale: 'log', limits: [FLOOR, 1] },
        },
      ),
    [c, stale, tk],
  )
  const buildMeans = useCallback(
    (fig: Figure) =>
      cartesian([histogram(c.means, { bins: 40, density: true, name: 'X̄ₙ', colour: tk.tab0, opacity: 0.75 })], {
        figure: fig,
        title: 'sample means',
        x: { label: 'sample mean X̄ₙ', limits: [0, 1] },
        y: { label: 'density' },
      }),
    [c, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Concentration inequalities against the truth"
      purpose="The mean of n bounded variables rarely strays far from μ; Chebyshev's bound falls like 1/(nt²), while Hoeffding's, Bernstein's and the relative-entropy Chernoff bound fall exponentially in n t², and the closer a bound uses the law (its variance, its mean), the tighter it sits on the simulated tail."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · the mean of n variables" columns={5}>
            <Select label="law" value={law} options={BOUNDED} onChange={(c) => set({ law: c })} />
            {law === 'bernoulli' && (
              <NumberField
                label="Bernoulli p"
                value={p}
                onChange={(c) => set({ p: c })}
                min={0.01}
                max={0.99}
                step={0.01}
              />
            )}
            <NumberField
              label="n"
              value={n}
              onChange={(c) => set({ n: c })}
              min={1}
              max={5000}
              integer
              ladder={[10, 50, 200, 1000]}
            />
            <NumberField
              label="Monte Carlo trials"
              value={trials}
              onChange={(c) => set({ trials: c })}
              min={100}
              max={200_000}
              integer
              ladder={[5000, 20_000, 100_000]}
            />
            <NumberField label="seed" value={seed} onChange={(c) => set({ seed: c })} min={0} max={9999} integer />
          </ControlPanel>
          <ControlPanel title="2 · deviation">
            <NumberField
              label="deviation t"
              value={t}
              onChange={(c) => set({ t: c })}
              min={0.01}
              max={0.5}
              step={0.005}
            />
          </ControlPanel>
        </div>
      }
      caption="concentrationStudy (concentration-study.ts) draws the trials' sample means and counts how often |X̄ₙ − μ| ≥ t; the bounds are omai-engine's chebyshevBound σ²/(nt²), hoeffdingBound 2e^{−2nt²}, bernsteinBound 2e^{−nt²/(2σ² + 2t/3)} and chernoffKlBound e^{−n KL(μ+t‖μ)} + e^{−n KL(μ−t‖μ)} (KL between Bernoulli laws, valid for any law on [0, 1]), each capped at 1. Left: tails on a log scale; the simulated tail ends where no trial deviated that far, and the bounds are floored at 10⁻⁵. Right: the sample means. With a small Bernoulli p the variance is small and Bernstein and Chernoff beat Hoeffding by orders of magnitude. Drag t on the left chart."
    >
      <div className="flex flex-col gap-2">
        <div className="grid gap-2 md:grid-cols-2">
          <div className="min-w-0">
            <ResponsiveChart
              aspect={360 / 300}
              narrowAspect={1.3}
              build={buildTail}
              overlay={
                <DraggableLine
                  axis="x"
                  value={t}
                  onChange={(c) => set({ t: Math.max(0.01, Math.min(0.5, c)) })}
                  min={0.01}
                  max={0.5}
                  step={0.005}
                  label="t"
                />
              }
            />
          </div>
          <div className="min-w-0" style={{ opacity: stale ? 0.6 : 1 }}>
            <ResponsiveChart aspect={360 / 300} narrowAspect={1.3} build={buildMeans} />
          </div>
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `at t = ${fmt(t, 2)}`,
              items: [
                { label: 'simulated', value: fmt(empiricalAt) },
                { label: 'Chernoff (KL)', value: fmt(at.chernoff) },
                { label: 'Bernstein', value: fmt(at.bernstein) },
                { label: 'Hoeffding', value: fmt(at.hoeffding) },
                { label: 'Chebyshev', value: fmt(at.chebyshev) },
              ],
            },
            {
              title: 'law',
              items: [
                { label: 'μ', value: fmt(c.mean) },
                { label: 'σ²', value: fmt(c.variance) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}

// ── 2 · McDiarmid ────────────────────────────────────────────────────────────────────────────────────────────────────

export function McdiarmidSpecimen() {
  const tk = useTokens()
  const { values: v, set } = useParams({ balls: 100, bins: 100, trials: 5000, seed: 1 })
  const { balls, bins, trials, seed } = v
  const inputs = useMemo(() => ({ balls, bins, trials, seed }), [balls, bins, trials, seed])
  const at0 = useSettled(inputs)
  const m = useMemo(() => mcdiarmidStudy(at0.seed, at0.balls, at0.bins, at0.trials), [at0])
  const stale = at0 !== inputs
  const buildTail = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'McDiarmid', x: m.t, y: floorAt(m.bound, 1e-4), colour: tk.tab0 },
            { name: 'simulated', x: m.t, y: floorAt(m.empirical, 1e-4), colour: tk.fg, markers: true },
          ]),
        ],
        {
          figure: fig,
          title: 'tail probability',
          x: { label: 'deviation t', limits: [0, 0.25] },
          y: { label: 'P(|f − E f| ≥ t)', scale: 'log', limits: [1e-4, 1] },
        },
      ),
    [m, tk],
  )
  const buildValues = useCallback(
    (fig: Figure) =>
      cartesian([histogram(m.values, { bins: 40, density: true, name: 'f', colour: tk.tab1, opacity: 0.75 })], {
        figure: fig,
        title: 'fraction of empty bins',
        x: { label: 'fraction of empty bins f', limits: [0, 1] },
        y: { label: 'density' },
      }),
    [m, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="McDiarmid's inequality beyond sums"
      purpose="The fraction of empty bins after n balls is not a sum of independent terms, but moving one ball changes it by at most 1/m, so McDiarmid's bounded-differences inequality gives P(|f − E f| ≥ t) ≤ 2 exp(−2t²m²/n)."
      controls={
        <ControlPanel title="1 · balls into bins" columns={4}>
          <NumberField
            label="balls n"
            value={balls}
            onChange={(c) => set({ balls: c })}
            min={1}
            max={5000}
            integer
            ladder={[50, 100, 500]}
          />
          <NumberField
            label="bins m"
            value={bins}
            onChange={(c) => set({ bins: c })}
            min={2}
            max={2000}
            integer
            ladder={[20, 100, 500]}
          />
          <NumberField
            label="trials"
            value={trials}
            onChange={(c) => set({ trials: c })}
            min={100}
            max={50_000}
            integer
            ladder={[1000, 5000, 20_000]}
          />
          <NumberField label="seed" value={seed} onChange={(c) => set({ seed: c })} min={0} max={9999} integer />
        </ControlPanel>
      }
      readouts={[
        { label: 'E f = (1 − 1/m)ⁿ', value: fmt(m.expected) },
        { label: 'bounded difference cᵢ', value: fmt(1 / bins) },
      ]}
      caption="mcdiarmidStudy (concentration-study.ts) throws n balls into m bins per trial (omai integer draws). Left: the simulated tail (ink) against omai-engine's mcDiarmidBound with cᵢ = 1/m, floored at 10⁻⁴. Right: the fractions of empty bins, centred near (1 − 1/m)ⁿ ≈ e^{−n/m}. The bound is loose by the factor the variance would buy (a Bernstein-type bound), but it needs nothing but the bounded differences."
    >
      <div className="grid gap-2 md:grid-cols-2" style={{ opacity: stale ? 0.6 : 1 }}>
        <div className="min-w-0">
          <ResponsiveChart aspect={360 / 300} narrowAspect={1.3} build={buildTail} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={360 / 300} narrowAspect={1.3} build={buildValues} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── 3 · LLN and CLT ──────────────────────────────────────────────────────────────────────────────────────────────────

const PATH_LENGTH = 2000
const PATHS = 8
const SUMS = 20_000
const STEPS = Array.from({ length: PATH_LENGTH }, (_, i) => i + 1)

export function LimitTheoremsSpecimen() {
  const tk = useTokens()
  const { values: v, set } = useParams({ law: 'exponential' as SummandLaw, p: 0.1, n: 10, seed: 1 })
  const { law, p, n, seed } = v
  const moments = lawMoments(law, p)
  const pathInputs = useMemo(() => ({ law, p, seed }), [law, p, seed])
  const pathAt = useSettled(pathInputs)
  const paths = useMemo(() => runningMeans(pathAt.seed, pathAt.law, pathAt.p, PATH_LENGTH, PATHS), [pathAt])
  const sumInputs = useMemo(() => ({ law, p, n, seed }), [law, p, n, seed])
  const sumAt = useSettled(sumInputs)
  const sums = useMemo(() => standardisedSums(sumAt.seed, sumAt.law, sumAt.p, sumAt.n, SUMS), [sumAt])
  const clipped = useMemo(() => sums.filter((s) => s >= -4 && s <= 4), [sums])
  const standard = useMemo(() => normal(0, 1), [])
  const finite = Number.isFinite(moments.variance)
  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            Array.from({ length: PATHS }, (_, r) => ({
              x: STEPS,
              y: Array.from(paths.subarray(r * PATH_LENGTH, (r + 1) * PATH_LENGTH)),
              colour: tk.tab0,
              width: 1,
            })),
          ),
          lines([{ name: 'μ', x: [1, PATH_LENGTH], y: [moments.mean, moments.mean], colour: tk.fg, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          title: 'running means',
          legend: false,
          x: { label: 'n', scale: 'log', limits: [1, PATH_LENGTH] },
          y: { label: 'running mean X̄ₙ', limits: [moments.mean - 2, moments.mean + 2] },
        },
      ),
    [paths, moments.mean, tk],
  )
  const buildSums = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(clipped, { bins: 60, range: [-4, 4], density: true, name: 'sums', colour: tk.tab1, opacity: 0.75 }),
          density(standard, { range: [-4, 4], n: 201, name: 'N(0, 1)', colour: tk.fg }),
        ],
        {
          figure: fig,
          title: `standardised sums, n = ${sumAt.n}`,
          x: { label: finite ? '√n (X̄ₙ − μ)/σ' : 'n^{1/3} (X̄ₙ − μ)', limits: [-4, 4] },
          y: { label: 'density', limits: [0, 0.8] },
        },
      ),
    [clipped, standard, finite, sumAt.n, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The law of large numbers and the central limit theorem"
      purpose="Running means settle on μ (the law of large numbers), and their fluctuations, scaled by √n/σ, approach the standard normal whatever the summands' law (the central limit theorem), but only when the variance is finite: a Pareto law with α = 1.5 has a skewed, heavy-tailed stable limit instead."
      controls={
        <ControlPanel title="1 · summands" columns={4}>
          <Select label="law" value={law} options={ALL} onChange={(c) => set({ law: c })} />
          {law === 'bernoulli' && (
            <NumberField
              label="Bernoulli p"
              value={p}
              onChange={(c) => set({ p: c })}
              min={0.01}
              max={0.99}
              step={0.01}
            />
          )}
          <NumberField
            label="n per sum"
            value={n}
            onChange={(c) => set({ n: c })}
            min={1}
            max={2000}
            integer
            ladder={[1, 2, 5, 10, 30, 100]}
          />
          <NumberField label="seed" value={seed} onChange={(c) => set({ seed: c })} min={0} max={9999} integer />
        </ControlPanel>
      }
      readouts={[
        { label: 'μ', value: fmt(moments.mean) },
        { label: 'σ²', value: finite ? fmt(moments.variance) : '∞' },
        { label: 'shown sums in [−4, 4]', value: `${clipped.length} / ${sums.length}` },
      ]}
      caption="runningMeans (left, 8 paths of 2000 draws, log n axis, μ dashed) and standardisedSums (right, 20 000 sums of n draws, histogram against the N(0, 1) density), from concentration-study.ts on omai distributions. Raise n from 1: the exponential's skewed histogram turns normal by n ≈ 30, the Bernoulli's lattice fills in, and the Pareto's stays skewed with occasional huge values (its sums are scaled by n^{1/3}, the stable law's rate)."
    >
      <div className="grid gap-2 md:grid-cols-2">
        <div className="min-w-0" style={{ opacity: pathAt !== pathInputs ? 0.6 : 1 }}>
          <ResponsiveChart aspect={360 / 300} narrowAspect={1.3} build={buildPaths} />
        </div>
        <div className="min-w-0" style={{ opacity: sumAt !== sumInputs ? 0.6 : 1 }}>
          <ResponsiveChart aspect={360 / 300} narrowAspect={1.3} build={buildSums} />
        </div>
      </div>
    </FigureFrame>
  )
}
