/**
 * Peeking at a running experiment: a simulation of the type-I error (or power) of a t-test read at every peek against
 * the mixture SPRT, and one experiment observation by observation with the fixed-n t interval, the confidence
 * sequence, both p-values and Wald's SPRT. Draws, tests and critical values from omai-engine.
 */
import { stdtrit } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { alwaysValidPValues, confidenceSequence, sprt, sprtNormal, ttest1samp } from 'omai-engine/stats/tests'
import { item, toFlat } from 'omai-engine/tensor'
import { useCallback, useEffect, useMemo } from 'react'
import { band, cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/** n standard-normal observations shifted by δ, one keyed stream per simulated experiment. */
const observations = (key: string, n: number, delta: number) =>
  toFlat(new Generator(keyFromPath(0, key)).normal([n])).map((v) => v + delta)

/**
 * The normal-mixture confidence sequence of a mixture sd τ: omai's `confidenceSequence` is tightest at n = m, its
 * mixture precision ρ = (L + log(L + 1)) / m with L = −2 log α; ρ = σ²/τ² (σ = 1) when m = (L + log(L + 1)) / τ².
 */
const optimiseAtFor = (alpha: number, tau: number) => {
  const L = -2 * Math.log(alpha)
  return (L + Math.log(L + 1)) / (tau * tau)
}

// ── 1 · Type-I error under peeking: a simulation ───────────────────────────────────────────────────────────────────

export function PeekingSimulationSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({ horizon: 300, every: 10, delta: 0, alpha: 0.05, tau: 0.3, runs: 400, seed: 1 })
  const { horizon: N, every, delta, alpha, tau, runs, seed } = s

  const sim = useMemo(() => {
    // The two-sided critical |t| at each n, once, so a peek is one comparison.
    const critical = Array.from({ length: N + 1 }, (_, n) => (n < 2 ? Infinity : item(stdtrit(n - 1, 1 - alpha / 2))))
    // The first n at which each procedure rejects (Infinity when it never does).
    const naiveAt: number[] = []
    const mixtureAt: number[] = []
    let fixed = 0
    for (let r = 0; r < runs; r++) {
      const x = observations(`peeking/${seed}/${r}`, N, delta)
      // Naive: a two-sided one-sample t-test at every peek, stopping at the first p ≤ α (|t| above the critical value).
      let sum = 0
      let sq = 0
      let first = Infinity
      for (let n = 1; n <= N; n++) {
        sum += x[n - 1]
        sq += x[n - 1] ** 2
        if (n < 2 || (n % every !== 0 && n !== N)) continue
        const mean = sum / n
        const sd = Math.sqrt(Math.max(0, (sq - n * mean * mean) / (n - 1)))
        const rejects = Math.abs(mean / (sd / Math.sqrt(n))) >= critical[n]
        if (rejects && first === Infinity) first = n
        if (n === N && rejects) fixed++
      }
      naiveAt.push(first)
      // The mixture SPRT's always-valid p-value: it rejects at the first n with p ≤ α.
      const p = toFlat(alwaysValidPValues(x, { sigma: 1, tau }))
      const at = p.findIndex((v) => v <= alpha)
      mixtureAt.push(at >= 0 ? at + 1 : Infinity)
    }
    const grid = Array.from({ length: Math.ceil(N / every) }, (_, i) => Math.min(N, (i + 1) * every))
    const share = (at: number[]) => grid.map((n) => at.filter((a) => a <= n).length / runs)
    return { grid, naive: share(naiveAt), mixture: share(mixtureAt), fixed: fixed / runs }
  }, [N, every, delta, alpha, tau, runs, seed])

  const yRange = useHeldRange(
    delta === 0 ? niceRange([0, Math.max(alpha, ...sim.naive, ...sim.mixture, sim.fixed) * 1.05]) : [0, 1],
    String(delta === 0),
  )
  const last = sim.grid.length - 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'naive t-test at every peek', x: sim.grid, y: sim.naive, colour: t.tab0 },
            { name: 'mSPRT (always valid)', x: sim.grid, y: sim.mixture, colour: t.tab1 },
          ]),
          points([{ name: 'one t-test at N', x: [N], y: [sim.fixed], colour: t.fg, size: 9 }]),
          referenceLines({ y: [{ value: alpha, label: `α = ${alpha}` }] }, { colour: t.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: 'observations so far n', limits: [0, N] },
          y: { label: delta === 0 ? 'share rejected (type-I error)' : 'share rejected (power)', limits: yRange },
        },
      ),
    [sim, N, alpha, delta, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Peeking inflates the type-I error; an always-valid test does not"
      purpose="A fixed-horizon test holds α only when it is read once. Reading it at every peek and stopping at the first p ≤ α gives the null hypothesis many chances to look rejected, so the error grows with the number of peeks. The mixture SPRT is valid at any stopping time: its error stays below α however often it is read."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · experiment" columns={3}>
            <NumberField
              label="horizon N"
              value={N}
              onChange={(v) => set({ horizon: v })}
              min={20}
              max={1000}
              step={10}
              integer
            />
            <NumberField
              label="peek every k observations"
              value={every}
              onChange={(v) => set({ every: v })}
              min={1}
              max={50}
              step={1}
              integer
            />
            <NumberField
              label="true effect δ (0: an A/A test)"
              value={delta}
              onChange={(v) => set({ delta: v })}
              min={0}
              max={0.6}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · tests" columns={4}>
            <NumberField
              label="level α"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.01}
              max={0.2}
              step={0.01}
            />
            <NumberField
              label="mixture sd τ (mSPRT)"
              value={tau}
              onChange={(v) => set({ tau: v })}
              min={0.05}
              max={2}
              step={0.05}
            />
            <NumberField
              label="simulated experiments"
              value={runs}
              onChange={(v) => set({ runs: v })}
              min={100}
              max={1000}
              step={50}
              integer
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'naive peeking, rejected by N', value: fmt(sim.naive[last] ?? Number.NaN) },
        { label: 'mSPRT, rejected by N', value: fmt(sim.mixture[last] ?? Number.NaN) },
        { label: 'one test at N', value: fmt(sim.fixed) },
        { label: 'peeks', value: sim.grid.length },
      ]}
      caption="Each experiment draws N observations from N(δ, 1). With δ = 0 every rejection is a false positive: the naive curve climbs well past α as peeks accumulate (more peeks, higher curve), while the mSPRT curve stays under the α line. With δ > 0 the curves become power: the always-valid test pays for its guarantee with some power, more for a mixture sd τ far from δ."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

// ── 2 · One experiment, observation by observation ─────────────────────────────────────────────────────────────────

const P_FLOOR = 1e-4

export function PeekingPlayerSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({
    delta: 0.25,
    horizon: 200,
    seed: 3,
    alpha: 0.05,
    tau: 0.3,
    effect: 0.3,
    beta: 0.2,
  })
  const { delta, horizon: N, seed, alpha, tau, effect, beta } = s
  const x = useMemo(() => observations(`peek-player/${seed}`, N, delta), [N, delta, seed])

  const paths = useMemo(() => {
    const n = x.map((_, i) => i + 1)
    let sum = 0
    const mean = x.map((v, i) => (sum += v) / (i + 1))
    const cs = confidenceSequence(x, { sigma: 1, alpha, optimiseAt: optimiseAtFor(alpha, tau) })
    // The always-valid p-value of the mixture: the running minimum of 1/Λₙ.
    const mixtureP = toFlat(alwaysValidPValues(x, { sigma: 1, tau }))
    // The fixed-n t-test and its 1 − α interval, recomputed at every n (undefined at n = 1).
    const naive = x.map((_, i) => (i < 1 ? null : ttest1samp(x.slice(0, i + 1), 0, { level: 1 - alpha })))
    const sp = sprt(x, { logLikelihoodRatio: sprtNormal(0, effect, 1), alpha, beta })
    return {
      n,
      mean,
      csLower: toFlat(cs.lower),
      csUpper: toFlat(cs.upper),
      tLower: naive.map((r) => r?.estimate?.interval?.[0] ?? Number.NaN),
      tUpper: naive.map((r) => r?.estimate?.interval?.[1] ?? Number.NaN),
      naiveP: naive.map((r) => r?.pValue ?? Number.NaN),
      mixtureP,
      llr: toFlat(sp.path),
      wald: { lower: sp.boundaries[0], upper: sp.boundaries[1] },
      sprtStop: sp.decision === 'continue' ? null : { n: sp.n, decision: sp.decision },
    }
  }, [x, tau, alpha, effect, beta])

  const playback = usePlayback(N, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [paths, pause, seek])
  const at = Math.min(playback.frame, N - 1)
  const upto = at + 1
  const cut = <T,>(a: readonly T[]) => a.slice(0, upto)
  const firstNaive = paths.naiveP.findIndex((p) => p <= alpha)
  const firstMixture = paths.mixtureP.findIndex((p) => p <= alpha)
  const clipP = (p: readonly number[]) => p.map((v) => (Number.isFinite(v) ? Math.max(P_FLOOR, v) : Number.NaN))
  const { wald } = paths
  const llrRange = useMemo(() => {
    const [lo, hi] = extentOf([...paths.llr, wald.lower, wald.upper]) ?? [-1, 1]
    return [lo - 1, hi + 1] as [number, number]
  }, [paths, wald])

  const buildMean = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 't interval (fixed n)',
              x: cut(paths.n),
              lower: cut(paths.tLower),
              upper: cut(paths.tUpper),
              colour: t.tab0,
              opacity: 0.2,
            },
            {
              name: 'confidence sequence',
              x: cut(paths.n),
              lower: cut(paths.csLower).map((v) => Math.max(v, -5)),
              upper: cut(paths.csUpper).map((v) => Math.min(v, 5)),
              colour: t.tab1,
              opacity: 0.25,
            },
          ]),
          lines([{ name: 'running mean', x: cut(paths.n), y: cut(paths.mean), colour: t.fg }]),
          referenceLines({ y: [{ value: 0, label: 'null mean 0' }] }, { colour: t.muted, dash: 'dashed' }),
          referenceLines({ y: [{ value: delta, label: 'true δ' }] }, { colour: t.muted }),
        ],
        { figure: fig, x: { limits: [1, N], show: false }, y: { label: 'mean', limits: [-1.5, 1.5] } },
      ),
    // cut depends on upto
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [paths, upto, N, delta, t],
  )
  const buildP = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 't-test p at this n', x: cut(paths.n), y: clipP(cut(paths.naiveP)), colour: t.tab0 },
            { name: 'mSPRT always-valid p', x: cut(paths.n), y: clipP(cut(paths.mixtureP)), colour: t.tab1 },
          ]),
          referenceLines({ y: [{ value: alpha, label: `α = ${alpha}` }] }, { colour: t.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { limits: [1, N], show: false },
          y: { label: 'p-value', scale: 'log', limits: [P_FLOOR, 1] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [paths, upto, N, alpha, t],
  )
  const buildLlr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'SPRT log-likelihood ratio',
              x: cut(paths.n).slice(0, paths.llr.length),
              y: cut(paths.llr),
              colour: t.tab2,
            },
          ]),
          referenceLines(
            {
              y: [
                { value: wald.upper, label: 'reject H₀' },
                { value: wald.lower, label: 'accept H₀' },
              ],
            },
            { colour: t.muted, dash: 'dashed' },
          ),
        ],
        { figure: fig, x: { label: 'observations n', limits: [1, N] }, y: { label: 'SPRT log-LR', limits: llrRange } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [paths, upto, N, wald, llrRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Peeking at one experiment"
      purpose="As observations arrive, the fixed-n t interval and p-value are recomputed at every n; the confidence sequence and the mixture p-value are built to be read at every n."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <NumberField
              label="true effect δ"
              value={delta}
              onChange={(v) => set({ delta: v })}
              min={0}
              max={1}
              step={0.01}
            />
            <NumberField
              label="observations N"
              value={N}
              onChange={(v) => set({ horizon: v })}
              min={20}
              max={500}
              step={10}
              integer
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={50}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · tests" columns={4}>
            <NumberField
              label="level α"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.01}
              max={0.2}
              step={0.01}
            />
            <NumberField
              label="mixture sd τ"
              value={tau}
              onChange={(v) => set({ tau: v })}
              min={0.05}
              max={2}
              step={0.05}
            />
            <NumberField
              label="SPRT alternative δ₁"
              value={effect}
              onChange={(v) => set({ effect: v })}
              min={0.05}
              max={1}
              step={0.05}
            />
            <NumberField
              label="SPRT β"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0.05}
              max={0.5}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="3 · observations" columns={1}>
            <Player controller={playback} stamp={(i) => `n = ${i + 1}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'n', value: upto },
        { label: 'mean', value: fmt(paths.mean[at] ?? Number.NaN) },
        { label: 't-test p (this n)', value: fmt(paths.naiveP[at] ?? Number.NaN) },
        { label: 'mSPRT p (always valid)', value: fmt(paths.mixtureP[at] ?? Number.NaN) },
        { label: 'first naive p ≤ α', value: firstNaive >= 0 ? `n = ${firstNaive + 1}` : 'never' },
        { label: 'first mSPRT p ≤ α', value: firstMixture >= 0 ? `n = ${firstMixture + 1}` : 'never' },
        {
          label: 'SPRT',
          value: paths.sprtStop ? `${paths.sprtStop.decision} at n = ${paths.sprtStop.n}` : 'no decision',
        },
      ]}
      caption="Play, or step with the arrows. Top: the running mean with the 1 − α t interval (recomputed at each n, so it may exclude 0 at some n by chance) and the confidence sequence of the normal mixture with sd τ (valid at every n at once, so wider). Middle: the t-test's p-value wanders and dips below α by chance under the null; the mixture p-value only falls. Bottom: Wald's SPRT log-likelihood ratio of N(δ₁, 1) against N(0, 1), which stops at the first boundary it crosses. Set δ = 0 and change the seed to watch false alarms appear in the naive p-value."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildMean} group="peek-player" />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.4} build={buildP} group="peek-player" />
        <ResponsiveChart aspect={720 / 150} narrowAspect={2.4} build={buildLlr} group="peek-player" />
      </div>
    </FigureFrame>
  )
}
