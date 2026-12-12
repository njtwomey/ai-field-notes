/**
 * Survival analysis from Kaplan–Meier to Cox: censored data with a known Weibull truth, the Kaplan–Meier curves of two
 * arms with the log-rank test, and the Cox and AFT model curves against the truth; then the Cox partial likelihood with
 * Newton's steps, under Efron's and Breslow's handling of ties. Data composed from omai-engine draws (`random`,
 * `dists.weibull`); the estimators and models from `omai-engine/survival`.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { weibull } from 'omai-engine/dists'
import { bernoulli, exponential, Generator, keyFromPath } from 'omai-engine/random'
import {
  aft,
  aftData,
  aftPredictSurvival,
  coxAlgorithm,
  coxData,
  coxDefaults,
  coxPh,
  coxPredictSurvival,
  coxProblem,
  kaplanMeier,
  logRankTest,
  survivalAt,
} from 'omai-engine/survival'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { band, cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

/** A right-continuous step function through (time, value) pairs, from (0, start). */
function steps(time: ArrayLike<number>, value: ArrayLike<number>, end: number, start = 1) {
  const x: number[] = [0]
  const y: number[] = [start]
  for (let i = 0; i < time.length; i++) {
    x.push(time[i], time[i])
    y.push(i === 0 ? start : value[i - 1], value[i])
  }
  x.push(end)
  y.push(time.length ? value[time.length - 1] : start)
  return { x, y }
}

/** The Weibull scale λ of the baseline: S₀(t) = exp(−(t/λ)^k). */
const SCALE = 10

/** The data row's values, shared by both figures. */
const DATA = {
  n: 200,
  treatment: -0.7,
  feature: 0.5,
  shape: 1.5,
  censoring: 0.03,
  followUp: 30,
  round: false as boolean,
  seed: 1,
}
type DataValues = typeof DATA

/** The data row's controls. */
function DataControls({ d, set }: { d: DataValues; set: (v: Partial<DataValues>) => void }) {
  return (
    <ControlPanel title="1 · data" columns={4}>
      <NumberField
        label="subjects"
        value={d.n}
        onChange={(n) => set({ n })}
        min={10}
        max={5000}
        integer
        ladder={[50, 100, 200, 1000]}
      />
      <NumberField
        label="treatment log hazard ratio β₁"
        value={d.treatment}
        onChange={(treatment) => set({ treatment })}
        min={-2}
        max={2}
        step={0.05}
      />
      <NumberField
        label="feature log hazard ratio β₂"
        value={d.feature}
        onChange={(feature) => set({ feature })}
        min={-2}
        max={2}
        step={0.05}
      />
      <NumberField
        label="Weibull shape k"
        value={d.shape}
        onChange={(shape) => set({ shape })}
        min={0.5}
        max={3}
        step={0.05}
      />
      <NumberField
        label="censoring rate"
        value={d.censoring}
        onChange={(censoring) => set({ censoring })}
        min={0}
        max={1}
        ladder={[0, 0.01, 0.03, 0.1]}
      />
      <NumberField
        label="follow-up ends at"
        value={d.followUp}
        onChange={(followUp) => set({ followUp })}
        min={0.1}
        ladder={[10, 20, 30, 100]}
      />
      <NumberField label="seed" value={d.seed} onChange={(seed) => set({ seed })} min={0} max={9999} integer />
      <Toggle label="round times up (ties)" value={d.round} onChange={(round) => set({ round })} />
    </ControlPanel>
  )
}

/**
 * Right-censored data from a Weibull proportional-hazards model, S(t | x) = exp(−(t/λ)^k e^{xᵀβ}), x = (treatment,
 * feature): each subject is treated with probability ½ and has one standard-normal feature. Under proportional hazards
 * T | x is Weibull with shape k and scale λe^{−xᵀβ/k}; censoring is exponential at the given rate, capped at the end
 * of follow-up. With `round`, observed times are rounded up to whole units (at least 1), which creates ties.
 */
function useSurvivalData(d: DataValues) {
  const { n, treatment, feature, shape, censoring, followUp, round, seed } = d
  return useMemo(() => {
    const g = new Generator(keyFromPath(0, `survival/${seed}`))
    const treat = toFlat(bernoulli(g.nextKey(), 0.5, [n]))
    const z = toFlat(g.normal([n]))
    const scales = treat.map((t, i) => SCALE * Math.exp(-(treatment * t + feature * (z[i] ?? 0)) / shape))
    const latent = toFlat(weibull(shape, scales).sample(g.nextKey()))
    const censor =
      censoring > 0
        ? toFlat(exponential(g.nextKey(), [n], censoring)).map((c) => Math.min(c, followUp))
        : latent.map(() => followUp)
    const time = latent.map((t, i) => {
      const observed = Math.min(t, censor[i] ?? followUp)
      return round ? Math.max(1, Math.ceil(observed)) : observed
    })
    const event = latent.map((t, i) => (t <= (censor[i] ?? followUp) ? 1 : 0))
    const rows = treat.map((t, i) => [t, z[i] ?? 0])
    return { time, event, rows }
  }, [n, treatment, feature, shape, censoring, followUp, round, seed])
}

/** The true survival of a subject with covariates x = (treatment, feature) at the given times. */
const trueSurvival = (d: DataValues, x: readonly [number, number], times: ArrayLike<number>) =>
  toFlat(weibull(d.shape, SCALE * Math.exp(-(d.treatment * x[0] + d.feature * x[1]) / d.shape)).sf(Array.from(times)))

type AftFamily = 'weibull' | 'lognormal'
type Ties = 'efron' | 'breslow'
const AFT_OPTIONS: { value: AftFamily; label: string }[] = [
  { value: 'weibull', label: 'Weibull AFT' },
  { value: 'lognormal', label: 'log-normal AFT' },
]
const TIES_OPTIONS: { value: Ties; label: string }[] = [
  { value: 'efron', label: 'efron' },
  { value: 'breslow', label: 'breslow' },
]
const LABEL = ['control', 'treated']

// ── 1 · Kaplan–Meier, log-rank, Cox and AFT ─────────────────────────────────────────────────────────────────────────

export function SurvivalCurvesSpecimen() {
  const t = useTokens()
  const { values: d, set } = useParams(DATA)
  const { values: show, set: setShow } = useParams({
    aft: 'weibull' as AftFamily,
    ties: 'efron' as Ties,
    truth: true as boolean,
    bands: true as boolean,
  })
  const data = useSurvivalData(d)
  const fitted = useMemo(() => {
    const { time, event, rows } = data
    const arms = [0, 1].map((arm) => {
      const idx = time.map((_, i) => i).filter((i) => rows[i]?.[0] === arm)
      const km = idx.length
        ? kaplanMeier(
            idx.map((i) => time[i]),
            idx.map((i) => event[i]),
          )
        : null
      return { km, censored: idx.filter((i) => event[i] === 0).map((i) => time[i]) }
    })
    const group = rows.map((r) => r[0] ?? 0)
    const test = arms.every((a) => a.km) ? logRankTest(time, event, group) : null
    const cox = coxPh(coxData(time, event, rows), { ties: show.ties })
    const aftFit = aft(aftData(time, event, rows), { distribution: show.aft })
    return { arms, test, cox, aft: aftFit }
  }, [data, show.aft, show.ties])
  const end = useMemo(() => Math.max(...data.time) * 1.02, [data])
  const grid = useMemo(() => Array.from({ length: 201 }, (_, i) => 0.01 + (end * i) / 200), [end])
  const { cox, aft: aftFit, arms, test } = fitted
  const slots = useMemo(() => [t.tab0, t.tab1], [t])

  const buildKm = useCallback(
    (fig: Figure) => {
      const bands = show.bands
        ? arms.flatMap((a, k) => {
            if (!a.km) return []
            // Where the log–log band is undefined (Ŝ at 0 or 1) it collapses onto the curve.
            const S = a.km.survival
            const lo = steps(
              a.km.time,
              a.km.lower.map((v, j) => (Number.isFinite(v) ? v : S[j])),
              end,
            )
            const hi = steps(
              a.km.time,
              a.km.upper.map((v, j) => (Number.isFinite(v) ? v : S[j])),
              end,
            )
            return [
              { name: `${LABEL[k]} 95% band`, x: hi.x, lower: lo.y, upper: hi.y, colour: slots[k], opacity: 0.12 },
            ]
          })
        : []
      const curves = arms.flatMap((a, k) =>
        a.km ? [{ name: LABEL[k], ...steps(a.km.time, a.km.survival, end), colour: slots[k] }] : [],
      )
      const ticks = arms.flatMap((a, k) => {
        const km = a.km
        if (!km || a.censored.length === 0) return []
        return [
          {
            name: `${LABEL[k]} censored`,
            x: a.censored,
            y: a.censored.map((time) => survivalAt(km, time)),
            colour: slots[k],
            symbol: 'cross',
            size: 6,
          },
        ]
      })
      return cartesian([...(bands.length ? [band(bands)] : []), lines(curves), points(ticks)], {
        figure: fig,
        title: 'Kaplan–Meier by arm',
        x: { label: 'time t', limits: [0, end] },
        y: { label: 'survival S(t)', limits: [0, 1] },
      })
    },
    [arms, end, slots, show.bands],
  )
  const buildModels = useCallback(
    (fig: Figure) => {
      const times = cox.baseline[0]?.time ?? []
      return cartesian(
        [
          lines([
            ...[0, 1].map((arm) => ({
              name: `Cox, ${LABEL[arm]}`,
              ...steps(times, coxPredictSurvival(cox, [arm, 0], times), end),
              colour: slots[arm],
            })),
            ...[0, 1].map((arm) => ({
              name: `AFT (smooth), ${LABEL[arm]}`,
              x: grid,
              y: aftPredictSurvival(aftFit, [arm, 0], grid),
              colour: slots[arm],
              width: 1,
            })),
            ...(show.truth
              ? [0, 1].map((arm) => ({
                  name: arm === 0 ? 'truth (dashed)' : undefined,
                  x: grid,
                  y: trueSurvival(d, [arm, 0], grid),
                  colour: t.fg,
                  dash: 'dashed' as const,
                  width: 1,
                }))
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'models against the truth (feature = 0)',
          x: { label: 'time t', limits: [0, end] },
          y: { label: 'survival S(t)', limits: [0, 1] },
        },
      )
    },
    [cox, aftFit, grid, end, d, show.truth, slots, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kaplan–Meier, log-rank, Cox and AFT"
      purpose="Kaplan–Meier multiplies the conditional survival 1 − d/n at each event time and uses censored subjects only while they are at risk; the log-rank test compares observed and expected events between arms; Cox and AFT models explain the gap with covariates, one through the hazard and one through the time scale."
      controls={
        <div className="flex w-full flex-col gap-3">
          <DataControls d={d} set={set} />
          <ControlPanel title="2 · models" columns={4}>
            <Choice
              label="parametric model"
              value={show.aft}
              options={AFT_OPTIONS}
              onChange={(v) => setShow({ aft: v })}
            />
            <Choice label="Cox ties" value={show.ties} options={TIES_OPTIONS} onChange={(v) => setShow({ ties: v })} />
            <Toggle label="true survival" value={show.truth} onChange={(v) => setShow({ truth: v })} />
            <Toggle label="Kaplan–Meier 95% bands" value={show.bands} onChange={(v) => setShow({ bands: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'log-rank χ²', value: test ? fmt(test.statistic) : '—' },
        { label: 'log-rank p-value', value: test ? fmt(test.pValue, 2) : '—' },
        { label: 'KM medians', value: arms.map((a) => (a.km ? fmt(a.km.median) : '—')).join(' / ') },
        {
          label: 'Cox hazard ratio (treated)',
          value: `${fmt(cox.coefficients[0]?.hazardRatio ?? Number.NaN)} (β̂₁ ${fmt(cox.coefficients[0]?.coefficient ?? Number.NaN)} ± ${fmt(cox.coefficients[0]?.standardError ?? Number.NaN, 2)})`,
        },
        {
          label: 'Cox β̂₂',
          value: `${fmt(cox.coefficients[1]?.coefficient ?? Number.NaN)} ± ${fmt(cox.coefficients[1]?.standardError ?? Number.NaN, 2)}`,
        },
        { label: 'C-index', value: fmt(cox.concordance) },
        { label: 'AFT time ratio (treated)', value: fmt(Math.exp(aftFit.beta[0] ?? Number.NaN)) },
        { label: 'AFT σ', value: fmt(aftFit.scale) },
        { label: 'truth −β₁/k', value: fmt(-d.treatment / d.shape) },
      ]}
      caption={`Weibull proportional-hazards times (a 0/1 treatment and a standard-normal feature, baseline scale ${SCALE}) censored at an exponential rate and at the end of follow-up, drawn with omai-engine's random and dists. Left: kaplanMeier per arm (steps, with log–log 95% bands and crosses at censored times) and logRankTest between arms. Right: the same arms by model, at feature 0: coxPh (Breslow's baseline times e^{xβ̂}), the AFT fit (aft) and the true curves (dashed ink). Under a Weibull truth both models are right; a log-normal AFT bends the wrong way in the tail. Rounding times up creates ties, where Efron's and Breslow's partial likelihoods differ.`}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.25} build={buildKm} />
        <ResponsiveChart aspect={1.25} build={buildModels} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · The partial likelihood and Newton's method ──────────────────────────────────────────────────────────────────

/** The iterate x of a state of omai's logged solver (its states carry `x`, `value`, `grad` and `step`). */
function iterateOf(state: unknown): number[] {
  if (typeof state === 'object' && state !== null && 'x' in state && state.x instanceof Float64Array) {
    return Array.from(state.x)
  }
  throw new Error('solver state without an iterate x')
}

export function PartialLikelihoodSpecimen() {
  const t = useTokens()
  const { values: d, set } = useParams(DATA)
  const data = useSurvivalData(d)
  const result = useMemo(() => {
    const cd = coxData(data.time, data.event, data.rows)
    const fits = (['efron', 'breslow'] as const).map((ties) => coxPh(cd, { ties }))
    const problems = (['efron', 'breslow'] as const).map((ties) => coxProblem(cd, { ties }))
    // Newton's iterates of the Efron fit, from β = 0 to the optimum, read off the solver's states.
    const path = Array.from(
      iterate(coxAlgorithm(cd, { ties: 'efron' }), { maxSteps: coxDefaults.maxIter, seed: 0 }),
      (s) => iterateOf(s.state),
    )
    const b2 = fits[0].beta[1] ?? 0
    const grid = Array.from({ length: 121 }, (_, i) => -3 + i * 0.05)
    const profiles = problems.map((problem) => grid.map((b) => problem.logLikelihood([b, b2])))
    return { fits, efron: problems[0], path, grid, profiles, b2 }
  }, [data])
  const iterations = result.path.length
  const playback = usePlayback(iterations, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const at = Math.min(playback.frame, iterations - 1)
  const pathX = result.path.map((b) => b[0] ?? Number.NaN)
  const pathY = result.path.map((b) => b[1] ?? Number.NaN)
  const llNow = result.efron.logLikelihood([pathX[at] ?? 0, pathY[at] ?? 0])
  const tiesCount = useMemo(() => {
    const seen = new Map<number, number>()
    for (let i = 0; i < data.time.length; i++)
      if (data.event[i] === 1) seen.set(data.time[i], (seen.get(data.time[i]) ?? 0) + 1)
    let tied = 0
    for (const c of seen.values()) if (c > 1) tied += c
    return tied
  }, [data])
  const llRange = useHeldRange(
    niceRange(padRange(extentOf(result.profiles.flat().filter(Number.isFinite)) ?? [-1, 0], 0.04)),
    JSON.stringify(d),
  )
  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Efron', x: result.grid, y: result.profiles[0], colour: t.tab0 },
            { name: 'Breslow', x: result.grid, y: result.profiles[1], colour: t.tab1, dash: 'dashed' },
          ]),
          points([
            {
              name: 'Newton iterate',
              x: [pathX[at] ?? Number.NaN],
              y: [result.efron.logLikelihood([pathX[at] ?? 0, result.b2])],
              colour: t.fg,
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'profile of ℓ along β₁',
          x: { label: 'β₁ (treatment), β₂ at its fit', limits: [-3, 3] },
          y: { label: 'partial log-likelihood ℓ', limits: llRange },
        },
      ),
    [result, pathX, at, llRange, t],
  )
  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'path', x: pathX.slice(0, at + 1), y: pathY.slice(0, at + 1), colour: t.tab0, markers: true },
          ]),
          points([{ name: 'truth', x: [d.treatment], y: [d.feature], colour: t.fg, size: 9, symbol: 'triangle' }]),
        ],
        {
          figure: fig,
          title: "Newton's path in (β₁, β₂)",
          x: { label: 'β₁', limits: [-3, 3] },
          y: { label: 'β₂', limits: [-3, 3] },
        },
      ),
    [pathX, pathY, at, d.treatment, d.feature, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The partial likelihood and Newton's steps"
      purpose="Cox's partial likelihood depends on the times only through their order, so the baseline hazard drops out; it is concave in β, and Newton's method with the exact information matrix reaches its maximum in a few steps."
      controls={
        <div className="flex w-full flex-col gap-3">
          <DataControls d={d} set={set} />
          <ControlPanel title="2 · Newton steps" columns={1}>
            <Player controller={playback} stamp={(k) => `step ${k} of ${iterations - 1}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: `β at step ${at}`, value: `(${fmt(pathX[at] ?? Number.NaN)}, ${fmt(pathY[at] ?? Number.NaN)})` },
        { label: 'ℓ(β)', value: fmt(llNow, 6) },
        { label: 'tied events', value: tiesCount },
        {
          label: 'β̂₁ Efron / Breslow',
          value: `${fmt(result.fits[0].beta[0] ?? Number.NaN, 4)} / ${fmt(result.fits[1].beta[0] ?? Number.NaN, 4)}`,
        },
      ]}
      caption="omai-engine's Cox partial log-likelihood (coxProblem) along β₁ with β₂ held at its Efron fit (left, Efron and Breslow), and the Newton iterates of coxAlgorithm from β = 0 (right; Efron ties). The ink point on the left is the current iterate's β₁ on the profile. Play the steps. Without ties the two curves coincide; with rounded times (data row) Breslow treats the tied subjects as all at risk for each event and shrinks the estimate towards zero."
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.25} build={buildProfile} />
        <ResponsiveChart aspect={1.25} build={buildPath} />
      </div>
    </FigureFrame>
  )
}
