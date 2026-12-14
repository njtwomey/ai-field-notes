import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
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

type View = 'curves' | 'likelihood'
type Ties = 'efron' | 'breslow'

const VIEWS: { value: View; label: string }[] = [
  { value: 'curves', label: 'Survival curves (KM vs Cox vs AFT)' },
  { value: 'likelihood', label: 'Partial likelihood & Newton steps' },
]
const TIES: { value: Ties; label: string }[] = [
  { value: 'efron', label: 'Efron approximation' },
  { value: 'breslow', label: 'Breslow approximation' },
]
const ROUNDING: { value: 'no' | 'yes'; label: string }[] = [
  { value: 'no', label: 'Continuous (no ties)' },
  { value: 'yes', label: 'Rounded (creates ties)' },
]

/** The true model: log hazard ratios of the 0/1 treatment and one standard-normal feature, Weibull shape and scale. */
const SHAPE = 1.5
const SCALE = 10
const FEATURE_BETA = 0.5
const FOLLOW_UP = 30

/**
 * Right-censored data from a Weibull proportional-hazards model, S(t | x) = exp(−(t/λ)^k e^{xᵀβ}): each subject is
 * treated with probability 1/2 and has one standard-normal feature. Under proportional hazards T | x is Weibull with
 * shape k and scale λ e^{−xᵀβ/k}; censoring is exponential with the given rate, capped at the end of follow-up. With
 * `round`, observed times are rounded up to whole units (at least 1), which creates ties; the event flags still compare
 * the unrounded times.
 */
function weibullPhData(g: Generator, n: number, beta: readonly [number, number], rate: number, round: boolean) {
  const treat = toFlat(bernoulli(g.nextKey(), 0.5, [n]))
  const feature = toFlat(g.normal([n]))
  const scales = treat.map((t, i) => SCALE * Math.exp(-(beta[0] * t + beta[1] * (feature[i] ?? 0)) / SHAPE))
  const latent = toFlat(weibull(SHAPE, scales).sample(g.nextKey()))
  const censor = toFlat(exponential(g.nextKey(), [n], rate)).map((c) => Math.min(c, FOLLOW_UP))
  const time = latent.map((t, i) => {
    const observed = Math.min(t, censor[i] ?? FOLLOW_UP)
    return round ? Math.max(1, Math.ceil(observed)) : observed
  })
  const event = latent.map((t, i) => (t <= (censor[i] ?? FOLLOW_UP) ? 1 : 0))
  return { time, event, rows: treat.map((t, i) => [t, feature[i] ?? 0]) }
}

/** The true survival of a subject with covariates [treatment, feature], at the given times. */
const trueSurvival = (beta: readonly [number, number], x: readonly [number, number], times: ArrayLike<number>) =>
  toFlat(weibull(SHAPE, SCALE * Math.exp(-(beta[0] * x[0] + beta[1] * x[1]) / SHAPE)).sf(Array.from(times)))

/** The iterate x of a state of omai's logged solver (its states carry `x`, `value`, `grad` and `step`). */
function iterateOf(state: unknown): number[] {
  if (typeof state === 'object' && state !== null && 'x' in state && state.x instanceof Float64Array) {
    return Array.from(state.x)
  }
  throw new Error('solver state without an iterate x')
}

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

export function CoxExplorer() {
  const tokens = useTokens()
  const [view, setView] = useState<View>('curves')
  const [treatmentBeta, setTreatmentBeta] = useState(-0.7)
  const [roundTies, setRoundTies] = useState(false)
  const [tiesMethod, setTiesMethod] = useState<Ties>('efron')

  const n = 200
  const censoringRate = 0.03
  const beta = useMemo((): [number, number] => [treatmentBeta, FEATURE_BETA], [treatmentBeta])

  const data = useMemo(
    () => weibullPhData(new Generator(keyFromPath(0, 'cox-specimen-data')), n, beta, censoringRate, roundTies),
    [beta, roundTies],
  )
  const tFlat = data.time
  const eFlat = data.event
  const rows = data.rows
  const cd = useMemo(() => coxData(tFlat, eFlat, rows), [tFlat, eFlat, rows])

  const fitted = useMemo(() => {
    const arms = [0, 1].map((arm) => {
      const idx = Array.from({ length: tFlat.length }, (_, i) => i).filter((i) => rows[i]?.[0] === arm)
      const ti = idx.map((i) => tFlat[i])
      const ei = idx.map((i) => eFlat[i])
      const km = idx.length ? kaplanMeier(ti, ei) : null
      return { km, censored: idx.filter((i) => eFlat[i] === 0).map((i) => tFlat[i]) }
    })

    const group = Float64Array.from({ length: tFlat.length }, (_, i) => rows[i]?.[0] ?? 0)
    const both = arms.every((a) => a.km)
    const test = both ? logRankTest(tFlat, eFlat, group) : null
    const cox = coxPh(cd, { ties: tiesMethod })
    const aftFit = aft(aftData(tFlat, eFlat, rows), { distribution: 'weibull' })
    // Harrell's C of the fitted linear predictor, as omai's coxPh reports it.
    const concordance = cox.concordance

    return { arms, test, cox, aft: aftFit, concordance }
  }, [cd, rows, tFlat, eFlat, tiesMethod])

  const end = useMemo(() => Math.max(...tFlat) * 1.02, [tFlat])
  const grid = useMemo(() => Float64Array.from({ length: 151 }, (_, i) => 0.01 + (end * i) / 150), [end])

  // Profiles along β₁ for partial likelihood view
  const likelihoodResult = useMemo(() => {
    const problems = (['efron', 'breslow'] as const).map((ties) => coxProblem(cd, { ties }))
    // The Newton iterates of the Efron fit, from β = 0 to the optimum, read off the solver's states.
    const path = Array.from(
      iterate(coxAlgorithm(cd, { ties: 'efron' }), { maxSteps: coxDefaults.maxIter, seed: 0 }),
      (s) => iterateOf(s.state),
    )
    const b2 = path[path.length - 1][1]
    const betaGrid = Float64Array.from({ length: 121 }, (_, i) => -3 + i * 0.05)
    const profiles = problems.map((problem) => Float64Array.from(betaGrid, (b) => problem.logLikelihood([b, b2])))
    return { efron: problems[0], path, betaGrid, profiles, b2 }
  }, [cd])

  const iterations = likelihoodResult.path.length
  const newton = usePlayback(iterations, { fps: 60 })
  const currentStep = Math.min(newton.frame, iterations - 1)
  const pathX = likelihoodResult.path.map((b) => b[0])
  const pathY = likelihoodResult.path.map((b) => b[1])

  const tiesCount = useMemo(() => {
    const seen = new Map<number, number>()
    for (let i = 0; i < tFlat.length; i++) {
      if (eFlat[i] === 1) seen.set(tFlat[i], (seen.get(tFlat[i]) ?? 0) + 1)
    }
    let tied = 0
    for (const c of seen.values()) if (c > 1) tied += c
    return tied
  }, [tFlat, eFlat])

  const { cox, aft: aftFit, arms, test } = fitted
  const slots = useMemo(() => [tokens.tab0, tokens.tab1], [tokens])

  const buildKm = useCallback(
    (fig: Figure) => {
      const label = ['control (x₁=0)', 'treated (x₁=1)']
      const bands = arms.flatMap((a, k) => {
        if (!a.km) return []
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
        return [{ name: `${label[k]} 95% CI`, x: hi.x, lower: lo.y, upper: hi.y, colour: slots[k], opacity: 0.15 }]
      })
      const curves = arms.flatMap((a, k) =>
        a.km ? [{ name: `KM: ${label[k]}`, ...steps(a.km.time, a.km.survival, end), colour: slots[k] }] : [],
      )
      const marks = arms.flatMap((a, k) => {
        const km = a.km
        if (!km || a.censored.length === 0) return []
        return [
          {
            name: `Censored ${label[k]}`,
            x: a.censored,
            y: a.censored.map((time) => survivalAt(km, time)),
            colour: slots[k],
            size: 5,
          },
        ]
      })
      return cartesian([band(bands), lines(curves), points(marks)], {
        figure: fig,
        title: 'Kaplan–Meier by treatment arm',
        x: { label: 'time t', limits: [0, end] },
        y: { label: 'survival S(t)', limits: [0, 1] },
      })
    },
    [arms, end, slots],
  )

  const buildFits = useCallback(
    (fig: Figure) => {
      const label = ['control (x₁=0)', 'treated (x₁=1)']
      const times = cox.baseline[0].time
      return cartesian(
        [
          lines([
            ...[0, 1].map((arm) => ({
              name: `Cox model: ${label[arm]}`,
              ...steps(times, coxPredictSurvival(cox, [arm, 0], times), end),
              colour: slots[arm],
            })),
            ...[0, 1].map((arm) => ({
              name: `AFT fit: ${label[arm]}`,
              x: grid,
              y: aftPredictSurvival(aftFit, [arm, 0], grid),
              colour: slots[arm],
              width: 1,
            })),
            ...[0, 1].map((arm) => ({
              name: `Truth: ${label[arm]}`,
              x: grid,
              y: trueSurvival(beta, [arm, 0], grid),
              colour: tokens.fg,
              dash: 'dashed' as const,
              width: 1,
            })),
          ]),
        ],
        {
          figure: fig,
          title: 'Cox & AFT fits vs Weibull Ground Truth',
          x: { label: 'time t', limits: [0, end] },
          y: { label: 'survival S(t)', limits: [0, 1] },
        },
      )
    },
    [cox, aftFit, grid, end, beta, slots, tokens],
  )

  const buildProfile = useCallback(
    (fig: Figure) => {
      const at = pathX[currentStep] ?? 0
      return cartesian(
        [
          lines([
            { name: 'Efron', x: likelihoodResult.betaGrid, y: likelihoodResult.profiles[0], colour: tokens.tab0 },
            {
              name: 'Breslow',
              x: likelihoodResult.betaGrid,
              y: likelihoodResult.profiles[1],
              colour: tokens.tab1,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'Newton iterate',
              x: [at],
              y: [likelihoodResult.efron.logLikelihood([at, likelihoodResult.b2])],
              colour: tokens.fg,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Partial log-likelihood profile $\\ell(\\beta_1)$',
          x: { label: 'treatment coefficient β₁', limits: [-3, 3] },
          y: { label: 'partial log-likelihood ℓ(β)' },
        },
      )
    },
    [likelihoodResult, pathX, currentStep, tokens],
  )

  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Newton path',
              x: pathX.slice(0, currentStep + 1),
              y: pathY.slice(0, currentStep + 1),
              colour: tokens.tab0,
              markers: true,
            },
          ]),
          points([{ name: 'True coefficients', x: [treatmentBeta], y: [FEATURE_BETA], colour: tokens.fg, size: 8 }]),
        ],
        {
          figure: fig,
          title: 'Newton optimization trajectory in $(\\beta_1, \\beta_2)$',
          x: { label: 'β₁ (treatment)', limits: [-3, 2] },
          y: { label: 'β₂ (feature)', limits: [-2, 3] },
        },
      ),
    [pathX, pathY, currentStep, treatmentBeta, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cox proportional hazards: survival curves & partial likelihood"
      purpose="Explore the semiparametric Cox proportional hazards model, baseline hazard estimation, and partial likelihood optimization under Breslow and Efron ties."
      caption="Simulated Weibull survival times for a control arm (blue) and a treated arm (orange). In the survival-curves view, the left panel shows Kaplan–Meier steps with 95% bands and censoring marks; the right panel shows the Cox survival predictions with a Breslow baseline (steps), the accelerated failure time fits (thin lines) and the true Weibull curves (dashed ink). In the partial-likelihood view, the left panel is the partial log-likelihood $\ell(\beta_1)$ under the Efron (blue) and Breslow (dashed orange) tie approximations, with the current Newton iterate in ink; the right panel is the Newton path in $(\beta_1, \beta_2)$ towards the true coefficients (ink). Press play to step through Newton's method. Rounding the times creates ties, and the two approximations then diverge."
      controls={
        <>
          <Select width="auto" label="Explorer view" value={view} onChange={setView} options={VIEWS} />
          <NumberField
            label="Treatment log HR β₁"
            value={treatmentBeta}
            min={-1.8}
            max={1.2}
            step={0.1}
            onChange={setTreatmentBeta}
          />
          <Select width="auto" label="Ties handling" value={tiesMethod} onChange={setTiesMethod} options={TIES} />
          <Select
            width="auto"
            label="Round times"
            value={roundTies ? 'yes' : 'no'}
            onChange={(v) => setRoundTies(v === 'yes')}
            options={ROUNDING}
          />
          {view === 'likelihood' && (
            <div className="w-full">
              <Player controller={newton} stamp={(f) => `Newton step ${f} of ${iterations - 1}`} />
            </div>
          )}
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <Readouts
          items={[
            { label: 'HR treated', value: formatNumber(cox.coefficients[0].hazardRatio) },
            {
              label: 'β̂₁ (Cox)',
              value: `${formatNumber(cox.coefficients[0].coefficient)} ± ${formatNumber(cox.coefficients[0].standardError)}`,
            },
            { label: 'C-index', value: formatNumber(fitted.concordance) },
            {
              label: 'log-rank p',
              value: test ? (test.pValue < 0.001 ? '< 0.001' : formatNumber(test.pValue)) : '—',
            },
            { label: 'tied events', value: tiesCount },
          ]}
        />
        {view === 'curves' ? (
          <div className="grid gap-4 md:grid-cols-2">
            <ResponsiveChart aspect={1.2} build={buildKm} />
            <ResponsiveChart aspect={1.2} build={buildFits} />
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            <ResponsiveChart aspect={1.2} build={buildProfile} />
            <ResponsiveChart aspect={1.2} build={buildPath} />
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
