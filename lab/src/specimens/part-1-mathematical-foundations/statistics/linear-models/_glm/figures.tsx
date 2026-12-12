/**
 * GLM specimen: one generalised linear model per family, fitted by iteratively reweighted least squares and stepped
 * iteration by iteration. Data are drawn from the family's own distribution at a known mean; the fit is omai-engine's
 * IRLS algorithm (`irlsAlgorithm` on the design of `designOf`), and the p-value comes from the coefficient table of
 * `linearModel`.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { families } from 'omai-engine/dists'
import { designOf, irlsAlgorithm, linearModel, type FamilyName } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

type LinkName = families.LinkName
type DispersionFamily = families.DispersionFamily

type Setup = {
  label: string
  /** The family with a given link. */
  family: (link: LinkName) => DispersionFamily
  /** linearModel's name of the family. */
  name: FamilyName
  links: LinkName[]
  truth: (x: number) => number
  dispersion: number
}

/** The negative binomial's θ = 2 is omai's ancillary α = 1/θ. */
const NB_ALPHA = 0.5

const SETUPS = {
  gaussian: {
    label: 'Gaussian',
    family: (l) => families.gaussian(families.linkByName(l)),
    name: 'gaussian',
    links: ['identity', 'log'],
    truth: (x) => 1 + 0.8 * x,
    dispersion: 0.5,
  },
  bernoulli: {
    label: 'Bernoulli',
    family: (l) => families.binomial(families.linkByName(l)),
    name: 'binomial',
    links: ['logit', 'probit', 'cloglog'],
    truth: (x) => 1 / (1 + Math.exp(-(0.3 + 1.5 * x))),
    dispersion: 1,
  },
  poisson: {
    label: 'Poisson',
    family: (l) => families.poisson(families.linkByName(l)),
    name: 'poisson',
    links: ['log', 'identity', 'sqrt'],
    truth: (x) => Math.exp(0.5 + 0.6 * x),
    dispersion: 1,
  },
  gamma: {
    label: 'gamma',
    family: (l) => families.gamma(families.linkByName(l)),
    name: 'gamma',
    links: ['log', 'inverse', 'identity'],
    truth: (x) => Math.exp(0.8 + 0.5 * x),
    dispersion: 0.3,
  },
  inverseGaussian: {
    label: 'inverse Gaussian',
    family: (l) => families.inverseGaussian(families.linkByName(l)),
    name: 'inverse-gaussian',
    links: ['log', 'inverseSquared'],
    truth: (x) => Math.exp(0.4 + 0.4 * x),
    dispersion: 0.2,
  },
  negativeBinomial: {
    label: 'negative binomial (θ = 2)',
    family: (l) => families.negativeBinomial(NB_ALPHA, families.linkByName(l)),
    name: 'negative-binomial',
    links: ['log', 'sqrt'],
    truth: (x) => Math.exp(0.8 + 0.6 * x),
    dispersion: 1,
  },
} satisfies Record<string, Setup>
type SetupName = keyof typeof SETUPS
const FAMILY_OPTIONS = (Object.keys(SETUPS) as SetupName[]).map((value) => ({ value, label: SETUPS[value].label }))
const LINK_LABEL: Partial<Record<LinkName, string>> = { inverseSquared: 'inverse squared' }

const N = 80
const MAX_STEPS = 25
const GRID_X = Array.from({ length: 101 }, (_, i) => -2 + (4 * i) / 100)

/** Whole decades about the positive values, for a log axis. */
const decades = (values: readonly number[]): Range => {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

/** One GLM per family, fitted by IRLS, stepped iteration by iteration. */
export function IrlsSteps() {
  const t = useTokens()
  const { values, set } = useParams({ family: 'poisson' as SetupName, seed: 1 })
  const name = values.family
  const setup: Setup = SETUPS[name]
  // Each family remembers the link last chosen for it; the first is its default.
  const [links, setLinks] = useState<Partial<Record<SetupName, LinkName>>>({})
  const chosenLink = links[name] ?? setup.links[0]
  const seed = values.seed
  const data = useMemo(() => {
    const g = new Generator(keyFromPath(0, `glm-${name}-${seed}`))
    const x = toFlat(g.uniform([N], -2, 2))
    // Responses drawn from the family's own distribution at the true means.
    const y = toFlat(setup.family(chosenLink).distribution(x.map(setup.truth), setup.dispersion).sample(g.nextKey()))
    return { x, y }
    // The data depend on the family and seed only; the link is a choice of model.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [name, seed, setup])
  const fit = useMemo(() => {
    const family = setup.family(chosenLink)
    const link = families.linkByName(chosenLink)
    const learn = { x: data.x.map((v) => [v]), y: data.y }
    const problem = { design: designOf(learn, 'IrlsSteps'), family, link, alpha: 0, l1Ratio: 0, fitIntercept: true }
    // The start (the intercept at the link of the mean response, slope 0) and every IRLS iterate after it.
    const states = Array.from(iterate(irlsAlgorithm(problem), { maxSteps: MAX_STEPS, seed: 0 }), (s) => s.state)
    const deviance = states.map((s) =>
      item(family.deviance(data.y, link.inverse(data.x.map((v) => s.intercept + (s.coef[0] ?? 0) * v)))),
    )
    const model = linearModel({
      family: setup.name,
      link: chosenLink,
      alpha: 0,
      solver: 'irls',
      maxIter: MAX_STEPS,
      nbAlpha: NB_ALPHA,
    }).fit(learn)
    const table = model.exposition[0]
    const pValue = table?.kind === 'coefficientTable' ? (table.pValues?.[0] ?? Number.NaN) : Number.NaN
    return { states, deviance, link, scale: model.params.scale, pValue }
  }, [data, setup, chosenLink])
  const steps = fit.states.length
  const playback = usePlayback(steps, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [fit, pause, seek])
  const k = Math.min(playback.frame, steps - 1)
  const state = fit.states[k]
  const curve = useMemo(
    () => toFlat(fit.link.inverse(GRID_X.map((v) => state.intercept + (state.coef[0] ?? 0) * v))),
    [fit, state],
  )
  const truth = useMemo(() => GRID_X.map(setup.truth), [setup])
  // The deviance above its final value, on a log axis: the gap closes quadratically near the optimum.
  const gap = useMemo(() => {
    const final = fit.deviance[fit.deviance.length - 1] ?? 0
    return {
      x: fit.deviance.map((_, i) => i),
      y: fit.deviance.map((v) => (Number.isFinite(v) ? Math.max(v - final, 1e-12) : Number.NaN)),
    }
  }, [fit])
  const yRange = useHeldRange(
    niceRange(padRange(extentOf([...data.y, ...truth].filter(Number.isFinite)) ?? [0, 1], 0.04)),
    `${name}-${seed}`,
  )
  const gapRange = useMemo(() => decades(gap.y.filter(Number.isFinite)), [gap])
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.muted, size: 5 }]),
          lines([
            { name: 'true mean', x: GRID_X, y: truth, colour: t.tab2, dash: 'dashed' },
            { name: k === 0 ? 'μ at the start' : `μ after step ${k}`, x: GRID_X, y: curve, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-2, 2] }, y: { label: 'y, μ(x)', limits: yRange } },
      ),
    [data, truth, curve, k, yRange, t],
  )
  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'deviance − final deviance', x: gap.x, y: gap.y, colour: t.tab0, markers: true }]),
          points([{ name: 'current', x: [k], y: [gap.y[k] ?? Number.NaN], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'IRLS step', limits: [0, Math.max(1, steps - 1)] },
          y: { label: 'deviance gap', scale: 'log', limits: gapRange },
        },
      ),
    [gap, k, steps, gapRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="IRLS for six families"
      purpose="Each IRLS step is a weighted least-squares fit to the working response z = η + (y − μ)/μ′(η); a few steps take the constant start to the maximum-likelihood fit."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="family" value={name} options={FAMILY_OPTIONS} onChange={(family) => set({ family })} />
            <Select
              key={name}
              label="link"
              value={chosenLink}
              options={setup.links.map((l) => ({ value: l, label: LINK_LABEL[l] ?? l }))}
              onChange={(l) => setLinks((m) => ({ ...m, [name]: l }))}
            />
            <NumberField
              label="data seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={20}
              step={1}
              integer
            />
          </div>
          <Player controller={playback} stamp={(i) => `step ${i}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'slope β₁', value: formatValue(state.coef[0] ?? Number.NaN) },
        { label: 'intercept β₀', value: formatValue(state.intercept) },
        { label: 'deviance', value: formatValue(fit.deviance[k] ?? Number.NaN) },
        { label: 'step halvings', value: state.halvings },
        { label: 'converged after', value: `${steps - 1} steps` },
        { label: 'dispersion φ̂', value: formatValue(fit.scale) },
        { label: 'p-value of β₁', value: formatValue(fit.pValue) },
      ]}
      caption="Step through the iterations: step 0 is the start (the intercept at the link of the mean response, slope 0), and each step refits. The canonical link converges in a handful of steps; a non-canonical one (identity for Poisson, inverse for gamma) may halve a step that would leave the mean space. The lower panel shows how far the deviance is above its final value, on a log scale; it never rises, and near the optimum the gap shrinks quadratically (the digits double each step). Gaps below 10⁻¹² are drawn at 10⁻¹²."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={buildFit} />
        <ResponsiveChart aspect={720 / 190} narrowAspect={2.2} build={buildGap} />
      </div>
    </FigureFrame>
  )
}
