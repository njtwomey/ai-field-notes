import { useCallback, useMemo } from 'react'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  causalStudy,
  type Cloud,
  type Environment,
  mix,
  observationalLogLikelihood,
  rotateMoments,
  shiftScore,
  splitShift,
} from '../_shared/causal-latents'

type Interventions = 'one' | 'both'
type Target = 'doZ2' | 'doZ1'

const DEGREES = Array.from({ length: 73 }, (_, i) => i * 2.5)
const RADIUS = 3
const AXIS = Array.from({ length: 81 }, (_, i) => -3.4 + (6.8 * i) / 80)
const CHOICES: { value: Interventions; label: string }[] = [
  { value: 'one', label: '$\\mathrm{do}(z_2)$' },
  { value: 'both', label: '$\\mathrm{do}(z_1)$ and $\\mathrm{do}(z_2)$' },
]
const NAMES: Record<Environment, string> = {
  observational: 'observational',
  doZ2: '$\\mathrm{do}(z_2)$',
  doZ1: '$\\mathrm{do}(z_1)$',
}

/** The axis of code coordinate k at angle θ as a polyline, in latent space or mapped through the mixing. */
function axisCurve(angle: number, k: 0 | 1, mixed: boolean): Cloud {
  const u = k === 0 ? [Math.cos(angle), Math.sin(angle)] : [-Math.sin(angle), Math.cos(angle)]
  const pts = AXIS.map((s) => (mixed ? mix(s * u[0], s * u[1]) : [s * u[0], s * u[1]]))
  return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
}

/**
 * Two latent causal variables z₁ → z₂ seen through a nonlinear mixing, and a family of encoders that differ by a
 * rotation of the code. Observational data cannot choose among them; interventions on single latents change a single
 * mechanism only in the code whose axes are the causal variables.
 */
export function MechanismShift() {
  const t = useTokens()
  const { values, set } = useParams({
    interventions: 'both' as Interventions,
    observations: false as boolean,
    angle: 45,
    n: 400,
    seed: 1,
  })
  const { interventions, observations, angle, n, seed } = values
  const targets = useMemo<Target[]>(() => (interventions === 'both' ? ['doZ2', 'doZ1'] : ['doZ2']), [interventions])
  const study = useMemo(() => causalStudy(n, seed, targets, DEGREES), [n, seed, targets])
  const theta = (angle * Math.PI) / 180
  const colours = useMemo<Record<Environment, string>>(
    () => ({ observational: t.tab0, doZ2: t.tab1, doZ1: t.tab2 }),
    [t],
  )
  const shown = useMemo<Environment[]>(() => ['observational', ...targets], [targets])

  const splits = useMemo(
    () => targets.map((e) => splitShift(study.fits[e], study.fits.observational, theta, study.totals[e])),
    [study, targets, theta],
  )
  const best = shiftScore(splits)
  const logLikelihood = useMemo(() => observationalLogLikelihood(study.latents.observational, theta), [study, theta])
  const code = rotateMoments(study.fits.observational, theta)
  const codeCorrelation = code.covariance[0][1] / Math.sqrt(code.covariance[0][0] * code.covariance[1][1])

  const buildSpace = useCallback(
    (fig: Figure) => {
      const clouds = observations ? study.observations : study.latents
      const a1 = axisCurve(theta, 0, observations)
      const a2 = axisCurve(theta, 1, observations)
      const tip = (k: 0 | 1) => {
        const c = k === 0 ? a1 : a2
        return [c.x[c.x.length - 1], c.y[c.y.length - 1]]
      }
      return cartesian(
        [
          points(
            shown.map((e) => ({
              name: NAMES[e],
              x: clouds[e].x,
              y: clouds[e].y,
              colour: colours[e],
              size: 3,
              opacity: 0.5,
            })),
          ),
          lines([
            { name: 'code axis $\\hat z_1$', x: a1.x, y: a1.y, colour: t.fg, width: 2 },
            { name: 'code axis $\\hat z_2$', x: a2.x, y: a2.y, colour: t.fg, width: 1.5, dash: 'dashed' },
          ]),
          points([
            {
              x: [tip(0)[0], tip(1)[0]],
              y: [tip(0)[1], tip(1)[1]],
              colour: t.fg,
              symbol: 'none',
              labels: ['$\\hat z_1$', '$\\hat z_2$'],
              labelOffset: [8, -10],
            },
          ]),
        ],
        observations
          ? {
              figure: fig,
              aspect: 'equal',
              x: { label: '$x_1$', limits: [-3, 8] },
              y: { label: '$x_2$', limits: [-4.5, 6.5] },
            }
          : {
              figure: fig,
              aspect: 'equal',
              x: { label: '$z_1$ (cause)', limits: [-4, 4] },
              y: { label: '$z_2$ (effect)', limits: [-4, 4] },
            },
      )
    },
    [observations, study, theta, shown, colours, t],
  )

  const buildBars = useCallback(
    (fig: Figure) => {
      const categories =
        best.order === 0
          ? ['$p(\\hat z_1)$', '$p(\\hat z_2 \\mid \\hat z_1)$']
          : ['$p(\\hat z_2)$', '$p(\\hat z_1 \\mid \\hat z_2)$']
      return cartesian(
        [
          bars(
            categories,
            targets.map((e, i) => ({
              name: NAMES[e],
              values: [splits[i][best.order].root, splits[i][best.order].child],
              colour: colours[e],
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'mechanism of the code, better causal order' },
          y: { label: 'share of the shift (nats)', limits: [0, 3.5] },
        },
      )
    },
    [best.order, targets, splits, colours],
  )

  const buildScore = useCallback(
    (fig: Figure) => {
      const truth = [0, 36, 72]
      return cartesian(
        [
          lines([
            {
              name: 'observational log-likelihood lost (nats per point)',
              x: DEGREES,
              y: study.likelihoodGap,
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
            { name: 'mechanism-shift score (nats)', x: DEGREES, y: study.score, colour: t.tab3, width: 2.5 },
          ]),
          points([
            {
              name: 'causal variables (up to order)',
              x: truth.map((i) => DEGREES[i]),
              y: truth.map((i) => study.score[i]),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'code angle $\\theta$ (degrees)', limits: [0, 180], ticks: { interval: 45 } },
          y: { label: 'nats', limits: [-0.05, 0.6] },
        },
      )
    },
    [study, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Interventions pick out the causal variables"
      caption={`Latents from the causal model $z_1 \\sim \\mathcal{N}(0, 1)$, $z_2 = 0.8 z_1 + \\varepsilon$ with $\\varepsilon \\sim \\mathcal{N}(0, 0.36)$, ${n} points per environment, seen through an invertible nonlinear mixing $x = g(z)$ (switch on "show observations $x$" to see the data as the learner does). Each candidate encoder undoes the mixing and then rotates the code by $\\theta$: $\\hat z_1 = \\cos\\theta \\, z_1 + \\sin\\theta \\, z_2$ and $\\hat z_2 = -\\sin\\theta \\, z_1 + \\cos\\theta \\, z_2$. Every $\\theta$ fits the observational data equally well, so the dashed curve, the observational log-likelihood lost relative to $\\theta = 0$, is zero at every angle. The interventions replace $z_2$, or $z_1$, by an independent $\\mathcal{N}(1, 1)$ draw. The bar chart splits each intervention's shift, the KL divergence from the observational Gaussian fit, between the two mechanisms of the code under the better causal order; the total is the same at every $\\theta$. Near $\\theta$ = 0° and 90°, where the code axes are the causal variables (swapped at 90°), each intervention moves one mechanism and the bar beside it stays near zero. At $\\theta$ = 45° the observational code has uncorrelated coordinates, so an independence-seeking method could return it, yet both mechanisms move. The solid curve sums, over the interventions, the shift outside the most-changed mechanism; it is near zero only at the causal variables (ink diamonds), up to sampling error. Drag the point on the circle or the vertical line to set $\\theta$.`}
      controls={
        <>
          <Choice
            label="interventions"
            value={interventions}
            options={CHOICES}
            onChange={(v) => set({ interventions: v })}
            width="auto"
          />
          <Toggle label="show observations $x$" value={observations} onChange={(v) => set({ observations: v })} />
          <NumberField
            label="points per environment"
            value={n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={5000}
            step={50}
            integer
            ladder={[100, 400, 1000, 4000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'code angle $\\theta$', value: `${formatNumber(angle)}°` },
        { label: 'observational log-likelihood', value: `${formatNumber(logLikelihood)} nats per point` },
        { label: '$\\corr(\\hat z_1, \\hat z_2)$, observational', value: formatNumber(codeCorrelation) },
        {
          label: 'better causal order',
          value: best.order === 0 ? 'coordinate 1 → coordinate 2' : 'coordinate 2 → coordinate 1',
        },
        { label: 'mechanism-shift score', value: `${formatNumber(best.score)} nats` },
        ...targets.map((e) => ({ label: `total shift, ${NAMES[e]}`, value: `${formatNumber(study.totals[e])} nats` })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildSpace}
          overlay={
            observations ? undefined : (
              <DraggablePoints
                points={[[RADIUS * Math.cos(theta), RADIUS * Math.sin(theta)]]}
                labels={['code angle θ']}
                colour={t.tab4}
                constrain={onCircle([0, 0], RADIUS)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p === undefined) return
                  const d = ((((Math.atan2(p[1], p[0]) * 180) / Math.PI) % 180) + 180) % 180
                  set({ angle: Math.round(d / 2.5) * 2.5 })
                }}
              />
            )
          }
        />
        <ResponsiveChart square build={buildBars} />
      </div>
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.2}
        build={buildScore}
        overlay={
          <DraggableLine
            colour={t.tab4}
            axis="x"
            value={angle}
            onChange={(v) => set({ angle: Math.max(0, Math.min(180, Math.round(v / 2.5) * 2.5)) })}
            min={0}
            max={180}
            step={2.5}
            label="code angle θ"
          />
        }
      />
    </FigureFrame>
  )
}
