import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/hooks'
import { marginCurves, marginPoint, type MarginLoss } from '../_shared/preference-losses'
import type { VariantRun, VariantsInput } from '../_shared/post-training.stage'
import type { PreferenceLoss } from '../_shared/toy-policy'

/** Margins z = β h drawn in the top panels. */
const ZS = Array.from({ length: 161 }, (_, i) => -4 + i * 0.05)
const Z_LIMITS: [number, number] = [-4, 4]

/** The responses of the training panels: chosen W, rejected L and six others, as in the likelihood-displacement figure. */
const FEATURES = [
  [1.4, 0.8],
  [1.1, 1.1],
  [-1.5, 1.2],
  [0, 1.6],
  [-1.6, -0.6],
  [0.2, -1.4],
  [1.8, -1.0],
  [-0.6, 0.2],
]
const LOG_REF = Math.log(1 / FEATURES.length)

/** The runs of the training panels, each with the usual default of its own hyperparameter. */
const RUNS: { loss: PreferenceLoss; beta: number; nllWeight: number; name: string; slot: number }[] = [
  { loss: 'dpo', beta: 0.1, nllWeight: 0, name: 'DPO, $\\beta = 0.1$', slot: 0 },
  { loss: 'ipo', beta: 0.05, nllWeight: 0, name: 'IPO, $\\tau = 0.05$', slot: 2 },
  { loss: 'simpo', beta: 2, nllWeight: 0, name: 'SimPO, $\\beta = 2$', slot: 4 },
  { loss: 'kto', beta: 0.1, nllWeight: 0, name: 'KTO, $\\beta = 0.1$', slot: 5 },
  { loss: 'orpo', beta: 0.1, nllWeight: 0, name: 'ORPO, $\\lambda = 0.1$', slot: 6 },
  { loss: 'dpo', beta: 0.1, nllWeight: 1, name: 'DPO + NLL (RPO)', slot: 7 },
]

const MARGIN_LOSSES: { kind: MarginLoss; name: string; slot: number }[] = [
  { kind: 'dpo', name: 'DPO (logistic)', slot: 0 },
  { kind: 'cdpo', name: 'conservative DPO', slot: 1 },
  { kind: 'ipo', name: 'IPO (squared)', slot: 2 },
  { kind: 'hinge', name: 'SLiC (hinge)', slot: 3 },
]

export function PreferenceLosses() {
  const t = useTokens()
  const slots = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7], [t])
  const { values: state, set } = useParams({
    z: 0.7,
    epsilon: 0.1,
    learningRate: 0.05,
    steps: 500,
  })
  const { z, epsilon, learningRate, steps } = state

  // The margin losses are cheap: computed on the page, redrawn as ε changes.
  const curves = useMemo(() => marginCurves(ZS, epsilon), [epsilon])
  const here = useMemo(() => MARGIN_LOSSES.map((m) => ({ ...m, ...marginPoint(m.kind, z, epsilon) })), [z, epsilon])

  // The six training runs share one stage; the last result stays drawn (faded) while a new one trains.
  const stages = useMemo(
    () => [
      contentStage<undefined, VariantRun[]>({
        name: 'training',
        module: 'fine-tuning-and-alignment/_shared/post-training',
        fn: 'variants',
        input: (): VariantsInput => ({
          features: FEATURES,
          theta0: [0, 0],
          runs: RUNS.map(({ loss, beta, nllWeight }) => ({ loss, beta, nllWeight })),
          labelSmoothing: epsilon,
          learningRate,
          steps,
        }),
      }),
    ],
    [epsilon, learningRate, steps],
  )
  const job = useJob<VariantRun[]>({ stages, inputs: [epsilon, learningRate, steps] })
  const runs = useLastResult(job.result)
  const fade = job.phase === 'running' ? 0.4 : 1

  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            MARGIN_LOSSES.map((m) => ({
              name: m.name,
              x: ZS,
              y: curves[m.kind].loss,
              colour: slots[m.slot],
              width: 2,
            })),
          ),
          points(here.map((h) => ({ name: `${h.name} at $z$`, x: [z], y: [h.loss], colour: slots[h.slot], size: 7 }))),
        ],
        { figure: fig, x: { label: 'margin $z = \\beta h$', limits: Z_LIMITS }, y: { label: 'loss', limits: [0, 5] } },
      ),
    [curves, here, z, slots],
  )

  const buildWeight = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            MARGIN_LOSSES.map((m) => ({
              name: m.name,
              x: ZS,
              y: curves[m.kind].weight,
              colour: slots[m.slot],
              width: 2,
            })),
          ),
          referenceLines({ y: [0], x: [z] }, { colour: t.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: 'margin $z = \\beta h$', limits: Z_LIMITS },
          y: { label: 'gradient weight $-dL/dz$', limits: [-2, 2] },
        },
      ),
    [curves, z, slots, t],
  )

  const steppedX = useMemo(() => Array.from({ length: steps + 1 }, (_, i) => i), [steps])
  const buildChosen = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(runs && runs[0].logpChosen.length === steppedX.length
            ? [
                lines(
                  RUNS.map((r, i) => ({
                    name: r.name,
                    x: steppedX,
                    y: runs[i].logpChosen,
                    colour: slots[r.slot],
                    width: 2,
                    opacity: fade,
                  })),
                ),
              ]
            : []),
          referenceLines({ y: [LOG_REF] }, { colour: t.muted, dash: 'dashed' }),
        ],
        { figure: fig, x: { label: 'step', limits: [0, steps] }, y: { label: '$\\log \\pi(\\text{chosen})$' } },
      ),
    [runs, steppedX, steps, fade, slots, t],
  )

  const buildMargin = useCallback(
    (fig: Figure) =>
      cartesian(
        runs && runs[0].logpChosen.length === steppedX.length
          ? [
              lines(
                RUNS.map((r, i) => ({
                  name: r.name,
                  x: steppedX,
                  y: runs[i].logpChosen.map((c, k) => c - runs[i].logpRejected[k]),
                  colour: slots[r.slot],
                  width: 2,
                  opacity: fade,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'step', limits: [0, steps] },
          y: { label: '$h$ = log-ratio of chosen $-$ of rejected' },
        },
      ),
    [runs, steppedX, steps, fade, slots],
  )

  const readouts = [
    ...here.map((h) => ({
      label: `${h.name}: loss, weight`,
      value: `${formatNumber(h.loss)}, ${formatNumber(h.weight)}`,
    })),
    ...(runs
      ? RUNS.map((r, i) => ({
          label: `${r.name}: $\\pi(\\text{chosen})$, largest other`,
          value: `${formatNumber(runs[i].final[0])}, ${formatNumber(runs[i].otherMax[runs[i].otherMax.length - 1])}`,
        }))
      : [{ label: 'training', value: `${Math.round(job.progress * 100)}%` }]),
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Preference losses as functions of the margin, and what they do to one pair"
      caption="Top left: four losses of one preference pair as functions of the margin $z = \beta h$, where $h$ is the chosen response's log-ratio to the reference minus the rejected response's. DPO's logistic loss (blue), conservative DPO with label smoothing $\varepsilon$ (orange), IPO's squared loss with target margin 1 (green; $\tau = \beta / 2$) and SLiC's hinge $\max(0, 1 - z)$ (amber). Top right: the gradient weight $-dL/dz$, the factor by which each loss scales the push on $h$. Drag the vertical line to move $z$. DPO's weight falls towards 0 but never reaches it; the hinge's is 1 until $z = 1$ and then 0; IPO's turns negative past $z = 1$ and pulls the margin back; conservative DPO's turns negative past $z = \log((1 - \varepsilon)/\varepsilon)$, 2.2 for $\varepsilon = 0.1$. Bottom: the toy policy of the likelihood-displacement figure (eight responses with fixed two-dimensional features, a uniform reference, the chosen response W close to the rejected L) trained with Adam on the one pair under six losses. Bottom left: $\log \pi(\text{chosen})$, with the reference value $\log 1/8$ dashed. Bottom right: the margin $h$. At the defaults DPO, IPO, SimPO and KTO all lower $\log \pi(\text{chosen})$, because on one pair every pairwise loss pushes the parameters along the same direction, the difference of the two responses' features, and that direction leads to a third response. With 1,000 steps, IPO's margin levels off at its target of 10 nats while DPO's keeps growing past 20. KTO's separate term for the chosen response lifts $\log \pi(\text{chosen})$ again once the rejected response is far down, from a low of about −11 to −5.5 by step 500. ORPO and DPO with a negative log-likelihood term on the chosen response (RPO) raise $\log \pi(\text{chosen})$ to about −0.24 by step 500 and make the chosen response the most probable one."
      controls={
        <>
          <NumberField
            label="label smoothing $\varepsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0}
            max={0.45}
            ladder={[0, 0.05, 0.1, 0.2]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={1}
            log
            ladder={[0.01, 0.05, 0.1]}
          />
          <NumberField
            label="steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 300, 500, 1000]}
          />
        </>
      }
      readouts={readouts}
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart
            aspect={360 / 260}
            narrowAspect={1.3}
            build={buildLoss}
            overlay={
              <DraggableLine
                colour={t.tab7}
                axis="x"
                value={z}
                onChange={(v) => set({ z: Math.min(4, Math.max(-4, Number(v.toFixed(2)))) })}
                min={Z_LIMITS[0]}
                max={Z_LIMITS[1]}
                label={`$z$ = ${formatNumber(z)}`}
              />
            }
          />
          <ResponsiveChart aspect={360 / 260} narrowAspect={1.3} build={buildWeight} />
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={360 / 220} narrowAspect={1.5} build={buildChosen} />
          <ResponsiveChart aspect={360 / 220} narrowAspect={1.5} build={buildMargin} />
        </div>
      </div>
    </FigureFrame>
  )
}
