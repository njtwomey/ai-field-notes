import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { contentStage } from '@/workers/stage'
import {
  SCORE_GRID,
  SITUATIONS,
  SITUATION_LABELS,
  presetOf,
  type Situation,
  type SituationName,
} from '../_shared/betaScores'
import type { Fits, FitsInput, Method } from './beta-fits.stage'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const PRESETS = [
  ...(Object.keys(SITUATIONS) as SituationName[]).map((value) => ({ value, label: SITUATION_LABELS[value] })),
  { value: 'custom' as const, label: 'your own', disabled: true },
]
const SHAPE_LADDER = [0.3, 0.5, 1, 2, 3, 5, 10]
const INITIAL: FitsInput = { ...SITUATIONS.overconfident, n: 500, seed: 0 }

const NAMES: [Method, string][] = [
  ['raw', 'raw'],
  ['logistic', 'logistic'],
  ['beta', 'beta'],
  ['isotonic', 'isotonic'],
  ['truth', 'true posterior'],
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A small fixed vertical spread for the label strips (not random: the golden-ratio sequence). */
const jitter = (i: number) => (((i * 0.6180339887) % 1) - 0.5) * 0.05

/**
 * Beta, logistic and isotonic calibration fitted to one seeded calibration set drawn from a beta situation, against
 * the true posterior, with a reliability diagram and the log loss and Brier score of each on a large test set. The
 * sampling, fits and scores run in the stage worker.
 */
export function CalibrationSampleFits() {
  const { values, set } = useParams(INITIAL)
  const situation: Situation = values
  const preset = presetOf(situation) ?? 'custom'

  const stages = useMemo(
    () => [
      contentStage<undefined, Fits>({
        name: 'fitting',
        module: 'beta-calibration/beta-fits',
        fn: 'betaFits',
        input: () => values,
      }),
    ],
    [values],
  )
  const job = useJob<Fits>({ stages, inputs: [values] })
  const fits = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const t = useTokens()
  const colours: Record<Method, string> = useMemo(
    () => ({ raw: t.muted, logistic: t.tab3, beta: t.tab2, isotonic: t.tab4, truth: t.fg }),
    [t],
  )
  const opacity = stale ? 0.4 : 1

  const buildMaps = useCallback(
    (fig: Figure) => {
      const layers: ReturnType<typeof lines>[] = []
      if (fits) {
        const neg = fits.scores.flatMap((_, i) => (fits.labels[i] ? [] : [i]))
        const pos = fits.scores.flatMap((_, i) => (fits.labels[i] ? [i] : []))
        const strip = (idx: number[], y: number, colour: string, name: string) =>
          idx.length === 0
            ? []
            : [
                {
                  name,
                  x: idx.map((i) => fits.scores[i] ?? 0),
                  y: idx.map((i) => y + jitter(i)),
                  colour,
                  size: 4,
                  opacity: 0.35,
                  outline: false,
                },
              ]
        const sets = [...strip(neg, 0, t.tab0, 'negatives (y = 0)'), ...strip(pos, 1, t.tab1, 'positives (y = 1)')]
        if (sets.length > 0) layers.push(points(sets))
        layers.push(
          lines([
            { name: 'identity', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, dash: 'dashed' },
            { name: 'truth', x: SCORE_GRID, y: fits.maps.truth, colour: colours.truth, width: 3, opacity },
            { name: 'logistic', x: SCORE_GRID, y: fits.maps.logistic, colour: colours.logistic, width: 2, opacity },
            { name: 'isotonic', x: SCORE_GRID, y: fits.maps.isotonic, colour: colours.isotonic, width: 2, opacity },
            { name: 'beta', x: SCORE_GRID, y: fits.maps.beta, colour: colours.beta, width: 2, opacity },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'score s', limits: [0, 1] },
        y: { label: 'calibrated probability', limits: [-0.05, 1.05] },
      })
    },
    [fits, colours, opacity, t],
  )
  const buildReliability = useCallback(
    (fig: Figure) => {
      const curve = (m: Method, name: string, dash?: 'dashed') => {
        const r = fits?.reliability[m]
        return r && r.x.length > 0
          ? [{ name, x: r.x, y: r.y, colour: colours[m], width: 2, markers: true, opacity, ...(dash ? { dash } : {}) }]
          : []
      }
      return cartesian(
        [
          lines([
            { name: 'perfect calibration', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, dash: 'dashed' },
            ...curve('raw', 'raw score', 'dashed'),
            ...curve('logistic', 'logistic'),
            ...curve('isotonic', 'isotonic'),
            ...curve('beta', 'beta'),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'mean predicted probability (test bin)', limits: [0, 1] },
          y: { label: 'fraction of positives (test bin)', limits: [0, 1] },
        },
      )
    },
    [fits, colours, opacity, t],
  )

  const shape = (label: string, key: 'alpha1' | 'beta1' | 'alpha0' | 'beta0') => (
    <NumberField
      label={label}
      value={values[key]}
      onChange={(v) => set({ [key]: v } as Partial<FitsInput>)}
      min={0.1}
      max={20}
      log
      ladder={SHAPE_LADDER}
    />
  )
  const metric = (m: Method, label: string, group: 'test log loss (nats)' | 'test Brier score') => ({
    label,
    value: fits ? fmt(group === 'test Brier score' ? fits.brier[m] : fits.logLoss[m], 4) : '—',
    colour: colours[m],
    group,
  })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitting the three calibrators to one calibration set"
      caption={
        <MathText
          text={`A calibration set of $n$ (score, label) pairs is drawn from the situation (labels with probability $\\pi_1$, then each score from its class's beta distribution) and shown as two strips: negatives at 0, positives at 1. Left: the true posterior (ink) and the maps fitted to the set by logistic calibration (amber), isotonic calibration (pink) and beta calibration (green). Right: the reliability diagram of each on a test set of 20,000 fresh cases, in ten equal-width bins; a calibrated map lies on the diagonal. Change the situation, the shapes, the prior, the size $n$ or the seed. The opening state is the overconfident situation of the first figure with $n = 500$ and seed 0. The fitted beta map has $a = 0.55$, $b = 0.76$, $c = -0.14$ (the truth is $0.5$, $0.5$, $0$) and follows the posterior to both ends. The logistic map flattens at 0.12 and 0.89. Isotonic calibration's end blocks predict exactly 0 and 1, so each test case in them with the other label costs about 36 nats (the log loss is clipped at machine precision), and its test log loss (0.72) is the worst of the four, above even the raw scores (0.61). The Brier score caps the cost of a confident mistake at 1: on it isotonic (0.193) ties logistic (0.193), and beta (0.189) is closest to the truth (0.187).${
            stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''
          }${job.phase === 'error' ? ` (The fit failed: ${String(job.error)}.)` : ''}`}
        />
      }
      controls={
        <>
          <Choice
            label="situation"
            value={preset as SituationName | 'custom'}
            options={PRESETS}
            onChange={(v) => {
              if (v !== 'custom') set(SITUATIONS[v])
            }}
            width="auto"
          />
          {shape('positives $\\alpha_1$', 'alpha1')}
          {shape('positives $\\beta_1$', 'beta1')}
          {shape('negatives $\\alpha_0$', 'alpha0')}
          {shape('negatives $\\beta_0$', 'beta0')}
          <NumberField
            label="prior $\pi_1$"
            value={values.prior}
            onChange={(v) => set({ prior: v })}
            min={0.05}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="calibration cases $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={5000}
            integer
            log
            ladder={[50, 200, 500, 1000, 5000]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'fitted a, b, c',
          value: fits ? `${fmt(fits.fitted.a)}, ${fmt(fits.fitted.b)}, ${fmt(fits.fitted.c)}` : '—',
          colour: colours.beta,
          group: 'beta parameters',
        },
        {
          label: 'true a, b, c',
          value: fits ? `${fmt(fits.truth.a)}, ${fmt(fits.truth.b)}, ${fmt(fits.truth.c)}` : '—',
          colour: colours.truth,
          group: 'beta parameters',
        },
        ...NAMES.map(([m, label]) => metric(m, label, 'test log loss (nats)')),
        ...NAMES.map(([m, label]) => metric(m, label, 'test Brier score')),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildMaps} />
        <ResponsiveChart square build={buildReliability} />
      </div>
    </FigureFrame>
  )
}
