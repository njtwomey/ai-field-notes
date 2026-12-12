import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { normal } from 'omai-engine/dists'
import { toFlat } from 'omai-engine/tensor'
import { bayesError, mixtureDensities, ruleBoundaries, ruleError } from '../_shared/line-mixtures'
import type { contamination, ContaminationInput } from './contamination.stage'
import { drawOpenSetSample, fitEm, KNOWN, noveltyKeep, RHOS, UNSEEN_SD } from './open-set-study'

const X_RANGE: [number, number] = [-5, 6]
const XS = Array.from({ length: 221 }, (_, i) => X_RANGE[0] + ((X_RANGE[1] - X_RANGE[0]) * i) / 220)
/** w · N(x | m, v) over XS, one vector call. */
const weightedGauss = (w: number, m: number, v: number) => toFlat(normal(m, Math.sqrt(v)).prob(XS)).map((p) => w * p)
const KNOWN_DENSITIES = [0, 1].map((k) => mixtureDensities(KNOWN.classes[k], XS))

type Method = 'plain' | 'filtered'
const METHODS: { value: Method; label: string }[] = [
  { value: 'plain', label: 'all unlabelled points' },
  { value: 'filtered', label: 'unlabelled points the novelty filter keeps' },
]
type Curve = ReturnType<typeof contamination>

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * An unseen class in the unlabelled data drags a two-class model; a novelty filter fitted to the labels removes the
 * far ones and misses the near ones.
 */
export function OpenSetContamination() {
  const t = useTokens()
  const { values, set } = useParams({
    rho: 0.6,
    unseen: 3.5,
    method: 'plain' as Method,
    alpha: 0.01,
    perClass: 4,
    seed: 33,
  })
  const { rho, unseen, method, alpha, perClass, seed } = values
  const bayes = useMemo(() => bayesError(KNOWN), [])

  // The curve over ρ (8 samples, three EM fits each) runs in the site's stage worker.
  const stages = useMemo(
    () => [
      contentStage<undefined, Curve>({
        name: 'running EM',
        module: 'open-set-semi-supervised-learning/contamination',
        fn: 'contamination',
        input: (): ContaminationInput => ({ seed, perClass, alpha, unseenMean: unseen }),
      }),
    ],
    [seed, perClass, alpha, unseen],
  )
  const job = useJob<Curve>({ stages, inputs: [seed, perClass, alpha, unseen] })
  const curve = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale =
    curve === undefined ||
    curve.input.seed !== seed ||
    curve.input.perClass !== perClass ||
    curve.input.alpha !== alpha ||
    curve.input.unseenMean !== unseen

  const shown = useMemo(() => {
    const sample = drawOpenSetSample(seed, 0, perClass, rho, unseen)
    const keep = noveltyKeep(sample, alpha)
    const fit = fitEm(sample, method === 'filtered' ? keep : null)
    const supervised = fitEm(sample, null, 0)
    return { sample, keep, fit, error: ruleError(KNOWN, fit), supervisedError: ruleError(KNOWN, supervised) }
  }, [seed, perClass, rho, unseen, alpha, method])
  const { sample, keep, fit } = shown
  const unseenCount = sample.isUnseen.filter(Boolean).length
  const removed = sample.x.filter((_, i) => sample.isUnseen[i] && !keep[i]).length

  const buildFit = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1]
      const kept = sample.x.filter((_, i) => sample.labels[i] < 0 && keep[i])
      const dropped = sample.x.filter((_, i) => sample.labels[i] < 0 && !keep[i])
      const bounds = ruleBoundaries(fit).filter((b) => b > X_RANGE[0] && b < X_RANGE[1])
      return cartesian(
        [
          lines([
            ...[0, 1].map((k) => ({
              name: `class ${k}, true`,
              x: XS,
              y: KNOWN_DENSITIES[k].map((p) => ((1 - rho) / 2) * p),
              colour: slots[k],
              dash: 'dashed' as const,
              width: 1,
              opacity: 0.45,
            })),
            {
              name: 'unseen class, true',
              x: XS,
              y: weightedGauss(rho, unseen, UNSEEN_SD ** 2),
              colour: t.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
            ...[0, 1].map((k) => ({
              name: `class ${k}, fitted`,
              x: XS,
              y: weightedGauss(fit.weights[k], fit.means[k], fit.covariances[k]),
              colour: slots[k],
            })),
            ...(bounds.length > 0
              ? [
                  {
                    name: 'fitted boundary',
                    x: bounds.flatMap((b) => [b, b, Number.NaN]),
                    y: bounds.flatMap(() => [0, 0.5, Number.NaN]),
                    colour: t.fg,
                  },
                ]
              : []),
          ]),
          ...(kept.length > 0 ? [rug(kept, { name: 'unlabelled, used', colour: t.muted, length: 6 })] : []),
          ...(dropped.length > 0
            ? [rug(dropped, { name: 'unlabelled, removed by the filter', colour: t.tab7, length: 9 })]
            : []),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'density', limits: [0, 0.5] } },
      )
    },
    [sample, keep, fit, rho, unseen, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) => {
      const rows = curve?.rows ?? []
      const x = rows.length > 0 ? RHOS : []
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            {
              name: 'EM on all unlabelled points',
              x,
              y: rows.map((r) => r.plain),
              colour: t.tab2,
              markers: true,
              opacity,
            },
            {
              name: 'EM on the filtered points',
              x,
              y: rows.map((r) => r.filtered),
              colour: t.tab3,
              markers: true,
              opacity,
            },
            {
              name: 'labels alone',
              x,
              y: rows.map((r) => r.supervised),
              colour: t.muted,
              dash: 'dashed',
              width: 1,
              opacity: stale ? 0.3 : 0.7,
            },
            { name: 'Bayes error', x: [0, 0.9], y: [bayes, bayes], colour: t.muted, width: 1, opacity: 0.45 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'share ρ from the unseen class', limits: [0, 0.9] },
          y: { label: 'test error on the known classes', limits: [0, 0.5] },
        },
      )
    },
    [curve, stale, bayes, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An unseen class in the unlabelled data"
      caption="Two known classes on the line (means ∓1.2, standard deviation 0.6) with a few labels each, and 300 unlabelled points of which a share ρ comes from an unseen class (standard deviation 0.5). Semi-supervised EM fits one Gaussian per known class. Left: the true densities (dashed: the known classes and, in grey, the unseen one), the fitted class Gaussians (solid) and the fitted boundary (ink), with the unlabelled points as ticks along the bottom: grey ticks are used, red ticks are removed by the novelty filter, which drops a point when a chi-squared test against the nearest labelled class mean rejects it at level α. Drag the vertical line to move the unseen class. Right: exact test error on the known classes, averaged over 8 samples, for EM on all unlabelled points, EM on the filtered points, and the labels alone (dashed); drag the vertical line to set ρ. An unseen class far from both known classes is absorbed by the nearer class's Gaussian, which stretches towards it and moves the boundary; the filter removes most of its points. An unseen class close to a known class, or between the two, passes the filter and still does harm."
      controls={
        <>
          <Select label="EM trains on" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="novelty filter level α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={1e-6}
            max={0.999}
            log
            ladder={[0.001, 0.01, 0.05]}
            slider={false}
          />
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={2}
            max={50}
            integer
            ladder={[2, 4, 10]}
            slider={false}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'error of this fit', value: formatNumber(shown.error) },
        { label: 'labels alone', value: formatNumber(shown.supervisedError) },
        { label: 'unseen points removed by the filter', value: `${removed} of ${unseenCount}` },
        { label: 'Bayes error', value: formatNumber(bayes) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={360 / 280}
          build={buildFit}
          overlay={
            <DraggableLine
              axis="x"
              value={unseen}
              min={-4.5}
              max={5.5}
              step={0.1}
              label="unseen class"
              onChange={(v) => set({ unseen: Math.round(Math.min(5.5, Math.max(-4.5, v)) * 10) / 10 })}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={360 / 280}
          build={buildCurve}
          overlay={
            <DraggableLine
              axis="x"
              value={rho}
              min={0}
              max={0.9}
              step={0.05}
              label="ρ"
              onChange={(v) => set({ rho: Math.round(Math.min(0.9, Math.max(0, v)) * 20) / 20 })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
