import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  ASSUMED_PRIORS,
  type LinearScore,
  linearAccuracy,
  suData,
  suFit,
  suSweep,
  supervisedFit,
} from '../_shared/weak-label-training'

const SEPARATION = 2.5
const BOX: [number, number] = [-3, 5]
/** Similar pairs drawn as segments; the fit uses all of them. */
const SHOWN_PAIRS = 40

/** The segment of the line f(x) = 0 inside the box, or empty arrays when it misses the box. */
function boundary(f: LinearScore): { x: number[]; y: number[] } {
  const [a, b] = f.w
  if (Math.abs(b) > Math.abs(a)) {
    const xs = [BOX[0], BOX[1]]
    return { x: xs, y: xs.map((x) => -(a * x + f.b) / b) }
  }
  if (a === 0) return { x: [], y: [] }
  const ys = [BOX[0], BOX[1]]
  return { x: ys.map((y) => -(b * y + f.b) / a), y: ys }
}

/**
 * SU learning on two Gaussian classes in the plane: unlabelled points, similar pairs and the linear boundary fitted
 * from them with an assumed class prior; and the test accuracy against the assumed prior.
 */
export function SimilarUnlabelled() {
  const t = useTokens()
  const { values, set } = useParams({ prior: 0.7, assumed: 0.7, pairs: 300, unlabelled: 600, seed: 2 })
  const { prior, assumed, pairs, unlabelled, seed } = values
  const data = useMemo(
    () => suData({ prior, pairs, unlabelled, separation: SEPARATION, seed }),
    [prior, pairs, unlabelled, seed],
  )
  const sweep = useMemo(() => suSweep(data), [data])
  const supervised = useMemo(() => supervisedFit(data), [data])
  const supervisedAccuracy = useMemo(() => linearAccuracy(supervised, data.test.x, data.test.y), [supervised, data])
  const usable = Math.abs(assumed - 0.5) >= 0.01
  const fit = useMemo(() => (usable ? suFit(data, assumed) : null), [data, assumed, usable])
  const accuracy = fit ? linearAccuracy(fit, data.test.x, data.test.y) : NaN

  const buildPlane = useCallback(
    (fig: Figure) => {
      const shown = Math.min(SHOWN_PAIRS, data.pairs.first.length)
      const segments = (cls: number) => {
        const xs: number[] = []
        const ys: number[] = []
        for (let p = 0; p < shown; p++) {
          if (data.pairs.cls[p] !== cls) continue
          const a = data.pool.x[data.pairs.first[p]]
          const b = data.pool.x[data.pairs.second[p]]
          xs.push(a[0], b[0], Number.NaN)
          ys.push(a[1], b[1], Number.NaN)
        }
        return { x: xs, y: ys }
      }
      const pos = segments(1)
      const neg = segments(0)
      const learnt = fit ? boundary(fit) : { x: [], y: [] }
      const reference = boundary(supervised)
      return cartesian(
        [
          points([
            {
              name: 'unlabelled',
              x: data.unlabelled.x.map((r) => r[0]),
              y: data.unlabelled.x.map((r) => r[1]),
              colour: t.muted,
              size: 3,
              opacity: 0.6,
            },
          ]),
          lines([
            { name: 'similar pair, hidden class +1', x: pos.x, y: pos.y, colour: t.tab0, width: 1 },
            { name: 'similar pair, hidden class −1', x: neg.x, y: neg.y, colour: t.tab1, width: 1 },
            {
              name: 'logistic regression on true labels',
              x: reference.x,
              y: reference.y,
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'SU boundary', x: learnt.x, y: learnt.y, colour: t.fg, width: 2 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: BOX }, y: { label: '$x_2$', limits: BOX } },
      )
    },
    [data, fit, supervised, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) => {
      // One curve with a gap at ½, where the SU risk is undefined.
      const below = ASSUMED_PRIORS.filter((p) => p < 0.5).length
      const xs = [...ASSUMED_PRIORS.slice(0, below), 0.5, ...ASSUMED_PRIORS.slice(below)]
      const ys = [...sweep.slice(0, below), Number.NaN, ...sweep.slice(below)]
      return cartesian(
        [
          lines([
            {
              name: 'logistic regression on true labels',
              x: [0, 1],
              y: [supervisedAccuracy, supervisedAccuracy],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            { name: 'true prior', x: [prior, prior], y: [0, 1], colour: t.tab2, dash: 'dotted', width: 1 },
            { name: 'assumed prior', x: [assumed, assumed], y: [0, 1], colour: t.fg, width: 1 },
            { name: 'SU fit', x: xs, y: ys, colour: t.tab0, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'assumed class prior $\\hat{\\pi}$', limits: [0, 1] },
          y: { label: 'test accuracy', limits: [0, 1] },
        },
      )
    },
    [sweep, supervisedAccuracy, prior, assumed, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning a boundary from similar pairs and unlabelled points"
      caption={`Two Gaussian classes in the plane, means ${SEPARATION} apart, from the engine's positiveUnlabelled generator (only its true labels are used, to draw the data). Similar pairs are drawn as Bao et al. define them: both points from class +1 with probability $\\pi^2/(\\pi^2 + (1 - \\pi)^2)$, otherwise both from class −1. A linear score is fitted by L-BFGS to the SU risk with the logistic loss and the assumed prior $\\hat{\\pi}$, plus a small L2 penalty. Left: the unlabelled points (grey), the first ${SHOWN_PAIRS} similar pairs coloured by their hidden class (blue for +1, orange for −1), the SU boundary (ink) and logistic regression fitted to the true labels of the unlabelled points (dashed). Right: test accuracy of the SU fit (blue) on 1000 labelled points against $\\hat{\\pi}$, with the true prior dotted (green) and the assumed prior as an ink line. No class label enters the fit. With the defaults the SU fit reaches 0.90 against 0.91 for logistic regression on true labels. The accuracy curve is mirrored about $\\tfrac{1}{2}$: an assumed prior below $\\tfrac{1}{2}$ names the wrong class positive and the accuracy becomes one minus itself. Near $\\tfrac{1}{2}$ the factor $1/(2\\hat{\\pi} - 1)$ blows up and the estimate becomes useless.`}
      controls={
        <>
          <NumberField
            label="assumed prior $\hat{\pi}$"
            value={assumed}
            onChange={(v) => set({ assumed: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="true prior $\pi$"
            value={prior}
            onChange={(v) => set({ prior: v })}
            min={0.55}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="similar pairs $n_S$"
            value={pairs}
            onChange={(v) => set({ pairs: v })}
            min={10}
            max={1000}
            integer
            ladder={[30, 100, 300, 1000]}
          />
          <NumberField
            label="unlabelled points $n_U$"
            value={unlabelled}
            onChange={(v) => set({ unlabelled: v })}
            min={20}
            max={2000}
            integer
            ladder={[100, 600, 2000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'SU test accuracy', value: fit ? formatNumber(accuracy) : 'π̂ = ½: undefined' },
        { label: 'logistic regression on true labels', value: formatNumber(supervisedAccuracy) },
        { label: 'SU risk at the fit', value: fit ? formatNumber(fit.risk) : '–' },
        {
          label: 'positive pairs',
          value: `${data.pairs.cls.filter((c) => c === 1).length} of ${data.pairs.cls.length}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
        <ResponsiveChart className="min-w-0" square build={buildSweep} />
      </div>
    </FigureFrame>
  )
}
