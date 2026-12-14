import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gram, makeKernel, samples } from '../../_shared/gp'
import { anomalyScore, classModel } from '../_shared/hgp'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const T = 40
const PHASE = Array.from({ length: T }, (_, i) => i / T)
const PER_CLASS = 6
const PHASE_RANGE: [number, number] = [0, 1]
const STAR_RANGE: [number, number] = [0, 19]
const CLASSES = ['Cepheid-like', 'RR Lyrae-like', 'eclipsing binary'] as const

/** Smoothed sawtooth: a fast rise to maximum and a slow decline, as in a Cepheid. */
const cepheid = (p: number) =>
  0.7 * [1, 2, 3, 4].reduce((s, k) => s + ((k % 2 ? 1 : -1) * Math.sin(2 * Math.PI * k * p)) / k, 0)
/** A steeper sawtooth with more harmonics, similar in shape to the Cepheid template. */
const rrLyrae = (p: number) =>
  0.8 *
  [1, 2, 3, 4, 5, 6, 7, 8].reduce((s, k) => s + ((k % 2 ? 1 : -1) * Math.sin(2 * Math.PI * k * (p - 0.05))) / k, 0)
const dip = (p: number, c: number, w: number) => {
  const d = ((p - c + 1.5) % 1) - 0.5
  return Math.exp(-0.5 * (d / w) ** 2)
}
/** Constant light with a deep primary and a shallow secondary eclipse half a period apart. */
const eclipsing = (p: number) => 0.6 - 1.4 * dip(p, 0.25, 0.05) - 0.7 * dip(p, 0.75, 0.05)
const TEMPLATES = [cepheid, rrLyrae, eclipsing]

/** Hyperparameters of the class model; the synthetic stars are generated from the same values. */
const SG = 1
const ELL_G = 0.1
const SF = 0.3
const ELL_F = 0.15
const SN = 0.2
const KG = makeKernel('matern32', { ell: ELL_G, sf: SG })
const KF = makeKernel('matern32', { ell: ELL_F, sf: SF })

/** Each star's own smooth deviation from its class template and its noise, fixed once so only the anomaly moves. */
const DEVIATIONS: number[][][] = (() => {
  const r = new Generator(3)
  const cov = gram(KF, PHASE, PHASE)
  return CLASSES.map(() =>
    samples(
      PHASE.map(() => 0),
      cov,
      Array.from({ length: PER_CLASS }, () => PHASE.map(() => item(r.normal([])))),
    ).map((h) => h.map((v) => v + SN * item(r.normal([])))),
  )
})()

type Kind = 'blend' | 'shift' | 'dip'
const KIND_OPTIONS = [
  { value: 'blend' as const, label: 'blend toward eclipse' },
  { value: 'shift' as const, label: 'phase shift' },
  { value: 'dip' as const, label: 'extra dip' },
]

/** The last Cepheid-like star, distorted by amount d. */
function anomaly(kind: Kind, d: number): number[] {
  const own = DEVIATIONS[0][PER_CLASS - 1]
  return PHASE.map((p, i) => {
    switch (kind) {
      case 'blend':
        return (1 - d) * cepheid(p) + d * eclipsing(p) + own[i]
      case 'shift':
        return cepheid((p - 0.5 * d + 1) % 1) + own[i]
      case 'dip':
        return cepheid(p) - 1.2 * d * dip(p, 0.6, 0.04) + own[i]
    }
  })
}

/** A range that covers every range shown so far and never shrinks, so the axes hold still while the controls move. */
function useHeld(values: readonly number[]): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Synthetic phase-folded light curves from three classes. Each star is scored by the negative log predictive density
 * of its whole curve under a hierarchical GP fitted to the other stars of its class.
 */
export function StarAnomaly() {
  const t = useTokens()
  const { values: state, set } = useParams({ kind: 'blend' as Kind, d: 0.5 })

  const r = useMemo(() => {
    const curves = CLASSES.map((_, c) =>
      DEVIATIONS[c].map((h, i) =>
        c === 0 && i === PER_CLASS - 1 ? anomaly(state.kind, state.d) : PHASE.map((p, k) => TEMPLATES[c](p) + h[k]),
      ),
    )
    // Leave one out: each star is scored under the class model of the other five.
    const scores = curves.map((ys) =>
      ys.map((y, i) =>
        anomalyScore(
          classModel(
            KG,
            KF,
            SN * SN,
            PHASE,
            ys.filter((_, m) => m !== i),
          ),
          y,
        ),
      ),
    )
    const held = classModel(KG, KF, SN * SN, PHASE, curves[0].slice(0, PER_CLASS - 1))
    const sd = held.chol.map((row) => Math.sqrt(row.reduce((s, v) => s + v * v, 0)))
    return { curves, scores, held, sd }
  }, [state.kind, state.d])

  const anomalyScoreValue = r.scores[0][PER_CLASS - 1]
  const normal = r.scores.flatMap((s, c) => (c === 0 ? s.slice(0, PER_CLASS - 1) : s))
  const rank = 1 + normal.filter((s) => s > anomalyScoreValue).length

  const curves = useMemo((): Curve[] => {
    const upper = r.held.mean.map((m, i) => m + 2 * r.sd[i])
    const lower = r.held.mean.map((m, i) => m - 2 * r.sd[i])
    return [
      ...r.curves[0]
        .slice(0, PER_CLASS - 1)
        .map((y, i): Curve => ({ name: `Cepheid-like star ${i + 1}`, x: PHASE, y, colour: t.muted })),
      { name: 'class model mean', x: PHASE, y: r.held.mean, colour: t.fg },
      { name: 'class model ± 2 sd', x: PHASE, y: upper, colour: t.fg, dash: 'dashed' },
      { name: 'class model − 2 sd', x: PHASE, y: lower, colour: t.fg, dash: 'dashed' },
      { name: 'distorted star', x: PHASE, y: r.curves[0][PER_CLASS - 1], colour: t.tab3 },
    ]
  }, [r, t])
  const brightness = useHeld([
    ...r.curves[0].flat(),
    ...r.held.mean.map((m, i) => m + 2 * r.sd[i]),
    ...r.held.mean.map((m, i) => m - 2 * r.sd[i]),
  ])
  const scoreRange = useHeld(r.scores.flat())

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'phase φ', limits: PHASE_RANGE },
        y: { label: 'brightness', limits: brightness },
      }),
    [curves, brightness],
  )
  const buildScores = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2]
      return cartesian(
        [
          points([
            ...CLASSES.map((name, c) => ({
              name,
              x: r.scores[c].map((_, i) => c * PER_CLASS + i + 1).filter((_, i) => c !== 0 || i < PER_CLASS - 1),
              y: r.scores[c].filter((_, i) => c !== 0 || i < PER_CLASS - 1),
              colour: slots[c],
            })),
            { name: 'distorted star', x: [PER_CLASS], y: [anomalyScoreValue], colour: t.tab3 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'star', limits: STAR_RANGE },
          y: { label: 'anomaly score S', limits: scoreRange },
        },
      )
    },
    [r, anomalyScoreValue, scoreRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scoring phase-folded light curves with a class HGP"
      caption="Eighteen synthetic stars, six per class, each on 40 phase points. Left: the five undistorted Cepheid-like stars (grey), the predictive mean (ink) and $\pm 2$ sd (ink dashed) of a new replicate under the HGP fitted to them, and the sixth star, distorted by the chosen distortion and amount $d$. Right: every star's anomaly score $S(\yvec) = -\ln p(\yvec \mid \text{other stars of its class})$, computed leave-one-out. Both kernels are Matérn 3/2 and the hyperparameters are the generating values. The phase-shift distortion moves the curve by $d/2$ of a cycle; a small shift is flagged more strongly than a large change of shape, because the model compares curves point by point in phase."
      controls={
        <>
          <Choice label="distortion" value={state.kind} options={KIND_OPTIONS} onChange={(kind) => set({ kind })} />
          <NumberField
            label="distortion amount d"
            value={state.d}
            onChange={(d) => set({ d })}
            min={0}
            max={1}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'score of distorted star', value: formatNumber(anomalyScoreValue) },
        { label: 'highest score among the other 17', value: formatNumber(Math.max(...normal)) },
        { label: 'rank of distorted star', value: `${rank} of 18` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildCurves} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
