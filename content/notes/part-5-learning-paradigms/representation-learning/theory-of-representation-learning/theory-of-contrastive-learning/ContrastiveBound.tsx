import { useCallback, useMemo } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { latentClassStudy } from '../_shared/latent-classes'

/** Encoder scales along the x-axis. */
const SCALES = Array.from({ length: 61 }, (_, i) => i * 0.05)

/** The value of a curve at scale s, by linear interpolation on the grid. */
function at(curve: readonly number[], s: number): number {
  const u = Math.min(SCALES.length - 1, Math.max(0, s / 0.05))
  const i = Math.min(SCALES.length - 2, Math.floor(u))
  const w = u - i
  return (1 - w) * curve[i] + w * curve[i + 1]
}

/**
 * Arora et al.'s latent-class bound on a family of encoders f(x) = s x: the contrastive loss, its two parts, the bound
 * (L_un - tau) / (1 - tau) and the mean classifier's supervised loss, against the encoder scale s.
 */
export function ContrastiveBound() {
  const t = useTokens()
  const { values, set } = useParams({ classes: 4, spread: 0.4, scale: 1.5, seed: 1 })
  const { classes, spread, scale, seed } = values
  const study = useMemo(() => latentClassStudy(classes, spread, SCALES, seed), [classes, spread, seed])
  const best = useMemo(() => {
    const k = study.contrastive.indexOf(Math.min(...study.contrastive))
    return SCALES[k]
  }, [study])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [{ value: 1, label: '$\\ell(0) = 1$ bit' }] }, { colour: t.muted, dash: 'dashed' }),
          lines([
            {
              name: 'same-class negative, $L_{\\mathrm{un}}^{=}$',
              x: SCALES,
              y: study.same,
              colour: t.tab4,
              dash: 'dotted',
            },
            {
              name: 'contrastive loss $L_{\\mathrm{un}}$',
              x: SCALES,
              y: study.contrastive,
              colour: t.tab0,
              width: 2.5,
            },
            {
              name: 'bound $(L_{\\mathrm{un}} - \\tau) / (1 - \\tau)$',
              x: SCALES,
              y: study.bound,
              colour: t.tab1,
              dash: 'dashed',
            },
            {
              name: 'different-class negative, $L_{\\mathrm{un}}^{\\neq}$',
              x: SCALES,
              y: study.different,
              colour: t.tab2,
            },
            {
              name: 'mean classifier $L_{\\mathrm{sup}}^{\\mu}$',
              x: SCALES,
              y: study.meanClassifierLoss,
              colour: t.tab3,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'encoder scale $s$, with $f(x) = s x$', limits: [0, 3] },
          y: { label: 'loss (bits)', limits: [0, 3] },
        },
      ),
    [study, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The contrastive loss bounds the mean classifier's loss"
      caption={`$K$ equally likely latent classes, each a Gaussian in $K$ dimensions with mean the unit vector $e_c$ and spread $\\sigma$ in every coordinate, so every pair of classes is equally far apart and the collision probability is $\\tau = 1/K$. The encoder is $f(x) = s x$, with the logistic loss $\\ell(v) = \\log_2(1 + e^{-v})$ and one negative. Curves are Monte Carlo averages over 3000 draws, each noise term paired with its negative, so the two Jensen steps of the bound hold draw by draw. At every $s$ the bound (dashed) lies above the different-class loss, which lies above the mean classifier's loss. The same-class loss (dotted) never falls below $\\ell(0) = 1$ and grows with $s$, so the contrastive loss reaches its minimum at a smaller scale than the mean classifier's loss. The gap from the bound to the different-class loss is $\\tau(L_{\\mathrm{un}}^{=} - 1)/(1 - \\tau)$: raise $K$ to shrink it. Raise $\\sigma$ to widen the gap from the different-class loss to the mean classifier's. Drag the vertical line to read the values at one scale.`}
      controls={
        <>
          <NumberField
            label="latent classes $K$"
            value={classes}
            onChange={(v) => set({ classes: v })}
            min={2}
            max={32}
            integer
            ladder={[2, 4, 8, 16, 32]}
          />
          <NumberField
            label="within-class spread $\sigma$"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0}
            max={1.5}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'collision probability $\\tau$', value: formatNumber(study.tau) },
        {
          label: `$L_{\\mathrm{un}}$ at $s$ = ${formatNumber(scale)}`,
          value: formatNumber(at(study.contrastive, scale)),
        },
        { label: 'bound', value: formatNumber(at(study.bound, scale)) },
        { label: '$L_{\\mathrm{un}}^{\\neq}$', value: formatNumber(at(study.different, scale)) },
        { label: '$L_{\\mathrm{sup}}^{\\mu}$', value: formatNumber(at(study.meanClassifierLoss, scale)) },
        { label: 'scale minimising $L_{\\mathrm{un}}$', value: formatNumber(best) },
        { label: 'mean classifier error', value: formatNumber(study.meanClassifierError) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.1}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab5}
            axis="x"
            value={scale}
            onChange={(v) => set({ scale: Math.min(3, Math.max(0, Math.round(v * 20) / 20)) })}
            min={0}
            max={3}
            step={0.05}
            label="encoder scale $s$"
          />
        }
      />
    </FigureFrame>
  )
}
