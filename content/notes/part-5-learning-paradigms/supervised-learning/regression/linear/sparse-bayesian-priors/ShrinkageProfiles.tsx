import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normalMeansErrors, posteriorMeans } from '../_shared/shrinkage'

const Y_MAX = 8
const GRID = Array.from({ length: 161 }, (_, k) => (Y_MAX * k) / 160)

/**
 * Posterior mean of θ against the observation y ~ N(θ, 1) under four priors, with the spike-and-slab inclusion
 * probability, and the total squared error of each on a 200-means problem.
 */
export function ShrinkageProfiles() {
  const t = useTokens()
  const { values, set } = useParams({
    observed: 3,
    tau: 1,
    laplace: 0.5,
    horseshoe: 0.05,
    inclusion: 0.05,
    slab: 5,
    size: 5,
  })
  const settings = useMemo(
    () => ({
      tau: values.tau,
      laplace: values.laplace,
      horseshoe: values.horseshoe,
      inclusion: values.inclusion,
      slab: values.slab,
    }),
    [values.tau, values.laplace, values.horseshoe, values.inclusion, values.slab],
  )
  const curves = useMemo(() => posteriorMeans(GRID, settings), [settings])
  const errors = useMemo(() => normalMeansErrors(settings, values.size), [settings, values.size])
  const y0 = values.observed
  const at = useMemo(() => {
    const m = posteriorMeans([y0], settings)
    return {
      gaussian: m.gaussian[0] ?? 0,
      laplace: m.laplace[0] ?? 0,
      horseshoe: m.horseshoe[0] ?? 0,
      spikeSlab: m.spikeSlab[0] ?? 0,
      probability: m.probability[0] ?? 0,
    }
  }, [y0, settings])

  const buildMeans = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'no shrinkage', x: [0, Y_MAX], y: [0, Y_MAX], colour: t.muted, dash: 'dashed' },
            { name: 'Gaussian', x: GRID, y: curves.gaussian, colour: t.tab0 },
            { name: 'Laplace (Bayesian lasso)', x: GRID, y: curves.laplace, colour: t.tab1 },
            { name: 'horseshoe', x: GRID, y: curves.horseshoe, colour: t.tab2 },
            { name: 'spike and slab', x: GRID, y: curves.spikeSlab, colour: t.tab3 },
          ]),
          points([
            {
              x: [y0, y0, y0, y0],
              y: [at.gaussian, at.laplace, at.horseshoe, at.spikeSlab],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'observation $y$', limits: [0, Y_MAX] },
          y: { label: 'posterior mean $E[\\theta \\mid y]$', limits: [0, Y_MAX] },
        },
      ),
    [curves, at, y0, t],
  )

  const buildProbability = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$P(\\theta \\ne 0 \\mid y)$', x: GRID, y: curves.probability, colour: t.tab3 }]),
          points([{ x: [y0], y: [at.probability], colour: t.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'observation $y$', limits: [0, Y_MAX] },
          y: { label: 'inclusion probability', limits: [0, 1] },
        },
      ),
    [curves, at, y0, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How four priors shrink one observation"
      caption="One mean $\theta$ observed once with unit noise, $y \sim \mathcal{N}(\theta, 1)$. Left: the posterior mean of $\theta$ under each prior, against the dashed grey line of no shrinkage; the curves are odd, so only $y \ge 0$ is drawn. Drag the vertical line to move the observation. The Gaussian prior (blue) shrinks every observation by the same factor $\tau^2/(1 + \tau^2)$. The Laplace prior (orange) shrinks small observations more but still subtracts a constant from large ones. The horseshoe (green) and the spike and slab (amber) pull small observations almost to zero and leave large ones almost untouched. Right: the spike-and-slab posterior probability that $\theta$ is not zero. The readouts give the total squared error of each estimator on one draw of 200 means, ten of them equal to the signal size and the rest zero."
      controls={
        <>
          <NumberField
            label="Gaussian sd $\tau$"
            value={values.tau}
            onChange={(v) => set({ tau: v })}
            min={0.1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="Laplace scale $b$"
            value={values.laplace}
            onChange={(v) => set({ laplace: v })}
            min={0.1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="horseshoe global scale"
            value={values.horseshoe}
            onChange={(v) => set({ horseshoe: v })}
            min={0.01}
            max={2}
            step={0.01}
          />
          <NumberField
            label="slab probability $\pi$"
            value={values.inclusion}
            onChange={(v) => set({ inclusion: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="slab sd"
            value={values.slab}
            onChange={(v) => set({ slab: v })}
            min={0.5}
            max={10}
            step={0.5}
          />
          <NumberField
            label="signal size (200-means problem)"
            value={values.size}
            onChange={(v) => set({ size: v })}
            min={1}
            max={10}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: `at y = ${formatNumber(y0)}: Gaussian`, value: formatNumber(at.gaussian) },
        { label: 'Laplace', value: formatNumber(at.laplace) },
        { label: 'horseshoe', value: formatNumber(at.horseshoe) },
        { label: 'spike and slab', value: `${formatNumber(at.spikeSlab)} (P = ${formatNumber(at.probability)})` },
        { label: 'squared error: y itself', value: formatNumber(errors.mle) },
        { label: 'James–Stein', value: formatNumber(errors.jamesStein) },
        { label: 'Gaussian', value: formatNumber(errors.gaussian) },
        { label: 'Laplace', value: formatNumber(errors.laplace) },
        { label: 'horseshoe', value: formatNumber(errors.horseshoe) },
        { label: 'spike and slab', value: formatNumber(errors.spikeSlab) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildMeans}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={y0}
              onChange={(x) => set({ observed: Math.min(Y_MAX, Math.max(0, Math.round(x * 20) / 20)) })}
              min={0}
              max={Y_MAX}
              label="observation y"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildProbability} />
      </div>
    </FigureFrame>
  )
}
