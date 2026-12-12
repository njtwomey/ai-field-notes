import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { Resampling } from 'omai-engine/dynamics/filtering'
import { plotAspect } from '../../_shared/figure-helpers'
import { extendedKalman, particleFilter, simulate, STEPS, type When } from '../_shared/growth-model'

type Scheme = Extract<Resampling, 'multinomial' | 'systematic'>

const PARTICLES: { value: number; label: string }[] = [
  { value: 10, label: '10' },
  { value: 100, label: '100' },
  { value: 1000, label: '1000' },
  { value: 5000, label: '5000' },
]
const WHEN: { value: When; label: string }[] = [
  { value: 'always', label: 'every step' },
  { value: 'adaptive', label: 'ESS < N/2' },
  { value: 'never', label: 'never' },
]
const SCHEMES: { value: Scheme; label: string }[] = [
  { value: 'systematic', label: 'systematic' },
  { value: 'multinomial', label: 'multinomial' },
]

const BIN_CENTRES = Array.from({ length: 61 }, (_, i) => i - 30)
const T = Array.from({ length: STEPS }, (_, i) => i + 1)
/** Lines that leave the plotted range (the EKF, stray lineages) are clipped to the frame. */
const clip = (v: number) => Math.max(-30, Math.min(30, v))

/**
 * Weighted histogram of the filtering distribution at each step, one bin per unit of z, each column scaled to a
 * maximum of 1 so that sharp and diffuse posteriors are both visible. Rows are bins (row 0 at z = −30).
 */
function filteringDensity(history: number[][], weights: Float64Array[]): number[][] {
  const density = BIN_CENTRES.map(() => new Array<number>(STEPS).fill(0))
  history.forEach((particles, t) => {
    particles.forEach((z, i) => {
      const b = Math.round(z) + 30
      if (b >= 0 && b < BIN_CENTRES.length) density[b][t] += weights[t][i]
    })
  })
  for (let t = 0; t < STEPS; t++) {
    const peak = Math.max(...density.map((row) => row[t])) || 1
    density.forEach((row) => (row[t] /= peak))
  }
  return density
}

/**
 * Ancestral lineages of `count` particles spread evenly through the final population, traced back to step 1 through
 * the resampling indices. Repeated resampling makes them coalesce into a few ancestors (path degeneracy).
 */
function lineages(history: number[][], parent: number[][], count: number): number[][] {
  const n = history[0].length
  const k = Math.min(count, n)
  return Array.from({ length: k }, (_, j) => {
    let i = Math.floor((j * n) / k)
    const path = new Array<number>(history.length)
    for (let t = history.length - 1; t >= 0; t--) {
      path[t] = history[t][i]
      // parent[t] maps particles at step t + 1 to their parents at step t (the initial draws when t = 0).
      i = parent[t][i]
    }
    return path
  })
}

const rmse = (est: number[], truth: number[]) =>
  Math.sqrt(est.reduce((a, e, t) => a + (e - truth[t]) ** 2, 0) / est.length)

export function ParticleTracking() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 1000,
    when: 'always' as When,
    scheme: 'systematic' as Scheme,
    shown: 10,
    seed: 7,
  })

  const world = useMemo(() => simulate(values.seed), [values.seed])
  const ekf = useMemo(() => extendedKalman(world.obs), [world])
  const pf = useMemo(
    () => particleFilter(world.obs, values.n, values.scheme, values.when, values.seed),
    [world, values.n, values.scheme, values.when, values.seed],
  )
  const density = useMemo(() => filteringDensity(pf.history, pf.weights), [pf])
  const paths = useMemo(() => lineages(pf.history, pf.parent, values.shown), [pf, values.shown])

  const surface = useMemo(
    () =>
      heatmap(density, {
        x: T,
        y: BIN_CENTRES,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [0, 1],
        label: 'filtering density (column max 1)',
      }),
    [density],
  )

  const buildState = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([
            ...paths.map((y) => ({
              name: 'particle lineages',
              x: T,
              y: y.map(clip),
              colour: t.tab4,
              ...(paths.length > 1 ? { width: 1, opacity: 0.7 } : {}),
            })),
            { name: 'true state', x: T, y: world.truth, colour: t.tab1 },
            { name: 'particle filter mean', x: T, y: pf.mean, colour: t.tab2 },
            { name: 'EKF mean', x: T, y: ekf.map(clip), colour: t.tab3 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step t', limits: [0.5, STEPS + 0.5] },
          y: { label: 'state z', limits: [-30.5, 30.5] },
        },
      ),
    [surface, paths, world, pf, ekf, t],
  )
  const buildEss = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'effective sample size / N', x: T, y: pf.ess, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'step t', limits: [0.5, STEPS + 0.5] },
        y: { label: 'ESS / N', limits: [0, 1] },
      }),
    [pf, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Particles tracking a nonlinear state"
      controls={
        <>
          <Choice label="particles N" value={values.n} options={PARTICLES} onChange={(v) => set({ n: v })} />
          <Choice label="resample" value={values.when} options={WHEN} onChange={(v) => set({ when: v })} />
          <Choice
            label="resampling scheme"
            value={values.scheme}
            options={SCHEMES}
            onChange={(v) => set({ scheme: v })}
          />
          <NumberField
            label="lineages"
            value={values.shown}
            onChange={(v) => set({ shown: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'RMSE, particle filter', value: formatNumber(rmse(pf.mean, world.truth)) },
        { label: 'RMSE, EKF', value: formatNumber(rmse(ekf, world.truth)) },
        { label: 'mean ESS / N', value: formatNumber(pf.ess.reduce((a, b) => a + b, 0) / pf.ess.length) },
      ]}
      caption="The state follows strongly nonlinear dynamics and is observed through z²/20 plus noise, so each observation fits both z and −z. The shading is the particle filter's estimate of the filtering distribution at each step (each column scaled to a maximum of 1). It is often bimodal, with modes at ±z, and the filter keeps both until the dynamics break the tie. The extended Kalman filter keeps one Gaussian and frequently locks onto the wrong sign. Without resampling, the weights collapse onto a few particles within a few steps. The light lines are the ancestral lineages of particles spread evenly through the final population, traced back through the resampling steps; the lineages slider sets how many are drawn (at most N). With resampling at every step they coalesce into one or a few ancestors a few steps back: this is path degeneracy."
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={plotAspect(320)} narrowAspect={1.4} build={buildState} />
        <ResponsiveChart aspect={plotAspect(160)} narrowAspect={2.4} build={buildEss} />
      </div>
    </FigureFrame>
  )
}
