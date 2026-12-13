import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { loopData, LOOP_N } from './data'
import { fitGplvm, pcaScores, predictor, randomLatent, type Point } from './gplvm'
import { linspace, toFlat } from 'omai-engine/tensor'

const ITERATIONS = 400
const EVERY = 10
const GRID = 31
const BACK_CONSTRAINT_GAMMA = 4

type Init = 'pca' | 'random'
type Mapping = 'free' | 'back'
const INIT_OPTIONS = [
  { value: 'pca' as const, label: 'PCA' },
  { value: 'random' as const, label: 'random' },
]
const MAPPING_OPTIONS = [
  { value: 'free' as const, label: 'free latent points' },
  { value: 'back' as const, label: 'back-constrained' },
]

/** Largest distance between latent points that are neighbours on the curve, over the median such distance. */
function largestGap(X: Point[]): number {
  const d = X.map((p, i) => {
    const q = X[(i + X.length - 1) % X.length]
    return Math.hypot(p[0] - q[0], p[1] - q[1])
  })
  const sorted = [...d].sort((a, b) => a - b)
  return Math.max(...d) / sorted[Math.floor(sorted.length / 2)]
}

const Y = loopData()

/**
 * A two-dimensional GP-LVM fitted in the browser to 40 points on a closed curve in four dimensions. The heatmap is the
 * posterior standard deviation of the mapping; the player steps through the optimisation.
 */
export function LatentFit({ variant }: { variant: 'gplvm' | 'back-constrained' }) {
  const t = useTokens()
  const isGplvm = variant === 'gplvm'
  const { values: state, set } = useParams({
    init: (isGplvm ? 'pca' : 'random') as Init,
    mapping: (isGplvm ? 'free' : 'back') as Mapping,
    seed: 1,
  })
  const { init, mapping, seed } = state

  const fit = useMemo(() => {
    const back = mapping === 'back'
    const X0 = init === 'pca' ? pcaScores(Y) : randomLatent(LOOP_N, seed)
    const result = fitGplvm(Y, X0, {
      iterations: ITERATIONS,
      snapshotEvery: EVERY,
      backConstraint: back ? BACK_CONSTRAINT_GAMMA : undefined,
      initialAIsX0: back && init === 'random',
    })
    // Fixed axes for the whole run, so the view does not rescale while stepping.
    const all = result.snapshots.flatMap((s) => s.X)
    const lim = Math.max(1, ...all.map((p) => Math.max(Math.abs(p[0]), Math.abs(p[1])))) * 1.15
    return { ...result, lim }
  }, [init, mapping, seed])

  // The walk-through restarts at iteration 0 whenever the run changes.
  const pb = usePlayback(fit.snapshots.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [fit, pause, seek])
  const k = Math.min(pb.frame, fit.snapshots.length - 1)
  const snap = fit.snapshots[k]
  const prev = fit.snapshots[Math.max(k - 1, 0)]

  const axis = useMemo(() => toFlat(linspace(-fit.lim, fit.lim, GRID)), [fit.lim])
  const raster = useMemo(() => {
    const p = predictor(Y, snap)
    const sd = axis.map((b) => axis.map((a) => p.sd([a, b]) / snap.sf))
    return heatmap(sd, {
      x: axis,
      y: axis,
      ramp: palette.sequential,
      range: [0, 1],
      label: 'posterior sd ÷ $\\sigma_f$',
    })
  }, [axis, snap])

  const build = useCallback(
    (fig: Figure) => {
      const loop = [...snap.X, snap.X[0]]
      const moves =
        k === 0
          ? []
          : snap.X.flatMap((p, i) => {
              const q = prev.X[i]
              return Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.02 * fit.lim ? [{ from: q, to: p, magnitude: 1 }] : []
            })
      const lim: [number, number] = [-fit.lim, fit.lim]
      return cartesian(
        [
          raster,
          lines([{ name: 'curve order', x: loop.map((p) => p[0]), y: loop.map((p) => p[1]), colour: t.tab2 }]),
          points([{ name: 'latent points', x: snap.X.map((p) => p[0]), y: snap.X.map((p) => p[1]), colour: t.tab1 }]),
          ...(moves.length > 0 ? [vectorField(moves, { colour: t.fg, head: 6, width: 1.5 })] : []),
        ],
        { figure: fig, x: { label: '$x_1$', limits: lim }, y: { label: '$x_2$', limits: lim } },
      )
    },
    [raster, snap, prev, k, fit.lim, t],
  )

  const crossing = Math.hypot(snap.X[0][0] - snap.X[20][0], snap.X[0][1] - snap.X[20][1])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title={isGplvm ? 'Fitting a GP-LVM to a closed curve' : 'Free and back-constrained latent points'}
      caption={
        isGplvm
          ? 'Forty points on a closed curve in four dimensions; the two largest-variance coordinates trace a figure of eight and the third separates its branches. Play or step through the optimisation. Iteration 0 is the initialisation. With PCA, the curve crosses itself at the centre, placing points $n = 0$ and $n = 20$ together although they are about 1.3 apart in the data. The GP-LVM pushes them apart, and to do so it tears the loop into arcs: a long line in the curve order joins two points that are neighbours in the data. From a random start the optimiser stops in a worse local optimum. The heatmap is the posterior standard deviation of the mapping as a fraction of $\\sigma_f$: dark where no data constrain it.'
          : 'The same curve, started from random latent points. Play or step through the optimisation. Free latent points end in a tangle: neighbours on the curve (joined by the lines) sit far apart in the latent space, because nothing in the GP-LVM likelihood keeps them together. The back-constrained model sets $\\mathbf{X} = \\mathbf{K}_{\\mathrm{bc}} \\mathbf{A}$, a smooth kernel map of the data with $\\gamma = 4$, and optimises $\\mathbf{A}$. Points close in the data stay close in the latent space, and the loop comes out whole. Its log posterior is lower: the constraint trades likelihood for local distance preservation.'
      }
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            {isGplvm && (
              <Choice label="initialisation" value={init} options={INIT_OPTIONS} onChange={(v) => set({ init: v })} />
            )}
            {!isGplvm && (
              <Choice
                label="latent points"
                value={mapping}
                options={MAPPING_OPTIONS}
                onChange={(v) => set({ mapping: v })}
              />
            )}
            {(!isGplvm || init === 'random') && (
              <NumberField
                label="random seed"
                value={seed}
                onChange={(v) => set({ seed: v })}
                min={1}
                max={6}
                step={1}
                integer
              />
            )}
          </div>
          <Player
            controller={pb}
            stamp={(f) => `iteration ${fit.iterations[Math.min(f, fit.iterations.length - 1)]}`}
          />
        </div>
      }
      readouts={[
        { label: '$\\ln p(\\mathbf{Y} \\mid \\mathbf{X}) + \\ln p(\\mathbf{X})$', value: formatNumber(snap.logPost) },
        { label: 'length-scale $\\ell$', value: formatNumber(snap.ell) },
        { label: 'noise sd $\\sigma_n$', value: formatNumber(snap.sn) },
        { label: 'largest gap between curve neighbours ÷ median gap', value: formatNumber(largestGap(snap.X)) },
        ...(isGplvm ? [{ label: 'latent distance, points 0 and 20', value: formatNumber(crossing) }] : []),
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart aspect={576 / 420} build={build} />
      </div>
    </FigureFrame>
  )
}
