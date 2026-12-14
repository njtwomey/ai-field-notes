import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points as pointLayer, type Curve, type PointSet } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { componentLabels, gaussianEmAlgorithm, type GaussianEmState } from 'omai-engine/mixture'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { toArray } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The covariance shapes of the figure's menu. */
type CovarianceType = 'full' | 'diagonal' | 'spherical'
const OMAI_COVARIANCE = { full: 'full', diagonal: 'diag', spherical: 'spherical' } as const

/** The most EM iterations shown. */
const MAX_STEPS = 150

/**
 * One EM state as the figure shows it: the parameters after t M-steps, with the responsibilities and the mean
 * log-likelihood at those parameters, and whether the log-likelihood moved by less than the tolerance.
 */
type Shown = Pick<GaussianEmState, 'weights' | 'means' | 'covariances' | 'resp' | 'logLikelihood'> & {
  converged: boolean
}

const fmt = (v: number | null | undefined, digits = 3): string => {
  if (v == null || !Number.isFinite(v)) return '—'
  return v.toFixed(digits)
}

const columns = (rows: number[][]) => ({ x0: rows.map((r) => r[0]), x1: rows.map((r) => r[1]) })

type Vec2 = [number, number]

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

const COVARIANCE_OPTIONS: { value: CovarianceType; label: string }[] = [
  { value: 'full', label: 'full covariance (rotated ellipses)' },
  { value: 'diagonal', label: 'diagonal covariance (axis-aligned)' },
  { value: 'spherical', label: 'spherical covariance (isotropic circles)' },
]

/** Four round blobs of 60, 60, 50 and 40 points, in blob order. */
const blobData = () =>
  makeBlobs(keyFromPath(0, 'gmm/em/blobs'), {
    counts: [60, 60, 50, 40],
    shuffle: false,
    centers: [
      [-3, -2],
      [2.5, -2.5],
      [0, 2.5],
      [4, 2],
    ],
    sd: [0.8, 1.1, 0.7, 0.5],
  })

const defaultStartsForK = (k: number): Vec2[] => {
  if (k === 2)
    return [
      [-2, 3.5],
      [2, 3.5],
    ]
  if (k === 3)
    return [
      [-2.5, 3.5],
      [0, 3.5],
      [2.5, 3.5],
    ]
  if (k === 4)
    return [
      [-3, 3.5],
      [-1, 3.5],
      [1, 3.5],
      [3, 3.5],
    ]
  if (k === 5)
    return [
      [-3.5, 3.5],
      [-1.8, 3.5],
      [0, 3.5],
      [1.8, 3.5],
      [3.5, 3.5],
    ]
  return Array.from({ length: k }, (_, i) => [-3 + (6 * i) / (k - 1), 3.5] as Vec2)
}

export function GmmEmExplorer() {
  const t = useTokens()
  // The points cross from the generator once, as plain rows.
  const points = useMemo(() => toArray(blobData().data.x) as number[][], [])
  const cols = useMemo(() => columns(points), [points])

  const [k, setK] = useState(4)
  const [covariance, setCovariance] = useState<CovarianceType>('full')
  const [start, setStart] = useState<Vec2[]>(() => defaultStartsForK(4))

  const handleKChange = (newK: number) => {
    setK(newK)
    setStart(defaultStartsForK(newK))
  }

  const run = useMemo(() => {
    const kVal = start.length
    const initial = {
      weights: Array.from({ length: kVal }, () => 1 / kVal),
      means: start.map((p) => [p[0], p[1]]),
      covariances: start.map(() => [
        [4, 0],
        [0, 4],
      ]),
    }
    const em = gaussianEmAlgorithm(points, initial, { covarianceType: OMAI_COVARIANCE[covariance], tol: 1e-6 })
    // omai's state t holds the parameters after t M-steps beside the responsibilities and log-likelihood of the
    // parameters before them, so the figure's step t reads its parameters from state t and the rest from state t + 1.
    // One more step than shown gives the last shown state its likelihood; EM stops where the likelihood settled.
    const raw = Array.from(iterate(em, { maxSteps: MAX_STEPS + 1 }), (it) => it.state)
    const steps: Shown[] = raw.slice(0, -1).map((s, i) => ({
      weights: s.weights,
      means: s.means,
      covariances: s.covariances,
      resp: raw[i + 1].resp,
      logLikelihood: raw[i + 1].logLikelihood,
      converged: i > 0 && raw[i + 1].change < 1e-6,
    }))
    return { steps, ll: steps.map((s) => s.logLikelihood) }
  }, [points, start, covariance])

  // Every new run (k, covariance or a dragged start) opens at step 0.
  const pb = usePlayback(run.steps.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const currentStep = Math.min(pb.frame, run.steps.length - 1)
  const state = run.steps[currentStep]

  const owner = useMemo(() => componentLabels(state.resp), [state])

  const means = useMemo(() => state.means.map((m): Vec2 => [m[0], m[1]]), [state])

  const ellipses = useMemo(() => {
    return means.flatMap((m, j) =>
      [1, 2].map((sd) => {
        const ring = toArray(covarianceEllipse(m, state.covariances[j], { nStd: sd }).points) as number[][]
        // Close the outline, as before (the first point repeated at the end).
        const e = [...ring, ring[0]]
        return { j, sd, x: e.map((p) => p[0]), y: e.map((p) => p[1]) }
      }),
    )
  }, [means, state])

  // The log-likelihood axis is fitted to each whole run, so it holds while the player moves.
  const llLimits = useMemo((): Range => niceRange(padRange(extentOf(run.ll) ?? [-1, 0], 0.05)), [run])

  const buildData = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = Array.from({ length: k }, (_, j) => {
        const idx = cols.x0.flatMap((_, i) => (owner[i] === j ? [i] : []))
        return {
          name: `component ${j + 1}`,
          x: idx.map((i) => cols.x0[i]),
          y: idx.map((i) => cols.x1[i]),
          colour: slotColour(t, j),
          size: 6,
        }
      }).filter((s) => s.x.length > 0)
      const rings: Curve[] = ellipses.map((e) => ({
        name: `component ${e.j + 1}`,
        x: e.x,
        y: e.y,
        colour: slotColour(t, e.j),
        width: 2,
        ...(e.sd === 2 ? { dash: 'dashed' as const } : {}),
      }))
      return cartesian(
        [
          ...(sets.length > 0 ? [pointLayer(sets)] : []),
          lines(rings),
          pointLayer([
            {
              name: 'means',
              x: means.map((m) => m[0]),
              y: means.map((m) => m[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: '$x_0$', limits: [-6, 7] },
          y: { label: '$x_1$', limits: [-6, 6] },
        },
      )
    },
    [k, cols, owner, ellipses, means, t],
  )

  const buildLl = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'mean log-likelihood', x: run.ll.map((_, i) => i), y: run.ll, colour: t.tab0, width: 2 }]),
          pointLayer([
            { name: 'current', x: [currentStep], y: [run.ll[currentStep]], colour: t.fg, symbol: 'diamond', size: 16 },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step', limits: [0, Math.max(1, run.ll.length - 1)] },
          y: { label: 'log-likelihood', limits: llLimits },
        },
      ),
    [run, currentStep, llLimits, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Expectation-maximisation for Gaussian mixtures"
      purpose="The E-step computes the responsibilities of each component for every data point; the M-step refits mixing weights, means, and covariances to those soft assignments, monotonically increasing the log-likelihood."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Model structure" columns={3}>
            <Select
              label="covariance"
              value={covariance}
              onChange={(v) => setCovariance(v)}
              options={COVARIANCE_OPTIONS}
            />
            <NumberField
              label="$k$ components"
              value={k}
              onChange={handleKChange}
              min={2}
              max={6}
              step={1}
              integer
              ladder={[2, 3, 4, 5]}
            />
            <Button variant="outline" size="sm" onClick={() => setStart(defaultStartsForK(k))}>
              Reset starts
            </Button>
          </ControlPanel>
          <ControlPanel title="2 · EM steps">
            <Player controller={pb} stamp={(f) => `step ${f} of ${run.steps.length - 1}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'step', value: `${currentStep} of ${run.steps.length - 1}` },
        { label: 'mean log-likelihood', value: fmt(state.logLikelihood, 4) },
        { label: 'weights π', value: state.weights.map((w) => w.toFixed(2)).join(', ') },
        { label: 'converged', value: state.converged ? 'yes' : 'no' },
      ]}
      caption="Top: ellipses display the $1\sigma$ (solid) and $2\sigma$ (dashed) contours of each component, with the means as ink diamonds; each point takes the colour of its most responsible component. Bottom: the mean log-likelihood after each EM step (blue), with the current step as an ink diamond. Step through EM with the player, which opens at the starting point. Drag the red starting-centre handles on the top chart to change the initialisation and the local optimum EM reaches. Full covariance rotates arbitrarily to capture correlation; diagonal stays axis-aligned; spherical remains circular."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 420}
          narrowAspect={1}
          build={buildData}
          overlay={
            <DraggablePoints
              points={start}
              colour={t.tab7}
              labels={start.map((_, j) => `start ${j + 1}`)}
              onChange={(pts) => setStart(pts.map((p): Vec2 => [p[0], p[1]]))}
            />
          }
        />
        <ResponsiveChart aspect={720 / 140} narrowAspect={350 / 140} build={buildLl} />
      </div>
    </FigureFrame>
  )
}
