import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { clusterSeries } from '../../_shared/groups'
import {
  ari,
  clusterAffinity,
  LENGTHSCALES,
  scaleAt,
  selfTuningAffinity,
  twoScales,
} from '../_shared/spectral-affinities'
import type { ScaleSweep } from './self-tuning.stage'

type View = 'global' | 'self'

const VIEWS: { value: View; label: string }[] = [
  { value: 'global', label: 'global $\\sigma$' },
  { value: 'self', label: 'self-tuning' },
]

const CIRCLE = Array.from({ length: 65 }, (_, i) => (2 * Math.PI * i) / 64)
const SWEEP_X: [number, number] = [0.025, 2.4]
const NO_INPUT = {}

/** The sweep lengthscale nearest to ℓ on a log scale. */
function snap(l: number): number {
  const v = Math.log(Math.max(1e-3, l))
  return LENGTHSCALES.reduce((best, s) => (Math.abs(Math.log(s) - v) < Math.abs(Math.log(best) - v) ? s : best))
}

const circle = (c: readonly number[], r: number) => ({
  x: CIRCLE.map((a) => c[0] + r * Math.cos(a)),
  y: CIRCLE.map((a) => c[1] + r * Math.sin(a)),
})

/**
 * Spectral clustering of three blobs at two scales with one global Gaussian lengthscale against the self-tuning
 * affinity, whose scale at each point is the distance to its K-th neighbour. The global sweep runs in the worker.
 */
export function SelfTuningAffinity() {
  const t = useTokens()
  const { values, set } = useParams({ lengthscale: snap(0.11), neighbours: 7, view: 'global' as View })
  const [probe, setProbe] = useState<[number, number]>([0.3, 0.6])
  const data = useMemo(() => twoScales(), [])
  const n = data.x.length

  const stages = useMemo(
    () => [
      contentStage({
        name: 'global lengthscales',
        module: 'spectral-clustering/self-tuning',
        fn: 'selfTuningSweep',
        input: () => NO_INPUT,
      }),
    ],
    [],
  )
  const job = useJob<ScaleSweep>({ stages, inputs: [NO_INPUT] })
  const [last, setLast] = useState<ScaleSweep | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const sweep = finished ?? last

  const at = Math.max(0, LENGTHSCALES.indexOf(values.lengthscale))
  const selfLabels = useMemo(
    () => clusterAffinity(selfTuningAffinity(data.x, values.neighbours), n, 3),
    [data, n, values.neighbours],
  )
  const selfAri = useMemo(() => ari(data.y, selfLabels), [data, selfLabels])
  const globalLabels = sweep?.labels[at]
  const shown = values.view === 'self' ? selfLabels : globalLabels
  const sigma = useMemo(() => scaleAt(data.x, probe, values.neighbours), [data, probe, values.neighbours])
  const best = sweep ? Math.max(...sweep.ari) : undefined

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          pointLayer(shown ? clusterSeries(t, data.x, shown) : []),
          lines([
            { name: 'global $\\sigma$', ...circle(probe, values.lengthscale), colour: t.fg, width: 2, dash: 'dashed' },
            { name: `local $\\sigma_i$ ($K = ${values.neighbours}$)`, ...circle(probe, sigma), colour: t.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title:
            values.view === 'self' ? 'self-tuning affinity' : `global $\\sigma = ${values.lengthscale.toFixed(3)}$`,
          x: { label: '$x_1$', limits: [-1, 7] },
          y: { label: '$x_2$', limits: [-3, 4] },
        },
      ),
    [t, data, shown, probe, sigma, values.lengthscale, values.neighbours, values.view],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'global $\\sigma$',
              x: sweep ? sweep.lengthscales : [],
              y: sweep ? sweep.ari : [],
              colour: t.tab0,
              width: 2,
              markers: true,
            },
            {
              name: `self-tuning, $K = ${values.neighbours}$`,
              x: SWEEP_X,
              y: [selfAri, selfAri],
              colour: t.tab1,
              width: 2,
            },
          ]),
          pointLayer(
            sweep
              ? [
                  {
                    name: 'selected $\\sigma$',
                    x: [values.lengthscale],
                    y: [sweep.ari[at]],
                    colour: t.fg,
                    symbol: 'diamond' as const,
                    size: 10,
                  },
                ]
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: 'global width $\\sigma$', scale: 'log', limits: SWEEP_X },
          y: { label: 'adjusted Rand index', limits: [0, 1.05] },
        },
      ),
    [t, sweep, at, selfAri, values.lengthscale, values.neighbours],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One global scale against a scale per point"
      caption={`Three Gaussian blobs: two tight ones (sd 0.08, 50 points each) 0.6 apart and a wide one (sd 1, 150 points) to the right, clustered into three groups by spectral clustering (Ng–Jordan–Weiss). Right: the adjusted Rand index (ARI) against the true blobs for a global Gaussian affinity $\\exp(-d^2/2\\sigma^2)$ at 20 widths $\\sigma$ (blue), and for the self-tuning affinity $\\exp(-d^2/\\sigma_i\\sigma_j)$ (orange), where $\\sigma_i$ is the distance from point $i$ to its $K$-th nearest neighbour. Drag the vertical line to choose $\\sigma$ (ink diamond); the left panel shows the clusters it gives, or those of the self-tuning affinity. Drag the centre of the circles to compare the global $\\sigma$ (dashed ink) with the local scale $\\sigma_i$ that a point there would get (solid ink). A small $\\sigma$ breaks the wide blob into pieces; a $\\sigma$ large enough to hold the wide blob together joins the two tight blobs. No single $\\sigma$ does both, while $\\sigma_i$ is small in the tight blobs and large in the wide one.`}
      controls={
        <>
          <NumberField
            label="global width $\sigma$"
            value={values.lengthscale}
            onChange={(v) => set({ lengthscale: snap(v) })}
            min={LENGTHSCALES[0]}
            max={LENGTHSCALES[LENGTHSCALES.length - 1]}
            step={0.01}
            ladder={[0.05, 0.11, 0.3, 1]}
          />
          <NumberField
            label="neighbour $K$ of the local scale"
            value={values.neighbours}
            onChange={(v) => set({ neighbours: v })}
            min={1}
            max={30}
            integer
            ladder={[3, 7, 15]}
          />
          <Choice
            label="left panel"
            value={values.view}
            options={VIEWS}
            onChange={(v) => set({ view: v })}
            width="auto"
          />
        </>
      }
      readouts={[
        { label: 'σ (nearest of the sweep)', value: values.lengthscale.toFixed(3) },
        { label: 'ARI, global σ', value: sweep ? sweep.ari[at].toFixed(2) : '…' },
        { label: 'best ARI over σ', value: best === undefined ? '…' : best.toFixed(2) },
        { label: 'ARI, self-tuning', value: selfAri.toFixed(2) },
        { label: 'local σᵢ at the circles', value: sigma.toFixed(3) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildData}
          overlay={
            <DraggablePoints
              points={[probe]}
              place
              colour={t.tab2}
              labels={['centre of the scale circles']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setProbe([p[0], p[1]])
              }}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={values.lengthscale}
              onChange={(x) => set({ lengthscale: snap(x) })}
              min={LENGTHSCALES[0]}
              max={LENGTHSCALES[LENGTHSCALES.length - 1]}
              label="global width $\sigma$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
