import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { KS, PAIRS, SEPARATIONS, separatedBlobs, type TendencyInput, type TendencyResult } from './tendency.stage'

const S_MAX = SEPARATIONS[SEPARATIONS.length - 1]
const EMPTY: TendencyResult = { separations: [], hopkins: [], stability: [] }

/** The separation on the study's grid nearest to v. */
const snap = (v: number) => Math.round(Math.min(S_MAX, Math.max(0, v)) * 2) / 2

/**
 * Three Gaussian blobs moving apart: the Hopkins statistic against the separation, and the k-means stability index
 * against k at the chosen separation, beside the same index for one blob (separation 0).
 */
export function TendencyStability() {
  const t = useTokens()
  const { values, set } = useParams({ separation: 4, n: 150, seed: 1 })
  const { separation, n, seed } = values

  const data = useMemo(() => separatedBlobs(n, separation, seed), [n, separation, seed])
  const input = useMemo((): TendencyInput => ({ n, seed }), [n, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, TendencyResult>({
        name: 'sweeping separations',
        module: 'clustering-tendency-and-cluster-stability/tendency',
        fn: 'sweep',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<TendencyResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<TendencyResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const study = finished ?? last ?? EMPTY
  const stale = job.phase === 'running'

  const at = study.separations.indexOf(snap(separation))
  const h = at >= 0 ? study.hopkins[at] : NaN
  const stab = at >= 0 ? study.stability[at] : []
  const null0 = study.stability[0] ?? []
  const bestK = stab.length ? KS[stab.indexOf(Math.max(...stab))] : NaN

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            [0, 1, 2].map((j) => {
              const idx = data.labels.flatMap((l, i) => (l === j ? [i] : []))
              return {
                name: `blob ${j + 1}`,
                x: idx.map((i) => data.x[i][0]),
                y: idx.map((i) => data.x[i][1]),
                colour: [t.tab0, t.tab1, t.tab2][j],
                size: 5,
                opacity: 0.8,
              }
            }),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-4, 12] },
          y: { label: '$x_2$', limits: [-4, 11] },
        },
      ),
    [data, t],
  )

  const buildHopkins = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'uniform data: $\\mathbb{E}[H] = \\tfrac{1}{2}$',
              x: [0, S_MAX],
              y: [0.5, 0.5],
              colour: t.muted,
              width: 1,
              dash: 'dashed',
            },
            {
              name: 'Hopkins statistic $H$',
              x: study.separations,
              y: study.hopkins,
              colour: t.tab0,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
          ]),
          ...(Number.isFinite(h)
            ? [
                points([
                  {
                    name: 'chosen separation',
                    x: [snap(separation)],
                    y: [h],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 14,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'separation $s$ (blob standard deviations)', limits: [0, S_MAX] },
          y: { label: 'Hopkins statistic $H$', limits: [0.4, 1] },
        },
      ),
    [study, h, separation, stale, t],
  )

  const buildStability = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(null0.length
              ? [
                  {
                    name: 'one blob ($s = 0$)',
                    x: KS,
                    y: null0,
                    colour: t.muted,
                    width: 1.5,
                    dash: 'dashed' as const,
                    markers: true,
                  },
                ]
              : []),
            ...(stab.length
              ? [
                  {
                    name: `$s = ${snap(separation)}$`,
                    x: KS,
                    y: stab,
                    colour: t.tab1,
                    width: 2,
                    markers: true,
                    opacity: stale ? 0.4 : 1,
                  },
                ]
              : []),
          ]),
          ...(stab.length
            ? [
                points([
                  {
                    name: 'most stable $k$',
                    x: [bestK],
                    y: [Math.max(...stab)],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 14,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: '$k$', limits: [KS[0], KS[KS.length - 1]], ticks: { interval: 1 } },
          y: { label: 'stability (mean adjusted Rand index)', limits: [0, 1.02] },
        },
      ),
    [stab, null0, bestK, separation, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Clustering tendency and stability as three blobs separate"
      caption={`Left: $n$ points in three unit-variance Gaussian blobs (blue, orange, green) whose centres sit on an equilateral triangle of side $s$; at $s = 0$ they are one blob. Middle: the Hopkins statistic $H$ against $s$ (blue; $m = n/10$ probes, mean of 10 draws), with the chosen $s$ as an ink diamond; the dashed grey line is its mean on uniform data. Right: $k$-means stability for $k = 2$ to 6, the mean adjusted Rand index between the clusterings of ${PAIRS} pairs of 80% subsamples on the points both contain, at the chosen $s$ (orange) and for one blob (dashed grey); the ink diamond marks the most stable $k$. Drag the vertical line on the middle chart to set $s$. One blob already scores $H \\approx 0.8$, because a Gaussian is not uniform over its bounding box, and its 3-means clustering is moderately stable. Real clusters appear as stability near 1 at $k = 3$, clearly above the one-blob curve.`}
      controls={
        <>
          <NumberField
            label="separation $s$"
            value={separation}
            onChange={(v) => set({ separation: snap(v) })}
            min={0}
            max={S_MAX}
            step={0.5}
          />
          <NumberField
            label="points $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={300}
            step={30}
            integer
            ladder={[60, 150, 300]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        { label: 'Hopkins H', value: Number.isFinite(h) ? formatNumber(h) : '…' },
        { label: 'most stable k', value: Number.isFinite(bestK) ? String(bestK) : '…' },
        { label: 'stability at k = 3', value: stab.length ? formatNumber(stab[1]) : '…' },
        { label: 'one blob, k = 3', value: null0.length ? formatNumber(null0[1]) : '…' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildData} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildHopkins}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={separation}
              min={0}
              max={S_MAX}
              step={0.5}
              label="separation"
              onChange={(v) => set({ separation: snap(v) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildStability} />
      </div>
    </FigureFrame>
  )
}
