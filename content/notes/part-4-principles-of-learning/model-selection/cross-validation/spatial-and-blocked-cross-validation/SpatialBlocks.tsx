import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import type { SpatialStudy, SpatialStudyInput } from './spatial-study.stage'

/** Training points in the unit square and test points per square (as in spatial-study.stage.ts). */
const N_TRAIN = 150
const N_TEST = 200
/** Blocks per side tried by blocked cross-validation; each needs at least five blocks for five folds. */
const BLOCKS = [3, 4, 5, 6, 8, 10]
/** Buffer radii tried by buffered leave-one-out; radius 0 is ordinary leave-one-out. */
const RADII = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
const SIDES = BLOCKS.map((b) => 1 / b)
type MapView = 'blocks' | 'buffer'
const MAPS: { value: MapView; label: string }[] = [
  { value: 'blocks', label: 'blocked fold' },
  { value: 'buffer', label: 'buffered leave-one-out' },
]
const PANEL = 300

/** The value of `list` nearest to `x`. */
const nearestOf = (list: readonly number[], x: number) =>
  list.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a))
const value = (v: number | undefined) => (v === undefined ? '—' : formatNumber(v))

/**
 * Random, blocked, buffered and distance-matched cross-validation of k-nearest-neighbour regression on spatially
 * autocorrelated data, beside the errors in the sampled square and in a new region. The study runs in the stage worker.
 */
export function SpatialBlocks() {
  const t = useTokens()
  const { values, set } = useParams({
    range: 0.1,
    map: 'blocks' as MapView,
    blocks: 4,
    radius: 0.2,
    replicates: 6,
    coords: true as boolean,
  })
  const { range, replicates, coords } = values
  const blocks = BLOCKS.includes(values.blocks) ? values.blocks : 4
  const radius = nearestOf(RADII, values.radius)
  const stages = useMemo(
    () => [
      contentStage<undefined, SpatialStudy>({
        name: 'cross-validating',
        module: 'spatial-and-blocked-cross-validation/spatial-study',
        fn: 'spatialStudy',
        input: (): SpatialStudyInput => ({ range, replicates, coords, blocks: BLOCKS, radii: RADII }),
      }),
    ],
    [range, replicates, coords],
  )
  const job = useJob<SpatialStudy>({ stages, inputs: [stages] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const buffer = values.map === 'buffer'

  const map = useMemo(() => {
    if (!result?.map) return null
    const loc = result.map.loc
    const pick = (keep: (i: number) => boolean, from: number, to: number) => {
      const idx = Array.from({ length: to - from }, (_, k) => from + k).filter(keep)
      return { x: idx.map((i) => loc[2 * i]), y: idx.map((i) => loc[2 * i + 1]) }
    }
    const fresh = pick(() => true, N_TRAIN + N_TEST, N_TRAIN + 2 * N_TEST)
    if (buffer) {
      // The split of the radius shown whose buffer removes the most training points.
      const split = result.map.buffered[RADII.indexOf(radius)]
      const test = new Set(split?.test ?? [])
      const train = new Set(split?.train ?? [])
      return {
        train: pick((i) => train.has(i), 0, N_TRAIN),
        test: pick((i) => test.has(i), 0, N_TRAIN),
        dropped: pick((i) => !train.has(i) && !test.has(i), 0, N_TRAIN),
        fresh,
        grid: 0,
      }
    }
    const test = new Set(result.map.blockedTest[BLOCKS.indexOf(blocks)] ?? [])
    return {
      train: pick((i) => !test.has(i), 0, N_TRAIN),
      test: pick((i) => test.has(i), 0, N_TRAIN),
      dropped: { x: [], y: [] },
      fresh,
      grid: blocks,
    }
  }, [result, blocks, radius, buffer])

  const opacity = stale ? 0.4 : 1
  const buildMap = useCallback(
    (fig: Figure) => {
      const ticks = map ? Array.from({ length: map.grid + 1 }, (_, k) => k / map.grid) : []
      return cartesian(
        [
          ...(map && map.grid > 0
            ? [
                lines([
                  {
                    x: ticks.flatMap((v) => [v, v, NaN, 0, 1, NaN]),
                    y: ticks.flatMap((v) => [0, 1, NaN, v, v, NaN]),
                    colour: t.muted,
                    width: 1,
                  },
                ]),
              ]
            : []),
          ...(map && map.dropped.x.length > 0
            ? [points([{ name: 'inside the buffer', ...map.dropped, colour: t.muted, size: 5, opacity }])]
            : []),
          ...(map && map.train.x.length > 0
            ? [points([{ name: 'training rows', ...map.train, colour: t.tab0, size: 5, opacity }])]
            : []),
          ...(map && map.test.x.length > 0
            ? [
                points([
                  {
                    name: buffer ? 'test point' : 'test fold',
                    ...map.test,
                    colour: t.tab1,
                    size: buffer ? 9 : 6,
                    opacity,
                  },
                ]),
              ]
            : []),
          ...(map
            ? [points([{ name: 'new region', ...map.fresh, colour: t.muted, size: 4, opacity: 0.45 * opacity }])]
            : []),
        ],
        {
          figure: fig,
          title: buffer ? 'one buffered leave-one-out split' : 'training points, test fold and new region',
          aspect: 'equal',
          x: { label: 'east', limits: [0, 2] },
          y: { label: 'north', limits: [0, 1] },
        },
      )
    },
    [map, buffer, t, opacity],
  )
  const buildEstimates = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                { name: 'blocked CV', x: SIDES, y: result.blocked, colour: t.tab1, markers: true, opacity },
                { name: 'buffered LOO', x: RADII, y: result.buffered, colour: t.tab2, markers: true, opacity },
              ]),
              referenceLines({ y: [result.random] }, { colour: t.tab0, dash: 'dashed' }),
              referenceLines({ y: [result.same] }, { colour: t.fg }),
              referenceLines({ y: [result.fresh] }, { colour: t.fg, dash: 'dashed' }),
              // The lines' labels: random CV and the same-square truth lie close together, so they sit at the right end
              // (where the curves are high), the upper one above its line and the lower one below; the new-region
              // truth's label sits above its line at the left end, where the curves are still low.
              ...(
                [
                  [result.random, 'random CV', t.tab0],
                  [result.same, 'same square', t.fg],
                ] as const
              ).map(([y, label, colour]) =>
                points([
                  {
                    x: [0.52],
                    y: [y],
                    labels: [label],
                    labelColour: colour,
                    labelPosition: 'left',
                    labelOffset: [0, y >= Math.max(result.random, result.same) ? -9 : 9],
                    symbol: 'none',
                  },
                ]),
              ),
              points([
                {
                  x: [0],
                  y: [result.fresh],
                  labels: ['new region'],
                  labelColour: t.fg,
                  labelPosition: 'right',
                  labelOffset: [4, -9],
                  symbol: 'none',
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'estimates and truths',
          x: { label: 'block side b or buffer radius r (unit square = 1)', limits: [0, 0.52] },
          // Headroom above the highest curve holds the map handle's label clear of the curves.
          y: {
            label: 'mean squared error',
            limits: result
              ? [0, 1.3 * Math.max(result.random, result.same, result.fresh, ...result.blocked, ...result.buffered)]
              : { kind: 'auto', includeZero: true },
          },
        },
      ),
    [result, t, opacity],
  )
  const status = job.phase === 'running' ? ` (computing, ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      readouts={[
        { label: 'random 5-fold CV', value: value(result?.random), group: `estimates${status}` },
        {
          label: `blocked CV, ${blocks}×${blocks} blocks`,
          value: value(result?.blocked[BLOCKS.indexOf(blocks)]),
          group: `estimates${status}`,
        },
        {
          label: `buffered LOO, r = ${radius}`,
          value: value(result?.buffered[RADII.indexOf(radius)]),
          group: `estimates${status}`,
        },
        { label: 'NNDM leave-one-out', value: value(result?.nndm), group: 'matched to the new region' },
        { label: 'kNNDM 5-fold', value: value(result?.knndm), group: 'matched to the new region' },
        { label: 'error in the same square', value: value(result?.same), group: 'truth' },
        { label: 'error in the new region', value: value(result?.fresh), group: 'truth' },
      ]}
      width="fill"
      height="auto"
      title="Random folds against spatial blocks and buffers"
      controls={
        <>
          <NumberField
            label="correlation range ℓ"
            value={range}
            onChange={(x) => set({ range: x })}
            min={0.02}
            max={0.4}
            ladder={[0.03, 0.1, 0.2, 0.3]}
          />
          <Choice label="map shows" value={values.map} options={MAPS} onChange={(m) => set({ map: m })} />
          <NumberField
            label="blocks per side (map)"
            value={values.blocks}
            onChange={(x) => set({ blocks: x })}
            min={3}
            max={10}
            integer
            ladder={BLOCKS}
          />
          <NumberField
            label="buffer radius r (map)"
            value={values.radius}
            onChange={(x) => set({ radius: x })}
            min={0}
            max={0.5}
            ladder={RADII}
          />
          <NumberField
            label="replicate data sets"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={1}
            max={20}
            integer
            ladder={[2, 6, 12]}
          />
          <Toggle label="coordinates as features" value={coords} onChange={(b) => set({ coords: b })} />
        </>
      }
      caption={`A target that depends on two covariates which vary smoothly in space, plus a spatially smooth residual and independent noise (variance 0.25); all three fields are Gaussian-process draws with correlation range $\\ell$. ${N_TRAIN} training points lie in the left unit square. Left: the map of one data set, training points in blue, showing either the block grid and the test fold (orange) of the first blocked split, or the buffered leave-one-out split at radius $r$ whose buffer removes the most training points (test point orange, removed points grey inside the square). The grey points on the right are a new region the model has never seen. Right: the mean squared error of 5-nearest-neighbour regression, averaged over the replicate data sets, estimated by random 5-fold cross-validation (blue dashed line), by blocked 5-fold cross-validation at each block side (orange), and by buffered leave-one-out at each radius (green), beside the error measured on ${N_TEST} fresh points in the same square (interpolation, solid ink line) and in the new region (extrapolation, ink dashed line). The readouts add NNDM leave-one-out and kNNDM 5-fold cross-validation, which match their test-to-training distances to the distances from the new region to the sample. Drag the vertical line to change the map's block side or buffer radius. Raise $\\ell$ to widen the gap between the two truths.`}
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={360 / PANEL} build={buildMap} />
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / PANEL}
            narrowAspect={360 / PANEL}
            build={buildEstimates}
            overlay={
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={buffer ? radius : 1 / blocks}
                onChange={(x) => {
                  if (buffer) set({ radius: nearestOf(RADII, x) })
                  else set({ blocks: BLOCKS[SIDES.indexOf(nearestOf(SIDES, x))] })
                }}
                min={0}
                max={0.5}
                label="map"
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
