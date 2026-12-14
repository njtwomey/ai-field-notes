import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { CLEAN_LINE, type OutlierKind, outlierLine, sensSlopeLine, spatialTheilSenLine } from '../_shared/consensus'
import { type Line, lineAt, lineFit } from '../_shared/robust'

const KINDS: { value: OutlierKind; label: string }[] = [
  { value: 'vertical', label: 'shifted up' },
  { value: 'leverage', label: 'leverage' },
  { value: 'both', label: 'half of each' },
]

const N = 50
const X_LIMITS: [number, number] = [0, 12.5]
const Y_LIMITS: [number, number] = [-6, 36]
const GRID = [0, 12.5]
const S_LIMITS: [number, number] = [-6, 8]
const WIDTH = 0.25
const on = (l: Line) => GRID.map((v) => lineAt(l, v))
const EDGES = Array.from(
  { length: Math.round((S_LIMITS[1] - S_LIMITS[0]) / WIDTH) + 1 },
  (_, k) => S_LIMITS[0] + k * WIDTH,
)

/** Theil–Sen on a contaminated line: the fits, and the histogram of pairwise slopes whose median is the estimate. */
export function TheilSenSlopes() {
  const t = useTokens()
  const { values, set } = useParams({ kind: 'leverage' as OutlierKind, contamination: 0.2, seed: 1, px: 5, py: 9.5 })
  const { kind, contamination, seed, px, py } = values

  const data = useMemo(() => {
    const d = outlierLine(seed, { n: N, contamination, kind })
    return { x: [...d.x, px], y: [...d.y, py], outlier: [...d.outlier, false] }
  }, [seed, contamination, kind, px, py])

  const fits = useMemo(() => {
    const sen = sensSlopeLine(data.x, data.y)
    let clean = 0
    let pairs = 0
    for (let i = 0; i < data.x.length; i++)
      for (let j = i + 1; j < data.x.length; j++) {
        pairs += 1
        if (!data.outlier[i] && !data.outlier[j]) clean += 1
      }
    const inside = sen.slopes.filter((s) => s >= S_LIMITS[0] && s <= S_LIMITS[1])
    const counts = EDGES.slice(1).map((hi, k) => inside.filter((s) => s >= (EDGES[k] ?? 0) && s < hi).length)
    return {
      sen,
      spatial: spatialTheilSenLine(data.x, data.y),
      ols: lineFit(data.x, data.y),
      inside,
      peak: Math.max(1, ...counts),
      cleanShare: pairs > 0 ? clean / pairs : 0,
    }
  }, [data])

  const buildData = useCallback(
    (fig: Figure) => {
      const idx = data.x.map((_, i) => i).slice(0, -1)
      const good = idx.filter((i) => !data.outlier[i])
      const bad = idx.filter((i) => data.outlier[i])
      const pick = (rows: number[], v: readonly number[]) => rows.map((i) => v[i] ?? 0)
      return cartesian(
        [
          lines([
            { name: 'clean line', x: GRID, y: on(CLEAN_LINE), colour: t.muted, dash: 'dashed' },
            { name: 'least squares', x: GRID, y: on(fits.ols), colour: t.tab1, width: 2 },
            { name: 'Theil–Sen (median slope)', x: GRID, y: on(fits.sen.line), colour: t.tab2, width: 2.5 },
            {
              name: 'spatial-median Theil–Sen',
              x: GRID,
              y: on(fits.spatial),
              colour: t.tab4,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points(
            [
              { name: 'clean points', x: pick(good, data.x), y: pick(good, data.y), colour: t.tab0, size: 5 },
              { name: 'outliers', x: pick(bad, data.x), y: pick(bad, data.y), colour: t.tab3, size: 5 },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        { figure: fig, x: { label: '$x$', limits: X_LIMITS }, y: { label: '$y$', limits: Y_LIMITS } },
      )
    },
    [fits, data, t],
  )

  const buildSlopes = useCallback(
    (fig: Figure) => {
      const top = Math.ceil(fits.peak * 1.15)
      const mark = (name: string, s: number, colour: string, width: number, dash?: 'dashed') => ({
        name,
        x: [s, s],
        y: [0, top],
        colour,
        width,
        ...(dash ? { dash } : {}),
      })
      return cartesian(
        [
          ...(fits.inside.length > 0
            ? [histogram(fits.inside, { bins: EDGES, name: 'pairwise slopes', colour: t.tab0 })]
            : []),
          lines([
            mark('clean slope 1.5', CLEAN_LINE.slope, t.muted, 1.5, 'dashed'),
            mark('least-squares slope', fits.ols.slope, t.tab1, 2),
            mark('median slope', fits.sen.line.slope, t.fg, 2.5),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'slope of the pair', limits: S_LIMITS },
          y: { label: 'pairs', limits: [0, top] },
        },
      )
    },
    [fits, t],
  )

  const outside = fits.sen.slopes.length - fits.inside.length
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Theil–Sen: the median of the pairwise slopes"
      caption={`Left: fifty points from omai's linearOutliers generator (clean line $y = 2 + 1.5x$, dashed grey; clean points blue, outliers amber) plus one more point, the purple circle, which you can drag. Right: the slopes of all 1275 pairs, with their median (ink), which is the Theil–Sen slope, beside the least-squares slope (orange) and the clean slope 1.5 (dashed grey); the intercept is the median of $y - bx$ over the points, with $b$ that slope. The dashed pink line is omai's theilSen, the spatial median of the exact fits through every pair, which is scikit-learn's multivariate form; at the opening state its slope, 1.13, is so close to the median slope that it runs along the green Theil–Sen line. With 10 leverage outliers (20%) at seed 1, least squares has slope 0.36 and Theil–Sen 1.16: the median survives but is biased, because pairs of one clean point and one outlier have slopes spread to the left. At 30% fewer than half of the pairs are clean (0.49) and the median slope falls to 0.73; at 40% it is −0.05. Outliers shifted straight up leave the slope intact at any fraction, because a pair of two outliers has the clean slope too; only the intercept moves.`}
      controls={
        <>
          <Choice label="outliers" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} width="auto" />
          <NumberField
            label="contaminated fraction"
            value={contamination}
            onChange={(v) => set({ contamination: v })}
            min={0}
            max={0.5}
            step={0.02}
            ladder={[0, 0.2, 0.3, 0.4]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'pairs with both points clean', value: formatNumber(fits.cleanShare) },
        { label: 'least-squares slope', value: formatNumber(fits.ols.slope) },
        { label: 'Theil–Sen slope', value: formatNumber(fits.sen.line.slope) },
        { label: 'Theil–Sen intercept', value: formatNumber(fits.sen.line.intercept) },
        { label: 'spatial-median slope', value: formatNumber(fits.spatial.slope) },
        { label: 'slopes off the axis', value: `${outside} of ${fits.sen.slopes.length}` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={4 / 3}
          build={buildData}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              labels={['your point']}
              colour={t.tab6}
              constrain={inBox(X_LIMITS, Y_LIMITS)}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ px: Math.round(q[0] * 20) / 20, py: Math.round(q[1] * 20) / 20 })
              }}
            />
          }
        />
        <ResponsiveChart aspect={4 / 3} build={buildSlopes} />
      </div>
    </FigureFrame>
  )
}
