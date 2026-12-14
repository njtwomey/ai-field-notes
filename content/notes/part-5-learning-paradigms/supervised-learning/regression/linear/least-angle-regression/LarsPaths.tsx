import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { cn } from '@/lib/utils'
import { type KnotPath, larsPathsData } from '../_shared/diabetes'
import { featureCurveStyle } from '../_shared/featureCurves'

type Method = 'lar' | 'lasso'
const METHODS: { value: Method; label: string }[] = [
  { value: 'lar', label: 'LARS' },
  { value: 'lasso', label: 'LARS–lasso' },
]

/** Coefficients at ‖w‖₁ = t: the paths are straight lines between consecutive knots. */
function at(path: KnotPath, t: number): number[] {
  const norms = path.l1Norm
  let k = norms.findIndex((n) => n >= t)
  if (k <= 0) k = k === 0 ? 1 : norms.length - 1
  const span = norms[k] - norms[k - 1]
  const f = span > 0 ? Math.min(Math.max((t - norms[k - 1]) / span, 0), 1) : 1
  return path.coef.map((row) => row[k - 1] + f * (row[k] - row[k - 1]))
}

/** LARS and LARS–lasso paths on the diabetes data, from the engine's `larsPath`. */
export function LarsPaths() {
  const t = useTokens()
  const data = useMemo(() => larsPathsData(), [])
  // Position along the path as a fraction of the OLS solution's ‖w‖₁, so one control serves both methods.
  const { values: state, set } = useParams({ method: 'lasso' as Method, t: 0.4 })
  const path = data[state.method]
  const max = path.l1Norm[path.l1Norm.length - 1]
  const shown = state.t * max

  const curves = useMemo(
    () => data.features.map((name, j) => ({ x: path.l1Norm, y: path.coef[j], ...featureCurveStyle(t, name) })),
    [path, data, t],
  )
  // Both methods end at the same OLS solution, so one pair of ranges covers both.
  const ranges = useMemo(() => {
    const all = [data.lar, data.lasso]
    return {
      x: [0, Math.max(...all.map((p) => p.l1Norm[p.l1Norm.length - 1]))] as [number, number],
      y: niceRange(padRange(extentOf(all.flatMap((p) => p.coef.flat())) ?? [-1, 1], 0.04)),
    }
  }, [data])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: '$\\lVert \\mathbf{w} \\rVert_1$', limits: ranges.x },
        y: { label: 'coefficient', limits: [ranges.y[0], ranges.y[1]] },
      }),
    [curves, ranges],
  )
  const coef = at(path, shown)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Least-angle regression on the diabetes data"
      caption="Coefficients against $\lVert \mathbf{w} \rVert_1$, the total absolute size of the fit, from the empty model (left) to OLS (right). Each kink is a knot where a feature joins the active set. In plain LARS the ten features enter in ten steps and never leave. With the lasso modification, the coefficient of s3 reaches zero at $\alpha = 0.104$ and s3 leaves the active set; it rejoins at $\alpha = 0.062$ and ends with the opposite sign. The LARS–lasso path is exactly the lasso path. The table lists each change to the active set with the $\alpha$ at which it happens, in the lasso's scaling. Drag the $\lVert \mathbf{w} \rVert_1$ line to read the coefficients anywhere along the path."
      controls={
        <>
          <Choice label="method" value={state.method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="$\lVert \mathbf{w} \rVert_1$ as a fraction of the OLS $\lVert \mathbf{w} \rVert_1$"
            value={state.t}
            onChange={(v) => set({ t: v })}
            min={0}
            max={1}
            step={0.005}
          />
        </>
      }
      readouts={[
        { label: '‖w‖₁', value: formatNumber(shown) },
        { label: 'knots', value: path.l1Norm.length - 1 },
        { label: 'active features', value: coef.filter((c) => Math.abs(c) > 1e-9).length },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_240px]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 360}
          narrowAspect={1.1}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="x"
              value={shown}
              onChange={(x) => set({ t: Math.min(1, Math.max(0, x / max)) })}
              min={0}
              max={max}
              label="‖w‖₁"
            />
          }
        />
        <div className="space-y-4">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>at α</TableHead>
                <TableHead>event</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {path.events.map((e) => (
                <TableRow key={`${e.knot}-${e.feature}-${e.kind}`}>
                  <TableCell className="py-1 font-mono text-xs tabular-nums">{formatNumber(e.alpha)}</TableCell>
                  <TableCell className={cn('py-1 text-xs', e.kind === 'drop' && 'font-semibold')}>
                    {data.features[e.feature]} {e.kind === 'enter' ? 'joins' : 'leaves'}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </div>
    </FigureFrame>
  )
}
