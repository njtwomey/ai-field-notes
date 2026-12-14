import { useCallback, useMemo, useState } from 'react'
import { cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { BOX, exact, slackLayers, svmLayers } from './plot'
import { C0, X, Y, position, solve, type Point } from './solver'

const POINTS = X.map((_, i) => ({ value: String(i), label: `x${i + 1}` }))
const snap = (v: number, [lo, hi]: [number, number]) => Math.min(hi, Math.max(lo, Math.round(v * 10) / 10))

/** Reads a typed C (a number or a fraction such as 1/2) as log₂ C. */
function parseC(text: string): number | null {
  const [a, b] = text.trim().split('/')
  const c = b === undefined ? Number(a) : Number(a) / Number(b)
  return Number.isFinite(c) && c > 0 ? Math.log2(c) : null
}

/** The solved example: boundary, margins and each point's slack, with C on a slider and one point draggable. */
export function SlackExplorer() {
  const t = useTokens()
  // log₂ C in steps of 0.1, so that C = 1/2, 1, 2, ... are reachable exactly.
  const { values, set } = useParams({ logC: Math.log2(C0), dragged: '3' as string })
  const C = 2 ** values.logC
  const [pts, setPts] = useState<Point[]>(X)

  const r = useMemo(() => {
    const fit = solve(pts, Y, C)
    const margin = pts.map((p, s) => Y[s] * (fit.w[0] * p[0] + fit.w[1] * p[1] + fit.b))
    const xi = margin.map((m) => Math.max(0, 1 - m))
    const norm2 = fit.w[0] ** 2 + fit.w[1] ** 2
    const hinge = xi.reduce((s, v) => s + v, 0)
    return { ...fit, margin, xi, norm2, hinge, primal: norm2 / 2 + C * hinge }
  }, [pts, C])

  const k = Number(values.dragged)
  const status = (a: number) => (a < 1e-6 ? '0' : a > C - 1e-6 ? 'C' : 'free')

  const build = useCallback(
    (fig: Figure) =>
      cartesian([...svmLayers(pts, Y, r.w, r.b, t), ...slackLayers(pts, Y, r.w, r.b, t)], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: BOX.x },
        y: { label: 'x₂', limits: BOX.y },
      }),
    [pts, r.w, r.b, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Slack, multipliers and position of each point"
      caption="The solid line is the boundary $f(\xvec) = \wvec^\top \xvec + b = 0$ and the dashed lines are the margins $f = \pm 1$. A coloured segment runs from each point with positive slack to its own margin line (green inside the margin, amber when misclassified); its length in units of $f$ is $\xi_i = \max(0, 1 - y_i f(\xvec_i))$. The table gives each point's $\alpha$, $y f$ and $\xi$. Choose a point and drag it (or press anywhere on the plot) to move it; lower $C$ to widen the margin and pull more points to $\alpha = C$."
      controls={
        <>
          <NumberField
            label="C (price of one unit of slack)"
            value={values.logC}
            onChange={(v) => set({ logC: v })}
            min={-4}
            max={4}
            step={0.1}
            format={(v) => exact(2 ** v)}
            draftText={(v) => exact(2 ** v).replace('−', '-')}
            parse={parseC}
            ladder={[-4, -2, -1, 0, 1, 2, 4]}
          />
          <Select label="point to drag" value={values.dragged} options={POINTS} onChange={(v) => set({ dragged: v })} />
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              setPts(X)
              set({ logC: Math.log2(C0) })
            }}
          >
            Reset to the example
          </Button>
        </>
      }
      readouts={[
        { label: 'w', value: `(${exact(r.w[0])}, ${exact(r.w[1])})` },
        { label: 'b', value: exact(r.b) },
        { label: 'margin width 2/‖w‖', value: formatNumber(2 / Math.sqrt(r.norm2)) },
        { label: 'Σξᵢ', value: exact(r.hinge) },
        { label: 'primal ½‖w‖² + CΣξᵢ', value: exact(r.primal) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div
          className="mx-auto w-full max-w-lg"
          role="img"
          aria-label="Six points, the SVM boundary and margins, and slack segments"
        >
          <ResponsiveChart
            aspect={1.25}
            build={build}
            overlay={
              <DraggablePoints
                points={[pts[k]]}
                place
                colour={t.tab0}
                labels={[`x${k + 1}`]}
                onChange={(moved) => {
                  const q = moved[0]
                  if (q) setPts((prev) => prev.map((p, s) => (s === k ? [snap(q[0], BOX.x), snap(q[1], BOX.y)] : p)))
                }}
              />
            }
          />
        </div>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>point</TableHead>
              <TableHead className="text-right">y</TableHead>
              <TableHead className="text-right">α</TableHead>
              <TableHead className="text-right">y f(x)</TableHead>
              <TableHead className="text-right">ξ</TableHead>
              <TableHead>position</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {pts.map((p, s) => (
              <TableRow key={s}>
                <TableCell className="py-1 font-mono text-xs">
                  x{s + 1} ({formatNumber(p[0])}, {formatNumber(p[1])})
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {Y[s] > 0 ? '+1' : '−1'}
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {exact(r.alpha[s])} <span className="text-muted-foreground">({status(r.alpha[s])})</span>
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">{exact(r.margin[s])}</TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">{exact(r.xi[s])}</TableCell>
                <TableCell className="py-1 text-xs">{position(r.margin[s])}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </FigureFrame>
  )
}
