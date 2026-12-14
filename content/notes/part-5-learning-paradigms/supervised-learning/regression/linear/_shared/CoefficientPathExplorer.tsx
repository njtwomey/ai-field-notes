import { useCallback, useMemo, useState, type ReactNode } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure } from 'omai-render/figure'
import { DraggableLine, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import type { CoefficientPath } from './diabetes'
import { cn } from '@/lib/utils'
import { featureCurveStyle } from './featureCurves'
import { nearest } from './features'

/**
 * Coefficient paths against the base-10 logarithm of the penalty, with a draggable penalty line that snaps to the path's grid,
 * and a table of the coefficients at that penalty.
 */
export function CoefficientPathExplorer({
  path,
  symbol,
  ols,
  start,
  children,
}: {
  path: CoefficientPath
  /** The penalty's symbol as TeX without dollars, e.g. `\lambda` or `\alpha`. */
  symbol: string
  /** OLS coefficients, shown in the table for comparison. */
  ols?: number[]
  /** Starting penalty value; the nearest grid point is used. */
  start: number
  /** Extra readouts or controls, given the selected grid index. */
  children?: (index: number) => ReactNode
}) {
  const t = useTokens()
  const last = path.penalty.length - 1
  // The grid index of the penalty: the field steps along the grid and the line snaps to it.
  const [i, setI] = useState(() => nearest(path.penalty.map(Math.log10), Math.log10(start)))
  const logs = useMemo(() => path.penalty.map((p) => Math.log10(p)), [path])

  const curves = useMemo(
    () => path.features.map((name, j) => ({ x: logs, y: path.coef[j], ...featureCurveStyle(t, name) })),
    [path, logs, t],
  )
  const xRange = useMemo(() => extentOf(logs) ?? [0, 1], [logs])
  const yRange = useMemo(() => niceRange(padRange(extentOf(path.coef.flat()) ?? [-1, 1], 0.04)), [path])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: `$\\log_{10} ${symbol}$`, limits: [xRange[0], xRange[1]] },
        y: { label: 'coefficient', limits: [yRange[0], yRange[1]] },
      }),
    [curves, symbol, xRange, yRange],
  )

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-6">
        <div className="w-64">
          <NumberField
            label={`penalty $${symbol}$`}
            integer
            value={i}
            onChange={setI}
            min={0}
            max={last}
            step={1}
            format={(k) => formatNumber(path.penalty[k])}
            draftText={(k) => String(path.penalty[k])}
            parse={(s) => {
              const v = Number(s)
              return s.trim() === '' || !(v > 0) ? null : nearest(logs, Math.log10(v))
            }}
          />
        </div>
        {children?.(i)}
      </div>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_220px]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 340}
          narrowAspect={1.2}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="x"
              value={logs[i]}
              onChange={(x) => setI(nearest(logs, x))}
              min={xRange[0]}
              max={xRange[1]}
              label={`$${symbol}$`}
            />
          }
        />
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>feature</TableHead>
              <TableHead className="text-right">
                at <MathText text={`$${symbol}$`} />
              </TableHead>
              {ols && <TableHead className="text-right">OLS</TableHead>}
            </TableRow>
          </TableHeader>
          <TableBody>
            {path.features.map((name, j) => {
              const c = path.coef[j][i]
              return (
                <TableRow key={name}>
                  <TableCell className="py-1 font-mono text-xs">{name}</TableCell>
                  <TableCell
                    className={cn('py-1 text-right font-mono text-xs tabular-nums', c === 0 && 'text-muted-foreground')}
                  >
                    {c === 0 ? '0' : formatNumber(c)}
                  </TableCell>
                  {ols && (
                    <TableCell className="py-1 text-right font-mono text-xs text-muted-foreground tabular-nums">
                      {formatNumber(ols[j])}
                    </TableCell>
                  )}
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
      </div>
    </div>
  )
}
