import { useCallback } from 'react'
import { cartesian, heatmap, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import palette from '@design/palette.json'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import type { ChartOutput, HeatmapOutput, Output, Series } from '@/generated/contracts'
import { generatedUrl } from '@/lib/generated'

/**
 * Renders one `emit.*` record. Add a case here whenever a new output kind is added to contracts.py; the switch is
 * exhaustive, so `tsc` fails until it is handled.
 */
export function OutputView({ output, runDir }: { output: Output; runDir: string }) {
  return (
    <figure className="space-y-3">
      {output.title && <figcaption className="text-sm font-medium">{output.title}</figcaption>}
      <OutputBody output={output} runDir={runDir} />
    </figure>
  )
}

function OutputBody({ output, runDir }: { output: Output; runDir: string }) {
  switch (output.kind) {
    case 'text':
      return <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-4 font-mono text-xs">{output.text}</pre>
    case 'metrics':
      return (
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          {Object.entries(output.values).map(([k, v]) => (
            <div key={k} className="rounded-lg border px-3 py-2">
              <dt className="text-xs text-muted-foreground">{k}</dt>
              <dd className="font-mono text-lg tabular-nums">{typeof v === 'number' ? formatNumber(v) : v}</dd>
            </div>
          ))}
        </dl>
      )
    case 'table':
      return (
        <div className="max-h-96 overflow-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                {output.columns.map((c) => (
                  <TableHead key={c}>{c}</TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {output.rows.map((row, i) => (
                <TableRow key={i}>
                  {row.map((cell, j) => (
                    <TableCell key={j} className="font-mono text-xs tabular-nums">
                      {typeof cell === 'number' ? formatNumber(cell) : (cell ?? '')}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )
    case 'chart':
      return <ChartView output={output} />
    case 'heatmap':
      return <HeatmapView output={output} />
    case 'file':
      return output.mime.startsWith('image/') ? (
        <img
          src={generatedUrl(`${runDir}/${output.path}`)}
          alt={output.title ?? output.path}
          className="rounded-lg border"
        />
      ) : (
        <a href={generatedUrl(`${runDir}/${output.path}`)} className="underline">
          {output.path}
        </a>
      )
    default:
      return output satisfies never
  }
}

const SLOTS = ['tab0', 'tab1', 'tab2', 'tab3', 'tab4', 'tab5', 'tab6', 'tab7'] as const

/** Palette slot k (design/palette.json, through the theme's `tab0` to `tab7`), cycling past the last. */
const slot = (t: Tokens, k: number) => t[SLOTS[((k % SLOTS.length) + SLOTS.length) % SLOTS.length]]

/**
 * Layers for a run's series, in order: a line or a scatter per series in the next palette slot, the series named
 * `centroids` in ink. A scatter with a `group` per point draws one set per group, group k in slot k.
 */
function seriesLayers(series: readonly Series[], t: Tokens): Layer[] {
  return series.map((s, i) => {
    const colour = s.name === 'centroids' ? t.fg : slot(t, i)
    if (s.type === 'line') return lines([{ name: s.name, x: s.x, y: s.y, colour }])
    const group = s.group
    if (!group) return points([{ name: s.name, x: s.x, y: s.y, colour }])
    const ids = [...new Set(group)].sort((a, b) => a - b)
    return points(
      ids.map((g) => {
        const at = group.flatMap((v, j) => (v === g ? [j] : []))
        return { name: `${s.name} ${g}`, x: at.map((j) => s.x[j]), y: at.map((j) => s.y[j]), colour: slot(t, g) }
      }),
    )
  })
}

function ChartView({ output }: { output: ChartOutput }) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(seriesLayers(output.series, t), {
        figure: fig,
        x: { label: output.x_label },
        y: { label: output.y_label },
      }),
    [output, t],
  )
  return <ResponsiveChart build={build} {...(output.title ? { label: output.title } : {})} />
}

function HeatmapView({ output }: { output: HeatmapOutput }) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(output.z, { x: output.x, y: output.y, smooth: 'cells', ramp: palette.sequential }),
          ...seriesLayers(output.overlay, t),
        ],
        { figure: fig, x: { label: output.x_label }, y: { label: output.y_label } },
      ),
    [output, t],
  )
  return <ResponsiveChart build={build} {...(output.title ? { label: output.title } : {})} />
}
