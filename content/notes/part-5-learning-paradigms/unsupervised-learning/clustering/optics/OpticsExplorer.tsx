import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, points as pointLayer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ControlPanel, DraggableLine, FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { dbscan, opticsOrdering } from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

const columns = (rows: number[][]) => ({ x0: rows.map((r) => r[0]), x1: rows.map((r) => r[1]) })

export function OpticsExplorer() {
  const t = useTokens()
  // 200 points on two moons (sklearn's layout), outer moon first.
  const data = useMemo(
    () =>
      toArray(
        generate(moons, { knobs: { n: 200, noise: 0.08, shuffle: false }, key: keyFromPath(0, 'optics/moons') }).data.x,
      ) as number[][],
    [],
  )
  const cols = useMemo(() => columns(data), [data])

  const [eps, setEps] = useState(0.15)
  const [minSamples, setMinSamples] = useState(5)

  const model = useMemo(() => {
    const { labels, roles } = dbscan.with({ eps, minSamples }).fit({ x: data }, { explain: false }).params
    return { labels, roles, clusters: new Set(labels.filter((l) => l >= 0)).size }
  }, [data, eps, minSamples])
  const order = useMemo(() => opticsOrdering(data, { minSamples }), [data, minSamples])

  const groups = useMemo(() => {
    const { labels, roles } = model
    const pick = (f: (i: number) => boolean) => {
      const idx = cols.x0.map((_, i) => i).filter(f)
      return { idx, x: idx.map((i) => cols.x0[i]), y: idx.map((i) => cols.x1[i]) }
    }
    const core = pick((i) => roles[i] === 'core')
    return {
      core: { ...core, group: core.idx.map((i) => labels[i] % 8) },
      border: pick((i) => roles[i] === 'border'),
      noise: pick((i) => labels[i] < 0),
    }
  }, [model, cols])

  const reach = useMemo(() => {
    const r = order.reachability
    const ordering = order.ordering
    const bars = ordering.map((p) => (Number.isFinite(r[p]) ? r[p] : NaN))
    const top = Math.max(...bars.filter(Number.isFinite)) * 1.1
    return {
      x: ordering.map((_, i) => i),
      y: bars.map((b) => (Number.isFinite(b) ? b : top)),
      top,
    }
  }, [order])

  const counts = {
    core: groups.core.idx.length,
    border: groups.border.idx.length,
    noise: groups.noise.idx.length,
  }

  const buildData = useCallback(
    (fig: Figure) => {
      const core: PointSet[] = Array.from({ length: 8 }, (_, c) => {
        const idx = groups.core.group.flatMap((g, i) => (g === c ? [i] : []))
        return {
          name: `cluster ${c + 1}`,
          x: idx.map((i) => groups.core.x[i]),
          y: idx.map((i) => groups.core.y[i]),
          colour: slotColour(t, c),
          size: 6,
        }
      }).filter((s) => s.x.length > 0)
      const { border, noise } = groups
      return cartesian(
        [
          ...(noise.x.length > 0
            ? [pointLayer([{ name: 'noise', x: noise.x, y: noise.y, colour: t.muted, size: 6, opacity: 0.7 }])]
            : []),
          ...(core.length > 0 ? [pointLayer(core)] : []),
          // Border points as rings: an ink disc with a smaller disc of the background over it.
          ...(border.x.length > 0
            ? [
                pointLayer([{ name: 'border', x: border.x, y: border.y, colour: t.fg, size: 10, outline: false }]),
                pointLayer([{ name: 'border', x: border.x, y: border.y, colour: t.bg, size: 7, outline: false }]),
              ]
            : []),
        ],
        { figure: fig, aspect: 'equal', legend: false, x: { label: 'x₀' }, y: { label: 'x₁' } },
      )
    },
    [groups, t],
  )

  const buildReach = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(reach.x, {
            bins: reach.x.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: reach.y,
            name: 'reachability',
            colour: t.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'OPTICS ordering', limits: [-0.5, reach.x.length - 0.5] },
          y: { label: 'reachability distance', limits: [0, reach.top] },
        },
      ),
    [reach, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="OPTICS reachability plot and DBSCAN extraction"
      purpose="OPTICS orders points along density paths so that cluster structures across all ε radii are visible in a single reachability diagram; dragging ε slices the valleys into clusters."
      controls={
        <ControlPanel title="Density parameters" columns={2}>
          <NumberField
            label="ε threshold"
            value={eps}
            onChange={(v) => setEps(Math.max(0.02, Math.min(0.5, v)))}
            min={0.02}
            max={0.5}
            step={0.01}
            ladder={[0.08, 0.12, 0.15, 0.2, 0.3]}
          />
          <NumberField
            label="minSamples"
            value={minSamples}
            onChange={setMinSamples}
            min={2}
            max={15}
            step={1}
            integer
            ladder={[3, 5, 8, 10]}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'clusters', value: String(model.clusters) },
        { label: 'core points', value: String(counts.core) },
        { label: 'border points', value: String(counts.border) },
        { label: 'noise points', value: String(counts.noise) },
      ]}
      caption="Drag the horizontal ε line on the reachability diagram below: each valley below the dashed threshold defines a cluster, while high peaks mark boundaries between clusters or isolated noise points. In the top plot, core points are filled by cluster, border points are ringed, and noise is grey."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 330} narrowAspect={1.1} build={buildData} />
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={350 / 220}
          build={buildReach}
          overlay={
            <DraggableLine
              axis="y"
              value={eps}
              min={0.02}
              max={reach.top}
              step={0.01}
              label={`ε = ${eps.toFixed(2)}`}
              onChange={(y) => setEps(Math.max(0.02, Math.min(reach.top, y)))}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
