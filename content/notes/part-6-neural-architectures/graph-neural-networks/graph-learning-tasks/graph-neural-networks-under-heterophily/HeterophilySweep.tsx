import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { homophily as edgeHomophily } from 'omai-engine/graph'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { slotColour } from '../../_shared/graph-drawing'
import {
  drawBlockModel,
  homophilySweep,
  idealAccuracies,
  labelledSplit,
  neighbourMean,
  viewAccuracies,
  VIEW_NAMES,
  VIEWS,
} from '../_shared/linear-node-models'

/** Panels 280 px high at a half-page width. */
const ASPECT = 352 / 280
/** Short legend names, so the legend takes one row above the plot (the readouts give the full names). */
const LEGEND_NAMES: Record<(typeof VIEWS)[number], string> = {
  features: 'features only',
  gcn: 'GCN',
  'ego-neighbour': 'H2GCN',
}
const BLOCK = 100
const GRID = Array.from({ length: 11 }, (_, i) => i / 10)
const FINE = Array.from({ length: 101 }, (_, i) => i / 100)
const percent = (x: number) => `${Math.round(100 * x)}%`

/** Three linear node classifiers on a two-block contextual stochastic block model, against edge homophily. */
export function HeterophilySweep() {
  const { values: state, set } = useParams({ homophily: 0.2, degree: 6, signal: 1, perClass: 20 })
  const { homophily, degree, signal, perClass } = state
  const t = useTokens()

  // The sweep (33 graphs and 99 fits) runs once the inputs rest; the last one stays drawn, faded, meanwhile.
  const latest = useMemo(() => ({ degree, signal, perClass }), [degree, signal, perClass])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const sweep = useMemo(
    () =>
      homophilySweep({
        homophilies: GRID,
        setting: { blockSize: BLOCK, degree: settled.degree, signal: settled.signal },
        perClass: settled.perClass,
        seeds: 3,
      }),
    [settled],
  )

  const current = useMemo(() => {
    const d = drawBlockModel(keyFromPath(0, 'heterophily', 'figure', 'graph'), {
      blockSize: BLOCK,
      degree,
      signal,
      homophily,
    })
    const y = d.y
    const split = labelledSplit(new Generator(keyFromPath(0, 'heterophily', 'figure', 'split')), y, perClass)
    // Along the class-difference direction: own value u_v and the mean of the neighbours' values.
    const xs = toArray(d.x) as number[][]
    const u = xs.map((r) => (r[0] - r[1]) / Math.SQRT2)
    const m = (toArray(neighbourMean(d)) as number[][]).map((r) => (r[0] - r[1]) / Math.SQRT2)
    return { y, u, m, accuracy: viewAccuracies(d, split), measured: edgeHomophily(d.graph, y) }
  }, [homophily, degree, signal, perClass])

  const buildNodes = useCallback(
    (fig: Figure) => {
      // The GCN's mean mixes u and m as (u + d m) / (d + 1): its decision boundary is the line u + d m = 0.
      const classes = [0, 1].map((c) => {
        const nodes = current.y.map((_, v) => v).filter((v) => current.y[v] === c)
        return {
          name: `class ${c}`,
          x: nodes.map((v) => current.u[v]),
          y: nodes.map((v) => current.m[v]),
          colour: slotColour(t, c),
          size: 5,
        }
      })
      return cartesian(
        [
          points(classes.filter((s) => s.x.length > 0)),
          lines([
            {
              name: 'GCN boundary $u + d\\,m = 0$',
              x: [-4, 4],
              y: [4 / degree, -4 / degree],
              colour: t.fg,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: `nodes at $h$ = ${formatNumber(homophily)}`,
          x: { label: 'own feature $u_v$', limits: [-4, 4] },
          y: { label: 'neighbour mean $m_v$', limits: [-3, 3] },
        },
      )
    },
    [current, degree, homophily, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...VIEWS.map((v, k) => ({
              name: LEGEND_NAMES[v],
              x: GRID,
              y: sweep[v],
              colour: slotColour(t, k),
              markers: true,
              opacity: stale ? 0.4 : 1,
            })),
            // The formulas share their model's colour, dashed (the caption says so), and stay out of the legend.
            ...VIEWS.map((v, k) => ({
              x: FINE,
              y: idealAccuracies(v, FINE, { degree, signal }),
              colour: slotColour(t, k),
              width: 1,
              dash: 'dashed' as const,
            })),
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy against homophily',
          x: { label: 'edge homophily $h$', limits: [0, 1] },
          y: { label: 'test accuracy', limits: [0.4, 1] },
        },
      ),
    [sweep, stale, degree, signal, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where averaging the neighbours stops helping"
      controls={
        <>
          <NumberField
            label="edge homophily $h$"
            value={homophily}
            onChange={(v) => set({ homophily: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="expected degree $d$"
            value={degree}
            onChange={(v) => set({ degree: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[2, 6, 15]}
          />
          <NumberField
            label="feature signal"
            value={signal}
            onChange={(v) => set({ signal: v })}
            min={0}
            max={5}
            ladder={[0.5, 1, 2]}
          />
          <NumberField
            label="labelled nodes per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={2}
            max={80}
            step={1}
            integer
            ladder={[5, 20, 50]}
          />
        </>
      }
      caption={`Two classes of ${BLOCK} nodes in a contextual stochastic block model: each node expects $d$ neighbours, a share $h$ of them in its own class, and carries two features whose class means differ by the feature signal. Three logistic regressions are fitted on the labelled nodes: on the node's own features (no edges), on the mean over the node and its neighbours (a linear GCN layer), and on the node's own features next to its neighbours' mean (H2GCN's separation of ego and neighbours). Left: every node at the chosen $h$, along the class-difference direction, its own value $u$ against its neighbours' mean $m$, coloured by class; the dashed line $u + d\\,m = 0$ is the only boundary the GCN mean can draw. Right: test accuracy against $h$, averaged over three graphs (solid), and the accuracy the formula of the note predicts when every node has degree exactly $d$ (dashed). The GCN mean is worst near $h = (d - 1)/(2d)$, where a node's own value and its neighbours' cancel; the separated model never falls below the features-only model. Drag the amber vertical line or use the slider to set $h$.`}
      readouts={[
        { label: 'measured edge homophily', value: formatNumber(current.measured) },
        ...VIEWS.map((v) => ({ label: VIEW_NAMES[v], value: percent(current.accuracy[v]) })),
        { label: 'GCN worst at h', value: formatNumber((degree - 1) / (2 * degree)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildNodes} />
        <ResponsiveChart
          className="min-w-0"
          aspect={ASPECT}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={homophily}
              onChange={(v) => set({ homophily: v })}
              min={0}
              max={1}
              step={0.01}
              label="$h$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
