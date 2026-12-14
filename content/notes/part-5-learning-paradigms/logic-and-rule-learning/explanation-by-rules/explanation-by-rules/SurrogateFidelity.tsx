import { useCallback, useMemo } from 'react'
import {
  cartesian,
  contours,
  type Curve,
  heatmap,
  type Layer,
  lines,
  type PointSet,
  points,
  segments,
} from 'omai-render/charts'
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
import { nearestIndex, useLastResult } from '../_shared/figure-helpers'
import { asGrid, boxSegments, boxText, MOONS_X, MOONS_Y } from '../_shared/rule-boxes'
import type { SurrogateInput, SurrogateResult } from './surrogate.stage'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

/**
 * Global surrogate rules for a network on two moons: the network's class-1 probability with the leaf boxes of a
 * surrogate tree of the chosen size, and fidelity and accuracy against the number of rules, with two rule lists.
 */
export function SurrogateFidelity() {
  const t = useTokens()
  const { values, set } = useParams({ leaves: 7, noise: 0.25, hidden: 16, epochs: 300, rate: 0.01, seed: 1 })
  const { leaves, noise, hidden, epochs, rate, seed } = values

  const stages = useMemo(() => {
    const input: SurrogateInput = { noise, hidden, epochs, rate, seed }
    return [
      contentStage<undefined, SurrogateResult>({
        name: 'training the network and fitting surrogates',
        module: 'explanation-by-rules/surrogate',
        fn: 'fitSurrogates',
        input: () => input,
      }),
    ]
  }, [noise, hidden, epochs, rate, seed])
  const job = useJob<SurrogateResult>({ stages, inputs: [noise, hidden, epochs, rate, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const sizes = result ? result.sizes : []
  const k =
    sizes.length > 0
      ? nearestIndex(
          sizes.map((s) => s.leaves),
          leaves,
        )
      : -1
  const size = k >= 0 ? sizes[k] : undefined
  const maxLeaves = sizes.length > 0 ? sizes[sizes.length - 1].leaves : 30

  const field = useMemo(() => (result ? asGrid(result.prob, result.gx.length, result.gy.length) : null), [result])

  const buildMap = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (result && field) {
        layers.push(
          heatmap(field, {
            x: result.gx,
            y: result.gy,
            ramp: [t.tab0, t.tab1],
            range: [0, 1],
            colourBar: false,
            opacity: stale ? 0.15 : 0.3,
          }),
          contours(field, { x: result.gx, y: result.gy, levels: [0.5], colour: t.fg, labels: false, width: 1 }),
        )
      }
      const sets: PointSet[] = []
      if (result) {
        for (const c of [0, 1]) {
          const idx = result.train.y.flatMap((v, i) => (v === c ? [i] : []))
          if (idx.length > 0)
            sets.push({
              name: `class ${c}`,
              x: idx.map((i) => result.train.x[i][0]),
              y: idx.map((i) => result.train.x[i][1]),
              colour: c === 1 ? t.tab1 : t.tab0,
              size: 4,
              opacity: 0.6,
            })
        }
        if (size && size.disagree.length > 0)
          sets.push({
            name: 'rules ≠ network (held-out points)',
            x: size.disagree.map((i) => result.test.x[i][0]),
            y: size.disagree.map((i) => result.test.x[i][1]),
            colour: t.fg,
            symbol: 'diamond',
            size: 6,
          })
      }
      if (sets.length > 0) layers.push(points(sets))
      if (size) {
        for (const c of [0, 1]) {
          const segs = size.boxes.filter((b) => b.label === c).flatMap((b) => boxSegments(b, MOONS_X, MOONS_Y))
          if (segs.length > 0)
            layers.push(segments(segs, { name: `rules for class ${c}`, colour: c === 1 ? t.tab1 : t.tab0, width: 1.5 }))
        }
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: '$x_1$', limits: MOONS_X },
        y: { label: '$x_2$', limits: MOONS_Y },
      })
    },
    [result, field, size, stale, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) => {
      const xs = sizes.map((s) => s.leaves)
      const curves: Curve[] = [
        { name: 'fidelity of the tree', x: xs, y: sizes.map((s) => s.fidelity), colour: t.tab2, width: 2 },
        { name: 'accuracy of the tree', x: xs, y: sizes.map((s) => s.accuracy), colour: t.tab3, width: 2 },
        ...(result
          ? [
              {
                name: 'accuracy of the network',
                x: [0, maxLeaves + 2],
                y: [result.netAccuracy, result.netAccuracy],
                colour: t.fg,
                dash: 'dashed' as const,
              },
            ]
          : []),
      ]
      const lists = result ? result.lists : []
      const listSets: PointSet[] =
        lists.length > 0
          ? [
              {
                name: 'rule lists: fidelity',
                x: lists.map((l) => l.rules),
                y: lists.map((l) => l.fidelity),
                colour: t.tab2,
                symbol: 'rect',
                size: 9,
                labels: lists.map((l) => l.name),
                labelPosition: 'top',
              },
            ]
          : []
      const low = Math.min(0.8, ...sizes.map((s) => s.accuracy))
      return cartesian([lines(curves), ...(listSets.length > 0 ? [points(listSets)] : [])], {
        figure: fig,
        x: { label: 'rules (leaves of the tree; list rules without the default)', limits: [0, maxLeaves + 2] },
        y: { label: 'share of held-out points', limits: [Math.floor(low * 20) / 20, 1] },
      })
    },
    [sizes, result, maxLeaves, t],
  )

  const topRules = size ? [...size.boxes].sort((a, b) => b.cover - a.cover) : []
  const ripper = result?.lists.find((l) => l.name === 'RIPPER')

  return (
    <FigureFrame
      readouts={[
        {
          label: 'fidelity to the network',
          value: fmt(size?.fidelity),
          group: size ? `surrogate tree with ${size.leaves} rules` : 'surrogate tree',
        },
        {
          label: 'accuracy',
          value: fmt(size?.accuracy),
          group: size ? `surrogate tree with ${size.leaves} rules` : 'surrogate tree',
        },
        {
          label: 'accuracy of the network',
          value: fmt(result?.netAccuracy),
          group: size ? `surrogate tree with ${size.leaves} rules` : 'surrogate tree',
        },
        {
          label: 'held-out points where they disagree',
          value: size ? `${size.disagree.length} of 2000` : '—',
          group: size ? `surrogate tree with ${size.leaves} rules` : 'surrogate tree',
        },
        ...topRules
          .slice(0, 5)
          .map((b) => ({
            label: `if ${boxText(b)}`,
            value: `class ${b.label}, covers ${Math.round(100 * b.cover)}%`,
          }))
          .map((r) => ({ ...r, group: 'largest rules of the tree' })),
        ...(ripper ? ripper.text : [])
          .slice(0, 8)
          .map((line, i) => ({ label: `${i + 1}`, value: line }))
          .map((r) => ({
            ...r,
            group: ripper
              ? `RIPPER list: ${ripper.rules} rules, ${ripper.conditions} conditions, fidelity ${fmt(ripper.fidelity)}`
              : 'RIPPER list',
          })),
      ]}
      width="fill"
      height="auto"
      title="Global surrogate rules for a network"
      caption={`A network with two hidden layers of tanh units, trained by Adam on 300 noisy two-moons points, is the black box. Its probability of class 1 shades the left panel, with its decision boundary in ink. The network labels 1000 fresh draws from the same distribution, and CART trees with a growing number of leaves are fitted to those labels; each leaf is one rule, drawn as a box in the colour of the class it predicts. Fidelity (green) is the share of 2000 held-out draws on which the rules agree with the network; accuracy (amber) is the share on which they agree with the true class. Ink diamonds mark held-out points where the chosen rules and the network disagree. The green squares are the fidelity of RIPPER and CN2 rule lists learned from the same labels. Drag the pink vertical line, or type a number, to choose the number of rules. Fidelity rises fast for the first few rules and then flattens, and accuracy stops at the network's own accuracy (dashed): the rules imitate the network, errors included.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="rules (tree leaves)"
            value={leaves}
            onChange={(v) => set({ leaves: v })}
            min={2}
            max={30}
            integer
            ladder={[4, 7, 14]}
          />
          <NumberField
            label="moons noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={0.5}
            step={0.01}
            ladder={[0.15, 0.25, 0.35]}
          />
          <NumberField
            label="hidden units per layer"
            value={hidden}
            onChange={(v) => set({ hidden: v })}
            min={2}
            max={64}
            integer
            ladder={[4, 16, 32]}
          />
          <NumberField
            label="training epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={1000}
            integer
            ladder={[100, 300, 600]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={0.1}
            step={0.001}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={1.45} build={buildMap} />
          <ResponsiveChart
            className="min-w-0"
            aspect={1.45}
            build={buildCurve}
            overlay={
              size ? (
                <DraggableLine
                  colour={t.tab4}
                  axis="x"
                  value={size.leaves}
                  onChange={(x) => set({ leaves: Math.max(2, Math.round(x)) })}
                  min={2}
                  max={maxLeaves}
                  step={1}
                  label="rules"
                />
              ) : undefined
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
