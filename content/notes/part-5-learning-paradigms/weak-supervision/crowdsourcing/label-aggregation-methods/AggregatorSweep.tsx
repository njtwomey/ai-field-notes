import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/use-last-result'
import { type Aggregator, ITEMS, PER_ITEM_GRID, SPAMMER_GRID, type SweepAxis, WORKERS } from '../_shared/aggregation'
import type { AggregationSweepInput, aggregationSweepStage } from './aggregation-sweep.stage'

type Sweep = ReturnType<typeof aggregationSweepStage>

const AXES: { value: SweepAxis; label: string }[] = [
  { value: 'spammers', label: 'share of spammers' },
  { value: 'perItem', label: 'workers per item' },
]

const NAMES: Record<Aggregator, string> = {
  majority: 'majority vote',
  oneCoin: 'one-coin (ZenCrowd)',
  full: 'Dawid–Skene',
  glad: 'GLAD',
  mace: 'MACE',
}

/**
 * Accuracy of five label aggregators against one crowd setting (the share of spammers or the workers per item), on
 * crowds from the engine's crowdLabels generator, beside the Bayes labels under the true confusion matrices. A
 * draggable line reads off one setting.
 */
export function AggregatorSweep() {
  const t = useTokens()
  const { values, set } = useParams({
    axis: 'spammers' as SweepAxis,
    perItem: 5,
    spammers: 0.4,
    adversaries: 0,
    classes: 3,
    skill: 4,
    seed: 1,
  })
  const { axis, perItem, spammers, adversaries, classes, skill, seed } = values
  // The swept knob is not an input of the sweep: only the held knobs start a new one.
  const heldPerItem = axis === 'spammers' ? perItem : 0
  const heldSpammers = axis === 'perItem' ? spammers : 0
  const tag = `${axis}/${heldPerItem}/${heldSpammers}/${adversaries}/${classes}/${skill}/${seed}`
  const stages = useMemo(
    () => [
      contentStage<undefined, Sweep>({
        name: 'aggregating a crowd at every setting',
        module: 'label-aggregation-methods/aggregation-sweep',
        fn: 'aggregationSweepStage',
        input: (): AggregationSweepInput => ({
          tag,
          axis,
          perItem: heldPerItem,
          spammers: heldSpammers,
          adversaries,
          classes,
          skill,
          seed,
        }),
      }),
    ],
    [tag, axis, heldPerItem, heldSpammers, adversaries, classes, skill, seed],
  )
  const job = useJob<Sweep>({ stages, inputs: [tag] })
  const sweep = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = sweep === undefined || sweep.tag !== tag
  const opacity = stale ? 0.4 : 1
  const grid = axis === 'spammers' ? SPAMMER_GRID : PER_ITEM_GRID
  const current = axis === 'spammers' ? spammers : perItem
  const index = grid.reduce((best, g, i) => (Math.abs(g - current) < Math.abs(grid[best] - current) ? i : best), 0)
  const xs = sweep ? sweep.grid : []

  const build = useCallback(
    (fig: Figure) => {
      const colour: Record<Aggregator, string> = {
        majority: t.tab0,
        oneCoin: t.tab1,
        full: t.tab2,
        glad: t.tab3,
        mace: t.tab4,
      }
      const series = (Object.keys(NAMES) as Aggregator[]).map((a) => ({
        name: NAMES[a],
        x: xs,
        y: sweep ? sweep.accuracy[a] : [],
        colour: colour[a],
        markers: true,
        opacity,
      }))
      return cartesian(
        [
          lines([
            {
              name: 'chance, 1/K',
              x: [grid[0], grid[grid.length - 1]],
              y: [1 / classes, 1 / classes],
              colour: t.muted,
              dash: 'dotted',
              width: 1,
            },
            {
              name: 'Bayes labels (true confusions)',
              x: xs,
              y: sweep ? sweep.oracle : [],
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
              opacity,
            },
            ...series,
          ]),
        ],
        {
          figure: fig,
          x: {
            label: axis === 'spammers' ? 'share of spammers' : 'workers per item',
            limits: [grid[0], grid[grid.length - 1]],
          },
          y: { label: 'accuracy against the true labels', limits: [0, 1] },
        },
      )
    },
    [t, xs, sweep, opacity, grid, classes, axis],
  )

  const read = (a: Aggregator) =>
    sweep && !stale ? formatNumber(sweep.accuracy[a][index]) : job.phase === 'error' ? 'failed' : '…'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Five aggregators on simulated crowds"
      caption={`Crowds from the engine's crowdLabels generator: ${ITEMS} items with uniform true classes, ${WORKERS} workers, each item labelled by a random subset of them. An honest worker's confusion row for class c is drawn from a Dirichlet with weight 1 + skill on c and 1 elsewhere; spammers answer uniformly at random; adversaries answer the next class, (y + 1) mod K, with the same skill. One crowd is drawn per setting from the same seed, and each aggregator labels it without any gold labels. The dashed line is the accuracy of the Bayes labels under the true confusion matrices, the best any aggregator can reach. Drag the vertical line to read off one setting. With the defaults (5 workers per item, 3 classes, 40% spammers) majority vote labels 0.75 of the items correctly, GLAD 0.83, Dawid–Skene 0.85, the one-coin model 0.86 and MACE 0.87, against 0.89 for the Bayes labels. Add adversaries to see the one-coin model, GLAD and MACE, which spread a worker's errors evenly, fall behind the full confusion matrices: at 20% adversaries and 20% spammers Dawid–Skene keeps 0.92 and majority vote falls to 0.67. Once adversaries are as many as honest workers, every model settles on a relabelling of the classes.`}
      controls={
        <>
          <Select label="sweep" value={axis} options={AXES} onChange={(v) => set({ axis: v })} />
          {axis === 'spammers' ? (
            <NumberField
              label="workers per item"
              value={perItem}
              onChange={(v) => set({ perItem: v })}
              min={1}
              max={9}
              integer
              slider={false}
            />
          ) : (
            <NumberField
              label="share of spammers"
              value={spammers}
              onChange={(v) => set({ spammers: v })}
              min={0}
              max={0.8}
              step={0.1}
              slider={false}
            />
          )}
          <NumberField
            label="share of adversaries"
            value={adversaries}
            onChange={(v) => set({ adversaries: v })}
            min={0}
            max={0.5}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="classes K"
            value={classes}
            onChange={(v) => set({ classes: v })}
            min={2}
            max={6}
            integer
            slider={false}
          />
          <NumberField
            label="skill"
            value={skill}
            onChange={(v) => set({ skill: v })}
            min={0.5}
            max={20}
            step={0.5}
            ladder={[1, 4, 10]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: axis === 'spammers' ? 'spammers' : 'workers per item', value: formatNumber(grid[index]) },
        ...(Object.keys(NAMES) as Aggregator[]).map((a) => ({ label: NAMES[a], value: read(a) })),
        { label: 'Bayes labels', value: sweep && !stale ? formatNumber(sweep.oracle[index]) : '…' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={grid[index]}
            min={grid[0]}
            max={grid[grid.length - 1]}
            label={axis === 'spammers' ? 'share of spammers' : 'workers per item'}
            onChange={(v) =>
              axis === 'spammers'
                ? set({ spammers: Math.round(Math.min(0.8, Math.max(0, v)) * 10) / 10 })
                : set({ perItem: Math.round(Math.min(9, Math.max(1, v))) })
            }
          />
        }
      />
    </FigureFrame>
  )
}
