import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cellShapes, grid, percent } from '../_shared/figure-helpers'
import { adaBoostPredictions, conflictingMoons, trAdaBoost } from '../_shared/tradaboost'

const BOX = { x: [-1.8, 2.8] as const, y: [-1.6, 2.2] as const }
const GRID = grid(BOX.x, BOX.y, 47, 39)
const N_SOURCE = 150
/** Marker sizes in pixels for the weight buckets. */
const SIZES = [2, 3, 4, 6, 8, 11, 14]

const accuracy = (p: number[], y: number[]) => p.filter((v, i) => v === y[i]).length / Math.max(1, y.length)

/** Bucket a weight, relative to the uniform weight, into one of SIZES. */
const bucket = (relative: number) =>
  Math.max(0, Math.min(SIZES.length - 1, Math.round(1.2 * Math.log2(Math.max(1e-6, relative)) + 3)))

/**
 * TrAdaBoost on two moons whose source labels are flipped beyond a cut, with a few correctly labelled target points:
 * the row weights of each round as marker sizes and the vote of the second half of the rounds as regions, against
 * engine AdaBoost on the labelled target alone, on the pooled data, and on the target with the agreeing source rows (an
 * oracle that knows which source rows to drop).
 */
export function TrAdaBoostRounds() {
  const t = useTokens()
  const { values, set } = useParams({ cut: 1, labelled: 10, rounds: 20, depth: 2, share: 0.5, seed: 5 })
  const { cut, labelled, rounds, depth, share, seed } = values

  const run = useMemo(() => {
    const d = conflictingMoons({ cut, n: N_SOURCE, labelled, seed })
    const at = [...d.xtest, ...GRID.points]
    const tr = trAdaBoost(d, { rounds, depth, at, targetShare: share })
    const test = d.xtest.length
    const options = { rounds, depth, at: d.xtest }
    const votes = tr.votes
    const keep = d.xs.flatMap((p, i) => ((p[0] ?? 0) <= cut ? [i] : []))
    return {
      d,
      tr,
      testAccuracy: votes.map((v) => accuracy(v.slice(0, test), d.ytest)),
      regions: votes.map((v) => v.slice(test)),
      targetOnly: accuracy(adaBoostPredictions(d.xl, d.yl, options), d.ytest),
      pooled: accuracy(adaBoostPredictions([...d.xs, ...d.xl], [...d.ys, ...d.yl], options), d.ytest),
      oracle: accuracy(
        adaBoostPredictions(
          [...keep.map((i) => d.xs[i] ?? []), ...d.xl],
          [...keep.map((i) => d.ys[i] ?? 0), ...d.yl],
          options,
        ),
        d.ytest,
      ),
    }
  }, [cut, labelled, rounds, depth, share, seed])

  const walk = usePlayback(rounds, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(walk.frame, rounds - 1)
  const round = run.tr.rounds[at]

  const build = useCallback(
    (fig: Figure) => {
      const d = run.d
      const weights = round?.weights ?? []
      const total = d.xs.length + d.xl.length
      const sets: {
        name?: string
        x: number[]
        y: number[]
        colour: string
        size: number
        opacity?: number
        symbol?: string
      }[] = []
      for (const [domain, rows, labels, offset] of [
        ['source', d.xs, d.ys, 0],
        ['target', d.xl, d.yl, d.xs.length],
      ] as const) {
        for (const c of [0, 1]) {
          SIZES.forEach((size, b) => {
            const idx = labels.flatMap((y, i) =>
              y === c && bucket((weights[offset + i] ?? 0) * total) === b ? [i] : [],
            )
            if (idx.length === 0) return
            sets.push({
              x: idx.map((i) => rows[i]?.[0] ?? 0),
              y: idx.map((i) => rows[i]?.[1] ?? 0),
              colour: c === 0 ? t.tab0 : t.tab1,
              size: domain === 'target' ? size + 3 : size,
              opacity: domain === 'target' ? 1 : 0.55,
              symbol: domain === 'target' ? 'diamond' : 'circle',
            })
          })
        }
      }
      const styles = {
        0: { name: 'vote: class 0', colour: t.tab0, opacity: 0.14 },
        1: { name: 'vote: class 1', colour: t.tab1, opacity: 0.14 },
      }
      return cartesian([polygons(cellShapes(run.regions[at] ?? [], GRID, styles)), points(sets)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: '$x_1$', limits: [BOX.x[0], BOX.x[1]] },
        y: { label: '$x_2$', limits: [BOX.y[0], BOX.y[1]] },
      })
    },
    [run, round, at, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="TrAdaBoost, round by round"
      caption="Circles are the labelled source moons and points are coloured by label (class 0 blue, class 1 orange); the source labels are flipped to the right of the dashed cut (drag it); diamonds are the few labelled target points, which keep the true labels. Marker size is a row's weight in the round shown. Source rows that keep disagreeing with the trees shrink; target rows that are hard to fit grow. Shaded regions are TrAdaBoost's vote over the second half of the rounds so far. Step through the rounds with the player."
      controls={
        <>
          <NumberField
            label="cut on $x_1$"
            value={cut}
            onChange={(v) => set({ cut: v })}
            min={-1}
            max={2.5}
            step={0.1}
          />
          <NumberField
            label="labelled target points"
            value={labelled}
            onChange={(v) => set({ labelled: v })}
            min={2}
            max={60}
            step={1}
            integer
            ladder={[4, 10, 30]}
          />
          <NumberField
            label="boosting rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={2}
            max={100}
            step={1}
            integer
            ladder={[10, 20, 50]}
          />
          <NumberField
            label="tree depth"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <NumberField
            label="initial weight on target rows"
            value={share}
            onChange={(v) => set({ share: v })}
            min={0.02}
            max={0.9}
            step={0.02}
            ladder={[0.06, 0.5]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <div className="w-full">
            <Player controller={walk} stamp={(a) => 'round ' + (a + 1)} />
          </div>
        </>
      }
      readouts={[
        { label: 'target accuracy, TrAdaBoost so far', value: percent(run.testAccuracy[at]) },
        { label: 'weight on source rows', value: percent(round?.sourceShare) },
        { label: 'target error ε of this tree', value: round ? formatNumber(round.targetError) : '…' },
        { label: 'AdaBoost, labelled target only', value: percent(run.targetOnly) },
        { label: 'AdaBoost, source and target pooled', value: percent(run.pooled) },
        { label: 'AdaBoost, target and agreeing source (oracle)', value: percent(run.oracle) },
      ]}
    >
      <ResponsiveChart
        square
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={cut}
            onChange={(x) => set({ cut: Math.min(2.5, Math.max(-1, Math.round(x * 10) / 10)) })}
            min={-1}
            max={2.5}
            step={0.1}
            label="cut"
          />
        }
      />
    </FigureFrame>
  )
}
