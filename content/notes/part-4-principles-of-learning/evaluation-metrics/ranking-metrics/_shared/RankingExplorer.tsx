import { ArrowDown, ArrowUp, Minus, Plus } from 'lucide-react'
import { useCallback, useState } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { averagePrecision, isRelevant, ndcg, precisionAt, recallAt, reciprocalRank } from './ranking'

const START = [2, 0, 3, 1, 0, 0, 2, 0, 1, 0]
const MAX_GRADE = 3

/** Bars at integer ranks (aifn `Bars x y`): a histogram with one narrow bin per rank. */
const rankBars = (xs: number[], ys: number[], name: string, colour: string, opacity: number) =>
  histogram(xs, { bins: xs.flatMap((k) => [k - 0.4, k + 0.4]), weights: ys, name, colour, opacity })

/**
 * One query's ranked list, editable: move documents up and down, change their relevance grades, and set how many
 * relevant documents the ranking missed. Every ranking metric in this subtopic is computed from the same list.
 */
export function RankingExplorer() {
  const tk = useTokens()
  const [grades, setGrades] = useState<number[]>(START)
  const { values, set } = useParams({ k: 5, missed: 1 })
  const { k, missed } = values

  const retrieved = grades.filter(isRelevant).length
  const totalRelevant = retrieved + missed
  const move = (i: number, d: -1 | 1) =>
    setGrades((g) => {
      const j = i + d
      if (j < 0 || j >= g.length) return g
      const next = [...g]
      ;[next[i], next[j]] = [next[j], next[i]]
      return next
    })
  const regrade = (i: number, d: -1 | 1) =>
    setGrades((g) => g.map((v, j) => (j === i ? Math.min(MAX_GRADE, Math.max(0, v + d)) : v)))

  const inTop = (i: number) => i < k

  const build = useCallback(
    (fig: Figure) => {
      const ranks = grades.map((_, i) => i + 1)
      const top = ranks.filter((_, i) => i < k)
      const rest = ranks.filter((_, i) => i >= k)
      return cartesian(
        [
          ...(top.length > 0
            ? [
                rankBars(
                  top,
                  grades.filter((_, i) => i < k),
                  'in the top k',
                  tk.tab0,
                  0.85,
                ),
              ]
            : []),
          ...(rest.length > 0
            ? [
                rankBars(
                  rest,
                  grades.filter((_, i) => i >= k),
                  'below the cut-off',
                  tk.muted,
                  0.7,
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'rank', limits: [0.5, START.length + 0.5], ticks: { interval: 1 } },
          y: { label: 'relevance grade', limits: [0, MAX_GRADE] },
        },
      )
    },
    [grades, k, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One ranked list, every ranking metric"
      caption="Each row is a retrieved document, in rank order, with a relevance grade from 0 (not relevant) to 3. Move documents up or down, change their grades, and set how many relevant documents the ranking missed entirely. Precision, recall, average precision and reciprocal rank treat any grade above 0 as relevant; NDCG uses the grades themselves. The bars show the grades, with the top k highlighted."
      controls={
        <>
          <NumberField
            label="cut-off k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={START.length}
            step={1}
            integer
            slider={false}
            format={(v) => String(v)}
          />
          <NumberField
            label="relevant documents not retrieved"
            value={missed}
            onChange={(v) => set({ missed: v })}
            min={0}
            max={5}
            step={1}
            integer
            slider={false}
            format={(v) => String(v)}
          />
          <Button variant="outline" size="sm" onClick={() => setGrades([...grades].sort((a, b) => b - a))}>
            Sort into the ideal order
          </Button>
          <Button variant="outline" size="sm" onClick={() => setGrades([...grades].reverse())}>
            Reverse
          </Button>
          <Button variant="outline" size="sm" onClick={() => setGrades(START)}>
            Reset
          </Button>
        </>
      }
      readouts={[
        { label: `P@${k}`, value: formatNumber(precisionAt(grades, k)) },
        { label: `R@${k}`, value: formatNumber(recallAt(grades, k, totalRelevant)) },
        { label: 'AP', value: formatNumber(averagePrecision(grades, totalRelevant)) },
        { label: 'reciprocal rank', value: formatNumber(reciprocalRank(grades)) },
        { label: `NDCG@${k}`, value: formatNumber(ndcg(grades, k)) },
        { label: `R-precision (R = ${totalRelevant})`, value: formatNumber(precisionAt(grades, totalRelevant)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <ol className="space-y-1 text-sm">
          {grades.map((g, i) => (
            <li
              key={i}
              className={`flex items-center gap-2 rounded-md px-2 py-1 ${inTop(i) ? 'bg-muted' : 'text-muted-foreground'}`}
            >
              <span className="w-6 text-right font-mono text-xs tabular-nums">{i + 1}</span>
              <span className="flex-1">
                grade <span className="font-mono tabular-nums">{g}</span>
                {isRelevant(g) ? '' : ' (not relevant)'}
              </span>
              <Button variant="ghost" size="icon-xs" aria-label="Lower grade" onClick={() => regrade(i, -1)}>
                <Minus />
              </Button>
              <Button variant="ghost" size="icon-xs" aria-label="Raise grade" onClick={() => regrade(i, 1)}>
                <Plus />
              </Button>
              <Button
                variant="ghost"
                size="icon-xs"
                aria-label="Move up"
                onClick={() => move(i, -1)}
                disabled={i === 0}
              >
                <ArrowUp />
              </Button>
              <Button
                variant="ghost"
                size="icon-xs"
                aria-label="Move down"
                onClick={() => move(i, 1)}
                disabled={i === grades.length - 1}
              >
                <ArrowDown />
              </Button>
            </li>
          ))}
        </ol>
        <ResponsiveChart className="min-w-0" aspect={400 / 320} build={build} />
      </div>
    </FigureFrame>
  )
}
