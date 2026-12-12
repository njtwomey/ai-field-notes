import { useMemo } from 'react'
import { FigureFrame, NumberField, useParams } from 'omai-render/react'
import { hyperbandSchedule } from 'omai-engine/tune'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'

/**
 * A rung's budget as a table key: omai builds R η^(i − s) by repeated multiplication, which can land a unit in the last
 * place away from the same budget in another bracket (6.999999999999999 against 7 for R = 7, η = 3).
 */
const budgetKey = (r: number) => Number(r.toPrecision(12))

/**
 * BOHB's choice of model budget over Hyperband's runs of successive halving: before each run samples its
 * configurations, the results available at each budget, and the largest budget with at least N_min + 2 of them.
 */
export function BohbModelBudget() {
  const { values: state, set } = useParams({ maxBudget: 81, eta: 3, d: 2, passes: 2 })
  const { maxBudget, eta, d, passes } = state

  const table = useMemo(() => {
    const schedule = hyperbandSchedule({ maxResource: maxBudget, reductionFactor: eta })
    const budgets = Array.from(
      new Set(schedule.brackets.flatMap((b) => b.rungs.map((g) => budgetKey(g.resource)))),
    ).sort((a, b) => a - b)
    const need = d + 1 + 2
    const counts = new Map<number, number>(budgets.map((b) => [b, 0]))
    const rows: { pass: number; s: number; start: string; counts: number[]; model: number | null }[] = []
    for (let p = 0; p < passes; p++) {
      for (const b of schedule.brackets) {
        const ready = budgets.filter((r) => counts.get(r)! >= need)
        rows.push({
          pass: p + 1,
          // Bracket s has s + 1 rungs.
          s: b.rungs.length - 1,
          start: `${b.rungs[0].nConfigs} at ${budgetKey(b.rungs[0].resource)}`,
          counts: budgets.map((r) => counts.get(r)!),
          model: ready.length ? Math.max(...ready) : null,
        })
        for (const g of b.rungs) counts.set(budgetKey(g.resource), counts.get(budgetKey(g.resource))! + g.nConfigs)
      }
    }
    return { budgets, rows, need }
  }, [maxBudget, eta, d, passes])

  const firstModel = table.rows.findIndex((r) => r.model !== null)
  const firstFull = table.rows.findIndex((r) => r.model === maxBudget)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Which budget BOHB models"
      caption="BOHB runs Hyperband's brackets in order. Before each run of successive halving draws its configurations, BOHB fits its density model to the results at one budget: the largest budget with at least N_min + 2 results, where N_min = d + 1. Each row is one run of successive halving; the columns n@r count the results available at budget r when the run starts (runs 1 to s_max + 1 are the first Hyperband pass), and the highlighted cell is the budget whose results the model uses (none: the configurations are drawn at random). Raise the number of hyperparameters d: the model needs more results, so it starts later and stays longer on cheap, less reliable budgets."
      controls={
        <>
          <NumberField
            label="maximum budget R"
            value={maxBudget}
            onChange={(v) => set({ maxBudget: v })}
            min={3}
            max={243}
            integer
            ladder={[9, 27, 81]}
            slider={false}
          />
          <NumberField
            label="reduction factor η"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={2}
            max={4}
            integer
            ladder={[2, 3, 4]}
            slider={false}
          />
          <NumberField
            label="hyperparameters d"
            value={d}
            onChange={(v) => set({ d: v })}
            min={1}
            max={30}
            integer
            ladder={[2, 6, 10]}
            slider={false}
          />
          <NumberField
            label="Hyperband passes"
            value={passes}
            onChange={(v) => set({ passes: v })}
            min={1}
            max={3}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'results needed at a budget, N_min + 2', value: String(table.need) },
        { label: 'first run with a model', value: firstModel < 0 ? 'none' : `run ${firstModel + 1}` },
        { label: 'first run modelling budget R', value: firstFull < 0 ? 'none' : `run ${firstFull + 1}` },
      ]}
    >
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>run</TableHead>
            <TableHead>s</TableHead>
            <TableHead>starts</TableHead>
            {table.budgets.map((b) => (
              <TableHead key={b} className="text-right">
                n@{b}
              </TableHead>
            ))}
            <TableHead className="text-right">model</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {table.rows.map((row, i) => (
            <TableRow key={i}>
              <TableCell className="py-1 font-mono text-xs">{i + 1}</TableCell>
              <TableCell className="py-1 font-mono text-xs">{row.s}</TableCell>
              <TableCell className="py-1 font-mono text-xs">{row.start}</TableCell>
              {row.counts.map((c, j) => (
                <TableCell
                  key={j}
                  className={`py-1 text-right font-mono text-xs tabular-nums ${
                    table.budgets[j] === row.model ? 'bg-muted font-semibold' : ''
                  }`}
                >
                  {c}
                </TableCell>
              ))}
              <TableCell className="py-1 text-right font-mono text-xs tabular-nums">{row.model ?? 'random'}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </FigureFrame>
  )
}
