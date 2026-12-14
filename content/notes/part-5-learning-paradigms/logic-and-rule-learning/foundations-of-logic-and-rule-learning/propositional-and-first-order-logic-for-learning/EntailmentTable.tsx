import { useMemo } from 'react'
import { ControlPanel, FigureFrame, Toggle, useParams, Select } from 'omai-render/react'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { cn } from '@/lib/utils'
import { evaluateFormula, formulaToString, parseFormula, truthTable, type Formula } from 'omai-engine/logic'

const ATOMS = ['rain', 'sprinkler', 'wet']
const wet = parseFormula('wet')
const rain = parseFormula('rain')
const sprinkler = parseFormula('sprinkler')
const formulaText = (f: Formula) => formulaToString(f, { style: 'unicode' })

type PremiseKey = 'rainWet' | 'sprinklerWet' | 'either' | 'dry'

/** The premises the reader can put in the knowledge base. */
const PREMISES: { key: PremiseKey; formula: Formula }[] = [
  { key: 'rainWet', formula: parseFormula('rain -> wet') },
  { key: 'sprinklerWet', formula: parseFormula('sprinkler -> wet') },
  { key: 'either', formula: parseFormula('rain | sprinkler') },
  { key: 'dry', formula: parseFormula('~wet') },
]

const QUERIES: Record<string, Formula> = {
  wet,
  rain,
  sprinkler,
  'not-rain': parseFormula('~rain'),
  'rain-or-sprinkler': parseFormula('rain | sprinkler'),
  'rain-and-sprinkler': parseFormula('rain & sprinkler'),
}

// Everything the table shows is fixed by the 8 interpretations, so it is computed once, when the module loads: each
// row's atom values, each premise's and each query's truth value in it, and the labels as plain text. The rows run from
// all atoms true to all false (omai's truth table runs the other way).
const ROWS = truthTable({ kind: 'const', value: true }, ATOMS)
  .rows.map((r) => r.valuation)
  .reverse()
const ATOM_MARKS = ROWS.map((I) => ATOMS.map((a) => I[a]))
const PREMISE_TRUTH: Record<PremiseKey, boolean[]> = Object.fromEntries(
  PREMISES.map((p) => [p.key, ROWS.map((I) => evaluateFormula(p.formula, I))]),
) as Record<PremiseKey, boolean[]>
const QUERY_TRUTH: Record<string, boolean[]> = Object.fromEntries(
  Object.entries(QUERIES).map(([k, f]) => [k, ROWS.map((I) => evaluateFormula(f, I))]),
)
const PREMISE_TEXT: Record<PremiseKey, string> = Object.fromEntries(
  PREMISES.map((p) => [p.key, formulaText(p.formula)]),
) as Record<PremiseKey, string>
const QUERY_TEXT: Record<string, string> = Object.fromEntries(
  Object.entries(QUERIES).map(([k, f]) => [k, formulaText(f)]),
)

const KB_LABEL: Record<PremiseKey, string> = {
  rainWet: 'rain → wet',
  sprinklerWet: 'sprinkler → wet',
  either: 'rain ∨ sprinkler',
  dry: '¬wet',
}
const QUERY_OPTIONS = Object.keys(QUERIES).map((value) => ({ value, label: QUERY_TEXT[value] }))

const mark = (b: boolean) => (b ? 'T' : 'F')

/** A truth table: the models of a knowledge base and whether a query holds in all of them. */
export function EntailmentTable() {
  const { values: kb, set: setKb } = useParams({
    rainWet: true as boolean,
    sprinklerWet: true as boolean,
    either: true as boolean,
    dry: false as boolean,
  })
  const { values: q, set: setQ } = useParams({ query: 'wet' as string })
  const active = PREMISES.filter((p) => kb[p.key]).map((p) => p.key)
  const activeKey = active.join(',')
  const query = QUERY_TRUTH[q.query]
  // Models: the rows where every active premise is true; counter-models: models where φ is false.
  const { models, counter } = useMemo(() => {
    const keys = activeKey ? (activeKey.split(',') as PremiseKey[]) : []
    const m = ROWS.map((_, r) => keys.every((k) => PREMISE_TRUTH[k][r]))
    return { models: m, counter: m.map((isModel, r) => isModel && !query[r]) }
  }, [activeKey, query])
  const nModels = models.filter(Boolean).length
  const nCounter = counter.filter(Boolean).length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Entailment by checking every interpretation"
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="knowledge base" columns={4} collapsible={false}>
            {PREMISES.map((p) => (
              <Toggle key={p.key} label={KB_LABEL[p.key]} value={kb[p.key]} onChange={(v) => setKb({ [p.key]: v })} />
            ))}
          </ControlPanel>
          <Select label="query φ" value={q.query} options={QUERY_OPTIONS} onChange={(v) => setQ({ query: v })} />
        </div>
      }
      readouts={[
        { label: 'interpretations', value: ROWS.length },
        { label: 'models of the knowledge base', value: nModels },
        { label: 'counter-models (KB true, φ false)', value: nCounter },
        {
          label: 'verdict',
          value: nModels === 0 ? 'KB unsatisfiable: it entails every φ' : nCounter === 0 ? 'KB ⊨ φ' : 'KB ⊭ φ',
        },
      ]}
      caption="Switch premises in or out of the knowledge base KB and pick a query $\varphi$. Each row is one interpretation of the three atoms. Shaded rows are the models of KB, the interpretations that make every premise true. KB entails $\varphi$ when $\varphi$ is true in every shaded row; a shaded row with $\varphi$ false is a counter-model and is marked. Removing a premise can only add models, so it can only remove entailments."
    >
      <div className="overflow-auto">
        <Table className="font-mono text-sm">
          <TableHeader>
            <TableRow>
              {ATOMS.map((a) => (
                <TableHead key={a} className="text-center">
                  {a}
                </TableHead>
              ))}
              {active.map((k) => (
                <TableHead key={k} className="text-center">
                  {PREMISE_TEXT[k]}
                </TableHead>
              ))}
              <TableHead className="text-center">KB</TableHead>
              <TableHead className="text-center">φ = {QUERY_TEXT[q.query]}</TableHead>
              <TableHead />
            </TableRow>
          </TableHeader>
          <TableBody>
            {ROWS.map((_, r) => (
              <TableRow
                key={r}
                className={cn(models[r] && 'bg-muted font-semibold', !models[r] && 'text-muted-foreground')}
              >
                {ATOM_MARKS[r].map((v, j) => (
                  <TableCell key={j} className="text-center">
                    {mark(v)}
                  </TableCell>
                ))}
                {active.map((k) => (
                  <TableCell key={k} className="text-center">
                    {mark(PREMISE_TRUTH[k][r])}
                  </TableCell>
                ))}
                <TableCell className="text-center">{mark(models[r])}</TableCell>
                <TableCell className="text-center">{mark(query[r])}</TableCell>
                <TableCell className="font-sans text-xs">
                  {counter[r] ? 'counter-model' : models[r] ? 'model' : ''}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </FigureFrame>
  )
}
