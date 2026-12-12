import { useState } from 'react'
import { Controls, NumberField, Readouts } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const percent = (v: number) => `${Number((v * 100).toFixed(4))}%`
const fromPercent = (text: string): number | null => {
  const v = Number(text.replace('%', '').trim())
  return text.trim() === '' || !Number.isFinite(v) ? null : v / 100
}

/** omai-render's typed number field in its states: float and integer, bounds, log scale, ladders, a format, disabled. */
export function NumberFieldDemo() {
  const [lr, setLr] = useState(1e-3)
  const [episodes, setEpisodes] = useState(200)
  const [every, setEvery] = useState(10)
  const [gamma, setGamma] = useState(0.95)
  const [tolerance, setTolerance] = useState(1e-6)
  const [dropout, setDropout] = useState(0.1)
  const [budget, setBudget] = useState(250)
  const [offset, setOffset] = useState(-3.5)
  return (
    <div className="flex flex-col gap-4 rounded-xl border bg-card p-4">
      <Controls label="typed numbers">
        <NumberField
          label="learning rate · log, 1e-6 to 1"
          value={lr}
          onChange={setLr}
          min={1e-6}
          max={1}
          log
          ladder={[1e-4, 3e-4, 1e-3, 3e-3]}
        />
        <NumberField
          label="episodes · integer, 1 to 10000"
          value={episodes}
          onChange={setEpisodes}
          integer
          min={1}
          max={10_000}
          ladder={[200, 400, 800, 1600]}
        />
        <NumberField
          label="update every · integer, at least 1"
          value={every}
          onChange={setEvery}
          integer
          min={1}
          ladder={[1, 4, 10, 100]}
        />
        <NumberField
          label="discount γ · 0 to 0.99, step 0.01"
          value={gamma}
          onChange={setGamma}
          min={0}
          max={0.99}
          step={0.01}
        />
        <NumberField
          label="tolerance · log, 1e-12 to 1"
          value={tolerance}
          onChange={setTolerance}
          min={1e-12}
          max={1}
          log
        />
      </Controls>
      <Controls label="formats, units and states">
        <NumberField
          label="dropout · shown and typed as a percentage"
          value={dropout}
          onChange={setDropout}
          min={0}
          max={0.9}
          step={0.01}
          format={percent}
          parse={fromPercent}
          draftText={percent}
        />
        <NumberField label="time budget" unit="ms" value={budget} onChange={setBudget} integer min={10} max={2000} />
        <NumberField
          label="offset · unbounded, no slider"
          value={offset}
          onChange={setOffset}
          step={0.5}
          ladder={false}
        />
        <NumberField label="disabled" value={3e-4} onChange={() => {}} min={1e-6} max={1} log disabled />
      </Controls>
      <Readouts
        items={[
          { label: 'learning rate', value: formatNumber(lr) },
          { label: 'episodes', value: episodes },
          { label: 'update every', value: every },
          { label: 'γ', value: formatNumber(gamma) },
          { label: 'tolerance', value: formatNumber(tolerance) },
          { label: 'dropout', value: formatNumber(dropout) },
          { label: 'budget', value: `${budget} ms` },
          { label: 'offset', value: formatNumber(offset) },
        ]}
      />
      <p className="text-xs text-muted-foreground">
        Type a value and press Enter (or leave the field): a draft that cannot be read or breaks a bound turns the field
        red with its reason and is not committed (try 0 for the learning rate, 2.5 for the episodes or 20000 for the
        budget). − and + (and ↑/↓) step by the step, on a log scale along 1, 2, 5, 10; Shift moves ten steps or a whole
        decade. A field with two finite bounds has a slider along its bottom edge; the chevron opens the ladder of
        suggested values. The dropout field shows and reads a percentage through its own format and parse.
      </p>
    </div>
  )
}
