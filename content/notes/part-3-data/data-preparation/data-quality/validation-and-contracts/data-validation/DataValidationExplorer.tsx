import { useMemo } from 'react'
import { FigureFrame, NumberField, useParams, Select } from 'omai-render/react'

type SchemaAnomaly = 'none' | 'type_mismatch' | 'duplicate_keys'

const SCHEMA_ANOMALY_OPTIONS: { value: SchemaAnomaly; label: string }[] = [
  { value: 'none', label: 'valid structural schema' },
  { value: 'type_mismatch', label: 'type mismatch (timestamp string)' },
  { value: 'duplicate_keys', label: 'duplicate primary keys (0.8% dupes)' },
]

export function DataValidationExplorer() {
  const { values, set } = useParams({ schemaAnomaly: 'none' as SchemaAnomaly, nullRate: 0.01, psiDrift: 0.06 })

  const results = useMemo(() => {
    // 5 Expectations:
    // 1. Schema & Types
    const schemaPass = values.schemaAnomaly === 'none'
    const schemaMsg =
      values.schemaAnomaly === 'none'
        ? 'Pass (all 12 columns match contract types)'
        : values.schemaAnomaly === 'type_mismatch'
          ? 'Fail (expected DateTime, got Utf8)'
          : 'Pass (schema matches, pending key check)'

    // 2. Uniqueness
    const uniquePass = values.schemaAnomaly !== 'duplicate_keys'
    const uniqueMsg = uniquePass ? 'Pass (0 duplicate user_ids)' : 'Fail (8 duplicate user_ids detected)'

    // 3. Nullability threshold (contract SLA <= 3%)
    const nullPass = values.nullRate <= 0.03
    const nullMsg = `${(values.nullRate * 100).toFixed(1)}% missing (SLA threshold: ≤ 3.0%)`

    // 4. Value Bounds Check [0, 100]
    const boundsPass = true
    const boundsMsg = 'Pass (100% of values in range [0, 100])'

    // 5. Distribution Stability (PSI <= 0.10)
    const psiPass = values.psiDrift <= 0.1
    const psiLevel =
      values.psiDrift <= 0.1
        ? 'Stable (no drift)'
        : values.psiDrift <= 0.2
          ? 'Moderate drift'
          : 'Severe drift (model degradation)'
    const psiMsg = `PSI = ${values.psiDrift.toFixed(3)} (${psiLevel}, threshold: ≤ 0.10)`

    const checks = [
      { name: 'Schema & Column Types', pass: schemaPass, detail: schemaMsg },
      { name: 'Primary Key Uniqueness', pass: uniquePass, detail: uniqueMsg },
      { name: 'Column Nullability SLA', pass: nullPass, detail: nullMsg },
      { name: 'Value Domain Ranges', pass: boundsPass, detail: boundsMsg },
      { name: 'Distribution Stability (PSI)', pass: psiPass, detail: psiMsg },
    ]

    const failures = checks.filter((c) => !c.pass).length
    const pipelineAction = failures === 0 ? 'INGEST & SCORE' : 'CIRCUIT BREAKER: QUARANTINE'

    return {
      checks,
      failures,
      pipelineAction,
    }
  }, [values.schemaAnomaly, values.nullRate, values.psiDrift])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Automated batch data validation suite and circuit breaking"
      caption="Five checks run on an incoming batch, with their results in the table: column types, uniqueness of the primary key, a share of nulls of at most 3%, the range of values (which always passes here) and a population stability index (PSI) of at most 0.10. The selector injects a schema anomaly and the fields set the null fraction and the drift. A single failed check trips the circuit breaker, which quarantines the batch instead of scoring it."
      exportFormats={[]}
      controls={
        <>
          <Select
            label="schema anomaly"
            value={values.schemaAnomaly}
            options={SCHEMA_ANOMALY_OPTIONS}
            onChange={(v) => set({ schemaAnomaly: v })}
          />
          <NumberField
            label="observed null fraction"
            value={values.nullRate}
            onChange={(v) => set({ nullRate: v })}
            min={0.0}
            max={0.08}
            step={0.01}
          />
          <NumberField
            label="distribution drift (PSI)"
            value={values.psiDrift}
            onChange={(v) => set({ psiDrift: v })}
            min={0.02}
            max={0.35}
            step={0.02}
          />
        </>
      }
      readouts={[
        { label: 'pipeline decision', value: results.pipelineAction },
        { label: 'failed expectations', value: `${results.failures} / 5` },
        { label: 'nullability status', value: values.nullRate <= 0.03 ? 'Within SLA' : 'SLA Breached' },
        { label: 'distribution stability', value: values.psiDrift <= 0.1 ? 'Stable' : 'Drifting' },
      ]}
    >
      <div style={{ padding: '12px 16px', overflowX: 'auto', fontSize: '13px', lineHeight: 1.5 }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
          <thead>
            <tr style={{ borderBottom: '2px solid rgba(128,128,128,0.3)', fontWeight: 600 }}>
              <th style={{ padding: '6px 8px' }}>Expectation / Assertion</th>
              <th style={{ padding: '6px 8px' }}>Status</th>
              <th style={{ padding: '6px 8px' }}>Measured Result</th>
            </tr>
          </thead>
          <tbody>
            {results.checks.map((check, idx) => (
              <tr key={idx} style={{ borderBottom: '1px solid rgba(128,128,128,0.15)' }}>
                <td style={{ padding: '6px 8px', fontWeight: 500 }}>{check.name}</td>
                <td
                  style={{
                    padding: '6px 8px',
                    fontWeight: 600,
                    color: check.pass ? '#16a34a' : '#ef4444',
                  }}
                >
                  {check.pass ? '✓ PASS' : '✗ FAIL'}
                </td>
                <td style={{ padding: '6px 8px' }}>{check.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </FigureFrame>
  )
}
