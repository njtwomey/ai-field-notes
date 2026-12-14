import { useMemo } from 'react'
import { FigureFrame, Select, useParams, useTokens } from 'omai-render/react'

interface EmployeeTuple {
  id: number
  name: string
  role: string
  department: string
  salary: number
  managerId: number
}

const BASELINE_DATA: EmployeeTuple[] = [
  { id: 1, name: 'Alice', role: 'Engineering Director', department: 'Platform', salary: 210000, managerId: 0 },
  { id: 2, name: 'Bob', role: 'Staff Engineer', department: 'Platform', salary: 180000, managerId: 1 },
  { id: 3, name: 'Charlie', role: 'Data Scientist', department: 'Analytics', salary: 140000, managerId: 1 },
  // Corruption 1: Charlie has role Data Scientist but department typed as "Hardware" (violates FD: Role -> Department)
  { id: 4, name: 'Dana', role: 'Data Scientist', department: 'Hardware', salary: 145000, managerId: 1 },
  // Corruption 2: Evan earns 250,000 while reporting to Bob (180,000) (violates Denial Constraint: Salary <= Manager.Salary)
  { id: 5, name: 'Evan', role: 'Junior Engineer', department: 'Platform', salary: 250000, managerId: 2 },
  // Corruption 3: Frank has negative salary (-80,000) (violates Domain Constraint: Salary > 0)
  { id: 6, name: 'Frank', role: 'Data Scientist', department: 'Analytics', salary: -80000, managerId: 1 },
]

/** Violations in a table: rows whose department disagrees with the majority for their role (role -> department), and
 * rows breaking a denial constraint (salary > 0, salary <= the manager's salary). */
function countViolations(rows: EmployeeTuple[]) {
  const byRole = new Map<string, Map<string, number>>()
  for (const r of rows) {
    const m = byRole.get(r.role) ?? new Map<string, number>()
    m.set(r.department, (m.get(r.department) ?? 0) + 1)
    byRole.set(r.role, m)
  }
  let fd = 0
  for (const m of byRole.values()) {
    const counts = [...m.values()]
    fd += counts.reduce((a, b) => a + b, 0) - Math.max(...counts)
  }
  const salary = new Map(rows.map((r) => [r.id, r.salary]))
  let dc = 0
  for (const r of rows) {
    if (r.salary <= 0) dc++
    else if (r.managerId && r.salary > (salary.get(r.managerId) ?? Infinity)) dc++
  }
  return { fd, dc }
}

type RepairMethod = 'raw' | 'min_cardinality' | 'probabilistic'

const REPAIR_METHOD_OPTIONS: { value: RepairMethod; label: string }[] = [
  { value: 'raw', label: 'unrepaired database (active violations)' },
  { value: 'min_cardinality', label: 'minimal cardinality repair (ILP)' },
  { value: 'probabilistic', label: 'probabilistic repair (HoloClean PGM)' },
]

export function ConstraintRepairExplorer() {
  const { values, set } = useParams({ repairMethod: 'raw' as RepairMethod })

  const repaired = useMemo(() => {
    const rows = BASELINE_DATA.map((r) => ({ ...r }))
    let cellsChanged = 0

    if (values.repairMethod === 'raw') {
      return { rows, cellsChanged: 0 }
    }

    if (values.repairMethod === 'min_cardinality') {
      // Minimal cell updates:
      // 1. Dana.department -> 'Analytics' (1 cell to fix FD)
      rows[3].department = 'Analytics'
      cellsChanged++

      // 2. Evan.salary -> 180,000 (clamp to manager salary Bob: 180,000)
      rows[4].salary = 180000
      cellsChanged++

      // 3. Frank.salary -> 1 (minimal positive integer satisfying Salary > 0)
      // Note: minimal cardinality doesn't know typical data scientist salaries!
      rows[5].salary = 1
      cellsChanged++

      return { rows, cellsChanged }
    }

    // Probabilistic repair (HoloClean):
    // Leverages distribution priors:
    // 1. Dana.department -> 'Analytics' (P(Dept='Analytics' | Role='Data Scientist') ~ 0.99)
    rows[3].department = 'Analytics'
    cellsChanged++

    // 2. Evan.salary -> 95,000 (draws from Junior Engineer salary prior N(95k, 10k) <= 180k)
    rows[4].salary = 95000
    cellsChanged++

    // 3. Frank.salary -> 142,000 (inverts sign / draws from Data Scientist prior ~ 140k)
    rows[5].salary = 142000
    cellsChanged++

    return { rows, cellsChanged }
  }, [values.repairMethod])
  const violations = countViolations(repaired.rows)
  const isConsistent = violations.fd + violations.dc === 0
  const t = useTokens()
  const bad = t.tab7
  const good = t.tab2
  const tint = (c: string) => `color-mix(in srgb, ${c} 20%, transparent)`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Integrity constraints, conflict hypergraphs, and holistic repair"
      caption="Six employee records under a functional dependency (role determines department) and two denial constraints (salary is positive and no higher than the manager's salary). The unrepaired table has three violating cells, in red: Dana's department, Evan's salary above his manager's and Frank's negative salary. Each repair, chosen with the selector, changes those three cells, shown in green, and leaves the table consistent. Minimum-cardinality repair changes as few cells as possible and accepts any value that satisfies the constraints, such as a salary of 1 dollar for Frank. Probabilistic repair (HoloClean) also weighs how likely each value is given the other records, and gives Evan and Frank salaries typical of their roles."
      exportFormats={[]}
      controls={
        <>
          <Select
            label="repair policy"
            value={values.repairMethod}
            options={REPAIR_METHOD_OPTIONS}
            onChange={(v) => set({ repairMethod: v })}
          />
        </>
      }
      readouts={[
        { label: 'database consistency', value: isConsistent ? 'consistent' : 'violated' },
        { label: 'FD violations', value: `${violations.fd}` },
        { label: 'denial constraint violations', value: `${violations.dc}` },
        { label: 'cells modified', value: `${repaired.cellsChanged} cells` },
      ]}
    >
      <div style={{ padding: '12px 16px', overflowX: 'auto', fontSize: '13px', lineHeight: 1.5 }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
          <thead>
            <tr style={{ borderBottom: '2px solid rgba(128,128,128,0.3)', fontWeight: 600 }}>
              <th style={{ padding: '6px 8px' }}>ID</th>
              <th style={{ padding: '6px 8px' }}>Name</th>
              <th style={{ padding: '6px 8px' }}>Role</th>
              <th style={{ padding: '6px 8px' }}>Department</th>
              <th style={{ padding: '6px 8px' }}>Salary</th>
              <th style={{ padding: '6px 8px' }}>Manager</th>
            </tr>
          </thead>
          <tbody>
            {repaired.rows.map((row) => {
              const isDanaDept = row.id === 4
              const isEvanSal = row.id === 5
              const isFrankSal = row.id === 6

              const isDeptModified = isDanaDept && values.repairMethod !== 'raw'
              const isEvanSalModified = isEvanSal && values.repairMethod !== 'raw'
              const isFrankSalModified = isFrankSal && values.repairMethod !== 'raw'

              const isDeptViolating = isDanaDept && values.repairMethod === 'raw'
              const isEvanViolating = isEvanSal && values.repairMethod === 'raw'
              const isFrankViolating = isFrankSal && values.repairMethod === 'raw'

              return (
                <tr key={row.id} style={{ borderBottom: '1px solid rgba(128,128,128,0.15)' }}>
                  <td style={{ padding: '6px 8px' }}>{row.id}</td>
                  <td style={{ padding: '6px 8px', fontWeight: 500 }}>{row.name}</td>
                  <td style={{ padding: '6px 8px' }}>{row.role}</td>
                  <td
                    style={{
                      padding: '6px 8px',
                      backgroundColor: isDeptViolating ? tint(bad) : isDeptModified ? tint(good) : 'transparent',
                      color: isDeptViolating ? bad : isDeptModified ? good : 'inherit',
                      fontWeight: isDeptViolating || isDeptModified ? 600 : 'normal',
                    }}
                  >
                    {row.department} {isDeptViolating && '(FD error)'} {isDeptModified && '(repaired)'}
                  </td>
                  <td
                    style={{
                      padding: '6px 8px',
                      backgroundColor:
                        isEvanViolating || isFrankViolating
                          ? tint(bad)
                          : isEvanSalModified || isFrankSalModified
                            ? tint(good)
                            : 'transparent',
                      color:
                        isEvanViolating || isFrankViolating
                          ? bad
                          : isEvanSalModified || isFrankSalModified
                            ? good
                            : 'inherit',
                      fontWeight:
                        isEvanViolating || isFrankViolating || isEvanSalModified || isFrankSalModified ? 600 : 'normal',
                    }}
                  >
                    ${row.salary.toLocaleString()} {isEvanViolating && '(> manager)'}
                    {isFrankViolating && '(< 0)'}
                    {(isEvanSalModified || isFrankSalModified) && '(repaired)'}
                  </td>
                  <td style={{ padding: '6px 8px' }}>ID: {row.managerId || 'None'}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </FigureFrame>
  )
}
