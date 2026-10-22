// Runs every validation case from the validation page on the CPU reference
// solver, at a coarse grid, and holds it to the same limits.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CASES, cpuRunner } from '../src/physics/cases.ts';

// The grating needs c/d well inside the resolved band, so it gets a finer grid.
const SPACING: Record<string, number> = { grating: 0.025 };

for (const c of CASES) {
  test(`validation: ${c.title}`, async () => {
    const result = await c.run(cpuRunner, SPACING[c.id] ?? 0.05);
    for (const m of result.metrics) {
      assert.ok(Number.isFinite(m.value), `${m.label} is not finite`);
      assert.ok(m.value <= m.limit, `${m.label}: ${m.value.toFixed(4)}${m.unit} exceeds ${m.limit}${m.unit}`);
    }
  });
}
