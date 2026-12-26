# THINK UP — product engineering standard

Founder-approved portfolio direction: develop the full natural value of approved features, not merely their minimum implementation. This standard supplements existing architecture, security, release gates and coordination rules; it does not authorize new scope, purchases, deployment, privacy expansion or weakened controls.

## Review each feature or journey
1. Identify the intended user outcome, existing contract and current evidence. Trace entry → meaningful action → outcome/receipt → recovery → next step. Reuse existing surfaces and shared capabilities; no duplicate screen, store, engine or paywall.
2. Find missing depth, avoidable effort, disconnected data and edge cases. Build sophistication underneath; use progressive disclosure, accessible controls, consistent design, responsive feedback and clearly differentiated states. Never substitute decorative polish for a working workflow.
3. Distinguish observations, estimates, simulations, drafts, validated outcomes and unsupported claims. No false precision, fabricated success or unsafe default.
4. Classify: P0 safety/integrity/release blocker; P1 approved flagship gap; P2 natural enhancement within approved scope; Future separately approved expansion; Experimental hypothesis only. New scope cannot silently become a launch requirement.
5. Record acquisition/activation, user success, retention or operational value as a **hypothesis** with measurable acceptance, not a revenue or superiority claim. Use strong relevant comparisons, consented/synthetic evidence and accessibility/performance regressions.
6. Coordinate via existing issue/PR; check main and all intersecting open branches, claim exact files and tests, avoid overlapping edits, use a focused review branch. Record commit, test commands/results, evidence links, device/environment, limitations, owner, dependencies and rollback. Unknown/blocked is never a pass; drafts/specs are not implementations. No merge or production promotion without respective review and authorization.

## Repository-specific audit (2026-12-26)
**Observed (public source only):** docs/release/NATIVE_REPLACEMENT_ADMISSION.md distinguishes loaded from replacement-ready and requires eight independent checkpoint-bound gates; docs/CPU_PREFILL_SPEED_GATE.md explicitly distinguishes parameter tests from measured latency. Open issues #10 (admission/load) and #40 (task continuity) and guarded endpoint PRs already cover core implementation.

**Release (extend existing gates):**
- [ ] #10: independently prove signed scope, nonce replay rejection, revoked access, request-size/load/queue recovery, cancellation and isolation across synthetic actor pairs; report actual deployment evidence only from authorized private validation.
- [ ] #40: test model proposal → authorized caller-owned execution → verified receipt → continuation after interruption. Unknown result must reconcile, never repeat blindly; no provider swap based on text claims.
- [ ] Run checkpoint-specific task quality and safety, first useful token, p50/p95 latency, memory, concurrency and recovery against fixed comparators and quality constraints. Track exact-resume state (weights/adapter, optimizer, scheduler, RNG, step, data/config identity) versus a new training stage; no false resume. Maintain fallback until all gates and separate approval.
- [ ] Use existing eval harness, baseline commands in AGENTS.md; publish only sanitized aggregate synthetic evidence. Never commit private operational reports, user records, credentials, proprietary cross-repo artifacts or private architecture details.

**Future:** opt-in local inference efficiency and capability extensions only after measured benefit and scoped safety; no broad benchmark chase at core task expense. User value hypothesis: trustworthy useful first response, fewer failed handoffs, stable latency at same quality.
