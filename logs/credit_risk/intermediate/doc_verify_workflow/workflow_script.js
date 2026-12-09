export const meta = {
  name: 'handoff-doc-verify',
  description: 'Fact-check and completeness-check the credit-risk handoff docs against repo files',
  phases: [{ title: 'Check' }],
}
const CTX = `Repo: /home/somdip.sen/FM-Training-Team3-Somdip. Docs under review: logs/credit_risk/HANDOFF_CONTEXT.md, logs/credit_risk/RUN_RECORD.md, logs/credit_risk/intermediate/exploration_log.md. Evidence: notebook/05_credit_risk_labels_split.ipynb (executed, has outputs; also logs/credit_risk/05_outputs.txt), scripts/*.py (generators = source of truth for notebooks 05/06), notebook/06_credit_risk_head_training.ipynb (NOT yet executed; a run is in progress — do NOT run, open-for-write, or modify any notebook, and do NOT start Python processes that load tok_pit shards or the model; RAM is tight), logs/credit_risk/review_findings_raw.json, data/credit_risk/split_manifest.json, logs/credit_risk/run_*.log, git log. Read-only: do not edit any file. Small read-only polars queries on data/credit_risk/labels/*.parquet or embeddings/*.parquet are OK with /home/somdip.sen/FM-Training-Team3-Somdip/.FM_pretraining/bin/python.`
const SCH = {type:'object', properties:{issues:{type:'array', items:{type:'object', properties:{doc:{type:'string'}, quote:{type:'string'}, problem:{type:'string'}, evidence:{type:'string'}, correction:{type:'string'}}, required:['doc','quote','problem','evidence','correction']}}}, required:['issues']}
phase('Check')
const [facts, gaps] = await parallel([
  () => agent(`${CTX}\n\nFACT CHECK: verify every number, path, file name, parameter value, and claim about what the code does in the three docs against the evidence files. Report only statements that are wrong or contradicted (with the exact quote, evidence, and the corrected text). Ignore style.`, {label:'fact-check', schema:SCH}),
  () => agent(`${CTX}\n\nCOMPLETENESS CRITIC: the docs must let a brand-new Claude session continue this work with no other context. Compare against the generators and notebooks: what decision, parameter, file, caveat, or reproduction step is missing or ambiguous enough that a new session would get it wrong? Report only concrete gaps with suggested text to add (use quote="" and doc = where to add).`, {label:'completeness', schema:SCH}),
])
return {facts: facts?.issues || [], gaps: gaps?.issues || []}