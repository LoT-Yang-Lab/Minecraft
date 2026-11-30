#!/usr/bin/env node
'use strict';

// Offline model checks for Task 2. Run with --help for the input and output contract.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { isDeepStrictEqual } = require('node:util');

const html = fs.readFileSync(path.join(__dirname, 'Task2-demo.html'), 'utf8');
const context = vm.createContext({});
for (const match of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
  vm.runInContext(match[1], context);
}
const M = context.Task2Model;
const currentRule = M.TRANSITION_SEMANTICS, legacyRule = M.LEGACY_TRANSITION_SEMANTICS;
const schemaRules = new Map([
  ['task2-program-construction-v4-radial', legacyRule],
  ['task2-program-construction-v5-local-forks', legacyRule],
  ['task2-program-construction-v6-program-units', currentRule]
]);
const policies = [1, 2, 4, 8, Infinity, 'DFS'];
const name = policy => policy === 'DFS' ? 'DFS' : 'B=' + policy;
const sameCost = (a, b) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) < 1e-9;
const plain = x => JSON.parse(JSON.stringify(x));
const equal = (a, b) => a !== undefined && b !== undefined && isDeepStrictEqual(plain(a), plain(b));
const action = edge => edge.trace.map(t => t.action.k + 'ABCD'[t.action.i]).join('→');
const expansionLimit = 4000;

// Path identity matters: physically identical states on distinct paths remain distinct nodes.
function createTree(world, programs, rule) {
  const successors = rule === currentRule ? M.successors : M.successorsLegacy;
  const root = { key: 'r', state: M.initial(), active: null, cost: 0, parent: null };
  function children(n) {
    if (!n.children) {
      n.children = Array.from(successors(n.state, n.active, programs, world), (edge, i) => ({
        key: n.key + '/' + i, parent: n, edge, state: edge.state, active: edge.active, cost: n.cost + edge.cost
      }));
    }
    return n.children;
  }
  return { root, children };
}

function viewOf(tree, root = tree.root, program, region) {
  return {
    root,
    children(n) {
      const all = tree.children(n);
      return n === root && program ? all.filter(x => x.edge.program === program && x.edge.region === region) : all;
    },
    terminal: n => M.goal(n.state) || Boolean(program && n !== root && n.edge.returned)
  };
}

function eligible(frontier, policy) {
  if (!frontier.length) return [];
  // DFS continues the newest pending sibling group, then backtracks; sibling order is free.
  if (policy === 'DFS') return frontier.filter(n => n.parent === frontier.at(-1).parent);
  const minimum = frontier.reduce((m, n) => Math.min(m, n.cost), Infinity);
  return frontier.filter(n => sameCost(n.cost, minimum));
}

function* choose(items, count, start = 0, selected = []) {
  if (selected.length === count) { yield selected.slice(); return; }
  for (let i = start; i <= items.length - (count - selected.length); i++) {
    selected.push(items[i]);
    yield* choose(items, count, i + 1, selected);
    selected.pop();
  }
}

function* afterExpansion(frontier, n, view, policy) {
  const pool = frontier.filter(x => x !== n).concat(view.children(n));
  if (policy === 'DFS' || pool.length <= policy) { yield pool; return; }
  const cutoff = pool.map(x => x.cost).sort((a, b) => a - b)[policy - 1];
  const certain = pool.filter(x => x.cost < cutoff && !sameCost(x.cost, cutoff));
  const tied = pool.filter(x => sameCost(x.cost, cutoff));
  for (const subset of choose(tied, policy - certain.length)) yield certain.concat(subset);
}

const displayId = n => n.id || n.key;
const frontierKey = frontier => frontier.map(n => n.key).sort().join('|');
function checkPrefix(view, observed, endpoint, policy) {
  let states = [[view.root]];
  const decisions = [];
  for (const n of observed) {
    const next = new Map(), possible = new Set();
    let supported = false, truncated = false;
    for (const f of states) {
      const permitted = eligible(f, policy);
      permitted.forEach(x => possible.add(displayId(x)));
      if (!permitted.includes(n) || view.terminal(n)) continue;
      supported = true;
      if (truncated) continue;
      for (const successor of afterExpansion(f, n, view, policy)) {
        next.set(frontierKey(successor), successor);
        if (next.size > expansionLimit) { truncated = true; break; }
      }
    }
    decisions.push({ expanded: displayId(n), possibleNextPops: [...possible], supported });
    if (!supported || truncated) return {
      decisions, expansionTrace: supported ? 'unresolved_tie_limit' : 'incompatible',
      strictEndpointGivenExpansions: endpoint ? (supported ? 'unresolved_tie_limit' : 'prefix_incompatible') : 'unobserved'
    };
    states = [...next.values()];
  }
  return {
    decisions, expansionTrace: observed.length ? 'compatible' : 'unobserved',
    strictEndpointGivenExpansions: endpoint
      ? (states.some(f => eligible(f, policy).includes(endpoint)) ? 'compatible' : 'incompatible') : 'unobserved'
  };
}

function onPath(node, target) {
  return target.key === node.key || target.key.startsWith(node.key + '/');
}

// This separate check ignores observed expansion order. A bounded exploration of tie resolutions
// must return unknown if it stops early; an observed compatible strict trajectory is already a witness.
function endpointOnly(view, target, policy) {
  if (!target) return 'unobserved';
  if (policy === 'DFS') return 'compatible';
  if (policy === Infinity) {
    const memo = new Map();
    function minimumRemaining(n) {
      if (view.terminal(n)) return 0;
      const k = JSON.stringify([n === view.root, n.state, n.active]);
      if (memo.has(k)) return memo.get(k);
      const best = view.children(n).reduce((m, c) => Math.min(m, c.edge.cost + minimumRemaining(c)), Infinity);
      memo.set(k, best);
      return best;
    }
    return sameCost(minimumRemaining(view.root), target.cost - view.root.cost) ? 'compatible' : 'incompatible';
  }
  let work = 0;
  const initialFrontiers = [[view.root]];
  const stack = [initialFrontiers[Symbol.iterator]()], seen = new Set();
  // Use iterators so wide cost ties are bounded without materializing all combinations.
  function* continuations(f) {
    const options = eligible(f, policy).sort((a, b) => Number(onPath(b, target)) - Number(onPath(a, target)));
    for (const n of options) {
      if (view.terminal(n)) continue;
      yield* afterExpansion(f, n, view, policy);
    }
  }
  while (stack.length) {
    const { value: f, done } = stack.at(-1).next();
    if (done) { stack.pop(); continue; }
    if (++work > expansionLimit) return 'unresolved_tie_limit';
    if (!f.some(n => onPath(n, target))) continue;
    const key = frontierKey(f);
    if (seen.has(key)) continue;
    seen.add(key);
    if (eligible(f, policy).includes(target)) return 'compatible';
    stack.push(continuations(f));
  }
  return 'incompatible';
}

function modelReports(view, expansions, endpoint) {
  return Object.fromEntries(policies.map(policy => {
    const result = checkPrefix(view, expansions, endpoint, policy);
    result.endpointPathAlone = result.strictEndpointGivenExpansions === 'compatible'
      ? 'compatible' : endpointOnly(view, endpoint, policy);
    return [name(policy), result];
  }));
}

function verifySubmission(e, node, start, expanded, rule, requireVersionFields) {
  const path = [];
  for (let n=node; n; n=n.parent) path.push(n);
  path.reverse();
  const calls = path.slice(1).map(n=>({node:n.id, edge:n.edge}));
  const trace = calls.flatMap(c=>c.edge.trace);
  if (!M.goal(node.state) || !sameCost(e.cost,node.cost) || e.expanded_nodes !== expanded ||
      !equal(e.library,start.library) || !equal(e.calls,calls) || !equal(e.trace,trace)) {
    throw Error('Incomplete or inconsistent submitted goal, library, expansion count, call path or physical trace.');
  }
  if (rule === currentRule && (requireVersionFields || Object.hasOwn(e,'state_path'))) {
    const states = path.map(n=>({node:n.id,progress:n.state.p.join(''),position:n.state.pos,active:n.active}));
    if (!equal(e.state_path,states)) throw Error('Missing or inconsistent submitted state path.');
  }
}

function readTrial(events, rule, requireVersionFields=true) {
  const start = events[0];
  if (start.event !== 'reveal_probe' || !Array.isArray(start.library)) throw Error('Missing probe reveal or locked library.');
  if (!Array.isArray(start.layout) || start.layout.length !== 8 || new Set(start.layout).size !== 8 ||
      start.layout.some(x => !Number.isInteger(x) || x < 1 || x > 9)) throw Error('Missing or invalid four-item layout.');
  const programs = M.compile(start.library);
  if (!programs.length || programs.length !== start.library.length || new Set(programs.map(p => p.id)).size !== programs.length) throw Error('Unrecognized locked library.');
  const tree = createTree({ omega: start.layout }, programs, rule);
  tree.root.id = 'n1';
  const nodes = new Map([['n1', tree.root]]), expansions = [], discarded = new Set();
  function checkFrontier(recorded) {
    if (recorded === undefined) return;
    const open=[];
    for (const node of nodes.values()) {
      if (node.expanded || M.goal(node.state)) continue;
      let ancestor=node;
      while (ancestor && !discarded.has(ancestor.id)) ancestor=ancestor.parent;
      if (!ancestor) open.push(node.id);
    }
    if (!Array.isArray(recorded) || !equal([...recorded].sort(),open.sort())) throw Error('Recorded open nodes disagree with the revealed search tree.');
  }
  let submitted, ended = false;
  for (const e of events.slice(1)) {
    const n = nodes.get(e.node);
    if (e.event === 'reveal_probe' || (e.layout && !equal(e.layout,start.layout))) throw Error('Probe or layout changed within the recorded trial.');
    if (rule === legacyRule && ((e.event === 'expand_node' &&
      ['legal_successors','expansion_kind','revealed_interactions'].some(k=>Object.hasOwn(e,k))) ||
      (e.event === 'submit_plan' && Object.hasOwn(e,'state_path')))) throw Error('Program-unit records conflict with legacy transition semantics.');
    if (e.event === 'discard_branch' || e.event === 'restore_branch') {
      if (!n || n===tree.root || ended) throw Error('Unknown or unavailable branch for '+e.event);
      if (e.event === 'restore_branch') {
        if (!discarded.delete(n.id)) throw Error('Restore without a recorded discard at '+n.id);
      } else {
        for (let a=n; a; a=a.parent) if (discarded.has(a.id)) throw Error('Duplicate discard at '+n.id);
        discarded.add(n.id);
      }
      continue;
    }
    if (!['expand_node', 'submit_plan', 'end_without_solution'].includes(e.event)) continue;
    if (ended) throw Error('An action follows the recorded trial endpoint.');
    if (e.event === 'end_without_solution') {
      if (!n || e.expanded_nodes !== expansions.length) throw Error('Incomplete end-without-solution record.');
      ended = true; continue;
    }
    if (!n) throw Error('Unknown observed node ' + e.node);
    for (let a = n; a; a = a.parent) if (discarded.has(a.id)) throw Error('Action at a discarded node ' + e.node);
    if (e.event === 'submit_plan') {
      verifySubmission(e,n,start,expansions.length,rule,requireVersionFields);
      submitted = n; ended = true; continue;
    }
    if (n.expanded || M.goal(n.state)) throw Error('Duplicate or terminal expansion ' + e.node);
    if (!Array.isArray(e.children)) throw Error('Missing revealed children at ' + e.node);
    if (!equal(e.state,n.state) || !equal(e.active,n.active)) throw Error('Missing or inconsistent expansion state or program context at ' + e.node);
    checkFrontier(e.frontier_before);
    const unmatched = [...tree.children(n)];
    if (rule === currentRule && (requireVersionFields ||
        ['legal_successors','expansion_kind','revealed_interactions'].some(k=>Object.hasOwn(e,k)))) {
      const k=unmatched.length, interactions=unmatched.reduce((sum,c)=>sum+c.edge.trace.length,0);
      if (e.legal_successors !== k || e.expansion_kind !== (k===0?'dead_end':k===1?'single_successor':'branching') ||
          e.revealed_interactions !== interactions) throw Error('Missing or inconsistent program-unit expansion counts at '+e.node);
    }
    for (const child of e.children) {
      const edge = child.edge;
      if (!edge || !Array.isArray(edge.trace)) throw Error('Missing child edge at ' + e.node);
      const i = unmatched.findIndex(x => equal(x.state,child.state) && equal(x.active,child.active) &&
        sameCost(x.cost,child.cost) && equal(x.edge,edge));
      if (i < 0 || !child.id || nodes.has(child.id)) throw Error('Child ID, state, binding, physical trace, cost or program boundary mismatch at ' + e.node);
      const [match] = unmatched.splice(i, 1);
      match.id = child.id; nodes.set(child.id, match);
    }
    if (unmatched.length) throw Error('Incomplete legal child set at ' + e.node);
    n.expanded = true; expansions.push(n);
    checkFrontier(e.frontier_after);
  }
  return { programs, tree, expansions, submitted, ended };
}

function expansionWork(children) {
  const traces = children.flatMap(n => n.edge.trace);
  return { localType:children.length === 0 ? 'deadEnd' : children.length === 1 ? 'forced' : 'branching',
    generatedTransitions:children.length, generatedInteractions:traces.length,
    generatedPhysicalSteps:traces.reduce((sum,t) => sum + t.steps, 0) };
}

function summarizeWork(observations) {
  const work = { expansions:observations.length, deadEnd:0, forced:0, branching:0,
    generatedTransitions:0, generatedInteractions:0, generatedPhysicalSteps:0 };
  for (const o of observations) {
    work[o.localType]++;
    work.generatedTransitions += o.generatedTransitions;
    work.generatedInteractions += o.generatedInteractions;
    work.generatedPhysicalSteps += o.generatedPhysicalSteps;
  }
  return work;
}

function pathWork(node) {
  let transitions=0, interactions=0, physicalSteps=0;
  for (let n=node; n.parent; n=n.parent) {
    transitions++;
    interactions += n.edge.trace.length;
    for (const t of n.edge.trace) physicalSteps += t.steps;
  }
  return {transitions, interactions, physicalSteps};
}

function reportTrial(events, rule, replay) {
  const { programs, tree, expansions, submitted, ended } = replay;
  const fullView = viewOf(tree);
  const whole = modelReports(fullView, expansions, submitted);
  const observations = events.filter(e => e.event === 'expand_node').map((event,index)=>{
    const node=expansions[index];
    return {node:event.node, progress:node.state.p.join(''), cell:node.state.pos, room:M.roomOf(node.state.pos),
      activeProgram:node.active?.program ?? null, region:node.active?.region ?? null, cumulativeCost:node.cost,
      viewBefore:event.view_before ?? null, ...expansionWork(tree.children(node))};
  });
  const callViews = [];
  const stratified = programs.filter(p => p.kind === 'scope' || p.onsetOnly);
  for (const root of expansions.filter(n => !n.active)) {
    const calls = new Map();
    for (const c of tree.children(root)) if (stratified.some(p => p.id === c.edge.program)) {
      calls.set(c.edge.program + '/' + c.edge.region, c.edge);
    }
    for (const {program, region} of calls.values()) {
      const view = viewOf(tree, root, program, region);
      const members = new Set([root]);
      const local = [], returns = [];
      for (const n of expansions) {
        if (!members.has(n) || view.terminal(n)) continue;
        local.push(n);
        for (const c of view.children(n)) {
          members.add(c);
          if (view.terminal(c)) returns.push(c);
        }
      }
      const chosen = submitted && returns.find(n => onPath(n, submitted));
      const definition = programs.find(p => p.id === program);
      callViews.push({ root: root.id, program, programName:M.referenceProgramName(definition,region) || program, region, retainedExpansions: local.length,
        expansionWork:summarizeWork(local.map(n=>expansionWork(view.children(n)))),
        endpointOnSubmittedPath: chosen?.id || null, models: modelReports(view, local, chosen) });
    }
  }
  const retainedWidths = Object.entries(whole).filter(([k,r]) => k !== 'DFS' &&
    r.expansionTrace !== 'incompatible' && r.strictEndpointGivenExpansions !== 'incompatible').map(([k]) => k);
  return { status: 'analyzed', transitionSemantics:rule, layout: events[0].layout, lockedLibrary: events[0].library,
    outcome: submitted ? 'submitted' : ended ? 'ended_without_solution' : 'unfinished_at_export',
    expanded: expansions.length, expansionWork:summarizeWork(observations),
    uiSubmittedGoal: submitted ? {node: submitted.id, cost: submitted.cost, validRevealedPath: true, ...pathWork(submitted)} : null,
    observations, expansionsWithView:observations.filter(e=>e.viewBefore !== null).length,
    navigationEvents:events.filter(e=>e.event === 'view_navigation').length,
    exposureEvents:events.filter(e=>e.event === 'view_exposure').length,
    scope: stratified.length ? 'Global free exploration is an alternative; within-call reports condition on program and region. Dispatch is not estimated.' : 'Full trial',
    globalModels: whole, globalWidthsNotRuledOut: retainedWidths, conditionedCalls: callViews };
}

// Screening examples use one declared, common tie order. Differences here are not identification results.
function exampleRun(view, policy) {
  let frontier = [view.root];
  const trace = [], pops = [];
  while (frontier.length) {
    const n = eligible(frontier, policy)[0];
    pops.push(n);
    trace.push({ key: n.key, choice: n === view.root ? 'root' : action(n.edge), cost: +n.cost.toFixed(4), endpoint: view.terminal(n) });
    if (view.terminal(n)) break;
    frontier = afterExpansion(frontier, n, view, policy).next().value;
  }
  return { trace, pops };
}

function examples() {
  const results = [];
  for (const world of M.WORLDS) for (const kind of ['basic','package','batch','location']) {
    const programs = M.compile(M.modelPreset(kind));
    const tree = createTree(world, programs, currentRule);
    const regions = kind === 'location' ? [...new Set(tree.children(tree.root).map(n => n.edge.region))] : [0];
    for (const region of regions) {
      const view = region ? viewOf(tree, tree.root, programs[0].id, region) : viewOf(tree);
      const runs = policies.map(policy => exampleRun(view, policy));
      const prefixLimit = 16;
      const predictions = runs.map((run,i) => checkPrefix(view, run.pops.slice(0,prefixLimit), null, policies[i]).decisions);
      const namedChoices = {};
      function describe(key) {
        if (namedChoices[key]) return;
        let node = tree.root;
        for (const index of key.split('/').slice(1)) node = tree.children(node)[Number(index)];
        namedChoices[key] = { parent:node.parent?.key ?? null, action:node.edge ? action(node.edge) : 'root',
          totalCost:+node.cost.toFixed(4), operation:view.terminal(node)?'accept_endpoint':'expand' };
      }
      const differences = [];
      for (let i = 0; i < policies.length; i++) for (let j = i+1; j < policies.length; j++) {
        const a = predictions[i], b = predictions[j];
        for (let k = 0; k < Math.min(a.length,b.length); k++) {
          const left = new Set(a[k].possibleNextPops), right = new Set(b[k].possibleNextPops);
          const leftOnly = [...left].filter(id => !right.has(id)), rightOnly = [...right].filter(id => !left.has(id));
          if (leftOnly.length || rightOnly.length) {
            const shared = [...left].filter(id=>right.has(id));
            [...leftOnly,...rightOnly,...shared].forEach(describe);
            differences.push({ models:[name(policies[i]),name(policies[j])], decision:k+1,
              commonPrefix:runs[i].trace.slice(0,k), leftOnly, rightOnly, shared,
              support:shared.length?'overlapping':'disjoint' });
            break;
          }
          if (a[k].expanded !== b[k].expanded) break; // Later decisions have different histories.
        }
      }
      const outcomes = Object.fromEntries(policies.map((p,i)=>{
        const run = runs[i], end = run.pops.at(-1);
        const expanded = run.pops.filter(n=>!view.terminal(n));
        const work = summarizeWork(expanded.map(n=>expansionWork(view.children(n))));
        return [name(p), { expansions:expanded.length, expansionWork:work, endpoint:run.trace.at(-1),
          endpointPathWork:view.terminal(end) ? pathWork(end) : null }];
      }));
      results.push({layout:world.name, omega:world.omega, program:kind, region, differences, choices:namedChoices, outcomes});
    }
  }
  return {status:'illustrative_only', transitionSemantics:currentRule, ties:'Representative paths and outcomes use deterministic first-admissible tie order. Differences compare ALL supported next pops after the SAME prefix (up to the first 16 decisions of those paths). A model-exclusive choice is informative; a shared choice is not. No listed difference is inconclusive. Slash-separated IDs encode zero-based successor indices in the full library tree. Location ends at the first regional return, conditioned on region.', results};
}

function analyzeTrial(data, events) {
  const declared = data.transition_semantics, versioned = schemaRules.get(data.schema);
  if (data.schema && !versioned) throw Error('Unsupported trace schema: '+data.schema);
  if (declared && declared !== legacyRule && declared !== currentRule) throw Error('Unknown transition semantics: '+declared);
  if (declared && versioned && declared !== versioned) throw Error('Trace schema and transition semantics disagree.');
  const rule = versioned || declared;
  if (rule) return reportTrial(events, rule, readTrial(events, rule));
  // Anonymous logs can be identified only when their observed children eliminate one rule.
  const matching = [], failures = [];
  for (const candidate of [legacyRule,currentRule]) {
    try { matching.push({ candidate, replay:readTrial(events,candidate,false) }); }
    catch (error) { failures.push(error.message); }
  }
  if (matching.length === 1) return { ...reportTrial(events, matching[0].candidate, matching[0].replay),
    semanticsEvidence:'inferred_from_recorded_children' };
  if (!matching.length) throw Error([...new Set(failures)].join(' / '));
  return { status:'unresolved', reason:'Missing schema and transition semantics; recorded choices fit both versions.',
    compatibleSemantics:matching.map(m=>m.candidate) };
}

function analyze(data) {
  if (!Array.isArray(data.events)) throw Error('Expected a Task 2 trace JSON containing events.');
  const settings = {c_step:M.CSTEP, c_item:M.CITEM, gamma:vm.runInContext('GAMMA',context),
    room_edges:M.ROOM_EDGES, doorways:M.doorPairs, navigation_ties:'deterministic direction order'};
  const mismatches = Object.keys(settings).filter(k => data.parameters?.[k] !== undefined && !equal(data.parameters[k],settings[k]));
  const groups = new Map();
  for (const e of data.events.filter(e => e.phase === 'probe')) {
    const key = e.block + '/' + e.trial;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(e);
  }
  return { status:groups.size?'probe_records':'no_probe_records', inputSchema:data.schema || null,
    interpretation: 'Compatibility under all admissible cost ties, not likelihood or inferred individual capacity. Each schema uses its own displayed transitions for beam pruning; forced expansions stay in the trace. Local types count zero, one or multiple legal children. Generated work sums all revealed alternatives; submitted path work counts only that path. Up to '+expansionLimit+' tie-frontier alternatives per decision or standalone final-path check; unresolved results remain possible. DFS prioritizes the last generated sibling group. Browsing, pruning, restoring and replay are not expansions. View snapshots describe visible options, not gaze; null means unknown. UI submission may precede a model terminal pop. Within-call traces project out other calls; their counts can share roots and a submitted return does not establish commitment time.',
    trials: [...groups].map(([trial,events])=>{
      try {
        if (mismatches.length) throw Error('Model parameters differ from the current simulator: '+mismatches.join(', '));
        return {trial, ...analyzeTrial(data,events)};
      }
      catch(e) { return {trial, status:'unresolved', reason:e.message}; }
    }) };
}

try {
  const arg = process.argv[2];
  if (!arg || arg === '--help') console.log([
    'node note/analyze-task2-search.cjs TRACE.json',
    'node note/analyze-task2-search.cjs --simulate',
    'Writes JSON to stdout. Read trials[].status before using model results.',
    'Trace mode replays the locked library and layout under v4/v5 forced chains or v6 program units.',
    'Incomplete/inconsistent transition or submission records are unresolved. Missing exposure remains unknown.',
    'Expansion counts include forced reveals. Generated work sums all children; submitted work follows the selected path.',
    '--simulate screens illustrative layouts under current program units and reports common-prefix prediction differences.'
  ].join('\n'));
  else console.log(JSON.stringify(arg === '--simulate' ? examples() : analyze(JSON.parse(fs.readFileSync(arg,'utf8'))), null, 2));
} catch (error) { console.error(error.message); process.exitCode = 1; }
