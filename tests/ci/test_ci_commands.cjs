const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const test = require("node:test");
const handleCommand = require("../../.github/scripts/ci-commands.cjs");

function harness(overrides = {}) {
  const calls = [];
  const pr = {
    number: 532, state: "open", base: { ref: "main" },
    labels: [{ name: "run-ci" }], created_at: "2026-10-01T00:00:00Z",
    head: { sha: "current", ref: "feature", repo: { full_name: "author/kernel" } },
    ...overrides.pr,
  };
  const record = (method) => async (args) => { calls.push({ method, ...args }); };
  const github = {
    rest: {
      repos: { getCollaboratorPermissionLevel: async () => ({
        data: { permission: overrides.permission || "write" },
      }) },
      pulls: {
        get: async () => ({ data: pr }),
        listFiles: "listFiles",
      },
      issues: { createComment: record("comment") },
      actions: {
        listWorkflowRuns: "list",
        createWorkflowDispatch: record("dispatch"),
        reRunWorkflow: record("rerun"),
        reRunWorkflowFailedJobs: record("failed"),
      },
    },
    paginate: async (method, args) => {
      if (method === "listFiles") {
        return overrides.files || [];
      }
      return (overrides.runs || []).filter((run) =>
        run.workflow === args.workflow_id && run.event === args.event);
    },
  };
  const context = {
    repo: { owner: "sgl-project", repo: "sgl-kernel-xpu" },
    payload: {
      repository: { default_branch: "main" },
      issue: { number: 532, pull_request: {} },
      comment: { body: overrides.command || "/rerun-ci",
        user: { login: "maintainer", type: "User" } },
    },
  };
  return { calls, github, context, core: { info: () => {} } };
}

function run(overrides = {}) {
  return {
    id: 100, event: "pull_request", workflow: "pr-test-xpu.yml",
    status: "completed", conclusion: "failure", head_sha: "current",
    pull_requests: [{ number: 532 }], html_url: "https://example.test/run/100",
    ...overrides,
  };
}

test("full rerun dispatches current XPU head and reruns lint", async () => {
  const fixture = harness({ runs: [run({ workflow: "lint.yml" })] });
  await handleCommand(fixture);
  assert.deepEqual(fixture.calls.filter((call) => call.method === "dispatch")[0].inputs,
    { pr_number: "532", head_sha: "current" });
  assert.equal(fixture.calls.filter((call) => call.method === "rerun").length, 1);
});

test("skipped label snapshot starts a new XPU run, not an old rerun", async () => {
  const fixture = harness({ runs: [run({ conclusion: "skipped" })] });
  await handleCommand(fixture);
  assert.equal(fixture.calls.filter((call) => call.method === "dispatch").length, 1);
  assert.equal(fixture.calls.filter((call) => call.method === "rerun").length, 0);
});

test("full rerun re-runs existing non-skipped pull_request XPU run to update PR checks", async () => {
  const fixture = harness({ runs: [run({ id: 100, conclusion: "failure" })] });
  await handleCommand(fixture);
  assert.equal(fixture.calls.filter((call) => call.method === "dispatch").length, 0);
  const reruns = fixture.calls.filter((call) => call.method === "rerun");
  assert.equal(reruns.length, 1);
  assert.equal(reruns[0].run_id, 100);
});

test("full rerun prefers non-skipped pull_request XPU run over newer workflow_dispatch", async () => {
  const fixture = harness({ runs: [
    run({ id: 100, conclusion: "failure" }),
    run({
      id: 101, event: "workflow_dispatch", conclusion: "success",
      display_title: "PR Test (XPU) #532 @ current",
    }),
  ] });
  await handleCommand(fixture);
  assert.equal(fixture.calls.filter((call) => call.method === "dispatch").length, 0);
  const reruns = fixture.calls.filter((call) => call.method === "rerun");
  assert.equal(reruns.length, 1);
  assert.equal(reruns[0].run_id, 100);
});

test("full rerun prefers older non-skipped pull_request XPU run over newer skipped run", async () => {
  const fixture = harness({ runs: [
    run({ id: 100, conclusion: "failure" }),
    run({ id: 101, conclusion: "skipped" }),
  ] });
  await handleCommand(fixture);
  assert.equal(fixture.calls.filter((call) => call.method === "dispatch").length, 0);
  const reruns = fixture.calls.filter((call) => call.method === "rerun");
  assert.equal(reruns.length, 1);
  assert.equal(reruns[0].run_id, 100);
});

for (const permission of ["read", "triage"]) {
  test(`rejects ${permission} permission`, async () => {
    const fixture = harness({ permission });
    await handleCommand(fixture);
    assert.deepEqual(fixture.calls.map((call) => call.method), ["comment"]);
  });
}

for (const pr of [{ labels: [] }, { state: "closed" }, { base: { ref: "release" } }]) {
  test(`rejects ineligible PR ${JSON.stringify(pr)}`, async () => {
    const fixture = harness({ pr });
    await handleCommand(fixture);
    assert.deepEqual(fixture.calls.map((call) => call.method), ["comment"]);
  });
}

test("failed-only ignores old heads and successful runs", async () => {
  const fixture = harness({ command: "/rerun-failed-ci", runs: [
    run({ head_sha: "old" }), run({ id: 101, conclusion: "success" }),
  ] });
  await handleCommand(fixture);
  assert.deepEqual(fixture.calls.map((call) => call.method), ["comment"]);
});

test("failed-only reruns failed jobs from the latest dispatch", async () => {
  const fixture = harness({ command: "/rerun-failed-ci", runs: [run(), run({
    id: 101, event: "workflow_dispatch", display_title: "PR Test (XPU) #532 @ current",
  })] });
  await handleCommand(fixture);
  assert.equal(fixture.calls.find((call) => call.method === "failed").run_id, 101);
});

test("active run prevents duplicate dispatch", async () => {
  const fixture = harness({ runs: [run({ status: "queued", conclusion: null })] });
  await handleCommand(fixture);
  assert.deepEqual(fixture.calls.map((call) => call.method), ["comment"]);
});

test("does not interpret arguments or injected text as commands", async () => {
  const fixture = harness({ command: "/rerun-ci\nconsole.log('untrusted')" });
  await handleCommand(fixture);
  assert.equal(fixture.calls.length, 0);
});

test("dispatch resolver publishes the current PR head", async () => {
  const fixture = harness({ files: [{ filename: "src/sycl/MoETopKGate.cpp" }] });
  const outputs = {};
  fixture.context.payload.inputs = { pr_number: "532", head_sha: "current" };
  fixture.core.setOutput = (key, value) => { outputs[key] = value; };
  await handleCommand.resolvePr(fixture);
  assert.deepEqual(outputs, { number: "532", sha: "current", needs_cpp_build: "true" });
});

test("dispatch resolver skips C++ build for Python/test/doc-only PRs", async () => {
  const fixture = harness({
    files: [
      { filename: "python/sgl_kernel/attention.py" },
      { filename: "tests/test_flash_attention.py" },
      { filename: "README.md" },
    ],
  });
  const outputs = {};
  fixture.context.payload.inputs = { pr_number: "532", head_sha: "current" };
  fixture.core.setOutput = (key, value) => { outputs[key] = value; };
  await handleCommand.resolvePr(fixture);
  assert.equal(outputs.needs_cpp_build, "false");
});

test("dispatch resolver enables C++ build on renamed C++ file or truncated file list", async () => {
  const renamed = harness({
    files: [{ filename: "doc/moved.txt", previous_filename: "include/old.h" }],
  });
  const outputs1 = {};
  renamed.context.payload.inputs = { pr_number: "532", head_sha: "current" };
  renamed.core.setOutput = (key, value) => { outputs1[key] = value; };
  await handleCommand.resolvePr(renamed);
  assert.equal(outputs1.needs_cpp_build, "true");

  const truncated = harness({
    pr: { changed_files: 5000 },
    files: [{ filename: "tests/test_a.py" }],
  });
  const outputs2 = {};
  truncated.context.payload.inputs = { pr_number: "532", head_sha: "current" };
  truncated.core.setOutput = (key, value) => { outputs2[key] = value; };
  await handleCommand.resolvePr(truncated);
  assert.equal(outputs2.needs_cpp_build, "true");
});

test("dispatch resolver rejects a head changed after the command", async () => {
  const fixture = harness();
  fixture.context.payload.inputs = { pr_number: "532", head_sha: "old" };
  await assert.rejects(handleCommand.resolvePr(fixture), /head changed/);
});

test("dispatch resolver rejects removed labels", async () => {
  const fixture = harness({ pr: { labels: [] } });
  fixture.context.payload.inputs = { pr_number: "532", head_sha: "current" };
  await assert.rejects(handleCommand.resolvePr(fixture), /have run-ci/);
});

test("dispatch resolver rejects malformed PR numbers", async () => {
  const fixture = harness();
  fixture.context.payload.inputs = { pr_number: "532; echo unsafe", head_sha: "current" };
  await assert.rejects(handleCommand.resolvePr(fixture), /positive PR number/);
});

test("resolver handles normal PR events", async () => {
  const fixture = harness();
  const outputs = {};
  fixture.context.payload.pull_request = { number: 532, head: { sha: "current" } };
  fixture.core.setOutput = (key, value) => { outputs[key] = value; };
  await handleCommand.resolvePr(fixture);
  assert.equal(outputs.sha, "current");
});

test("ignores bot comments and non-PR issues", async () => {
  for (const kind of ["bot", "issue"]) {
    const fixture = harness();
    if (kind === "bot") {
      fixture.context.payload.comment.user.type = "Bot";
    } else {
      delete fixture.context.payload.issue.pull_request;
    }
    await handleCommand(fixture);
    assert.equal(fixture.calls.length, 0);
  }
});

test("failed-only never reruns another PR sharing the commit", async () => {
  const fixture = harness({ command: "/rerun-failed-ci", runs: [run({
    pull_requests: [{ number: 999 }], head_branch: "other",
    head_repository: { full_name: "other/kernel" },
  }), run({
    id: 101, event: "workflow_dispatch", display_title: "PR Test (XPU) #999 @ current",
  })] });
  await handleCommand(fixture);
  assert.deepEqual(fixture.calls.map((call) => call.method), ["comment"]);
});

test("matches a fork run even when GitHub omits pull_requests", async () => {
  const fixture = harness({ command: "/rerun-failed-ci", runs: [run({
    pull_requests: [], head_branch: "feature",
    head_repository: { full_name: "author/kernel" },
  })] });
  await handleCommand(fixture);
  assert.equal(fixture.calls.find((call) => call.method === "failed").run_id, 100);
});

for (const command of ["/rerun-ci", "/rerun-failed-ci"]) {
  test(`${command} respects another PR's explicit association on the same branch`, async () => {
    const fixture = harness({ command, runs: [run({
      workflow: "lint.yml", pull_requests: [{ number: 999 }],
      head_branch: "feature", head_repository: { full_name: "author/kernel" },
    })] });
    await handleCommand(fixture);
    assert.equal(fixture.calls.filter((call) => call.method === "rerun" ||
      call.method === "failed").length, 0);
    assert.equal(fixture.calls.filter((call) => call.method === "dispatch").length,
      command === "/rerun-ci" ? 1 : 0);
  });

  for (const workflow of ["pr-test-xpu.yml", "lint.yml"]) {
    for (const status of ["queued", "in_progress"]) {
      test(`${command} preserves an older ${status} retry of ${workflow}`, async () => {
        const fixture = harness({ command, runs: [
          run({ workflow, id: 100, status, conclusion: null }),
          run({ workflow, id: 101 }),
        ] });
        await handleCommand(fixture);
        assert.equal(fixture.calls.filter((call) => call.method === "rerun" ||
          call.method === "failed").length, 0);
        assert.equal(fixture.calls.filter((call) => call.method === "dispatch").length,
          workflow === "lint.yml" && command === "/rerun-ci" ? 1 : 0);
        assert.match(fixture.calls.find((call) => call.method === "comment").body,
          new RegExp(`${workflow}: already active:`));
      });
    }
  }

  test(`${command} preserves an older active XPU dispatch`, async () => {
    const fixture = harness({ command, runs: [
      run({
        id: 99, event: "workflow_dispatch", status: "in_progress", conclusion: null,
        display_title: "PR Test (XPU) #532 @ current",
      }),
      run({ id: 101 }),
    ] });
    await handleCommand(fixture);
    assert.deepEqual(fixture.calls.map((call) => call.method), ["comment"]);
    assert.match(fixture.calls[0].body, /pr-test-xpu.yml: already active:/);
  });
}

test("skipped runs are not failed-only rerun candidates", async () => {
  const fixture = harness({ command: "/rerun-failed-ci", runs: [run({ conclusion: "skipped" })] });
  await handleCommand(fixture);
  assert.deepEqual(fixture.calls.map((call) => call.method), ["comment"]);
});

test("lint limits the workflow token to read-only contents", () => {
  const workflow = readFileSync(`${__dirname}/../../.github/workflows/lint.yml`, "utf8");
  assert.match(workflow, /^permissions:\n  contents: read\n/m);
});

test("host benchmark processing checks out the same PR merge ref as the container", () => {
  const workflow = readFileSync(`${__dirname}/../../.github/workflows/pr-test-xpu.yml`, "utf8");
  const checkout = workflow.match(/      - name: Checkout code\n([\s\S]*?)(?=\n      - name:)/)[1];
  assert.match(checkout, /ref: refs\/pull\/\$\{\{ needs\.resolve-pr\.outputs\.number \}\}\/merge/);
  assert.match(checkout, /persist-credentials: false/);
  assert.match(workflow, /PR_MERGE_REF: refs\/pull\/\$\{\{ needs\.resolve-pr\.outputs\.number \}\}\/merge/);
});

test("artifact uploads in pr-test-xpu.yml are non-blocking", () => {
  const workflow = readFileSync(`${__dirname}/../../.github/workflows/pr-test-xpu.yml`, "utf8");
  for (const name of ["Upload baseline update artifact (fork PRs)", "Upload build log"]) {
    const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const match = workflow.match(new RegExp(`      - name: ${escaped}\\n([\\s\\S]*?)(?=\\n      - name:|$)`));
    assert.ok(match, `step not found: ${name}`);
    assert.match(match[1], /continue-on-error: true/);
  }
});
