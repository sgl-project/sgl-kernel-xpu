const workflows = ["pr-test-xpu.yml", "lint.yml"];
const failedConclusions = new Set([
  "failure", "timed_out", "cancelled", "action_required", "startup_failure", "stale",
]);

module.exports = async function handleCommand({ github, context, core }) {
  const { issue, comment, repository } = context.payload;
  const command = comment.body.trim();
  if (!issue.pull_request || comment.user.type === "Bot" ||
      !["/rerun-ci", "/rerun-failed-ci"].includes(command)) {
    return;
  }

  const repo = context.repo;
  const reply = (body) => github.rest.issues.createComment({
    ...repo, issue_number: issue.number, body,
  });
  const { data: permission } = await github.rest.repos.getCollaboratorPermissionLevel({
    ...repo, username: comment.user.login,
  });
  if (!["admin", "maintain", "write"].includes(permission.permission)) {
    await reply("CI commands require write, maintain, or admin repository permission.");
    return;
  }

  const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: issue.number });
  if (pr.state !== "open" || pr.base.ref !== repository.default_branch) {
    await reply("CI commands require an open PR targeting the default branch.");
    return;
  }
  if (!pr.labels.some((label) => label.name === "run-ci")) {
    await reply("Add the `run-ci` label before requesting CI.");
    return;
  }

  const messages = [];
  for (const workflow of workflows) {
    const runs = await github.paginate(github.rest.actions.listWorkflowRuns, {
      ...repo, workflow_id: workflow, event: "pull_request", head_sha: pr.head.sha,
      per_page: 100,
    });
    const candidates = runs.filter((run) => run.head_sha === pr.head.sha &&
      (run.pull_requests.some((pull) => pull.number === pr.number) ||
       (run.pull_requests.length === 0 && run.head_branch === pr.head.ref &&
        run.head_repository.full_name === pr.head.repo.full_name)));
    if (workflow === "pr-test-xpu.yml") {
      const dispatched = await github.paginate(github.rest.actions.listWorkflowRuns, {
        ...repo, workflow_id: workflow, event: "workflow_dispatch",
        created: `>=${pr.created_at}`, per_page: 100,
      });
      const title = `PR Test (XPU) #${pr.number} @ ${pr.head.sha}`;
      candidates.push(...dispatched.filter((run) => run.display_title === title));
    }
    const active = candidates.find((run) => run.status !== "completed");
    if (active) {
      messages.push(`${workflow}: already active: ${active.html_url}`);
      continue;
    }
    const latest = candidates.sort((left, right) => right.id - left.id)[0];

    if (command === "/rerun-failed-ci") {
      if (latest && failedConclusions.has(latest.conclusion)) {
        await github.rest.actions.reRunWorkflowFailedJobs({ ...repo, run_id: latest.id });
        messages.push(`${workflow}: requested failed-job rerun: ${latest.html_url}`);
      } else {
        messages.push(`${workflow}: no failed run for the current PR head.`);
      }
    } else if (workflow === "pr-test-xpu.yml") {
      // Re-run an existing non-skipped pull_request run so GitHub updates the PR check
      // status in place; fall back to workflow_dispatch when no eligible PR run exists
      // (e.g., the PR run was skipped before `run-ci` was added).
      const latestPr = candidates.find(
        (run) => run.event === "pull_request" && run.conclusion !== "skipped",
      );
      if (latestPr) {
        await github.rest.actions.reRunWorkflow({ ...repo, run_id: latestPr.id });
        messages.push(`${workflow}: requested full rerun: ${latestPr.html_url}`);
      } else {
        await github.rest.actions.createWorkflowDispatch({
          ...repo, workflow_id: workflow, ref: repository.default_branch,
          inputs: { pr_number: String(pr.number), head_sha: pr.head.sha },
        });
        messages.push(`${workflow}: dispatched for PR #${pr.number} at \`${pr.head.sha}\`.`);
      }
    } else if (latest && latest.conclusion !== "skipped") {
      await github.rest.actions.reRunWorkflow({ ...repo, run_id: latest.id });
      messages.push(`${workflow}: requested full rerun: ${latest.html_url}`);
    } else {
      messages.push(`${workflow}: no eligible run for the current PR head.`);
    }
  }
  core.info(messages.join("\n"));
  await reply(messages.join("\n\n"));
};

const CPP_BUILD_PATTERNS = [
  /^src\//,
  /^include\//,
  /^cmake\//,
  /(^|\/)CMakeLists\.txt$/,
  /^pyproject\.toml$/,
  /^tools\/memory\//,
  /^\.github\/workflows\/pr-test-xpu\.yml$/,
  /^Dockerfile\.xpu_kernel$/,
];

function fileNeedsCppBuild(file) {
  return CPP_BUILD_PATTERNS.some((re) => re.test(file.filename) ||
    (file.previous_filename && re.test(file.previous_filename)));
}

module.exports.resolvePr = async function resolvePr({ github, context, core }) {
  const inputs = context.payload.inputs || {};
  const number = context.payload.pull_request?.number || inputs.pr_number;
  if (!/^[1-9]\d*$/.test(String(number))) {
    throw new Error("A positive PR number is required.");
  }
  const { data: pr } = await github.rest.pulls.get({
    ...context.repo, pull_number: Number(number),
  });
  if (pr.state !== "open" || pr.base.ref !== context.payload.repository.default_branch ||
      !pr.labels.some((label) => label.name === "run-ci")) {
    throw new Error("The PR must be open, target the default branch, and have run-ci.");
  }
  const expected = context.payload.pull_request?.head.sha || inputs.head_sha;
  if (expected !== pr.head.sha) {
    throw new Error("The PR head changed. Request CI again for the current head.");
  }
  let needsCppBuild = true;
  if (github.rest.pulls.listFiles) {
    try {
      const files = await github.paginate(github.rest.pulls.listFiles, {
        ...context.repo, pull_number: pr.number, per_page: 100,
      });
      if (!pr.changed_files || files.length >= pr.changed_files) {
        needsCppBuild = files.some(fileNeedsCppBuild);
      }
    } catch (err) {
      core.info(`Could not list PR files (${err.message}); defaulting needs_cpp_build=true.`);
    }
  }
  core.setOutput("number", String(pr.number));
  core.setOutput("sha", pr.head.sha);
  core.setOutput("needs_cpp_build", String(needsCppBuild));
};
