use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};

use serde_json::{Map, Value};
use telemetry::SessionTracer;

use crate::compact::{
    compact_session, compact_session_with_summary, compaction_removes_percent,
    estimate_session_tokens, should_compact, CompactionConfig, CompactionResult,
};
use crate::config::RuntimeFeatureConfig;
use crate::hooks::{HookAbortSignal, HookProgressReporter, HookRunResult, HookRunner};
use crate::permissions::{
    PermissionContext, PermissionOutcome, PermissionPolicy, PermissionPrompter,
};
use crate::session::{ContentBlock, ConversationMessage, Session};
use crate::usage::{TokenUsage, UsageTracker};

const DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD: u32 = 100_000;
const AUTO_COMPACTION_THRESHOLD_ENV_VAR: &str = "CLAUDE_CODE_AUTO_COMPACT_INPUT_TOKENS";

/// Default ceiling on text bytes held in `Session::messages` before compaction
/// fires regardless of reported token counts. Well above a normal session (the
/// token threshold trips long first), so this only catches the case the token
/// check structurally cannot see — see `maybe_auto_compact`.
const DEFAULT_RESIDENT_BYTES_THRESHOLD: usize = 8 * 1024 * 1024;
/// Least share of the session (estimated tokens, percent) an automatic
/// compaction must replace; below it, compacting costs more than it saves.
const MIN_COMPACTION_REMOVES_PERCENT: usize = 30;

/// Fully assembled request payload sent to the upstream model client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiRequest {
    pub system_prompt: Vec<String>,
    pub messages: Vec<ConversationMessage>,
}

/// Streamed events emitted while processing a single assistant turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssistantEvent {
    Thinking {
        thinking: String,
        signature: Option<String>,
    },
    TextDelta(String),
    ToolUse {
        id: String,
        name: String,
        input: String,
    },
    Usage(TokenUsage),
    PromptCache(PromptCacheEvent),
    MessageStop,
}

/// Prompt-cache telemetry captured from the provider response stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptCacheEvent {
    pub unexpected: bool,
    pub reason: String,
    pub previous_cache_read_input_tokens: u32,
    pub current_cache_read_input_tokens: u32,
    pub token_drop: u32,
}

/// Minimal streaming API contract required by [`ConversationRuntime`].
pub trait ApiClient {
    fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError>;

    /// Write the summary for an automatic compaction of `request.messages`
    /// (the whole session, before anything is removed). A client that sends
    /// it as the same request it would send next, plus one instruction, reads
    /// the conversation from the provider's prompt cache. `None` (the default)
    /// uses the heuristic summary in `compact.rs`.
    fn summarize_for_compaction(&mut self, _request: ApiRequest) -> Option<String> {
        None
    }
}

/// Trait implemented by tool dispatchers that execute model-requested tools.
pub trait ToolExecutor {
    fn execute(&mut self, tool_name: &str, input: &str) -> Result<String, ToolError>;

    /// Like [`execute`](Self::execute), but also receives the model-assigned
    /// `tool_use_id` of the call being run. The runtime always dispatches
    /// through this method; executors that need to correlate a result with
    /// the call that produced it (e.g. to route UI events) override it, and
    /// everyone else gets the default, which ignores the id.
    fn execute_with_id(
        &mut self,
        _tool_use_id: &str,
        tool_name: &str,
        input: &str,
    ) -> Result<String, ToolError> {
        self.execute(tool_name, input)
    }

    /// Whether this call may run at the same time as its neighbours. The
    /// runtime hands a run of two or more consecutive safe calls to
    /// [`execute_batch`](Self::execute_batch) instead of running them one by
    /// one; any call that isn't safe ends the run, so later calls still see
    /// its effects. Only calls whose side effects no sibling could observe
    /// (reads) should say yes. Defaults to `false`: an executor that doesn't
    /// opt in keeps strictly sequential execution.
    fn is_concurrency_safe(&self, _tool_name: &str, _input: &str) -> bool {
        false
    }

    /// Run calls that each passed [`is_concurrency_safe`](Self::is_concurrency_safe).
    /// Must return one result per call, in the order given; whether and how
    /// they overlap is up to the executor. The default runs them in sequence.
    fn execute_batch(&mut self, calls: &[ToolCall]) -> Vec<Result<String, ToolError>> {
        calls
            .iter()
            .map(|call| self.execute_with_id(&call.tool_use_id, &call.tool_name, &call.input))
            .collect()
    }

    /// Text the user sent while the turn was running, for the model to read
    /// before its next request. Asked once after each round that ran tools;
    /// the text goes into the session as a user message of its own, after
    /// that round's tool results. It is never folded into a tool result, so
    /// nothing a tool returns can pass itself off as the user. `None` (the
    /// default) adds nothing; empty or whitespace-only text is ignored.
    fn pending_user_input(&mut self) -> Option<String> {
        None
    }
}

/// One call in a batch handed to [`ToolExecutor::execute_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub tool_use_id: String,
    pub tool_name: String,
    pub input: String,
}

/// A model-issued tool call that has been through its pre-tool hook and the
/// permission check: ready to run, or already refused.
struct PreparedToolUse {
    tool_use_id: String,
    tool_name: String,
    effective_input: String,
    pre_hook_result: HookRunResult,
    outcome: PermissionOutcome,
}

/// Error returned when a tool invocation fails locally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolError {
    message: String,
}

impl ToolError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl Display for ToolError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ToolError {}

/// Error returned when a conversation turn cannot be completed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeError {
    message: String,
}

impl RuntimeError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl Display for RuntimeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for RuntimeError {}

/// Summary of one completed runtime turn, including tool results and usage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnSummary {
    pub assistant_messages: Vec<ConversationMessage>,
    pub tool_results: Vec<ConversationMessage>,
    pub prompt_cache_events: Vec<PromptCacheEvent>,
    pub iterations: usize,
    pub usage: TokenUsage,
    pub auto_compaction: Option<AutoCompactionEvent>,
}

/// Details about automatic session compaction applied during a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoCompactionEvent {
    pub removed_message_count: usize,
}

/// Coordinates the model loop, tool execution, hooks, and session updates.
pub struct ConversationRuntime<C, T> {
    session: Session,
    api_client: C,
    tool_executor: T,
    permission_policy: PermissionPolicy,
    system_prompt: Vec<String>,
    max_iterations: usize,
    usage_tracker: UsageTracker,
    hook_runner: HookRunner,
    auto_compaction_input_tokens_threshold: u32,
    auto_compaction_resident_bytes_threshold: usize,
    compaction_preserve_recent_messages: usize,
    hook_abort_signal: HookAbortSignal,
    hook_progress_reporter: Option<Box<dyn HookProgressReporter>>,
    session_tracer: Option<SessionTracer>,
}

impl<C, T> ConversationRuntime<C, T>
where
    C: ApiClient,
    T: ToolExecutor,
{
    #[must_use]
    pub fn new(
        session: Session,
        api_client: C,
        tool_executor: T,
        permission_policy: PermissionPolicy,
        system_prompt: Vec<String>,
    ) -> Self {
        Self::new_with_features(
            session,
            api_client,
            tool_executor,
            permission_policy,
            system_prompt,
            &RuntimeFeatureConfig::default(),
        )
    }

    #[must_use]
    #[allow(clippy::needless_pass_by_value)]
    pub fn new_with_features(
        session: Session,
        api_client: C,
        tool_executor: T,
        permission_policy: PermissionPolicy,
        system_prompt: Vec<String>,
        feature_config: &RuntimeFeatureConfig,
    ) -> Self {
        let usage_tracker = UsageTracker::from_session(&session);
        Self {
            session,
            api_client,
            tool_executor,
            permission_policy,
            system_prompt,
            max_iterations: usize::MAX,
            usage_tracker,
            hook_runner: HookRunner::from_feature_config(feature_config),
            auto_compaction_input_tokens_threshold: auto_compaction_threshold_from_env(),
            auto_compaction_resident_bytes_threshold: DEFAULT_RESIDENT_BYTES_THRESHOLD,
            compaction_preserve_recent_messages: CompactionConfig::default()
                .preserve_recent_messages,
            hook_abort_signal: HookAbortSignal::default(),
            hook_progress_reporter: None,
            session_tracer: None,
        }
    }

    #[must_use]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    #[must_use]
    pub fn with_auto_compaction_input_tokens_threshold(mut self, threshold: u32) -> Self {
        self.auto_compaction_input_tokens_threshold = threshold;
        self
    }

    /// How many of the newest messages an automatic compaction keeps verbatim
    /// (default 4: about two tool calls).
    #[must_use]
    pub fn with_compaction_preserve_recent_messages(mut self, count: usize) -> Self {
        self.compaction_preserve_recent_messages = count;
        self
    }

    /// Second, independent auto-compaction trigger: total bytes held in
    /// `session.messages`. See `maybe_auto_compact` for why the token threshold
    /// alone is not sufficient.
    #[must_use]
    pub fn with_auto_compaction_resident_bytes_threshold(mut self, threshold: usize) -> Self {
        self.auto_compaction_resident_bytes_threshold = threshold;
        self
    }

    #[must_use]
    pub fn with_hook_abort_signal(mut self, hook_abort_signal: HookAbortSignal) -> Self {
        self.hook_abort_signal = hook_abort_signal;
        self
    }

    #[must_use]
    pub fn with_hook_progress_reporter(
        mut self,
        hook_progress_reporter: Box<dyn HookProgressReporter>,
    ) -> Self {
        self.hook_progress_reporter = Some(hook_progress_reporter);
        self
    }

    #[must_use]
    pub fn with_session_tracer(mut self, session_tracer: SessionTracer) -> Self {
        self.session_tracer = Some(session_tracer);
        self
    }

    fn run_pre_tool_use_hook(&mut self, tool_name: &str, input: &str) -> HookRunResult {
        if let Some(reporter) = self.hook_progress_reporter.as_mut() {
            self.hook_runner.run_pre_tool_use_with_context(
                tool_name,
                input,
                Some(&self.hook_abort_signal),
                Some(reporter.as_mut()),
            )
        } else {
            self.hook_runner.run_pre_tool_use_with_context(
                tool_name,
                input,
                Some(&self.hook_abort_signal),
                None,
            )
        }
    }

    fn run_post_tool_use_hook(
        &mut self,
        tool_name: &str,
        input: &str,
        output: &str,
        is_error: bool,
    ) -> HookRunResult {
        if let Some(reporter) = self.hook_progress_reporter.as_mut() {
            self.hook_runner.run_post_tool_use_with_context(
                tool_name,
                input,
                output,
                is_error,
                Some(&self.hook_abort_signal),
                Some(reporter.as_mut()),
            )
        } else {
            self.hook_runner.run_post_tool_use_with_context(
                tool_name,
                input,
                output,
                is_error,
                Some(&self.hook_abort_signal),
                None,
            )
        }
    }

    fn run_post_tool_use_failure_hook(
        &mut self,
        tool_name: &str,
        input: &str,
        output: &str,
    ) -> HookRunResult {
        if let Some(reporter) = self.hook_progress_reporter.as_mut() {
            self.hook_runner.run_post_tool_use_failure_with_context(
                tool_name,
                input,
                output,
                Some(&self.hook_abort_signal),
                Some(reporter.as_mut()),
            )
        } else {
            self.hook_runner.run_post_tool_use_failure_with_context(
                tool_name,
                input,
                output,
                Some(&self.hook_abort_signal),
                None,
            )
        }
    }

    /// Run a session health probe to verify the runtime is functional after compaction.
    /// Returns Ok(()) if healthy, Err if the session appears broken.
    fn run_session_health_probe(&mut self) -> Result<(), String> {
        // Check if we have basic session integrity
        if self.session.messages.is_empty() && self.session.compaction.is_some() {
            // Freshly compacted with no messages - this is normal
            return Ok(());
        }

        // Verify tool executor is responsive with a non-destructive probe
        // Using glob_search with a pattern that won't match anything
        let probe_input = r#"{"pattern": "*.health-check-probe-"}"#;
        match self.tool_executor.execute("glob_search", probe_input) {
            Ok(_) => Ok(()),
            Err(e) => Err(format!("Tool executor probe failed: {e}")),
        }
    }

    /// Run a call's pre-tool hook and permission check, without executing it.
    fn prepare_tool_use(
        &mut self,
        tool_use_id: &str,
        tool_name: &str,
        input: &str,
        prompter: &mut Option<&mut dyn PermissionPrompter>,
    ) -> PreparedToolUse {
        let pre_hook_result = self.run_pre_tool_use_hook(tool_name, input);
        let effective_input = pre_hook_result
            .updated_input()
            .map_or_else(|| input.to_owned(), ToOwned::to_owned);
        let permission_context = PermissionContext::new(
            pre_hook_result.permission_override(),
            pre_hook_result.permission_reason().map(ToOwned::to_owned),
        );

        let outcome = if pre_hook_result.is_cancelled() {
            PermissionOutcome::Deny {
                reason: format_hook_message(
                    &pre_hook_result,
                    &format!("PreToolUse hook cancelled tool `{tool_name}`"),
                ),
            }
        } else if pre_hook_result.is_failed() {
            PermissionOutcome::Deny {
                reason: format_hook_message(
                    &pre_hook_result,
                    &format!("PreToolUse hook failed for tool `{tool_name}`"),
                ),
            }
        } else if pre_hook_result.is_denied() {
            PermissionOutcome::Deny {
                reason: format_hook_message(
                    &pre_hook_result,
                    &format!("PreToolUse hook denied tool `{tool_name}`"),
                ),
            }
        } else if let Some(prompt) = prompter.as_mut() {
            self.permission_policy.authorize_with_context(
                tool_name,
                &effective_input,
                &permission_context,
                Some(*prompt),
            )
        } else {
            self.permission_policy.authorize_with_context(
                tool_name,
                &effective_input,
                &permission_context,
                None,
            )
        };

        PreparedToolUse {
            tool_use_id: tool_use_id.to_owned(),
            tool_name: tool_name.to_owned(),
            effective_input,
            pre_hook_result,
            outcome,
        }
    }

    /// Execute one prepared call (or report its refusal) as a result message.
    fn run_prepared(&mut self, iteration: usize, prepared: PreparedToolUse) -> ConversationMessage {
        let PreparedToolUse {
            tool_use_id,
            tool_name,
            effective_input,
            pre_hook_result,
            outcome,
        } = prepared;
        match outcome {
            PermissionOutcome::Allow => {
                self.record_tool_started(iteration, &tool_name);
                let result =
                    self.tool_executor
                        .execute_with_id(&tool_use_id, &tool_name, &effective_input);
                self.finish_tool_use(
                    tool_use_id,
                    tool_name,
                    &effective_input,
                    &pre_hook_result,
                    result,
                )
            }
            PermissionOutcome::Deny { reason } => ConversationMessage::tool_result(
                tool_use_id,
                tool_name,
                merge_hook_feedback(pre_hook_result.messages(), reason, true),
                true,
            ),
        }
    }

    /// Execute the allowed calls of a concurrency-safe run through
    /// `execute_batch`, returning every call's result message in model order.
    fn run_prepared_batch(
        &mut self,
        iteration: usize,
        prepared: Vec<PreparedToolUse>,
    ) -> Vec<ConversationMessage> {
        let calls: Vec<ToolCall> = prepared
            .iter()
            .filter(|p| matches!(p.outcome, PermissionOutcome::Allow))
            .map(|p| ToolCall {
                tool_use_id: p.tool_use_id.clone(),
                tool_name: p.tool_name.clone(),
                input: p.effective_input.clone(),
            })
            .collect();
        for call in &calls {
            self.record_tool_started(iteration, &call.tool_name);
        }
        let mut results = self.tool_executor.execute_batch(&calls).into_iter();

        let mut messages = Vec::with_capacity(prepared.len());
        for PreparedToolUse {
            tool_use_id,
            tool_name,
            effective_input,
            pre_hook_result,
            outcome,
        } in prepared
        {
            let message = match outcome {
                PermissionOutcome::Allow => {
                    // An executor that returns too few results must not shift
                    // one call's output onto another; the missing ones fail.
                    let result = results.next().unwrap_or_else(|| {
                        Err(ToolError::new(
                            "tool executor returned no result for this call",
                        ))
                    });
                    self.finish_tool_use(
                        tool_use_id,
                        tool_name,
                        &effective_input,
                        &pre_hook_result,
                        result,
                    )
                }
                PermissionOutcome::Deny { reason } => ConversationMessage::tool_result(
                    tool_use_id,
                    tool_name,
                    merge_hook_feedback(pre_hook_result.messages(), reason, true),
                    true,
                ),
            };
            messages.push(message);
        }
        messages
    }

    /// Run the post-tool hook over an executed call's result.
    fn finish_tool_use(
        &mut self,
        tool_use_id: String,
        tool_name: String,
        effective_input: &str,
        pre_hook_result: &HookRunResult,
        result: Result<String, ToolError>,
    ) -> ConversationMessage {
        let (mut output, mut is_error) = match result {
            Ok(output) => (output, false),
            Err(error) => (error.to_string(), true),
        };
        output = merge_hook_feedback(pre_hook_result.messages(), output, false);

        let post_hook_result = if is_error {
            self.run_post_tool_use_failure_hook(&tool_name, effective_input, &output)
        } else {
            self.run_post_tool_use_hook(&tool_name, effective_input, &output, false)
        };
        let post_hook_blocked = post_hook_result.is_denied()
            || post_hook_result.is_failed()
            || post_hook_result.is_cancelled();
        if post_hook_blocked {
            is_error = true;
        }
        output = merge_hook_feedback(post_hook_result.messages(), output, post_hook_blocked);

        ConversationMessage::tool_result(tool_use_id, tool_name, output, is_error)
    }

    fn push_tool_result(
        &mut self,
        iteration: usize,
        result_message: ConversationMessage,
        tool_results: &mut Vec<ConversationMessage>,
    ) -> Result<(), RuntimeError> {
        self.session
            .push_message(result_message.clone())
            .map_err(|error| RuntimeError::new(error.to_string()))?;
        self.record_tool_finished(iteration, &result_message);
        tool_results.push(result_message);
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    pub fn run_turn(
        &mut self,
        user_input: impl Into<String>,
        mut prompter: Option<&mut dyn PermissionPrompter>,
    ) -> Result<TurnSummary, RuntimeError> {
        let user_input = user_input.into();

        // ROADMAP #38: Session-health canary - probe if context was compacted
        if self.session.compaction.is_some() {
            if let Err(error) = self.run_session_health_probe() {
                return Err(RuntimeError::new(format!(
                    "Session health probe failed after compaction: {error}. \
                     The session may be in an inconsistent state. \
                     Consider starting a fresh session with /session new."
                )));
            }
        }

        self.record_turn_started(&user_input);
        self.session
            .push_user_text(user_input)
            .map_err(|error| RuntimeError::new(error.to_string()))?;

        let mut assistant_messages = Vec::new();
        let mut tool_results = Vec::new();
        let mut prompt_cache_events = Vec::new();
        let mut iterations = 0;
        let mut auto_compaction = None;

        loop {
            iterations += 1;
            if iterations > self.max_iterations {
                let error = RuntimeError::new(
                    "conversation loop exceeded the maximum number of iterations",
                );
                self.record_turn_failed(iterations, &error);
                return Err(error);
            }

            let request = ApiRequest {
                system_prompt: self.system_prompt.clone(),
                messages: self.session.messages.clone(),
            };
            let events = match self.api_client.stream(request) {
                Ok(events) => events,
                Err(error) => {
                    self.record_turn_failed(iterations, &error);
                    return Err(error);
                }
            };
            let (assistant_message, usage, turn_prompt_cache_events) =
                match build_assistant_message(events) {
                    Ok(result) => result,
                    Err(error) => {
                        self.record_turn_failed(iterations, &error);
                        return Err(error);
                    }
                };
            if let Some(usage) = usage {
                self.usage_tracker.record(usage);
            }
            prompt_cache_events.extend(turn_prompt_cache_events);
            let pending_tool_uses = assistant_message
                .blocks
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolUse { id, name, input } => {
                        Some((id.clone(), name.clone(), input.clone()))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            self.record_assistant_iteration(
                iterations,
                &assistant_message,
                pending_tool_uses.len(),
            );

            self.session
                .push_message(assistant_message.clone())
                .map_err(|error| RuntimeError::new(error.to_string()))?;
            assistant_messages.push(assistant_message);

            if pending_tool_uses.is_empty() {
                break;
            }

            let mut next = 0;
            while next < pending_tool_uses.len() {
                // A run of consecutive calls the executor says may overlap (at
                // least one call, so an unsafe call forms a run of its own).
                let run_len = pending_tool_uses[next..]
                    .iter()
                    .take_while(|(_, name, input)| {
                        self.tool_executor.is_concurrency_safe(name, input)
                    })
                    .count()
                    .max(1);
                let run = &pending_tool_uses[next..next + run_len];
                next += run_len;

                let prepared: Vec<PreparedToolUse> = run
                    .iter()
                    .map(|(id, name, input)| self.prepare_tool_use(id, name, input, &mut prompter))
                    .collect();

                // A pre-tool hook may have rewritten an input into something
                // that is no longer safe to overlap; then the run goes one by one.
                let allowed = prepared
                    .iter()
                    .filter(|p| matches!(p.outcome, PermissionOutcome::Allow))
                    .count();
                let batchable = allowed > 1
                    && prepared.iter().all(|p| {
                        !matches!(p.outcome, PermissionOutcome::Allow)
                            || self
                                .tool_executor
                                .is_concurrency_safe(&p.tool_name, &p.effective_input)
                    });

                if batchable {
                    for result_message in self.run_prepared_batch(iterations, prepared) {
                        self.push_tool_result(iterations, result_message, &mut tool_results)?;
                    }
                } else {
                    for p in prepared {
                        let result_message = self.run_prepared(iterations, p);
                        self.push_tool_result(iterations, result_message, &mut tool_results)?;
                    }
                }
            }

            // Something the user sent mid-turn: the next request carries it.
            if let Some(text) = self
                .tool_executor
                .pending_user_input()
                .filter(|text| !text.trim().is_empty())
            {
                self.session
                    .push_user_text(text)
                    .map_err(|error| RuntimeError::new(error.to_string()))?;
            }

            // Check for compaction at the end of every iteration, not just once
            // after the loop naturally ends. A single turn can run dozens of
            // tool-call iterations without the model ever stopping to produce a
            // text-only response — the ONLY other place this was checked — so a
            // long, uninterrupted tool-call chain could sail straight past
            // auto_compaction_input_tokens_threshold with no chance to intervene
            // until the provider itself started rejecting the oversized request.
            //
            // (Re-added 2026-07-21 after an earlier revert: on the prior attempt
            // the turn had already grown to ~150 messages before crossing the
            // threshold for the first time, and compact_session's summarization
            // pass over that much accumulated content took several minutes.
            // Checking every iteration means compaction now runs against a much
            // smaller session the moment the threshold is first crossed, instead
            // of accumulating further — the fix stands; only the threshold
            // value, unchanged here, controls how large that session gets.)
            if let Some(event) = self.maybe_auto_compact() {
                auto_compaction = Some(event);
            }
        }

        if let Some(event) = self.maybe_auto_compact() {
            auto_compaction = Some(event);
        }

        let summary = TurnSummary {
            assistant_messages,
            tool_results,
            prompt_cache_events,
            iterations,
            usage: self.usage_tracker.cumulative_usage(),
            auto_compaction,
        };
        self.record_turn_completed(&summary);

        Ok(summary)
    }

    #[must_use]
    pub fn compact(&self, config: CompactionConfig) -> CompactionResult {
        compact_session(&self.session, config)
    }

    #[must_use]
    pub fn estimated_tokens(&self) -> usize {
        estimate_session_tokens(&self.session)
    }

    #[must_use]
    pub fn usage(&self) -> &UsageTracker {
        &self.usage_tracker
    }

    #[must_use]
    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn api_client_mut(&mut self) -> &mut C {
        &mut self.api_client
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    #[must_use]
    pub fn fork_session(&self, branch_name: Option<String>) -> Session {
        self.session.fork(branch_name)
    }

    #[must_use]
    pub fn into_session(self) -> Session {
        self.session
    }

    /// Approximate bytes of text held in a session's messages. Counts the string
    /// payloads only — struct overhead is noise next to tool outputs, which are
    /// what actually make a session large.
    fn estimate_session_bytes(session: &Session) -> usize {
        session
            .messages
            .iter()
            .flat_map(|m| m.blocks.iter())
            .map(|block| match block {
                ContentBlock::Text { text } => text.len(),
                ContentBlock::Thinking {
                    thinking,
                    signature,
                } => thinking.len() + signature.as_ref().map_or(0, String::len),
                ContentBlock::ToolUse { id, name, input } => id.len() + name.len() + input.len(),
                ContentBlock::ToolResult {
                    tool_use_id,
                    tool_name,
                    output,
                    ..
                } => tool_use_id.len() + tool_name.len() + output.len(),
            })
            .sum()
    }

    fn maybe_auto_compact(&mut self) -> Option<AutoCompactionEvent> {
        // Compare the threshold against the LAST API call's token count — the
        // actual size of the context as most recently sent (cache read/creation
        // tokens are part of the prompt on cache-aware providers). The cumulative
        // sum re-counts the entire context once per iteration, so a modest
        // session with a handful of tool calls crossed the threshold within a
        // single turn and compacted a conversation that was nowhere near the
        // context limit.
        let last = self.usage_tracker.current_turn_usage();
        let context_tokens = last
            .input_tokens
            .saturating_add(last.cache_read_input_tokens)
            .saturating_add(last.cache_creation_input_tokens);
        let over_tokens = context_tokens >= self.auto_compaction_input_tokens_threshold;

        // Second, independent trigger: how much the session actually HOLDS.
        //
        // The token check above measures the last request as *sent*, and callers
        // trim what they send — the Tenan client cuts non-recent tool results to
        // ~1.5k chars and windows them. So reported prompt tokens can sit well
        // under the threshold while `session.messages` keeps every byte every
        // tool ever produced, and a long tool-heavy turn could run to its
        // iteration cap holding hundreds of MB without ever compacting. It also
        // covers providers that under-report `input_tokens` (a `message_delta`
        // that omits it leaves the count at 0, disabling the check entirely).
        let resident_bytes = Self::estimate_session_bytes(&self.session);
        let over_resident = resident_bytes >= self.auto_compaction_resident_bytes_threshold;

        if !over_tokens && !over_resident {
            return None;
        }

        let config = CompactionConfig {
            preserve_recent_messages: self.compaction_preserve_recent_messages,
            max_estimated_tokens: 0,
        };
        if !should_compact(&self.session, config) {
            return None;
        }
        // Compacting rewrites the provider's prompt cache for the whole
        // conversation (and pays for a summary), so it has to remove enough to
        // be worth that. When the kept tail holds most of the session, e.g. a
        // large tool output that just arrived, wait: the tail moves on with
        // the next messages, and the check passes then.
        if compaction_removes_percent(&self.session, config) < MIN_COMPACTION_REMOVES_PERCENT {
            return None;
        }
        // The model writes the summary when the client can; it sees the whole
        // session, so the summary covers what's removed and what came before.
        let written = self.api_client.summarize_for_compaction(ApiRequest {
            system_prompt: self.system_prompt.clone(),
            messages: self.session.messages.clone(),
        });
        let result = compact_session_with_summary(&self.session, config, written.as_deref());

        if result.removed_message_count == 0 {
            return None;
        }

        self.session = result.compacted_session;
        Some(AutoCompactionEvent {
            removed_message_count: result.removed_message_count,
        })
    }

    fn record_turn_started(&self, user_input: &str) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert(
            "user_input".to_string(),
            Value::String(user_input.to_string()),
        );
        session_tracer.record("turn_started", attributes);
    }

    fn record_assistant_iteration(
        &self,
        iteration: usize,
        assistant_message: &ConversationMessage,
        pending_tool_use_count: usize,
    ) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert("iteration".to_string(), Value::from(iteration as u64));
        attributes.insert(
            "assistant_blocks".to_string(),
            Value::from(assistant_message.blocks.len() as u64),
        );
        attributes.insert(
            "pending_tool_use_count".to_string(),
            Value::from(pending_tool_use_count as u64),
        );
        session_tracer.record("assistant_iteration_completed", attributes);
    }

    fn record_tool_started(&self, iteration: usize, tool_name: &str) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert("iteration".to_string(), Value::from(iteration as u64));
        attributes.insert(
            "tool_name".to_string(),
            Value::String(tool_name.to_string()),
        );
        session_tracer.record("tool_execution_started", attributes);
    }

    fn record_tool_finished(&self, iteration: usize, result_message: &ConversationMessage) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let Some(ContentBlock::ToolResult {
            tool_name,
            is_error,
            ..
        }) = result_message.blocks.first()
        else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert("iteration".to_string(), Value::from(iteration as u64));
        attributes.insert("tool_name".to_string(), Value::String(tool_name.clone()));
        attributes.insert("is_error".to_string(), Value::Bool(*is_error));
        session_tracer.record("tool_execution_finished", attributes);
    }

    fn record_turn_completed(&self, summary: &TurnSummary) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert(
            "iterations".to_string(),
            Value::from(summary.iterations as u64),
        );
        attributes.insert(
            "assistant_messages".to_string(),
            Value::from(summary.assistant_messages.len() as u64),
        );
        attributes.insert(
            "tool_results".to_string(),
            Value::from(summary.tool_results.len() as u64),
        );
        attributes.insert(
            "prompt_cache_events".to_string(),
            Value::from(summary.prompt_cache_events.len() as u64),
        );
        session_tracer.record("turn_completed", attributes);
    }

    fn record_turn_failed(&self, iteration: usize, error: &RuntimeError) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert("iteration".to_string(), Value::from(iteration as u64));
        attributes.insert("error".to_string(), Value::String(error.to_string()));
        session_tracer.record("turn_failed", attributes);
    }
}

/// Reads the automatic compaction threshold from the environment.
#[must_use]
pub fn auto_compaction_threshold_from_env() -> u32 {
    parse_auto_compaction_threshold(
        std::env::var(AUTO_COMPACTION_THRESHOLD_ENV_VAR)
            .ok()
            .as_deref(),
    )
}

#[must_use]
fn parse_auto_compaction_threshold(value: Option<&str>) -> u32 {
    value
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .filter(|threshold| *threshold > 0)
        .unwrap_or(DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD)
}

fn build_assistant_message(
    events: Vec<AssistantEvent>,
) -> Result<
    (
        ConversationMessage,
        Option<TokenUsage>,
        Vec<PromptCacheEvent>,
    ),
    RuntimeError,
> {
    let mut text = String::new();
    let mut blocks = Vec::new();
    let mut prompt_cache_events = Vec::new();
    let mut finished = false;
    let mut usage = None;

    for event in events {
        match event {
            AssistantEvent::Thinking {
                thinking,
                signature,
            } => {
                flush_text_block(&mut text, &mut blocks);
                blocks.push(ContentBlock::Thinking {
                    thinking,
                    signature,
                });
            }
            AssistantEvent::TextDelta(delta) => text.push_str(&delta),
            AssistantEvent::ToolUse { id, name, input } => {
                flush_text_block(&mut text, &mut blocks);
                blocks.push(ContentBlock::ToolUse { id, name, input });
            }
            AssistantEvent::Usage(value) => usage = Some(value),
            AssistantEvent::PromptCache(event) => prompt_cache_events.push(event),
            AssistantEvent::MessageStop => {
                finished = true;
            }
        }
    }

    flush_text_block(&mut text, &mut blocks);

    if !finished {
        return Err(RuntimeError::new(
            "assistant stream ended without a message stop event",
        ));
    }
    if blocks.is_empty() {
        return Err(RuntimeError::new("assistant stream produced no content"));
    }

    Ok((
        ConversationMessage::assistant_with_usage(blocks, usage),
        usage,
        prompt_cache_events,
    ))
}

fn flush_text_block(text: &mut String, blocks: &mut Vec<ContentBlock>) {
    if !text.is_empty() {
        blocks.push(ContentBlock::Text {
            text: std::mem::take(text),
        });
    }
}

fn format_hook_message(result: &HookRunResult, fallback: &str) -> String {
    if result.messages().is_empty() {
        fallback.to_string()
    } else {
        result.messages().join("\n")
    }
}

fn merge_hook_feedback(messages: &[String], output: String, is_error: bool) -> String {
    if messages.is_empty() {
        return output;
    }

    let mut sections = Vec::new();
    if !output.trim().is_empty() {
        sections.push(output);
    }
    let label = if is_error {
        "Hook feedback (error)"
    } else {
        "Hook feedback"
    };
    sections.push(format!("{label}:\n{}", messages.join("\n")));
    sections.join("\n\n")
}

type ToolHandler = Box<dyn FnMut(&str) -> Result<String, ToolError>>;

/// Simple in-memory tool executor for tests and lightweight integrations.
#[derive(Default)]
pub struct StaticToolExecutor {
    handlers: BTreeMap<String, ToolHandler>,
}

impl StaticToolExecutor {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn register(
        mut self,
        tool_name: impl Into<String>,
        handler: impl FnMut(&str) -> Result<String, ToolError> + 'static,
    ) -> Self {
        self.handlers.insert(tool_name.into(), Box::new(handler));
        self
    }
}

impl ToolExecutor for StaticToolExecutor {
    fn execute(&mut self, tool_name: &str, input: &str) -> Result<String, ToolError> {
        self.handlers
            .get_mut(tool_name)
            .ok_or_else(|| ToolError::new(format!("unknown tool: {tool_name}")))?(input)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_assistant_message, parse_auto_compaction_threshold, ApiClient, ApiRequest,
        AssistantEvent, AutoCompactionEvent, ConversationRuntime, PromptCacheEvent, RuntimeError,
        StaticToolExecutor, ToolCall, ToolExecutor, DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD,
    };
    use crate::compact::CompactionConfig;
    use crate::config::{RuntimeFeatureConfig, RuntimeHookConfig};
    use crate::permissions::{
        PermissionMode, PermissionPolicy, PermissionPromptDecision, PermissionPrompter,
        PermissionRequest,
    };
    use crate::prompt::{ProjectContext, SystemPromptBuilder};
    use crate::session::{ContentBlock, ConversationMessage, MessageRole, Session};
    use crate::usage::TokenUsage;
    use crate::ToolError;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};
    use telemetry::{MemoryTelemetrySink, SessionTracer, TelemetryEvent};

    struct ScriptedApiClient {
        call_count: usize,
    }

    impl ApiClient for ScriptedApiClient {
        fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
            self.call_count += 1;
            match self.call_count {
                1 => {
                    assert!(request
                        .messages
                        .iter()
                        .any(|message| message.role == MessageRole::User));
                    Ok(vec![
                        AssistantEvent::TextDelta("Let me calculate that.".to_string()),
                        AssistantEvent::ToolUse {
                            id: "tool-1".to_string(),
                            name: "add".to_string(),
                            input: "2,2".to_string(),
                        },
                        AssistantEvent::Usage(TokenUsage {
                            input_tokens: 20,
                            output_tokens: 6,
                            cache_creation_input_tokens: 1,
                            cache_read_input_tokens: 2,
                        }),
                        AssistantEvent::MessageStop,
                    ])
                }
                2 => {
                    let last_message = request
                        .messages
                        .last()
                        .expect("tool result should be present");
                    assert_eq!(last_message.role, MessageRole::Tool);
                    Ok(vec![
                        AssistantEvent::TextDelta("The answer is 4.".to_string()),
                        AssistantEvent::Usage(TokenUsage {
                            input_tokens: 24,
                            output_tokens: 4,
                            cache_creation_input_tokens: 1,
                            cache_read_input_tokens: 3,
                        }),
                        AssistantEvent::PromptCache(PromptCacheEvent {
                            unexpected: true,
                            reason:
                                "cache read tokens dropped while prompt fingerprint remained stable"
                                    .to_string(),
                            previous_cache_read_input_tokens: 6_000,
                            current_cache_read_input_tokens: 1_000,
                            token_drop: 5_000,
                        }),
                        AssistantEvent::MessageStop,
                    ])
                }
                _ => unreachable!("extra API call"),
            }
        }
    }

    struct PromptAllowOnce;

    impl PermissionPrompter for PromptAllowOnce {
        fn decide(&mut self, request: &PermissionRequest) -> PermissionPromptDecision {
            assert_eq!(request.tool_name, "add");
            PermissionPromptDecision::Allow
        }
    }

    #[test]
    fn runs_user_to_tool_to_result_loop_end_to_end_and_tracks_usage() {
        let api_client = ScriptedApiClient { call_count: 0 };
        let tool_executor = StaticToolExecutor::new().register("add", |input| {
            let total = input
                .split(',')
                .map(|part| part.parse::<i32>().expect("input must be valid integer"))
                .sum::<i32>();
            Ok(total.to_string())
        });
        let permission_policy = PermissionPolicy::new(PermissionMode::WorkspaceWrite);
        let system_prompt = SystemPromptBuilder::new()
            .with_project_context(ProjectContext {
                cwd: PathBuf::from("/tmp/project"),
                current_date: "2026-03-31".to_string(),
                git_status: None,
                git_diff: None,
                git_context: None,
                instruction_files: Vec::new(),
            })
            .with_os("linux", "6.8")
            .build();
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            api_client,
            tool_executor,
            permission_policy,
            system_prompt,
        );

        let summary = runtime
            .run_turn("what is 2 + 2?", Some(&mut PromptAllowOnce))
            .expect("conversation loop should succeed");

        assert_eq!(summary.iterations, 2);
        assert_eq!(summary.assistant_messages.len(), 2);
        assert_eq!(summary.tool_results.len(), 1);
        assert_eq!(summary.prompt_cache_events.len(), 1);
        assert_eq!(runtime.session().messages.len(), 4);
        assert_eq!(summary.usage.output_tokens, 10);
        assert_eq!(summary.auto_compaction, None);
        assert!(matches!(
            runtime.session().messages[1].blocks[1],
            ContentBlock::ToolUse { .. }
        ));
        assert!(matches!(
            runtime.session().messages[2].blocks[0],
            ContentBlock::ToolResult {
                is_error: false,
                ..
            }
        ));
    }

    #[test]
    fn records_runtime_session_trace_events() {
        let sink = Arc::new(MemoryTelemetrySink::default());
        let tracer = SessionTracer::new("session-runtime", sink.clone());
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            ScriptedApiClient { call_count: 0 },
            StaticToolExecutor::new().register("add", |_input| Ok("4".to_string())),
            PermissionPolicy::new(PermissionMode::WorkspaceWrite),
            vec!["system".to_string()],
        )
        .with_session_tracer(tracer);

        runtime
            .run_turn("what is 2 + 2?", Some(&mut PromptAllowOnce))
            .expect("conversation loop should succeed");

        let events = sink.events();
        let trace_names = events
            .iter()
            .filter_map(|event| match event {
                TelemetryEvent::SessionTrace(trace) => Some(trace.name.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();

        assert!(trace_names.contains(&"turn_started"));
        assert!(trace_names.contains(&"assistant_iteration_completed"));
        assert!(trace_names.contains(&"tool_execution_started"));
        assert!(trace_names.contains(&"tool_execution_finished"));
        assert!(trace_names.contains(&"turn_completed"));
    }

    #[test]
    fn records_denied_tool_results_when_prompt_rejects() {
        struct RejectPrompter;
        impl PermissionPrompter for RejectPrompter {
            fn decide(&mut self, _request: &PermissionRequest) -> PermissionPromptDecision {
                PermissionPromptDecision::Deny {
                    reason: "not now".to_string(),
                }
            }
        }

        struct SingleCallApiClient;
        impl ApiClient for SingleCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                if request
                    .messages
                    .iter()
                    .any(|message| message.role == MessageRole::Tool)
                {
                    return Ok(vec![
                        AssistantEvent::TextDelta("I could not use the tool.".to_string()),
                        AssistantEvent::MessageStop,
                    ]);
                }
                Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "tool-1".to_string(),
                        name: "blocked".to_string(),
                        input: "secret".to_string(),
                    },
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new(
            Session::new(),
            SingleCallApiClient,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::WorkspaceWrite),
            vec!["system".to_string()],
        );

        let summary = runtime
            .run_turn("use the tool", Some(&mut RejectPrompter))
            .expect("conversation should continue after denied tool");

        assert_eq!(summary.tool_results.len(), 1);
        assert!(matches!(
            &summary.tool_results[0].blocks[0],
            ContentBlock::ToolResult { is_error: true, output, .. } if output == "not now"
        ));
    }

    #[test]
    fn denies_tool_use_when_pre_tool_hook_blocks() {
        struct SingleCallApiClient;
        impl ApiClient for SingleCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                if request
                    .messages
                    .iter()
                    .any(|message| message.role == MessageRole::Tool)
                {
                    return Ok(vec![
                        AssistantEvent::TextDelta("blocked".to_string()),
                        AssistantEvent::MessageStop,
                    ]);
                }
                Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "tool-1".to_string(),
                        name: "blocked".to_string(),
                        input: r#"{"path":"secret.txt"}"#.to_string(),
                    },
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new_with_features(
            Session::new(),
            SingleCallApiClient,
            StaticToolExecutor::new().register("blocked", |_input| {
                panic!("tool should not execute when hook denies")
            }),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
            &RuntimeFeatureConfig::default().with_hooks(RuntimeHookConfig::new(
                vec![shell_snippet("printf 'blocked by hook'; exit 2")],
                Vec::new(),
                Vec::new(),
            )),
        );

        let summary = runtime
            .run_turn("use the tool", None)
            .expect("conversation should continue after hook denial");

        assert_eq!(summary.tool_results.len(), 1);
        let ContentBlock::ToolResult {
            is_error, output, ..
        } = &summary.tool_results[0].blocks[0]
        else {
            panic!("expected tool result block");
        };
        assert!(
            *is_error,
            "hook denial should produce an error result: {output}"
        );
        assert!(
            output.contains("denied tool") || output.contains("blocked by hook"),
            "unexpected hook denial output: {output:?}"
        );
    }

    #[test]
    fn denies_tool_use_when_pre_tool_hook_fails() {
        struct SingleCallApiClient;
        impl ApiClient for SingleCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                if request
                    .messages
                    .iter()
                    .any(|message| message.role == MessageRole::Tool)
                {
                    return Ok(vec![
                        AssistantEvent::TextDelta("failed".to_string()),
                        AssistantEvent::MessageStop,
                    ]);
                }
                Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "tool-1".to_string(),
                        name: "blocked".to_string(),
                        input: r#"{"path":"secret.txt"}"#.to_string(),
                    },
                    AssistantEvent::MessageStop,
                ])
            }
        }

        // given
        let mut runtime = ConversationRuntime::new_with_features(
            Session::new(),
            SingleCallApiClient,
            StaticToolExecutor::new().register("blocked", |_input| {
                panic!("tool should not execute when hook fails")
            }),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
            &RuntimeFeatureConfig::default().with_hooks(RuntimeHookConfig::new(
                vec![shell_snippet("printf 'broken hook'; exit 1")],
                Vec::new(),
                Vec::new(),
            )),
        );

        // when
        let summary = runtime
            .run_turn("use the tool", None)
            .expect("conversation should continue after hook failure");

        // then
        assert_eq!(summary.tool_results.len(), 1);
        let ContentBlock::ToolResult {
            is_error, output, ..
        } = &summary.tool_results[0].blocks[0]
        else {
            panic!("expected tool result block");
        };
        assert!(
            *is_error,
            "hook failure should produce an error result: {output}"
        );
        assert!(
            output.contains("exited with status 1") || output.contains("broken hook"),
            "unexpected hook failure output: {output:?}"
        );
    }

    #[test]
    fn appends_post_tool_hook_feedback_to_tool_result() {
        struct TwoCallApiClient {
            calls: usize,
        }

        impl ApiClient for TwoCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(vec![
                        AssistantEvent::ToolUse {
                            id: "tool-1".to_string(),
                            name: "add".to_string(),
                            input: r#"{"lhs":2,"rhs":2}"#.to_string(),
                        },
                        AssistantEvent::MessageStop,
                    ]),
                    2 => {
                        assert!(request
                            .messages
                            .iter()
                            .any(|message| message.role == MessageRole::Tool));
                        Ok(vec![
                            AssistantEvent::TextDelta("done".to_string()),
                            AssistantEvent::MessageStop,
                        ])
                    }
                    _ => unreachable!("extra API call"),
                }
            }
        }

        let mut runtime = ConversationRuntime::new_with_features(
            Session::new(),
            TwoCallApiClient { calls: 0 },
            StaticToolExecutor::new().register("add", |_input| Ok("4".to_string())),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
            &RuntimeFeatureConfig::default().with_hooks(RuntimeHookConfig::new(
                vec![shell_snippet("printf 'pre hook ran'")],
                vec![shell_snippet("printf 'post hook ran'")],
                Vec::new(),
            )),
        );

        let summary = runtime
            .run_turn("use add", None)
            .expect("tool loop succeeds");

        assert_eq!(summary.tool_results.len(), 1);
        let ContentBlock::ToolResult {
            is_error, output, ..
        } = &summary.tool_results[0].blocks[0]
        else {
            panic!("expected tool result block");
        };
        assert!(
            !*is_error,
            "post hook should preserve non-error result: {output:?}"
        );
        assert!(
            output.contains('4'),
            "tool output missing value: {output:?}"
        );
        assert!(
            output.contains("pre hook ran"),
            "tool output missing pre hook feedback: {output:?}"
        );
        assert!(
            output.contains("post hook ran"),
            "tool output missing post hook feedback: {output:?}"
        );
    }

    /// The runtime must hand each call's own `tool_use_id` to the executor, in
    /// the order the model emitted the calls, so executors can correlate
    /// results without keeping a parallel queue of ids.
    #[test]
    fn executor_receives_each_tool_use_id_in_order() {
        struct TwoToolsApiClient {
            calls: usize,
        }

        impl ApiClient for TwoToolsApiClient {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(vec![
                        AssistantEvent::ToolUse {
                            id: "call-a".to_string(),
                            name: "echo".to_string(),
                            input: "first".to_string(),
                        },
                        AssistantEvent::ToolUse {
                            id: "call-b".to_string(),
                            name: "echo".to_string(),
                            input: "second".to_string(),
                        },
                        AssistantEvent::MessageStop,
                    ]),
                    _ => Ok(vec![
                        AssistantEvent::TextDelta("done".to_string()),
                        AssistantEvent::MessageStop,
                    ]),
                }
            }
        }

        struct RecordingExecutor {
            seen: std::rc::Rc<std::cell::RefCell<Vec<(String, String)>>>,
        }

        impl ToolExecutor for RecordingExecutor {
            fn execute(&mut self, _tool_name: &str, _input: &str) -> Result<String, ToolError> {
                panic!("runtime must dispatch through execute_with_id");
            }

            fn execute_with_id(
                &mut self,
                tool_use_id: &str,
                _tool_name: &str,
                input: &str,
            ) -> Result<String, ToolError> {
                self.seen
                    .borrow_mut()
                    .push((tool_use_id.to_string(), input.to_string()));
                Ok(input.to_string())
            }
        }

        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            TwoToolsApiClient { calls: 0 },
            RecordingExecutor { seen: seen.clone() },
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        runtime.run_turn("go", None).expect("tool loop succeeds");

        assert_eq!(
            *seen.borrow(),
            vec![
                ("call-a".to_string(), "first".to_string()),
                ("call-b".to_string(), "second".to_string()),
            ]
        );
    }

    /// One tool call, then a reply; keeps each request's messages.
    struct OneToolThenReplyApiClient {
        requests: std::rc::Rc<std::cell::RefCell<Vec<Vec<ConversationMessage>>>>,
    }

    impl ApiClient for OneToolThenReplyApiClient {
        fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
            let mut requests = self.requests.borrow_mut();
            requests.push(request.messages);
            if requests.len() == 1 {
                return Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "call-1".to_string(),
                        name: "echo".to_string(),
                        input: "x".to_string(),
                    },
                    AssistantEvent::MessageStop,
                ]);
            }
            Ok(vec![
                AssistantEvent::TextDelta("done".to_string()),
                AssistantEvent::MessageStop,
            ])
        }
    }

    /// Echoes each call; hands out `inbox` one entry per `pending_user_input`.
    struct InboxExecutor {
        inbox: Vec<Option<String>>,
        asked: usize,
    }

    impl ToolExecutor for InboxExecutor {
        fn execute(&mut self, _tool_name: &str, input: &str) -> Result<String, ToolError> {
            Ok(input.to_string())
        }

        fn pending_user_input(&mut self) -> Option<String> {
            self.asked += 1;
            if self.inbox.is_empty() {
                None
            } else {
                self.inbox.remove(0)
            }
        }
    }

    #[test]
    fn user_input_sent_mid_turn_follows_the_tool_results_as_a_user_message() {
        let requests = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            OneToolThenReplyApiClient {
                requests: requests.clone(),
            },
            InboxExecutor {
                inbox: vec![Some("only this year's contacts".to_string())],
                asked: 0,
            },
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        runtime.run_turn("go", None).expect("turn succeeds");

        let requests = requests.borrow();
        assert_eq!(requests.len(), 2);
        let second = &requests[1];
        let tool_result_at = second
            .iter()
            .position(|m| {
                m.blocks
                    .iter()
                    .any(|b| matches!(b, ContentBlock::ToolResult { .. }))
            })
            .expect("tool result sent");
        let last = second.last().expect("messages");
        assert_eq!(last.role, MessageRole::User);
        assert_eq!(
            last.blocks,
            vec![ContentBlock::Text {
                text: "only this year's contacts".to_string()
            }]
        );
        assert_eq!(tool_result_at, second.len() - 2);
        // Kept in the session, so the turn's history has it in place.
        assert!(runtime
            .session()
            .messages
            .iter()
            .any(|m| m.role == MessageRole::User
                && m.blocks
                    == vec![ContentBlock::Text {
                        text: "only this year's contacts".to_string()
                    }]));
    }

    #[test]
    fn pending_user_input_is_asked_only_after_rounds_that_ran_tools_and_blank_text_is_ignored() {
        let requests = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            OneToolThenReplyApiClient {
                requests: requests.clone(),
            },
            InboxExecutor {
                inbox: vec![Some("  \n".to_string())],
                asked: 0,
            },
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        runtime.run_turn("go", None).expect("turn succeeds");

        // One tool round, then the final reply: asked once, not after the reply.
        assert_eq!(runtime.tool_executor.asked, 1);
        let requests = requests.borrow();
        let last = requests[1].last().expect("messages");
        assert!(last
            .blocks
            .iter()
            .all(|b| matches!(b, ContentBlock::ToolResult { .. })));
    }

    /// Replays a fixed batch of tool calls once, then ends the turn.
    struct ScriptedCallsApiClient {
        calls: Vec<(&'static str, &'static str)>,
        sent: bool,
    }

    impl ApiClient for ScriptedCallsApiClient {
        fn stream(&mut self, _request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
            if self.sent {
                return Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ]);
            }
            self.sent = true;
            let mut events: Vec<AssistantEvent> = self
                .calls
                .iter()
                .map(|(id, name)| AssistantEvent::ToolUse {
                    id: (*id).to_string(),
                    name: (*name).to_string(),
                    input: format!("{id}-input"),
                })
                .collect();
            events.push(AssistantEvent::MessageStop);
            Ok(events)
        }
    }

    /// Treats `read`/`blocked` as concurrency-safe and logs how each call was
    /// dispatched: `batch:a,b` or `one:c`.
    struct BatchLoggingExecutor {
        log: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
        /// Results `execute_batch` drops off the end, to exercise the
        /// runtime's guard against a short result list.
        drop_from_batch: usize,
    }

    impl ToolExecutor for BatchLoggingExecutor {
        fn execute(&mut self, _tool_name: &str, _input: &str) -> Result<String, ToolError> {
            panic!("runtime must dispatch through execute_with_id or execute_batch");
        }

        fn execute_with_id(
            &mut self,
            tool_use_id: &str,
            _tool_name: &str,
            input: &str,
        ) -> Result<String, ToolError> {
            self.log.borrow_mut().push(format!("one:{tool_use_id}"));
            Ok(format!("out:{input}"))
        }

        fn is_concurrency_safe(&self, tool_name: &str, _input: &str) -> bool {
            matches!(tool_name, "read" | "blocked")
        }

        fn execute_batch(&mut self, calls: &[ToolCall]) -> Vec<Result<String, ToolError>> {
            let ids: Vec<&str> = calls.iter().map(|c| c.tool_use_id.as_str()).collect();
            self.log
                .borrow_mut()
                .push(format!("batch:{}", ids.join(",")));
            let keep = calls.len().saturating_sub(self.drop_from_batch);
            calls[..keep]
                .iter()
                .map(|c| Ok(format!("out:{}", c.input)))
                .collect()
        }
    }

    fn run_scripted_batch(
        calls: Vec<(&'static str, &'static str)>,
        drop_from_batch: usize,
    ) -> (Vec<String>, Vec<(String, String, bool)>) {
        let log = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            ScriptedCallsApiClient { calls, sent: false },
            BatchLoggingExecutor {
                log: log.clone(),
                drop_from_batch,
            },
            PermissionPolicy::new(PermissionMode::ReadOnly)
                .with_tool_requirement("read", PermissionMode::ReadOnly)
                .with_tool_requirement("write", PermissionMode::ReadOnly)
                .with_tool_requirement("blocked", PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );
        let summary = runtime.run_turn("go", None).expect("tool loop succeeds");
        let results = summary
            .tool_results
            .iter()
            .map(|message| match &message.blocks[0] {
                ContentBlock::ToolResult {
                    tool_use_id,
                    output,
                    is_error,
                    ..
                } => (tool_use_id.clone(), output.clone(), *is_error),
                other => panic!("expected a tool result, got {other:?}"),
            })
            .collect();
        let log = log.borrow().clone();
        (log, results)
    }

    #[test]
    fn consecutive_safe_calls_are_batched_and_an_unsafe_call_splits_the_run() {
        let (log, results) = run_scripted_batch(
            vec![
                ("r1", "read"),
                ("r2", "read"),
                ("w1", "write"),
                ("r3", "read"),
                ("r4", "read"),
                ("r5", "read"),
            ],
            0,
        );
        assert_eq!(log, vec!["batch:r1,r2", "one:w1", "batch:r3,r4,r5"]);
        let ids: Vec<&str> = results.iter().map(|(id, _, _)| id.as_str()).collect();
        assert_eq!(ids, vec!["r1", "r2", "w1", "r3", "r4", "r5"]);
        for (id, output, is_error) in &results {
            assert_eq!(output, &format!("out:{id}-input"));
            assert!(!is_error);
        }
    }

    #[test]
    fn a_lone_safe_call_is_not_batched() {
        let (log, _) = run_scripted_batch(vec![("w1", "write"), ("r1", "read")], 0);
        assert_eq!(log, vec!["one:w1", "one:r1"]);
    }

    #[test]
    fn a_denied_call_keeps_its_place_and_is_left_out_of_the_batch() {
        let (log, results) =
            run_scripted_batch(vec![("r1", "read"), ("b1", "blocked"), ("r2", "read")], 0);
        assert_eq!(log, vec!["batch:r1,r2"]);
        let summary: Vec<(&str, bool)> = results
            .iter()
            .map(|(id, _, is_error)| (id.as_str(), *is_error))
            .collect();
        assert_eq!(summary, vec![("r1", false), ("b1", true), ("r2", false)]);
        assert_eq!(
            results[2].1, "out:r2-input",
            "r2 must not receive b1's slot"
        );
    }

    #[test]
    fn a_short_batch_result_fails_the_missing_calls_instead_of_shifting() {
        let (_, results) =
            run_scripted_batch(vec![("r1", "read"), ("r2", "read"), ("r3", "read")], 1);
        assert_eq!(
            results[0],
            ("r1".to_string(), "out:r1-input".to_string(), false)
        );
        assert_eq!(
            results[1],
            ("r2".to_string(), "out:r2-input".to_string(), false)
        );
        assert!(results[2].2, "the call with no result must be an error");
        assert!(results[2].1.contains("no result"));
    }

    #[test]
    fn appends_post_tool_use_failure_hook_feedback_to_tool_result() {
        struct TwoCallApiClient {
            calls: usize,
        }

        impl ApiClient for TwoCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(vec![
                        AssistantEvent::ToolUse {
                            id: "tool-1".to_string(),
                            name: "fail".to_string(),
                            input: r#"{"path":"README.md"}"#.to_string(),
                        },
                        AssistantEvent::MessageStop,
                    ]),
                    2 => {
                        assert!(request
                            .messages
                            .iter()
                            .any(|message| message.role == MessageRole::Tool));
                        Ok(vec![
                            AssistantEvent::TextDelta("done".to_string()),
                            AssistantEvent::MessageStop,
                        ])
                    }
                    _ => unreachable!("extra API call"),
                }
            }
        }

        // given
        let mut runtime = ConversationRuntime::new_with_features(
            Session::new(),
            TwoCallApiClient { calls: 0 },
            StaticToolExecutor::new()
                .register("fail", |_input| Err(ToolError::new("tool exploded"))),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
            &RuntimeFeatureConfig::default().with_hooks(RuntimeHookConfig::new(
                Vec::new(),
                vec![shell_snippet("printf 'post hook should not run'")],
                vec![shell_snippet("printf 'failure hook ran'")],
            )),
        );

        // when
        let summary = runtime
            .run_turn("use fail", None)
            .expect("tool loop succeeds");

        // then
        assert_eq!(summary.tool_results.len(), 1);
        let ContentBlock::ToolResult {
            is_error, output, ..
        } = &summary.tool_results[0].blocks[0]
        else {
            panic!("expected tool result block");
        };
        assert!(
            *is_error,
            "failure hook path should preserve error result: {output:?}"
        );
        assert!(
            output.contains("tool exploded"),
            "tool output missing failure reason: {output:?}"
        );
        assert!(
            output.contains("failure hook ran"),
            "tool output missing failure hook feedback: {output:?}"
        );
        assert!(
            !output.contains("post hook should not run"),
            "normal post hook should not run on tool failure: {output:?}"
        );
    }

    #[test]
    fn reconstructs_usage_tracker_from_restored_session() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        session
            .messages
            .push(crate::session::ConversationMessage::assistant_with_usage(
                vec![ContentBlock::Text {
                    text: "earlier".to_string(),
                }],
                Some(TokenUsage {
                    input_tokens: 11,
                    output_tokens: 7,
                    cache_creation_input_tokens: 2,
                    cache_read_input_tokens: 1,
                }),
            ));

        let runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        assert_eq!(runtime.usage().turns(), 1);
        assert_eq!(runtime.usage().cumulative_usage().total_tokens(), 21);
    }

    #[test]
    fn compacts_session_after_turns() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new(
            Session::new(),
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );
        runtime.run_turn("a", None).expect("turn a");
        runtime.run_turn("b", None).expect("turn b");
        runtime.run_turn("c", None).expect("turn c");

        let result = runtime.compact(CompactionConfig {
            preserve_recent_messages: 2,
            max_estimated_tokens: 1,
        });
        assert!(result.summary.contains("Conversation summary"));
        assert_eq!(
            result.compacted_session.messages[0].role,
            MessageRole::System
        );
        assert_eq!(
            result.compacted_session.session_id,
            runtime.session().session_id
        );
        assert!(result.compacted_session.compaction.is_some());
    }

    #[test]
    fn persists_conversation_turn_messages_to_jsonl_session() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let path = temp_session_path("persisted-turn");
        let session = Session::new().with_persistence_path(path.clone());
        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        runtime
            .run_turn("persist this turn", None)
            .expect("turn should succeed");

        let restored = Session::load_from_path(&path).expect("persisted session should reload");
        fs::remove_file(&path).expect("temp session file should be removable");

        assert_eq!(restored.messages.len(), 2);
        assert_eq!(restored.messages[0].role, MessageRole::User);
        assert_eq!(restored.messages[1].role, MessageRole::Assistant);
        assert_eq!(restored.session_id, runtime.session().session_id);
    }

    #[test]
    fn forks_runtime_session_without_mutating_original() {
        let mut session = Session::new();
        session
            .push_user_text("branch me")
            .expect("message should append");

        let runtime = ConversationRuntime::new(
            session.clone(),
            ScriptedApiClient { call_count: 0 },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        let forked = runtime.fork_session(Some("alt-path".to_string()));

        assert_eq!(forked.messages, session.messages);
        assert_ne!(forked.session_id, session.session_id);
        assert_eq!(
            forked
                .fork
                .as_ref()
                .map(|fork| (fork.parent_session_id.as_str(), fork.branch_name.as_deref())),
            Some((session.session_id.as_str(), Some("alt-path")))
        );
        assert!(runtime.session().fork.is_none());
    }

    fn temp_session_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time should be after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("runtime-conversation-{label}-{nanos}.json"))
    }

    #[cfg(windows)]
    fn shell_snippet(script: &str) -> String {
        script.replace('\'', "\"")
    }

    #[cfg(not(windows))]
    fn shell_snippet(script: &str) -> String {
        script.to_string()
    }

    #[test]
    fn auto_compacts_when_context_size_crosses_threshold() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 120_000,
                        output_tokens: 4,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        session.messages = vec![
            // Older messages big enough that compacting them is worth it.
            crate::session::ConversationMessage::user_text("one ".repeat(50)),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "two ".repeat(50),
            }]),
            crate::session::ConversationMessage::user_text("three"),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "four".to_string(),
            }]),
        ];

        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");

        assert_eq!(
            summary.auto_compaction,
            Some(AutoCompactionEvent {
                removed_message_count: 2,
            })
        );
        assert_eq!(runtime.session().messages[0].role, MessageRole::System);
    }

    /// A client that writes the summary gets the whole session (so it can
    /// send the request it would send next) and its summary is the one kept.
    #[test]
    fn auto_compaction_uses_the_clients_written_summary() {
        struct SummarizingApi {
            seen: Option<usize>,
        }
        impl ApiClient for SummarizingApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 120_000,
                        output_tokens: 4,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
            fn summarize_for_compaction(&mut self, request: ApiRequest) -> Option<String> {
                self.seen = Some(request.messages.len());
                Some("Decided to rename the column to new_status.".to_string())
            }
        }

        let mut session = Session::new();
        session.messages = vec![
            crate::session::ConversationMessage::user_text("one"),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "two".to_string(),
            }]),
            crate::session::ConversationMessage::user_text("three"),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "four".to_string(),
            }]),
        ];

        let mut runtime = ConversationRuntime::new(
            session,
            SummarizingApi { seen: None },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000)
        .with_compaction_preserve_recent_messages(2);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");

        // 4 earlier + the prompt + the reply, all handed to the summarizer.
        assert_eq!(runtime.api_client.seen, Some(6));
        assert_eq!(
            summary.auto_compaction,
            Some(AutoCompactionEvent {
                removed_message_count: 4
            })
        );
        let ContentBlock::Text { text } = &runtime.session().messages[0].blocks[0] else {
            panic!("expected the continuation text");
        };
        assert!(text.contains("rename the column to new_status"), "{text}");
        assert!(
            !text.contains("Scope:"),
            "heuristic summary leaked in: {text}"
        );
        assert_eq!(runtime.session().messages.len(), 3);
    }

    #[test]
    fn auto_compaction_waits_while_the_kept_tail_holds_most_of_the_session() {
        // Over the threshold, but almost everything is in the messages that
        // compaction keeps (a large output that just arrived): compacting would
        // rewrite the whole prompt cache to save a few tokens.
        struct BigReplyApi {
            summarized: bool,
        }
        impl ApiClient for BigReplyApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("x".repeat(40_000)),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 120_000,
                        output_tokens: 10_000,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
            fn summarize_for_compaction(&mut self, _request: ApiRequest) -> Option<String> {
                self.summarized = true;
                Some("unused".to_string())
            }
        }

        let mut session = Session::new();
        session.messages = vec![
            crate::session::ConversationMessage::user_text("one"),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "two".to_string(),
            }]),
        ];
        let mut runtime = ConversationRuntime::new(
            session,
            BigReplyApi { summarized: false },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000)
        .with_compaction_preserve_recent_messages(2);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");

        assert_eq!(summary.auto_compaction, None);
        assert!(!runtime.api_client.summarized, "no summary is paid for");
        assert_eq!(runtime.session().messages.len(), 4);
    }

    #[test]
    fn does_not_auto_compact_on_cumulative_usage_across_iterations() {
        // Regression: the trigger previously summed input tokens across every
        // iteration of the turn. Each iteration re-sends the whole context, so
        // a ~60k context with one tool round-trip reported 120k "cumulative"
        // and compacted a session that was nowhere near the context limit.
        struct TwoStepApi {
            call_count: usize,
        }
        impl ApiClient for TwoStepApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                self.call_count += 1;
                if self.call_count == 1 {
                    Ok(vec![
                        AssistantEvent::ToolUse {
                            id: "tool-1".to_string(),
                            name: "noop".to_string(),
                            input: String::new(),
                        },
                        AssistantEvent::Usage(TokenUsage {
                            input_tokens: 60_000,
                            output_tokens: 4,
                            cache_creation_input_tokens: 0,
                            cache_read_input_tokens: 0,
                        }),
                        AssistantEvent::MessageStop,
                    ])
                } else {
                    Ok(vec![
                        AssistantEvent::TextDelta("done".to_string()),
                        AssistantEvent::Usage(TokenUsage {
                            input_tokens: 60_000,
                            output_tokens: 4,
                            cache_creation_input_tokens: 0,
                            cache_read_input_tokens: 0,
                        }),
                        AssistantEvent::MessageStop,
                    ])
                }
            }
        }

        let tool_executor =
            StaticToolExecutor::new().register("noop", |_input| Ok("ok".to_string()));
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            TwoStepApi { call_count: 0 },
            tool_executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");

        assert_eq!(summary.iterations, 2);
        assert_eq!(summary.usage.input_tokens, 120_000); // cumulative, for display
        assert_eq!(summary.auto_compaction, None); // live context peaked at 60k
    }

    /// The token check reads the LAST request's reported prompt size, which
    /// callers trim before sending. A provider that under-reports (or a caller
    /// that windows tool results) therefore keeps `input_tokens` small while the
    /// session itself grows without bound — this is the trigger that catches it.
    #[test]
    fn auto_compacts_on_resident_bytes_even_when_reported_tokens_stay_low() {
        struct TinyUsageApi;
        impl ApiClient for TinyUsageApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 1, // nowhere near the token threshold
                        output_tokens: 1,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        // Seed a session holding far more text than it is reporting.
        let mut session = Session::new();
        for _ in 0..8 {
            session.messages.push(ConversationMessage {
                role: MessageRole::User,
                blocks: vec![ContentBlock::Text {
                    text: "x".repeat(4096),
                }],
                usage: None,
            });
        }

        let mut runtime = ConversationRuntime::new(
            session,
            TinyUsageApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000)
        .with_auto_compaction_resident_bytes_threshold(16 * 1024);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");

        assert!(
            summary.auto_compaction.is_some(),
            "resident-byte threshold should compact despite input_tokens == 1"
        );
    }

    #[test]
    fn resident_bytes_threshold_does_not_fire_on_a_small_session() {
        struct TinyUsageApi;
        impl ApiClient for TinyUsageApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 1,
                        output_tokens: 1,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new(
            Session::new(),
            TinyUsageApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000)
        .with_auto_compaction_resident_bytes_threshold(16 * 1024);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");

        assert_eq!(summary.auto_compaction, None);
    }

    #[test]
    fn skips_auto_compaction_below_threshold() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 99_999,
                        output_tokens: 4,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new(
            Session::new(),
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");
        assert_eq!(summary.auto_compaction, None);
        assert_eq!(runtime.session().messages.len(), 2);
    }

    #[test]
    fn auto_compaction_threshold_defaults_and_parses_values() {
        assert_eq!(
            parse_auto_compaction_threshold(None),
            DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD
        );
        assert_eq!(parse_auto_compaction_threshold(Some("4321")), 4321);
        assert_eq!(
            parse_auto_compaction_threshold(Some("0")),
            DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD
        );
        assert_eq!(
            parse_auto_compaction_threshold(Some("not-a-number")),
            DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD
        );
    }

    #[test]
    fn compaction_health_probe_blocks_turn_when_tool_executor_is_broken() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                panic!("API should not run when health probe fails");
            }
        }

        let mut session = Session::new();
        session.record_compaction("summarized earlier work", 4);
        session
            .push_user_text("previous message")
            .expect("message should append");

        let tool_executor = StaticToolExecutor::new().register("glob_search", |_input| {
            Err(ToolError::new("transport unavailable"))
        });
        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            tool_executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        let error = runtime
            .run_turn("trigger", None)
            .expect_err("health probe failure should abort the turn");
        assert!(
            error
                .to_string()
                .contains("Session health probe failed after compaction"),
            "unexpected error: {error}"
        );
        assert!(
            error.to_string().contains("transport unavailable"),
            "expected underlying probe error: {error}"
        );
    }

    #[test]
    fn compaction_health_probe_skips_empty_compacted_session() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        session.record_compaction("fresh summary", 2);

        let tool_executor = StaticToolExecutor::new().register("glob_search", |_input| {
            Err(ToolError::new(
                "glob_search should not run for an empty compacted session",
            ))
        });
        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            tool_executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        let summary = runtime
            .run_turn("trigger", None)
            .expect("empty compacted session should not fail health probe");
        assert_eq!(summary.auto_compaction, None);
        assert_eq!(runtime.session().messages.len(), 2);
    }

    #[test]
    fn build_assistant_message_requires_message_stop_event() {
        // given
        let events = vec![AssistantEvent::TextDelta("hello".to_string())];

        // when
        let error = build_assistant_message(events)
            .expect_err("assistant messages should require a stop event");

        // then
        assert!(error
            .to_string()
            .contains("assistant stream ended without a message stop event"));
    }

    #[test]
    fn build_assistant_message_requires_content() {
        // given
        let events = vec![AssistantEvent::MessageStop];

        // when
        let error =
            build_assistant_message(events).expect_err("assistant messages should require content");

        // then
        assert!(error
            .to_string()
            .contains("assistant stream produced no content"));
    }

    #[test]
    fn build_assistant_message_places_thinking_block_before_text_and_tool_use() {
        // given
        let events = vec![
            AssistantEvent::Thinking {
                thinking: "pondering".to_string(),
                signature: Some("sig".to_string()),
            },
            AssistantEvent::TextDelta("hello".to_string()),
            AssistantEvent::ToolUse {
                id: "tool-1".to_string(),
                name: "echo".to_string(),
                input: "payload".to_string(),
            },
            AssistantEvent::MessageStop,
        ];

        // when
        let (message, _, _) = build_assistant_message(events)
            .expect("assistant message should preserve thinking, text, and tool blocks");

        // then
        assert_eq!(
            message.blocks,
            vec![
                ContentBlock::Thinking {
                    thinking: "pondering".to_string(),
                    signature: Some("sig".to_string()),
                },
                ContentBlock::Text {
                    text: "hello".to_string(),
                },
                ContentBlock::ToolUse {
                    id: "tool-1".to_string(),
                    name: "echo".to_string(),
                    input: "payload".to_string(),
                },
            ]
        );
    }

    #[test]
    fn static_tool_executor_rejects_unknown_tools() {
        // given
        let mut executor = StaticToolExecutor::new();

        // when
        let error = executor
            .execute("missing", "{}")
            .expect_err("unregistered tools should fail");

        // then
        assert_eq!(error.to_string(), "unknown tool: missing");
    }

    #[test]
    fn run_turn_errors_when_max_iterations_is_exceeded() {
        struct LoopingApi;

        impl ApiClient for LoopingApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "tool-1".to_string(),
                        name: "echo".to_string(),
                        input: "payload".to_string(),
                    },
                    AssistantEvent::MessageStop,
                ])
            }
        }

        // given
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            LoopingApi,
            StaticToolExecutor::new().register("echo", |input| Ok(input.to_string())),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_max_iterations(1);

        // when
        let error = runtime
            .run_turn("loop", None)
            .expect_err("conversation loop should stop after the configured limit");

        // then
        assert!(error
            .to_string()
            .contains("conversation loop exceeded the maximum number of iterations"));
    }

    #[test]
    fn run_turn_propagates_api_errors() {
        struct FailingApi;

        impl ApiClient for FailingApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Err(RuntimeError::new("upstream failed"))
            }
        }

        // given
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            FailingApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        // when
        let error = runtime
            .run_turn("hello", None)
            .expect_err("API failures should propagate");

        // then
        assert_eq!(error.to_string(), "upstream failed");
    }
}
